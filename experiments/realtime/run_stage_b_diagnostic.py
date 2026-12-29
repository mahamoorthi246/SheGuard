"""Standalone Stage B diagnostic runner (Production YAMNet + ShadowObserver).

Runs as a direct Python script (no PowerShell stdin piping) so Ctrl+C
(KeyboardInterrupt) reliably executes ``host.close(timeout=2.0)`` and flushes
every required production and shadow metric to stdout.

Safety guarantees:
- Does NOT modify ``audio/``, ``location/``, ``main.py``, or Stage A defaults.
- Does NOT save audio, trigger alerts/SMS/SOS, or make network requests.
- Shadow output is strictly metadata-only (``shadow_only=True, authoritative=False``).
"""

import argparse
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, TextIO

from audio.audio_pipeline import AudioPipeline
from experiments.realtime.live_capture_host import (
    CaptureResultRecord,
    CaptureStats,
    LiveCaptureConfig,
    LiveCaptureHost,
    ShadowBranchStats,
    validate_input_device,
)
from experiments.replay_pilot.realtime.microphone_stream import (
    EXPERIMENTAL_6S_OOD_REF_PATH,
    load_validated_ood_guard,
)
from experiments.replay_pilot.realtime.shadow_observer import (
    ShadowObserver,
    ShadowObserverConfig,
)


DEFAULT_DEVICE = 9
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_CHANNELS = 1
DEFAULT_DTYPE = "float32"
DEFAULT_BLOCKSIZE = 2048
DEFAULT_WINDOW_SEC = 0.96
DEFAULT_HOP_SEC = 0.48
DEFAULT_SHADOW_WINDOW_SEC = 6.0
DEFAULT_SHADOW_HOP_SEC = 1.5
DEFAULT_CLOSE_TIMEOUT_SEC = 2.0


def _latency_line(label: str, values_ms: List[float]) -> str:
    if not values_ms:
        return f"{label}: none"
    return (
        f"{label}: count={len(values_ms)}, min={min(values_ms):.1f}ms, "
        f"mean={sum(values_ms) / len(values_ms):.1f}ms, max={max(values_ms):.1f}ms"
    )


def format_stage_b_summary(
    *,
    device: Optional[int],
    device_name: str,
    host_api: str,
    sample_rate: int,
    channels: int,
    dtype: str,
    blocksize: int,
    ood_ref_path: str,
    duration_sec: float,
    keyboard_interrupt: bool,
    startup_error: Optional[str],
    close_error: Optional[str],
    prod_worker_alive: bool,
    shadow_feeder_alive: bool,
    shadow_observer_alive: bool,
    prod_stats: Optional[CaptureStats],
    shadow_stats: Optional[ShadowBranchStats],
    shadow_observer_processed: int,
    shadow_observer_dropped: int,
    shadow_observer_errors: int,
    prod_latencies_ms: List[float],
    shadow_latencies_ms: List[float],
) -> str:
    p_recv = prod_stats.received_chunks if prod_stats is not None else 0
    p_enq = prod_stats.enqueued_chunks if prod_stats is not None else 0
    p_drop = prod_stats.dropped_chunks if prod_stats is not None else 0
    p_ovf = prod_stats.callback_overflows if prod_stats is not None else 0
    p_disc = prod_stats.discontinuities if prod_stats is not None else 0
    p_proc = prod_stats.processed_windows if prod_stats is not None else 0
    p_err = prod_stats.worker_errors if prod_stats is not None else 0
    p_last = prod_stats.last_error if prod_stats is not None else None

    s_recv = shadow_stats.received_chunks if shadow_stats is not None else 0
    s_enq = shadow_stats.enqueued_chunks if shadow_stats is not None else 0
    s_drop = shadow_stats.dropped_chunks if shadow_stats is not None else 0
    s_ovf = shadow_stats.callback_overflows if shadow_stats is not None else 0
    s_disc = shadow_stats.discontinuities if shadow_stats is not None else 0
    s_sub = shadow_stats.submitted_windows if shadow_stats is not None else 0
    s_err = (shadow_stats.errors if shadow_stats is not None else 0) + shadow_observer_errors
    s_last = shadow_stats.last_error if shadow_stats is not None else None

    lines = [
        "",
        "=== STAGE B SHUTDOWN SUMMARY ===",
        f"device=[{device}] {device_name} | API={host_api}",
        f"format=sr:{sample_rate}, ch:{channels}, dtype:{dtype}, blocksize:{blocksize}",
        f"ood_ref={ood_ref_path}",
        f"duration_sec={duration_sec:.2f}",
        f"keyboard_interrupt={keyboard_interrupt}",
        f"startup_error={startup_error}",
        f"close_error={close_error}",
        "--- production ---",
        f"prod_received_chunks={p_recv}",
        f"prod_enqueued_chunks={p_enq}",
        f"prod_dropped_chunks={p_drop}",
        f"prod_callback_overflows={p_ovf}",
        f"prod_discontinuities={p_disc}",
        f"prod_processed_windows={p_proc}",
        f"prod_worker_errors={p_err}",
        f"prod_last_error={p_last}",
        f"prod_worker_alive={prod_worker_alive}",
        _latency_line("prod_latency_ms", prod_latencies_ms),
        "--- shadow (shadow_only=True, authoritative=False) ---",
        f"shadow_received_chunks={s_recv}",
        f"shadow_enqueued_chunks={s_enq}",
        f"shadow_dropped_chunks={s_drop + shadow_observer_dropped}",
        f"shadow_feeder_dropped_chunks={s_drop}",
        f"shadow_observer_dropped_chunks={shadow_observer_dropped}",
        f"shadow_callback_overflows={s_ovf}",
        f"shadow_discontinuities={s_disc}",
        f"shadow_submitted_windows={s_sub}",
        f"shadow_processed_windows={shadow_observer_processed}",
        f"shadow_errors={s_err}",
        f"shadow_last_error={s_last}",
        f"shadow_feeder_alive={shadow_feeder_alive}",
        f"shadow_observer_alive={shadow_observer_alive}",
        _latency_line("shadow_latency_ms", shadow_latencies_ms),
    ]
    return "\n".join(lines)


def run_stage_b_diagnostic(
    *,
    device: int = DEFAULT_DEVICE,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    dtype: str = DEFAULT_DTYPE,
    blocksize: int = DEFAULT_BLOCKSIZE,
    ood_ref_path: Optional[pathlib.Path] = None,
    close_timeout_sec: float = DEFAULT_CLOSE_TIMEOUT_SEC,
    pipeline: Optional[AudioPipeline] = None,
    shadow_observer: Optional[ShadowObserver] = None,
    sd_module: Optional[Any] = None,
    stream_factory: Optional[Callable[..., Any]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    out_stream: Optional[TextIO] = None,
) -> int:
    stream_out = out_stream if out_stream is not None else sys.stdout
    t_start = time.monotonic()

    device_name = "UNKNOWN"
    host_api = "UNKNOWN"
    keyboard_interrupt = False
    startup_error: Optional[str] = None
    close_error: Optional[str] = None
    prod_latencies_ms: List[float] = []
    shadow_latencies_ms: List[float] = []
    host: Optional[LiveCaptureHost] = None
    observer: Optional[ShadowObserver] = shadow_observer
    exit_code = 0

    resolved_ood_ref = pathlib.Path(ood_ref_path) if ood_ref_path is not None else pathlib.Path(EXPERIMENTAL_6S_OOD_REF_PATH)

    def _emit(line: str) -> None:
        stream_out.write(line + "\n")
        stream_out.flush()

    try:
        if sd_module is None:
            import sounddevice as sd_module  # type: ignore[no-redef]

        cfg = LiveCaptureConfig(
            device=device,
            sample_rate=sample_rate,
            channels=channels,
            dtype=dtype,
            blocksize=blocksize,
            window_duration_sec=DEFAULT_WINDOW_SEC,
            hop_duration_sec=DEFAULT_HOP_SEC,
            reset_temporal_per_window=True,
            shadow_enabled=True,
            shadow_window_sec=DEFAULT_SHADOW_WINDOW_SEC,
            shadow_hop_sec=DEFAULT_SHADOW_HOP_SEC,
        )

        info = validate_input_device(cfg, sd_module=sd_module)
        device_name = str(info.get("name", "UNKNOWN"))
        if "hostapi" in info and hasattr(sd_module, "query_hostapis"):
            try:
                host_api = str(sd_module.query_hostapis(info["hostapi"])["name"])
            except Exception:
                host_api = "UNKNOWN"

        _emit(
            f"Validated device [{cfg.device}]: {device_name} | API={host_api} | "
            f"sr={cfg.sample_rate} ch={cfg.channels} dtype={cfg.dtype} blocksize={cfg.blocksize}"
        )
        _emit(f"Shadow OOD reference: {resolved_ood_ref}")

        active_pipeline = pipeline if pipeline is not None else AudioPipeline()
        orig_analyze = active_pipeline.analyze_waveform

        def timed_analyze_waveform(
            waveform: Any,
            sample_rate: int,
            source_path: str = "<memory>",
            reset_temporal: bool = True,
        ) -> Any:
            t0 = time.perf_counter()
            try:
                return orig_analyze(
                    waveform,
                    sample_rate=sample_rate,
                    source_path=source_path,
                    reset_temporal=reset_temporal,
                )
            finally:
                prod_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        active_pipeline.analyze_waveform = timed_analyze_waveform  # type: ignore[method-assign]

        def on_prod_result(rec: CaptureResultRecord) -> None:
            if rec.error is not None:
                _emit(f"[PROD] win={rec.window_id:03d} disc={rec.discontinuity_before} ERROR={rec.error}")
                return
            res = rec.result
            lat = prod_latencies_ms[-1] if prod_latencies_ms else 0.0
            if res is None:
                _emit(f"[PROD] win={rec.window_id:03d} disc={rec.discontinuity_before} result=None")
                return
            _emit(
                f"[PROD] win={rec.window_id:03d} disc={rec.discontinuity_before} "
                f"silent={res.is_silent} assessment={res.decision.assessment.value} "
                f"ev={res.combined_distress_evidence:.3f} lat={lat:.1f}ms"
            )

        def on_shadow_record(rec: Dict[str, Any]) -> None:
            proc_ms = rec.get("processing_ms")
            if isinstance(proc_ms, (int, float)):
                shadow_latencies_ms.append(float(proc_ms))
            _emit(
                f"[SHADOW] win={rec.get('window_id')} ood={rec.get('is_ood')} "
                f"gated={rec.get('gated_low_energy')} label={rec.get('experimental_label')} "
                f"skip={rec.get('skipped_reason')} lat={proc_ms}ms "
                f"shadow_only={rec.get('shadow_only')} auth={rec.get('authoritative')}"
            )

        if observer is None:
            ood_guard, verified_ref, ref_mode = load_validated_ood_guard(resolved_ood_ref)
            _emit(f"Loaded OOD guard: path={verified_ref} | mode={ref_mode}")
            observer = ShadowObserver(
                config=ShadowObserverConfig(
                    enabled=True,
                    sample_rate=cfg.sample_rate,
                    window_sec=cfg.shadow_window_sec,
                    ood_ref_path=verified_ref,
                ),
                ood_guard=ood_guard,
                on_record=on_shadow_record,
            )

        host = LiveCaptureHost(
            config=cfg,
            pipeline=active_pipeline,
            on_result=on_prod_result,
            sd_module=sd_module,
            stream_factory=stream_factory,
            shadow_observer=observer,
        )

        _emit("Starting Stage B (Production YAMNet + ShadowObserver). Press Ctrl+C after ~10-15s...")
        host.start()
        while True:
            sleep_fn(0.25)

    except KeyboardInterrupt:
        keyboard_interrupt = True
        _emit("\nKeyboardInterrupt received. Shutting down both branches...")
    except Exception as exc:
        startup_error = f"{type(exc).__name__}: {exc}"
        exit_code = 1
        _emit(f"\nDiagnostic error: {startup_error}")
    finally:
        prod_stats: Optional[CaptureStats] = None
        shadow_stats: Optional[ShadowBranchStats] = None
        prod_worker_alive = False
        shadow_feeder_alive = False
        shadow_observer_alive = False
        obs_processed = 0
        obs_dropped = 0
        obs_errors = 0

        if host is not None:
            try:
                host.close(timeout=close_timeout_sec)
            except Exception as exc:
                close_error = f"{type(exc).__name__}: {exc}"
                exit_code = 1
            try:
                prod_stats = host.get_stats()
            except Exception as exc:
                close_error = close_error or f"prod_stats_error: {exc}"
                exit_code = 1
            try:
                shadow_stats = host.get_shadow_stats()
            except Exception as exc:
                close_error = close_error or f"shadow_stats_error: {exc}"
                exit_code = 1
            prod_worker_alive = bool(host.is_running)
            shadow_feeder_alive = bool(shadow_stats.feeder_alive) if shadow_stats is not None else False
        elif observer is not None:
            try:
                observer.close(timeout=close_timeout_sec)
            except Exception as exc:
                close_error = f"observer_close_error: {exc}"
                exit_code = 1

        if observer is not None:
            shadow_observer_alive = bool(observer.is_running)
            obs_processed = int(getattr(observer, "processed_windows", 0))
            obs_dropped = int(getattr(observer, "dropped_chunks", 0))
            obs_errors = int(getattr(observer, "errors", 0))

        duration_sec = time.monotonic() - t_start
        _emit(
            format_stage_b_summary(
                device=device,
                device_name=device_name,
                host_api=host_api,
                sample_rate=sample_rate,
                channels=channels,
                dtype=dtype,
                blocksize=blocksize,
                ood_ref_path=str(resolved_ood_ref),
                duration_sec=duration_sec,
                keyboard_interrupt=keyboard_interrupt,
                startup_error=startup_error,
                close_error=close_error,
                prod_worker_alive=prod_worker_alive,
                shadow_feeder_alive=shadow_feeder_alive,
                shadow_observer_alive=shadow_observer_alive,
                prod_stats=prod_stats,
                shadow_stats=shadow_stats,
                shadow_observer_processed=obs_processed,
                shadow_observer_dropped=obs_dropped,
                shadow_observer_errors=obs_errors,
                prod_latencies_ms=prod_latencies_ms,
                shadow_latencies_ms=shadow_latencies_ms,
            )
        )

    return exit_code


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage B integrated diagnostic runner (Production YAMNet + ShadowObserver)."
    )
    parser.add_argument("--device", type=int, default=DEFAULT_DEVICE, help="Input device index (default: 9)")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Sample rate in Hz (default: 48000)")
    parser.add_argument("--blocksize", type=int, default=DEFAULT_BLOCKSIZE, help="Callback block size (default: 2048)")
    parser.add_argument(
        "--ood-ref",
        type=pathlib.Path,
        default=pathlib.Path(EXPERIMENTAL_6S_OOD_REF_PATH),
        help="Path to validated 6s OOD reference NPZ",
    )
    args = parser.parse_args(argv)

    return run_stage_b_diagnostic(
        device=args.device,
        sample_rate=args.sample_rate,
        channels=DEFAULT_CHANNELS,
        dtype=DEFAULT_DTYPE,
        blocksize=args.blocksize,
        ood_ref_path=args.ood_ref,
    )


if __name__ == "__main__":
    raise SystemExit(main())
