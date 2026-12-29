"""Standalone Stage A diagnostic runner for LiveCaptureHost.

Runs production ``AudioPipeline`` (YAMNet only; no ``ShadowObserver``) directly
as a Python script so ``Ctrl+C`` (``KeyboardInterrupt``) reliably executes the
``finally`` block, calls ``host.close(timeout=2.0)``, and flushes every final
capture metric to stdout.

Does NOT save audio, send network requests/alerts, or modify production code.
"""

import argparse
import sys
import time
from typing import Any, Callable, List, Optional, TextIO

from audio.audio_pipeline import AudioPipeline
from experiments.realtime.live_capture_host import (
    CaptureResultRecord,
    CaptureStats,
    LiveCaptureConfig,
    LiveCaptureHost,
    validate_input_device,
)


DEFAULT_DEVICE = 9
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_CHANNELS = 1
DEFAULT_DTYPE = "float32"
DEFAULT_BLOCKSIZE = 2048
DEFAULT_WINDOW_SEC = 0.96
DEFAULT_HOP_SEC = 0.48
DEFAULT_CLOSE_TIMEOUT_SEC = 2.0


def format_shutdown_summary(
    *,
    device: Optional[int],
    device_name: str,
    host_api: str,
    sample_rate: int,
    channels: int,
    dtype: str,
    blocksize: int,
    duration_sec: float,
    keyboard_interrupt: bool,
    startup_error: Optional[str],
    close_error: Optional[str],
    worker_alive: bool,
    stats: Optional[CaptureStats],
    latencies_ms: List[float],
) -> str:
    """Format the required shutdown summary with every metric explicitly listed."""
    received_chunks = stats.received_chunks if stats is not None else 0
    enqueued_chunks = stats.enqueued_chunks if stats is not None else 0
    dropped_chunks = stats.dropped_chunks if stats is not None else 0
    callback_overflows = stats.callback_overflows if stats is not None else 0
    discontinuities = stats.discontinuities if stats is not None else 0
    processed_windows = stats.processed_windows if stats is not None else 0
    worker_errors = stats.worker_errors if stats is not None else 0
    last_error = stats.last_error if stats is not None else None
    if last_error is None:
        last_error = startup_error or close_error

    lines = [
        "",
        "=== STAGE A SHUTDOWN SUMMARY ===",
        f"device=[{device}] {device_name} | API={host_api}",
        f"format=sr:{sample_rate}, ch:{channels}, dtype:{dtype}, blocksize:{blocksize}",
        f"duration_sec={duration_sec:.2f}",
        f"keyboard_interrupt={keyboard_interrupt}",
        f"startup_error={startup_error}",
        f"close_error={close_error}",
        f"received_chunks={received_chunks}",
        f"enqueued_chunks={enqueued_chunks}",
        f"dropped_chunks={dropped_chunks}",
        f"callback_overflows={callback_overflows}",
        f"discontinuities={discontinuities}",
        f"processed_windows={processed_windows}",
        f"worker_errors={worker_errors}",
        f"last_error={last_error}",
        f"worker_alive={worker_alive}",
    ]
    if latencies_ms:
        lines.append(
            f"latency_ms: min={min(latencies_ms):.1f}, "
            f"mean={sum(latencies_ms) / len(latencies_ms):.1f}, "
            f"max={max(latencies_ms):.1f}"
        )
    else:
        lines.append("latency_ms: none")
    return "\n".join(lines)


def run_diagnostic(
    *,
    device: int = DEFAULT_DEVICE,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    dtype: str = DEFAULT_DTYPE,
    blocksize: int = DEFAULT_BLOCKSIZE,
    window_duration_sec: float = DEFAULT_WINDOW_SEC,
    hop_duration_sec: float = DEFAULT_HOP_SEC,
    close_timeout_sec: float = DEFAULT_CLOSE_TIMEOUT_SEC,
    pipeline: Optional[AudioPipeline] = None,
    sd_module: Optional[Any] = None,
    stream_factory: Optional[Callable[..., Any]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    out_stream: Optional[TextIO] = None,
) -> int:
    """Run the Stage A live capture diagnostic and always flush shutdown metrics."""
    stream_out = out_stream if out_stream is not None else sys.stdout
    t_start = time.monotonic()

    device_name = "UNKNOWN"
    host_api = "UNKNOWN"
    keyboard_interrupt = False
    startup_error: Optional[str] = None
    close_error: Optional[str] = None
    latencies_ms: List[float] = []
    host: Optional[LiveCaptureHost] = None
    exit_code = 0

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
            window_duration_sec=window_duration_sec,
            hop_duration_sec=hop_duration_sec,
            reset_temporal_per_window=True,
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
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        active_pipeline.analyze_waveform = timed_analyze_waveform  # type: ignore[method-assign]

        def on_result(rec: CaptureResultRecord) -> None:
            if rec.error is not None:
                _emit(f"win={rec.window_id:03d} disc={rec.discontinuity_before} ERROR={rec.error}")
                return
            res = rec.result
            lat = latencies_ms[-1] if latencies_ms else 0.0
            if res is None:
                _emit(f"win={rec.window_id:03d} disc={rec.discontinuity_before} result=None")
                return
            _emit(
                f"win={rec.window_id:03d} disc={rec.discontinuity_before} "
                f"silent={res.is_silent} assessment={res.decision.assessment.value} "
                f"ev={res.combined_distress_evidence:.3f} lat={lat:.1f}ms"
            )

        host = LiveCaptureHost(
            config=cfg,
            pipeline=active_pipeline,
            on_result=on_result,
            sd_module=sd_module,
            stream_factory=stream_factory,
        )

        _emit("Starting LiveCaptureHost (production AudioPipeline / YAMNet only). Press Ctrl+C to stop...")
        host.start()
        while True:
            sleep_fn(0.25)

    except KeyboardInterrupt:
        keyboard_interrupt = True
        _emit("\nKeyboardInterrupt received. Shutting down...")
    except Exception as exc:
        startup_error = f"{type(exc).__name__}: {exc}"
        exit_code = 1
        _emit(f"\nDiagnostic error: {startup_error}")
    finally:
        stats: Optional[CaptureStats] = None
        worker_alive = False
        if host is not None:
            try:
                host.close(timeout=close_timeout_sec)
            except Exception as exc:
                close_error = f"{type(exc).__name__}: {exc}"
                exit_code = 1
            try:
                stats = host.get_stats()
            except Exception as exc:
                if close_error is None:
                    close_error = f"get_stats_error: {exc}"
                exit_code = 1
            worker_alive = bool(host.is_running)

        duration_sec = time.monotonic() - t_start
        summary = format_shutdown_summary(
            device=device,
            device_name=device_name,
            host_api=host_api,
            sample_rate=sample_rate,
            channels=channels,
            dtype=dtype,
            blocksize=blocksize,
            duration_sec=duration_sec,
            keyboard_interrupt=keyboard_interrupt,
            startup_error=startup_error,
            close_error=close_error,
            worker_alive=worker_alive,
            stats=stats,
            latencies_ms=latencies_ms,
        )
        _emit(summary)

    return exit_code


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage A LiveCaptureHost diagnostic runner (ShadowObserver disabled)."
    )
    parser.add_argument("--device", type=int, default=DEFAULT_DEVICE, help="Input device index (default: 9)")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Sample rate in Hz (default: 48000)")
    parser.add_argument("--blocksize", type=int, default=DEFAULT_BLOCKSIZE, help="Callback block size (default: 2048)")
    args = parser.parse_args(argv)

    return run_diagnostic(
        device=args.device,
        sample_rate=args.sample_rate,
        channels=DEFAULT_CHANNELS,
        dtype=DEFAULT_DTYPE,
        blocksize=args.blocksize,
        window_duration_sec=DEFAULT_WINDOW_SEC,
        hop_duration_sec=DEFAULT_HOP_SEC,
    )


if __name__ == "__main__":
    raise SystemExit(main())
