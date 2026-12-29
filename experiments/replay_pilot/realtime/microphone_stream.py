"""Real-time microphone capture prototype for SheGuard AI replay experiments.

IMPORTANT WARNING:
Strictly EXPERIMENTAL — NOT validated for real-world deployment.
Underlying frozen pilot models were trained on 45 pairs from separate capture
sessions using a single playback device (`laptop_speaker`). Never saves audio
to disk and never captures audio automatically on import.

Usage:
    python -m experiments.replay_pilot.realtime.microphone_stream --list-devices
    python -m experiments.replay_pilot.realtime.microphone_stream
    python -m experiments.replay_pilot.realtime.microphone_stream --device 1
"""

import argparse
import pathlib
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = REALTIME_DIR.parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from ood_guard import ReplayOODGuard  # noqa: E402
from streaming_simulator import (  # noqa: E402
    EXPERIMENTAL_WARNING,
    BoundedAudioQueue,
    RollingRingBuffer,
    StreamingConfig,
    StreamingReplaySimulator,
    TemporalSmoother,
    load_frozen_pilot_models,
)
from train_replay_pilot import extract_replay_features_from_array  # noqa: E402


class MicrophoneError(RuntimeError):
    """Raised when the selected microphone device is missing or incompatible."""


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except Exception as exc:
        raise MicrophoneError(
            f"Failed to import sounddevice in current environment: {exc}"
        ) from exc
    return sd


def list_input_devices(sd_module: Optional[Any] = None) -> List[Dict[str, Any]]:
    """Query available input-capable audio devices without opening a stream."""
    sd = sd_module if sd_module is not None else _import_sounddevice()
    devices = sd.query_devices()
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    result: List[Dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in > 0:
            result.append(
                {
                    "index": idx,
                    "name": str(dev.get("name", "")),
                    "max_input_channels": max_in,
                    "default_samplerate": float(dev.get("default_samplerate", 0.0)),
                    "is_default": (idx == default_in),
                }
            )
    return result


def validate_input_device(
    device: Optional[int],
    sample_rate: int = 48000,
    channels: int = 1,
    dtype: str = "float32",
    sd_module: Optional[Any] = None,
) -> int:
    """Validate that an input device exists and supports the requested format."""
    sd = sd_module if sd_module is not None else _import_sounddevice()
    if device is None:
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        if default_in is None or int(default_in) < 0:
            raise MicrophoneError("No default microphone input device is available.")
        device_idx = int(default_in)
    else:
        device_idx = int(device)

    try:
        dev_info = sd.query_devices(device_idx)
    except Exception as exc:
        raise MicrophoneError(f"Invalid input device index {device_idx}: {exc}") from exc

    if int(dev_info.get("max_input_channels", 0)) < channels:
        raise MicrophoneError(
            f"Device {device_idx} ('{dev_info.get('name')}') does not support "
            f"{channels} input channel(s)."
        )

    try:
        sd.check_input_settings(
            device=device_idx,
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
        )
    except Exception as exc:
        raise MicrophoneError(
            f"Device {device_idx} does not support {sample_rate} Hz, "
            f"{channels} ch, {dtype}: {exc}"
        ) from exc

    return device_idx


DEFAULT_OOD_REF_PATH = PILOT_DIR / "pilot_features_48k.npz"
EXPERIMENTAL_6S_OOD_REF_PATH = PILOT_DIR / "pilot_features_48k_6s_ref.npz"
EXPECTED_FEATURE_DIM = 120


def load_validated_ood_guard(
    ref_path: Optional[pathlib.Path] = None,
    expected_dim: int = EXPECTED_FEATURE_DIM,
) -> Tuple[ReplayOODGuard, pathlib.Path, str]:
    """Load and validate a ReplayOODGuard reference NPZ without changing thresholds."""
    resolved = pathlib.Path(ref_path) if ref_path is not None else DEFAULT_OOD_REF_PATH
    if not resolved.is_file():
        raise MicrophoneError(f"OOD reference NPZ not found: {resolved}")

    try:
        data = np.load(str(resolved), allow_pickle=False)
    except Exception as exc:
        raise MicrophoneError(f"Failed to load OOD reference NPZ '{resolved}': {exc}") from exc

    if "X" not in data:
        raise MicrophoneError(f"OOD reference NPZ missing required 'X' array: {resolved}")

    X = np.asarray(data["X"], dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1:
        raise MicrophoneError(
            f"OOD reference 'X' must be a non-empty 2D array, got shape {X.shape} in '{resolved}'."
        )
    if X.shape[1] != expected_dim:
        raise MicrophoneError(
            f"OOD reference feature dimension mismatch in '{resolved}': "
            f"expected {expected_dim}, got {X.shape[1]}."
        )
    if not np.all(np.isfinite(X)):
        raise MicrophoneError(f"OOD reference contains non-finite value(s): {resolved}")

    try:
        if resolved.resolve() == DEFAULT_OOD_REF_PATH.resolve():
            mode = "full_clip_default"
        elif resolved.resolve() == EXPERIMENTAL_6S_OOD_REF_PATH.resolve():
            mode = "window_6s_experimental"
        elif "label" in data and str(data["label"]) == "EXPERIMENTAL_6S_OOD_REF_ONLY":
            mode = "window_6s_experimental"
        else:
            mode = "custom"
    except Exception:
        mode = "custom"

    guard = ReplayOODGuard.from_npz(str(resolved))
    return guard, resolved, mode


class LiveMicrophoneProcessor:
    """Coordinates lightweight audio callback, bounded queue, discontinuity guard, and worker."""

    def __init__(
        self,
        config: StreamingConfig = StreamingConfig(),
        simulator: Optional[StreamingReplaySimulator] = None,
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
        diagnostics: bool = False,
        device_index: Optional[int] = None,
        ood_guard: Optional[ReplayOODGuard] = None,
        ood_ref_path: Optional[pathlib.Path] = None,
        feature_extractor: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.config = config
        using_default_sim = simulator is None
        self.on_result = on_result
        self.diagnostics = diagnostics
        self.device_index = device_index
        self.feature_extractor = feature_extractor or extract_replay_features_from_array
        self.ood_ref_path: Optional[pathlib.Path] = None
        self.ood_ref_mode: str = "explicit_guard"
        if ood_guard is not None:
            if not isinstance(ood_guard, ReplayOODGuard):
                raise TypeError(
                    f"ood_guard must be a ReplayOODGuard instance, got {type(ood_guard).__name__}."
                )
            self.ood_guard: ReplayOODGuard = ood_guard
        elif using_default_sim or ood_ref_path is not None:
            guard, resolved_path, mode = load_validated_ood_guard(ood_ref_path)
            self.ood_guard = guard
            self.ood_ref_path = resolved_path
            self.ood_ref_mode = mode
        else:
            raise ValueError(
                "LiveMicrophoneProcessor requires an explicit ReplayOODGuard when a custom "
                "simulator is provided (fail-closed OOD protection)."
            )
        self.simulator = simulator or StreamingReplaySimulator(
            config=config,
            models=load_frozen_pilot_models(),
            ood_guard=self.ood_guard,
        )

        self.audio_queue = BoundedAudioQueue(maxsize=config.queue_maxsize)
        self.ring = RollingRingBuffer(capacity=config.window_samples)
        self.smoother = TemporalSmoother(max_windows=config.smoothing_windows)

        self._stop_event = threading.Event()
        self._discontinuity_event = threading.Event()
        self._lock = threading.Lock()

        self.callback_overflows: int = 0
        self.discontinuity_count: int = 0
        self.window_index: int = 0
        self._next_trigger_sample: int = config.window_samples
        self._worker_thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None

    @property
    def total_drops(self) -> int:
        return self.audio_queue.dropped_chunks + self.callback_overflows

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """Lightweight PortAudio callback: ONLY copies chunk into bounded queue.

        Never performs Librosa feature extraction or ML inference here.
        """
        if status:
            # PortAudio reports input_overflow or other stream flags via status
            input_overflow = getattr(status, "input_overflow", False)
            if input_overflow:
                with self._lock:
                    self.callback_overflows += 1
                self._discontinuity_event.set()
            else:
                self._discontinuity_event.set()

        if indata is None or frames <= 0:
            return

        # Copy 1D mono float32 chunk cleanly
        chunk = np.asarray(indata[:, 0] if indata.ndim == 2 else indata, dtype=np.float32).copy()
        accepted = self.audio_queue.push_nowait(chunk)
        if not accepted:
            self._discontinuity_event.set()

    def _reset_after_discontinuity(self, reason: str) -> Dict[str, Any]:
        """Reset rolling buffer and smoother so pre- and post-drop audio never splice."""
        with self._lock:
            self.discontinuity_count += 1
        # Drain any stale queued chunks from before the discontinuity
        while not self.audio_queue.empty():
            self.audio_queue.pop_nowait()

        self.ring = RollingRingBuffer(capacity=self.config.window_samples)
        self.smoother.reset()
        self._next_trigger_sample = self.config.window_samples

        event: Dict[str, Any] = {
            "window_index": self.window_index,
            "event": "DISCONTINUITY_RESET",
            "reason": reason,
            "rms": 0.0,
            "primary_label": "UNCERTAIN",
            "smoothed_label": "UNCERTAIN",
            "prob_live": None,
            "prob_playback": None,
            "logistic_regression": None,
            "random_forest": None,
            "rbf_svm_diagnostic": None,
            "feature_extraction_time_ms": 0.0,
            "inference_time_ms": 0.0,
            "dropped_chunks": self.audio_queue.dropped_chunks,
            "callback_overflows": self.callback_overflows,
            "discontinuity_count": self.discontinuity_count,
        }
        self.window_index += 1
        return event

    @staticmethod
    def _compute_audio_diagnostics(window_audio: np.ndarray, sample_rate: int) -> Dict[str, float]:
        """Compute RMS, peak amplitude, and noise-floor estimate (10th-pct frame RMS)."""
        arr = np.asarray(window_audio, dtype=np.float64)
        rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        # 20 ms non-overlapping frames for a lightweight noise-floor estimate
        frame_len = max(1, int(0.02 * sample_rate))
        num_frames = arr.size // frame_len
        if num_frames >= 2:
            framed = arr[: num_frames * frame_len].reshape(num_frames, frame_len)
            frame_rms = np.sqrt(np.mean(np.square(framed), axis=1))
            noise_floor = float(np.percentile(frame_rms, 10))
        else:
            noise_floor = rms
        return {
            "rms": rms,
            "peak": peak,
            "noise_floor": noise_floor,
        }

    def process_pending_once(self) -> List[Dict[str, Any]]:
        """Process queued chunks once (safe to call directly in unit tests)."""
        outputs: List[Dict[str, Any]] = []

        if self._discontinuity_event.is_set():
            self._discontinuity_event.clear()
            ev = self._reset_after_discontinuity("Audio overflow or dropped chunk detected.")
            outputs.append(ev)
            if self.on_result is not None:
                self.on_result(ev)
            return outputs

        while not self.audio_queue.empty():
            if self._discontinuity_event.is_set():
                self._discontinuity_event.clear()
                ev = self._reset_after_discontinuity("Audio overflow during processing.")
                outputs.append(ev)
                if self.on_result is not None:
                    self.on_result(ev)
                break

            chunk = self.audio_queue.pop_nowait()
            if chunk is None:
                break
            self.ring.write(chunk)

            while self.ring.is_filled and self.ring.total_written >= self._next_trigger_sample:
                snapshot = self.ring.read_latest()
                end_sec = float(self._next_trigger_sample) / float(self.config.sample_rate)
                start_sec = max(0.0, end_sec - self.config.window_sec)
                diag = self._compute_audio_diagnostics(snapshot, self.config.sample_rate)

                is_gated = (not np.isfinite(diag["rms"])) or (diag["rms"] < self.config.rms_threshold)
                ood_res: Optional[Dict[str, Any]] = None
                ood_flagged = False
                feat_ms = 0.0
                inf_ms = 0.0

                if is_gated:
                    # CRITICAL FIX: invalidate stale temporal history immediately when
                    # audio drops below the RMS gate so old PLAYBACK_LIKELY predictions
                    # and probabilities never persist across silence.
                    self.smoother.reset()
                    w_res: Dict[str, Any] = {
                        "window_index": self.window_index,
                        "start_sec": round(start_sec, 4),
                        "end_sec": round(end_sec, 4),
                        "rms": round(diag["rms"], 6),
                        "gated_low_energy": True,
                        "primary_label": "UNCERTAIN",
                        "smoothed_label": "UNCERTAIN",
                        "smoothed_pb_prob": None,
                        "logistic_regression": None,
                        "random_forest": None,
                        "rbf_svm_diagnostic": None,
                    }
                    p_pb = None
                    p_live = None
                else:
                    try:
                        t_feat0 = time.perf_counter()
                        feat_vec, _ = self.feature_extractor(snapshot, sr=self.config.sample_rate)
                        feat_ms = (time.perf_counter() - t_feat0) * 1000.0
                        ood_res = self.ood_guard.assess(feat_vec)
                        if not isinstance(ood_res, dict) or not isinstance(ood_res.get("is_ood"), bool):
                            raise ValueError(f"Malformed OOD assessment result: {ood_res!r}")
                        ood_flagged = ood_res["is_ood"]
                    except Exception as exc:
                        self.smoother.reset()
                        ood_flagged = True
                        ood_res = {
                            "is_ood": True,
                            "max_abs_z": float("inf"),
                            "rms_z": float("inf"),
                            "reason": f"Feature/OOD evaluation failed: {exc}",
                        }

                    if ood_flagged:
                        # Do NOT run LR/RF/SVM classification on OOD windows.
                        self.smoother.reset()
                        w_res = {
                            "window_index": self.window_index,
                            "start_sec": round(start_sec, 4),
                            "end_sec": round(end_sec, 4),
                            "rms": round(diag["rms"], 6),
                            "gated_low_energy": False,
                            "primary_label": "UNCERTAIN",
                            "smoothed_label": "UNCERTAIN",
                            "smoothed_pb_prob": None,
                            "logistic_regression": None,
                            "random_forest": None,
                            "rbf_svm_diagnostic": None,
                        }
                        p_pb = None
                        p_live = None
                    else:
                        w_res, _sim_feat_ms, inf_ms = self.simulator._evaluate_window(
                            window_idx=self.window_index,
                            window_audio=snapshot,
                            start_sec=start_sec,
                            end_sec=end_sec,
                            smoother=self.smoother,
                            precomputed_features=feat_vec,
                            ood_result=ood_res,
                        )
                        lr_info = w_res.get("logistic_regression")
                        rf_info = w_res.get("random_forest")
                        if lr_info is not None and rf_info is not None:
                            p_pb = 0.5 * (lr_info["prob_playback"] + rf_info["prob_playback"])
                            p_live = 1.0 - p_pb
                        elif w_res.get("smoothed_pb_prob") is not None:
                            p_pb = float(w_res["smoothed_pb_prob"])
                            p_live = 1.0 - p_pb
                        else:
                            p_pb = None
                            p_live = None

                self.window_index += 1
                self._next_trigger_sample += self.config.hop_samples

                event: Dict[str, Any] = {
                    **w_res,
                    "event": "WINDOW_PREDICTION",
                    "ood_flagged": ood_flagged,
                    "ood": ood_res,
                    "prob_live": round(p_live, 6) if p_live is not None else None,
                    "prob_playback": round(p_pb, 6) if p_pb is not None else None,
                    "feature_extraction_time_ms": round(feat_ms, 3),
                    "inference_time_ms": round(inf_ms, 3),
                    "dropped_chunks": self.audio_queue.dropped_chunks,
                    "callback_overflows": self.callback_overflows,
                    "discontinuity_count": self.discontinuity_count,
                }
                if self.diagnostics:
                    event["diagnostics"] = {
                        "device_index": self.device_index,
                        "sample_rate": self.config.sample_rate,
                        "rms": round(diag["rms"], 6),
                        "peak": round(diag["peak"], 6),
                        "noise_floor": round(diag["noise_floor"], 6),
                        "rms_threshold": self.config.rms_threshold,
                        "gate_decision": "GATED" if is_gated else "PASS",
                    }
                outputs.append(event)
                if self.on_result is not None:
                    self.on_result(event)

        return outputs

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.process_pending_once()
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._stop_event.set()
                break
            time.sleep(0.02)

    def start_worker(self) -> None:
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def stop_worker(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)
            self._worker_thread = None

    def run_stream(
        self,
        device: Optional[int] = None,
        sd_module: Optional[Any] = None,
    ) -> None:
        """Open sounddevice InputStream and process live mic audio until Ctrl+C."""
        sd = sd_module if sd_module is not None else _import_sounddevice()
        device_idx = validate_input_device(
            device=device,
            sample_rate=self.config.sample_rate,
            channels=1,
            dtype="float32",
            sd_module=sd,
        )
        self.device_index = device_idx

        print(f"WARNING: {EXPERIMENTAL_WARNING}")
        print(
            f"Starting microphone stream on device index {device_idx} "
            f"({self.config.sample_rate} Hz, mono, float32, block={self.config.chunk_samples}, "
            f"window={self.config.window_sec}s, hop={self.config.hop_sec}s, rms_gate={self.config.rms_threshold})."
        )
        ref_str = str(self.ood_ref_path) if self.ood_ref_path is not None else "<explicit ReplayOODGuard>"
        print(
            f"OOD reference: {ref_str} | mode={self.ood_ref_mode} | "
            f"max_abs_z_thr={self.ood_guard.max_abs_z_threshold}, rms_z_thr={self.ood_guard.rms_z_threshold}"
        )
        print("Buffering initial 6.0 s window... Press Ctrl+C to stop. (Audio is NOT saved to disk.)")

        self.start_worker()
        stream = None
        try:
            stream = sd.InputStream(
                device=device_idx,
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.config.chunk_samples,
                callback=self.audio_callback,
            )
            stream.start()
            while not self._stop_event.is_set():
                if not stream.active:
                    raise MicrophoneError("Microphone stream became inactive (possible disconnect).")
                time.sleep(0.1)
            if self._last_error:
                raise MicrophoneError(f"Worker thread stopped with error: {self._last_error}")
        except KeyboardInterrupt:
            print("\nStopping microphone stream cleanly (Ctrl+C)...")
        finally:
            self.stop_worker()
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
            print(
                f"Stream closed. Dropped chunks={self.audio_queue.dropped_chunks}, "
                f"callback overflows={self.callback_overflows}, "
                f"discontinuities={self.discontinuity_count}."
            )


def format_console_event(event: Dict[str, Any]) -> str:
    """Format a single streaming event or prediction for live console readout."""
    if event.get("event") == "DISCONTINUITY_RESET":
        return (
            f"[win {event['window_index']:03d}] UNCERTAIN | DISCONTINUITY RESET: {event['reason']} "
            f"| drops={event['dropped_chunks']} ovf={event['callback_overflows']}"
        )

    p_live = f"{event['prob_live']:.4f}" if event.get("prob_live") is not None else "N/A"
    p_pb = f"{event['prob_playback']:.4f}" if event.get("prob_playback") is not None else "N/A"
    lr = event.get("logistic_regression")
    rf = event.get("random_forest")
    svm = event.get("rbf_svm_diagnostic")
    lr_str = f"{lr['pred']}({lr['prob_playback']:.3f})" if lr else "GATED"
    rf_str = f"{rf['pred']}({rf['prob_playback']:.3f})" if rf else "GATED"
    svm_str = f"{svm['pred']}({svm['prob_playback']:.3f})" if svm else "GATED"

    base = (
        f"[win {event['window_index']:03d} {event['start_sec']:.1f}-{event['end_sec']:.1f}s] "
        f"PRED={event['smoothed_label']:15s} (raw={event['primary_label']}) | "
        f"P_LIVE={p_live} P_PB={p_pb} | "
        f"LR={lr_str} RF={rf_str} SVM_DIAG={svm_str} | "
        f"RMS={event['rms']:.4f} | "
        f"feat={event['feature_extraction_time_ms']:.1f}ms inf={event['inference_time_ms']:.1f}ms | "
        f"drops={event['dropped_chunks']} ovf={event['callback_overflows']}"
    )
    if event.get("ood_flagged") and event.get("ood"):
        ood = event["ood"]
        base += f" | OOD[{ood['reason']}]"
    diag = event.get("diagnostics")
    if diag:
        base += (
            f" | DIAG[dev={diag['device_index']} sr={diag['sample_rate']} "
            f"peak={diag['peak']:.4f} floor={diag['noise_floor']:.4f} "
            f"thr={diag['rms_threshold']:.4f} gate={diag['gate_decision']}]"
        )
    return base


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experimental real-time microphone replay detection prototype (does NOT save audio)."
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available input microphone devices and exit.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Optional input device index (defaults to system default microphone).",
    )
    parser.add_argument(
        "--rms-threshold",
        type=float,
        default=0.015,
        help="RMS energy gate threshold applied before peak normalization (default: 0.015).",
    )
    parser.add_argument(
        "--smoothing-windows",
        type=int,
        default=4,
        help="Number of active windows for temporal smoothing (3-5 recommended, default: 4).",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Print microphone energy diagnostics (RMS, peak, noise floor, gate, device, sample rate).",
    )
    parser.add_argument(
        "--ood-ref",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional OOD reference NPZ path. Defaults to full-clip pilot_features_48k.npz; "
            "pass experiments/replay_pilot/pilot_features_48k_6s_ref.npz for 6s window mode."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_devices:
        try:
            devices = list_input_devices()
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print("Available Input Devices (48 kHz mono prototype):")
        for dev in devices:
            marker = " [DEFAULT]" if dev["is_default"] else ""
            print(
                f"  [{dev['index']}] {dev['name']} "
                f"(in_ch={dev['max_input_channels']}, default_sr={dev['default_samplerate']:.0f} Hz){marker}"
            )
        return 0

    cfg = StreamingConfig(
        rms_threshold=args.rms_threshold,
        smoothing_windows=args.smoothing_windows,
    )
    try:
        processor = LiveMicrophoneProcessor(
            config=cfg,
            on_result=lambda ev: print(format_console_event(ev)),
            diagnostics=args.diagnostics,
            device_index=args.device,
            ood_ref_path=args.ood_ref,
        )
        processor.run_stream(device=args.device)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
