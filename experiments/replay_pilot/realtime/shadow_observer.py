"""Standalone, disabled-by-default, non-authoritative shadow-mode observer.

EXPERIMENTAL ONLY — NOT integrated into production `audio/` or `DecisionEngine`.
Never persists raw audio, never makes network requests, never raises into callers,
and marks every emitted metadata record with `shadow_only=True, authoritative=False`.
"""

from dataclasses import dataclass
import datetime
import pathlib
import queue
import sys
import threading
import time
from typing import Any, Callable, Dict, FrozenSet, Optional, Tuple

import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from ood_guard import ReplayOODGuard  # noqa: E402
from streaming_simulator import (  # noqa: E402
    StreamingConfig,
    StreamingReplaySimulator,
    TemporalSmoother,
)

EXPECTED_SAMPLE_RATE = 48000
EXPECTED_WINDOW_SEC = 6.0
EXPECTED_WINDOW_SAMPLES = int(round(EXPECTED_SAMPLE_RATE * EXPECTED_WINDOW_SEC))
FLOAT32_BYTES = 4

METADATA_WHITELIST: FrozenSet[str] = frozenset(
    {
        "timestamp_utc",
        "window_id",
        "sample_rate",
        "duration_sec",
        "rms",
        "gated_low_energy",
        "is_ood",
        "max_abs_z",
        "rms_z",
        "experimental_label",
        "raw_label",
        "processing_ms",
        "shadow_dropped_chunks",
        "shadow_errors",
        "discontinuity_reset",
        "skipped_reason",
        "shadow_only",
        "authoritative",
    }
)


@dataclass(frozen=True)
class ShadowObserverConfig:
    """Configuration for the standalone experimental shadow observer."""

    enabled: bool = False
    sample_rate: int = EXPECTED_SAMPLE_RATE
    window_sec: float = EXPECTED_WINDOW_SEC
    max_queue_items: int = 4
    max_queue_bytes: int = 4 * EXPECTED_WINDOW_SAMPLES * FLOAT32_BYTES
    rms_threshold: float = 0.015
    smoothing_windows: int = 4
    ood_ref_path: Optional[pathlib.Path] = None

    @property
    def window_samples(self) -> int:
        return int(round(self.window_sec * self.sample_rate))


def _sanitize_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    """Keep strictly whitelisted scalar metadata fields; never emit arrays/bytes."""
    clean: Dict[str, Any] = {}
    for key in METADATA_WHITELIST:
        if key not in record:
            continue
        val = record[key]
        if isinstance(val, (bool, int, float, str)) or val is None:
            clean[key] = val
    clean["shadow_only"] = True
    clean["authoritative"] = False
    return clean


def _utc_iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class ShadowObserver:
    """Isolated, fail-closed, metadata-only shadow observer (disabled by default)."""

    def __init__(
        self,
        config: ShadowObserverConfig = ShadowObserverConfig(),
        simulator: Optional[StreamingReplaySimulator] = None,
        ood_guard: Optional[ReplayOODGuard] = None,
        on_record: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self.on_record = on_record
        self.dropped_chunks: int = 0
        self.errors: int = 0
        self.processed_windows: int = 0
        self._queued_bytes: int = 0
        self._closed: bool = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._discontinuity_event = threading.Event()
        self._queue: "queue.Queue[Tuple[str, np.ndarray, int, int]]" = queue.Queue(
            maxsize=max(1, config.max_queue_items)
        )
        self._worker: Optional[threading.Thread] = None
        self.simulator: Optional[StreamingReplaySimulator] = None
        self.smoother = TemporalSmoother(max_windows=config.smoothing_windows)

        if not self.config.enabled:
            return

        if simulator is not None:
            if not isinstance(getattr(simulator, "ood_guard", None), ReplayOODGuard):
                raise ValueError(
                    "ShadowObserver requires a simulator configured with a valid ReplayOODGuard."
                )
            self.simulator = simulator
        else:
            if ood_guard is not None and not isinstance(ood_guard, ReplayOODGuard):
                raise TypeError(
                    f"ood_guard must be a ReplayOODGuard instance, got {type(ood_guard).__name__}."
                )
            stream_cfg = StreamingConfig(
                sample_rate=config.sample_rate,
                window_sec=config.window_sec,
                rms_threshold=config.rms_threshold,
                smoothing_windows=config.smoothing_windows,
            )
            self.simulator = StreamingReplaySimulator(
                config=stream_cfg,
                ood_guard=ood_guard,
                ood_ref_path=config.ood_ref_path,
            )

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="sheguard-shadow-observer",
            daemon=True,
        )
        self._worker.start()

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    @property
    def queued_bytes(self) -> int:
        with self._lock:
            return self._queued_bytes

    def _emit(self, raw_record: Dict[str, Any]) -> None:
        if self.on_record is None:
            return
        try:
            self.on_record(_sanitize_metadata(raw_record))
        except Exception:
            with self._lock:
                self.errors += 1

    def _emit_skipped(self, window_id: str, sample_rate: int, reason: str, *, discontinuity: bool = False) -> None:
        self._emit(
            {
                "timestamp_utc": _utc_iso_now(),
                "window_id": str(window_id),
                "sample_rate": int(sample_rate) if isinstance(sample_rate, (int, np.integer)) else None,
                "duration_sec": None,
                "rms": None,
                "gated_low_energy": False,
                "is_ood": False,
                "max_abs_z": None,
                "rms_z": None,
                "experimental_label": "UNCERTAIN",
                "raw_label": "UNCERTAIN",
                "processing_ms": 0.0,
                "shadow_dropped_chunks": self.dropped_chunks,
                "shadow_errors": self.errors,
                "discontinuity_reset": discontinuity,
                "skipped_reason": str(reason),
                "shadow_only": True,
                "authoritative": False,
            }
        )

    def submit_nowait(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        window_id: str = "unknown",
    ) -> bool:
        """Non-blocking submission of a raw 6.0 s, 48 kHz, mono float32 window.

        Never raises and never blocks the caller.
        """
        try:
            if not self.config.enabled or self._closed or self._stop_event.is_set():
                return False

            if int(sample_rate) != self.config.sample_rate:
                self._emit_skipped(window_id, int(sample_rate), "UNSUPPORTED_SAMPLE_RATE")
                return False

            if not isinstance(waveform, np.ndarray):
                self._emit_skipped(window_id, int(sample_rate), "INVALID_WAVEFORM_TYPE")
                return False

            if waveform.dtype != np.float32:
                self._emit_skipped(window_id, int(sample_rate), "INVALID_DTYPE")
                return False

            if waveform.ndim == 2 and waveform.shape[1] == 1:
                mono = waveform[:, 0]
            elif waveform.ndim == 1:
                mono = waveform
            else:
                self._emit_skipped(window_id, int(sample_rate), "INVALID_CHANNELS")
                return False

            if mono.shape[0] != self.config.window_samples:
                self._emit_skipped(window_id, int(sample_rate), "INVALID_WINDOW_LENGTH")
                return False

            if not np.all(np.isfinite(mono)):
                self._emit_skipped(window_id, int(sample_rate), "NON_FINITE_AUDIO")
                return False

            buf = mono.copy()
            nbytes = int(buf.nbytes)
            with self._lock:
                if self._queued_bytes + nbytes > self.config.max_queue_bytes:
                    self.dropped_chunks += 1
                    self._discontinuity_event.set()
                    return False
                try:
                    self._queue.put_nowait((str(window_id), buf, int(sample_rate), nbytes))
                except queue.Full:
                    self.dropped_chunks += 1
                    self._discontinuity_event.set()
                    return False
                self._queued_bytes += nbytes
                return True
        except Exception:
            with self._lock:
                self.errors += 1
            return False

    def _drain_stale_queue_locked(self) -> int:
        """Drain queued items while holding `self._lock` and reset `_queued_bytes`."""
        drained = 0
        while True:
            try:
                self._queue.get_nowait()
                drained += 1
            except queue.Empty:
                break
        self._queued_bytes = 0
        return drained

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                discontinuity = False
                with self._lock:
                    if self._discontinuity_event.is_set():
                        self._discontinuity_event.clear()
                        self._drain_stale_queue_locked()
                        discontinuity = True
                if discontinuity:
                    self.smoother.reset()
                    self._emit_skipped(
                        "discontinuity",
                        self.config.sample_rate,
                        "QUEUE_OVERFLOW_DISCONTINUITY",
                        discontinuity=True,
                    )
                    continue

                try:
                    window_id, audio, sr, nbytes = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                with self._lock:
                    self._queued_bytes = max(0, self._queued_bytes - nbytes)

                t0 = time.perf_counter()
                try:
                    assert self.simulator is not None
                    w_res, _f_ms, _i_ms = self.simulator._evaluate_window(
                        window_idx=self.processed_windows,
                        window_audio=audio,
                        start_sec=0.0,
                        end_sec=self.config.window_sec,
                        smoother=self.smoother,
                    )
                    proc_ms = (time.perf_counter() - t0) * 1000.0
                    self.processed_windows += 1
                    ood = w_res.get("ood") or {}
                    self._emit(
                        {
                            "timestamp_utc": _utc_iso_now(),
                            "window_id": window_id,
                            "sample_rate": sr,
                            "duration_sec": round(self.config.window_sec, 4),
                            "rms": w_res.get("rms"),
                            "gated_low_energy": bool(w_res.get("gated_low_energy", False)),
                            "is_ood": bool(w_res.get("ood_flagged", False)),
                            "max_abs_z": ood.get("max_abs_z"),
                            "rms_z": ood.get("rms_z"),
                            "experimental_label": str(w_res.get("smoothed_label", "UNCERTAIN")),
                            "raw_label": str(w_res.get("primary_label", "UNCERTAIN")),
                            "processing_ms": round(proc_ms, 3),
                            "shadow_dropped_chunks": self.dropped_chunks,
                            "shadow_errors": self.errors,
                            "discontinuity_reset": False,
                            "skipped_reason": None,
                            "shadow_only": True,
                            "authoritative": False,
                        }
                    )
                except Exception:
                    self.smoother.reset()
                    with self._lock:
                        self.errors += 1
                    self._emit_skipped(window_id, sr, "WORKER_ERROR", discontinuity=True)
            except Exception:
                self.smoother.reset()
                with self._lock:
                    self.errors += 1

    def close(self, timeout: float = 2.0) -> None:
        """Idempotent shutdown: signals worker to stop and preserves ref if still alive."""
        with self._lock:
            self._closed = True
            self._stop_event.set()
            worker = self._worker
        if worker is not None:
            worker.join(timeout=timeout)
            with self._lock:
                if self._worker is worker and not worker.is_alive():
                    self._worker = None
