"""Stage A standalone real-time microphone capture host for SheGuard AI.

Captures mono float32 audio through an injected or sounddevice InputStream,
buffers raw chunks in a bounded non-blocking queue, and feeds raw
un-resampled, un-normalized windows exclusively into the existing production
``AudioPipeline.analyze_waveform()`` entry point.

Safety guarantees:
- Does NOT modify ``audio/``, ``location/``, or ``main.py``.
- Does NOT import ``ShadowObserver`` or any experimental replay classifier.
- Does NOT resample or normalize before ``AudioPipeline.analyze_waveform()``.
- Does NOT send emergency alerts, SMS, SOS, or network requests.
- Rejects explicit/unsupported device and sample-rate configurations rather than
  silently assuming 48 kHz or falling back to another device.
"""

from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional

import numpy as np

from audio.audio_pipeline import AudioPipeline, PipelineResult


logger = logging.getLogger(__name__)


class CaptureConfigError(ValueError):
    """Raised when capture device or configuration validation fails."""


@dataclass(frozen=True)
class LiveCaptureConfig:
    """Explicit configuration for the Stage A standalone capture host."""

    device: Optional[int] = None
    sample_rate: int = 0
    channels: int = 1
    dtype: str = "float32"
    blocksize: int = 2048
    window_duration_sec: float = 0.96
    hop_duration_sec: float = 0.48
    max_queue_chunks: int = 256
    max_queue_bytes: int = 4 * 1024 * 1024
    reset_temporal_per_window: bool = True
    # Stage B optional shadow branch (strictly DISABLED by default)
    shadow_enabled: bool = False
    shadow_window_sec: float = 6.0
    shadow_hop_sec: float = 1.5
    shadow_max_queue_chunks: int = 256
    shadow_max_queue_bytes: int = 4 * 1024 * 1024

    def validate(self) -> None:
        """Validate static configuration parameters before device probing."""
        if self.device is None or isinstance(self.device, bool) or not isinstance(self.device, int):
            raise CaptureConfigError(
                "Explicit integer input device index is required (got "
                f"{self.device!r})."
            )
        if self.device < 0:
            raise CaptureConfigError(f"Input device index must be >= 0, got {self.device}.")
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int) or self.sample_rate <= 0:
            raise CaptureConfigError(
                "Explicit positive integer sample_rate is required (got "
                f"{self.sample_rate!r})."
            )
        if self.channels != 1:
            raise CaptureConfigError(f"Only mono capture (channels=1) is supported, got {self.channels}.")
        if self.dtype != "float32":
            raise CaptureConfigError(f"Only float32 capture is supported, got {self.dtype!r}.")
        if isinstance(self.blocksize, bool) or not isinstance(self.blocksize, int) or self.blocksize <= 0:
            raise CaptureConfigError(f"blocksize must be a positive integer, got {self.blocksize!r}.")
        if not np.isfinite(self.window_duration_sec) or self.window_duration_sec < 0.1:
            raise CaptureConfigError(
                f"window_duration_sec must be finite and >= 0.1, got {self.window_duration_sec!r}."
            )
        if not np.isfinite(self.hop_duration_sec) or not (0.0 < self.hop_duration_sec <= self.window_duration_sec):
            raise CaptureConfigError(
                "hop_duration_sec must be finite and satisfy 0 < hop <= window_duration_sec "
                f"(got hop={self.hop_duration_sec!r}, window={self.window_duration_sec!r})."
            )
        if self.max_queue_chunks <= 0:
            raise CaptureConfigError(f"max_queue_chunks must be > 0, got {self.max_queue_chunks}.")
        if self.max_queue_bytes <= 0:
            raise CaptureConfigError(f"max_queue_bytes must be > 0, got {self.max_queue_bytes}.")
        if self.shadow_enabled:
            if self.sample_rate != 48000:
                raise CaptureConfigError(
                    f"Shadow mode requires raw 48000 Hz input, got sample_rate={self.sample_rate}."
                )
            if not np.isfinite(self.shadow_window_sec) or self.shadow_window_sec <= 0.0:
                raise CaptureConfigError(
                    f"shadow_window_sec must be finite and > 0, got {self.shadow_window_sec!r}."
                )
            if not np.isfinite(self.shadow_hop_sec) or not (0.0 < self.shadow_hop_sec <= self.shadow_window_sec):
                raise CaptureConfigError(
                    "shadow_hop_sec must be finite and satisfy 0 < hop <= shadow_window_sec "
                    f"(got hop={self.shadow_hop_sec!r}, window={self.shadow_window_sec!r})."
                )
            if self.shadow_max_queue_chunks <= 0:
                raise CaptureConfigError(
                    f"shadow_max_queue_chunks must be > 0, got {self.shadow_max_queue_chunks}."
                )
            if self.shadow_max_queue_bytes <= 0:
                raise CaptureConfigError(
                    f"shadow_max_queue_bytes must be > 0, got {self.shadow_max_queue_bytes}."
                )

    @property
    def shadow_window_samples(self) -> int:
        """Number of raw capture samples per shadow observation window."""
        return max(1, int(round(self.shadow_window_sec * self.sample_rate)))

    @property
    def shadow_hop_samples(self) -> int:
        """Number of raw capture samples between shadow observation windows."""
        return max(1, int(round(self.shadow_hop_sec * self.sample_rate)))

    @property
    def window_samples(self) -> int:
        """Number of raw capture samples per analysis window."""
        return max(1, int(round(self.window_duration_sec * self.sample_rate)))

    @property
    def hop_samples(self) -> int:
        """Number of raw capture samples between consecutive analysis windows."""
        return max(1, int(round(self.hop_duration_sec * self.sample_rate)))


@dataclass(frozen=True)
class CaptureStats:
    """Thread-safe snapshot of capture host counters."""

    received_chunks: int
    enqueued_chunks: int
    dropped_chunks: int
    callback_overflows: int
    discontinuities: int
    processed_windows: int
    worker_errors: int
    queued_chunks: int
    queued_bytes: int
    last_error: Optional[str]


@dataclass(frozen=True)
class CaptureResultRecord:
    """Result record emitted by the worker thread for one analysis window."""

    window_id: int
    result: Optional[PipelineResult]
    error: Optional[str]
    discontinuity_before: bool


def validate_input_device(
    config: LiveCaptureConfig,
    sd_module: Optional[Any] = None,
) -> Dict[str, Any]:
    """Validate explicit device and sample rate against the audio backend.

    Raises ``CaptureConfigError`` when the device does not exist, lacks input
    channels, or rejects the requested sample rate/format. Never falls back to
    48 kHz or another device silently.
    """
    config.validate()

    if sd_module is None:
        try:
            import sounddevice as sd_module  # type: ignore[no-redef]
        except Exception as exc:
            raise CaptureConfigError(f"Failed to import sounddevice: {exc}") from exc

    try:
        device_info = sd_module.query_devices(config.device)
    except Exception as exc:
        raise CaptureConfigError(
            f"Input device {config.device} is unavailable: {exc}"
        ) from exc

    if not isinstance(device_info, dict):
        raise CaptureConfigError(
            f"Unexpected device info type for device {config.device}: {type(device_info).__name__}."
        )

    max_in = int(device_info.get("max_input_channels", 0))
    if max_in < config.channels:
        raise CaptureConfigError(
            f"Device {config.device} has max_input_channels={max_in}, "
            f"but channels={config.channels} was requested."
        )

    try:
        sd_module.check_input_settings(
            device=config.device,
            samplerate=config.sample_rate,
            channels=config.channels,
            dtype=config.dtype,
        )
    except Exception as exc:
        raise CaptureConfigError(
            f"Device {config.device} rejected requested format "
            f"(sr={config.sample_rate}, ch={config.channels}, dtype={config.dtype}): {exc}"
        ) from exc

    return dict(device_info)


@dataclass(frozen=True)
class ShadowBranchStats:
    """Thread-safe snapshot of optional shadow-branch counters."""

    enabled: bool
    received_chunks: int
    enqueued_chunks: int
    dropped_chunks: int
    callback_overflows: int
    discontinuities: int
    submitted_windows: int
    errors: int
    queued_chunks: int
    queued_bytes: int
    feeder_alive: bool
    observer_alive: bool
    last_error: Optional[str]


class LiveCaptureHost:
    """Bounded, non-blocking live capture host for production AudioPipeline."""

    def __init__(
        self,
        config: LiveCaptureConfig,
        pipeline: AudioPipeline,
        on_result: Optional[Callable[[CaptureResultRecord], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        sd_module: Optional[Any] = None,
        stream_factory: Optional[Callable[..., Any]] = None,
        shadow_observer: Optional[Any] = None,
    ) -> None:
        if pipeline is None:
            raise CaptureConfigError("pipeline must not be None.")
        config.validate()

        self.config = config
        self.pipeline = pipeline
        self._on_result = on_result
        self._on_error = on_error
        self._sd_module = sd_module
        self._stream_factory = stream_factory
        self._shadow_observer: Optional[Any] = shadow_observer if config.shadow_enabled else None

        self._lock = threading.Lock()
        self._queue: Deque[np.ndarray] = deque()
        self._queued_bytes = 0
        self._discontinuity_pending = False
        self._item_available = threading.Event()
        self._stop_event = threading.Event()

        # Worker-owned rolling buffer (never touched by the callback thread)
        self._rolling_buf = np.empty(0, dtype=np.float32)
        self._samples_since_emit = 0
        self._window_seq = 0
        self._last_window_had_discontinuity = False

        # Counters
        self._received_chunks = 0
        self._enqueued_chunks = 0
        self._dropped_chunks = 0
        self._callback_overflows = 0
        self._discontinuities = 0
        self._processed_windows = 0
        self._worker_errors = 0
        self._last_error: Optional[str] = None

        # Isolated optional shadow branch state (completely separate from production)
        self._shadow_lock = threading.Lock()
        self._shadow_queue: Deque[np.ndarray] = deque()
        self._shadow_queued_bytes = 0
        self._shadow_discontinuity_pending = False
        self._shadow_item_available = threading.Event()
        self._shadow_rolling_buf = np.empty(0, dtype=np.float32)
        self._shadow_samples_since_emit = 0
        self._shadow_window_seq = 0
        self._shadow_received_chunks = 0
        self._shadow_enqueued_chunks = 0
        self._shadow_dropped_chunks = 0
        self._shadow_callback_overflows = 0
        self._shadow_discontinuities = 0
        self._shadow_submitted_windows = 0
        self._shadow_errors = 0
        self._shadow_last_error: Optional[str] = None
        self._shadow_feeder: Optional[threading.Thread] = None

        # Runtime handles
        self._stream: Optional[Any] = None
        self._worker: Optional[threading.Thread] = None
        self._validated_device_info: Optional[Dict[str, Any]] = None

    @property
    def is_running(self) -> bool:
        """True if the worker thread is currently alive."""
        worker = self._worker
        return worker is not None and worker.is_alive()

    @property
    def validated_device_info(self) -> Optional[Dict[str, Any]]:
        """Validated backend metadata for the configured input device."""
        return dict(self._validated_device_info) if self._validated_device_info is not None else None

    @property
    def shadow_is_running(self) -> bool:
        """True if either the shadow feeder thread or ShadowObserver worker is alive."""
        feeder_alive = self._shadow_feeder is not None and self._shadow_feeder.is_alive()
        obs_alive = bool(getattr(self._shadow_observer, "is_running", False))
        return feeder_alive or obs_alive

    def get_shadow_stats(self) -> ShadowBranchStats:
        """Return a consistent snapshot of isolated shadow-branch counters."""
        with self._shadow_lock:
            feeder_alive = self._shadow_feeder is not None and self._shadow_feeder.is_alive()
            obs_alive = bool(getattr(self._shadow_observer, "is_running", False))
            return ShadowBranchStats(
                enabled=bool(self.config.shadow_enabled),
                received_chunks=self._shadow_received_chunks,
                enqueued_chunks=self._shadow_enqueued_chunks,
                dropped_chunks=self._shadow_dropped_chunks,
                callback_overflows=self._shadow_callback_overflows,
                discontinuities=self._shadow_discontinuities,
                submitted_windows=self._shadow_submitted_windows,
                errors=self._shadow_errors,
                queued_chunks=len(self._shadow_queue),
                queued_bytes=self._shadow_queued_bytes,
                feeder_alive=feeder_alive,
                observer_alive=obs_alive,
                last_error=self._shadow_last_error,
            )

    def get_stats(self) -> CaptureStats:
        """Return a consistent snapshot of runtime counters."""
        with self._lock:
            return CaptureStats(
                received_chunks=self._received_chunks,
                enqueued_chunks=self._enqueued_chunks,
                dropped_chunks=self._dropped_chunks,
                callback_overflows=self._callback_overflows,
                discontinuities=self._discontinuities,
                processed_windows=self._processed_windows,
                worker_errors=self._worker_errors,
                queued_chunks=len(self._queue),
                queued_bytes=self._queued_bytes,
                last_error=self._last_error,
            )

    def audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """Lightweight, non-blocking callback suitable for PortAudio.

        Only copies raw float32 mono samples into the bounded queue. Never runs
        resampling, normalization, Librosa, YAMNet, or blocking locks.
        """
        del frames, time_info
        has_overflow = bool(status)

        try:
            arr = np.asarray(indata, dtype=np.float32)
            if arr.ndim == 2:
                if arr.shape[1] != self.config.channels:
                    raise ValueError(f"Expected {self.config.channels} channel(s), got {arr.shape[1]}.")
                mono = arr[:, 0]
            elif arr.ndim == 1:
                mono = arr
            else:
                raise ValueError(f"Expected 1D or 2D audio chunk, got ndim={arr.ndim}.")
            chunk_copy = np.array(mono, dtype=np.float32, copy=True)
        except Exception as exc:
            if self._lock.acquire(blocking=False):
                try:
                    self._received_chunks += 1
                    self._dropped_chunks += 1
                    self._discontinuities += 1
                    self._discontinuity_pending = True
                    self._last_error = f"callback_error: {exc}"
                finally:
                    self._lock.release()
            self._item_available.set()
            return

        if not self._lock.acquire(blocking=False):
            # Never block the audio thread waiting for the worker.
            self._dropped_chunks += 1
            self._discontinuities += 1
            self._discontinuity_pending = True
            self._item_available.set()
            return

        try:
            self._received_chunks += 1
            if has_overflow:
                self._callback_overflows += 1
                self._discontinuities += 1
                self._discontinuity_pending = True

            nbytes = int(chunk_copy.nbytes)
            if (
                len(self._queue) >= self.config.max_queue_chunks
                or self._queued_bytes + nbytes > self.config.max_queue_bytes
            ):
                self._dropped_chunks += 1
                self._discontinuities += 1
                self._discontinuity_pending = True
            else:
                self._queue.append(chunk_copy)
                self._queued_bytes += nbytes
                self._enqueued_chunks += 1
        finally:
            self._lock.release()

        self._item_available.set()

        # Optional isolated shadow branch fan-out (never blocks or affects production)
        if self.config.shadow_enabled and self._shadow_observer is not None:
            self._enqueue_shadow_chunk_nonblocking(chunk_copy, has_overflow=has_overflow)

    def _enqueue_shadow_chunk_nonblocking(
        self,
        mono_chunk: np.ndarray,
        has_overflow: bool = False,
    ) -> None:
        try:
            shadow_copy = np.array(mono_chunk, dtype=np.float32, copy=True)
        except Exception as exc:
            if self._shadow_lock.acquire(blocking=False):
                try:
                    self._shadow_received_chunks += 1
                    self._shadow_dropped_chunks += 1
                    self._shadow_discontinuities += 1
                    self._shadow_discontinuity_pending = True
                    self._shadow_errors += 1
                    self._shadow_last_error = f"shadow_copy_error: {exc}"
                finally:
                    self._shadow_lock.release()
            self._shadow_item_available.set()
            return

        if not self._shadow_lock.acquire(blocking=False):
            self._shadow_received_chunks += 1
            self._shadow_dropped_chunks += 1
            self._shadow_discontinuities += 1
            self._shadow_discontinuity_pending = True
            self._shadow_item_available.set()
            return

        try:
            self._shadow_received_chunks += 1
            if has_overflow:
                self._shadow_callback_overflows += 1
                self._shadow_discontinuities += 1
                self._shadow_discontinuity_pending = True
            nbytes = int(shadow_copy.nbytes)
            if (
                len(self._shadow_queue) >= self.config.shadow_max_queue_chunks
                or self._shadow_queued_bytes + nbytes > self.config.shadow_max_queue_bytes
            ):
                self._shadow_dropped_chunks += 1
                self._shadow_discontinuities += 1
                self._shadow_discontinuity_pending = True
            else:
                self._shadow_queue.append(shadow_copy)
                self._shadow_queued_bytes += nbytes
                self._shadow_enqueued_chunks += 1
        finally:
            self._shadow_lock.release()

        self._shadow_item_available.set()

    def start(self) -> None:
        """Validate device configuration, start worker thread, and open stream."""
        if self.is_running:
            return

        device_info = validate_input_device(self.config, sd_module=self._sd_module)
        self._validated_device_info = device_info

        self._stop_event.clear()
        self._item_available.clear()
        with self._lock:
            self._queue.clear()
            self._queued_bytes = 0
            self._discontinuity_pending = False
        self._rolling_buf = np.empty(0, dtype=np.float32)
        self._samples_since_emit = 0
        self._last_window_had_discontinuity = False

        worker = threading.Thread(
            target=self._worker_loop,
            name="sheguard-live-capture-worker",
            daemon=True,
        )
        self._worker = worker
        worker.start()

        if self.config.shadow_enabled and self._shadow_observer is not None:
            self._shadow_item_available.clear()
            with self._shadow_lock:
                self._shadow_queue.clear()
                self._shadow_queued_bytes = 0
                self._shadow_discontinuity_pending = False
            self._shadow_rolling_buf = np.empty(0, dtype=np.float32)
            self._shadow_samples_since_emit = 0
            feeder = threading.Thread(
                target=self._shadow_feeder_loop,
                name="sheguard-shadow-feeder",
                daemon=True,
            )
            self._shadow_feeder = feeder
            feeder.start()

        try:
            factory = self._stream_factory
            if factory is None:
                sd_mod = self._sd_module
                if sd_mod is None:
                    import sounddevice as sd_mod  # type: ignore[no-redef]
                factory = sd_mod.InputStream

            stream = factory(
                device=self.config.device,
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype=self.config.dtype,
                blocksize=self.config.blocksize,
                callback=self.audio_callback,
            )
            stream.start()
            self._stream = stream
        except Exception as exc:
            self._record_error(f"stream_start_error: {exc}")
            self.close(timeout=2.0)
            raise

        logger.info(
            "LiveCaptureHost started (device=%d, sr=%d, ch=%d, blocksize=%d)",
            self.config.device,
            self.config.sample_rate,
            self.config.channels,
            self.config.blocksize,
        )

    def stop(self, timeout: float = 2.0) -> None:
        """Alias for idempotent shutdown."""
        self.close(timeout=timeout)

    def close(self, timeout: float = 2.0) -> None:
        """Idempotently stop the stream and join the worker thread."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                self._record_error(f"stream_stop_error: {exc}")
            try:
                stream.close()
            except Exception as exc:
                self._record_error(f"stream_close_error: {exc}")

        self._stop_event.set()
        self._item_available.set()
        self._shadow_item_available.set()

        worker = self._worker
        if worker is not None:
            if worker is not threading.current_thread():
                worker.join(timeout=max(0.0, float(timeout)))
            if not worker.is_alive():
                self._worker = None

        feeder = self._shadow_feeder
        if feeder is not None:
            if feeder is not threading.current_thread():
                feeder.join(timeout=max(0.0, float(timeout)))
            if not feeder.is_alive():
                self._shadow_feeder = None

        observer = self._shadow_observer
        if observer is not None and hasattr(observer, "close"):
            try:
                observer.close(timeout=max(0.0, float(timeout)))
            except Exception as exc:
                with self._shadow_lock:
                    self._shadow_errors += 1
                    self._shadow_last_error = f"shadow_close_error: {exc}"
                logger.warning("shadow_close_error: %s", exc)

    def __enter__(self) -> "LiveCaptureHost":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.close()

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._worker_errors += 1
            self._last_error = message
        logger.warning("%s", message)
        if self._on_error is not None:
            try:
                self._on_error(message)
            except Exception:
                pass

    def _reset_temporal_safely(self) -> None:
        verifier = getattr(self.pipeline, "temporal_verifier", None)
        if verifier is not None and hasattr(verifier, "reset"):
            try:
                verifier.reset()
            except Exception as exc:
                self._record_error(f"temporal_reset_error: {exc}")

    def _drain_discontinuity_locked(self) -> bool:
        """Drain stale pre-drop chunks while holding ``self._lock``."""
        if not self._discontinuity_pending:
            return False
        self._discontinuity_pending = False
        self._queue.clear()
        self._queued_bytes = 0
        return True

    def _shadow_feeder_loop(self) -> None:
        win_len = self.config.shadow_window_samples
        hop_len = self.config.shadow_hop_samples

        while True:
            chunk: Optional[np.ndarray] = None
            discontinuity = False

            with self._shadow_lock:
                if self._shadow_discontinuity_pending:
                    self._shadow_discontinuity_pending = False
                    self._shadow_queue.clear()
                    self._shadow_queued_bytes = 0
                    discontinuity = True
                elif self._shadow_queue:
                    chunk = self._shadow_queue.popleft()
                    self._shadow_queued_bytes = max(0, self._shadow_queued_bytes - int(chunk.nbytes))
                else:
                    self._shadow_item_available.clear()

            if discontinuity:
                self._shadow_rolling_buf = np.empty(0, dtype=np.float32)
                self._shadow_samples_since_emit = 0
                continue

            if chunk is None:
                if self._stop_event.is_set():
                    break
                self._shadow_item_available.wait(timeout=0.05)
                continue

            if self._shadow_rolling_buf.size == 0:
                self._shadow_rolling_buf = chunk.copy()
            else:
                self._shadow_rolling_buf = np.concatenate((self._shadow_rolling_buf, chunk))

            if self._shadow_rolling_buf.shape[0] > win_len:
                overflow = self._shadow_rolling_buf.shape[0] - win_len
                self._shadow_rolling_buf = self._shadow_rolling_buf[overflow:]

            self._shadow_samples_since_emit += int(chunk.shape[0])

            if self._shadow_rolling_buf.shape[0] < win_len:
                continue

            if self._shadow_window_seq > 0 and self._shadow_samples_since_emit < hop_len:
                continue

            self._shadow_samples_since_emit = 0
            window_copy = self._shadow_rolling_buf.copy()
            window_id = f"shadow_{self._shadow_window_seq}"
            self._shadow_window_seq += 1

            observer = self._shadow_observer
            if observer is None:
                continue
            try:
                observer.submit_nowait(
                    window_copy,
                    sample_rate=self.config.sample_rate,
                    window_id=window_id,
                )
                with self._shadow_lock:
                    self._shadow_submitted_windows += 1
            except Exception as exc:
                with self._shadow_lock:
                    self._shadow_errors += 1
                    self._shadow_last_error = f"shadow_submit_error: {exc}"
                logger.warning("shadow_submit_error: %s", exc)

    def _worker_loop(self) -> None:
        win_len = self.config.window_samples
        hop_len = self.config.hop_samples

        while True:
            chunk: Optional[np.ndarray] = None
            discontinuity = False

            with self._lock:
                if self._drain_discontinuity_locked():
                    discontinuity = True
                elif self._queue:
                    chunk = self._queue.popleft()
                    self._queued_bytes = max(0, self._queued_bytes - int(chunk.nbytes))
                else:
                    self._item_available.clear()

            if discontinuity:
                self._rolling_buf = np.empty(0, dtype=np.float32)
                self._samples_since_emit = 0
                self._last_window_had_discontinuity = True
                self._reset_temporal_safely()
                continue

            if chunk is None:
                if self._stop_event.is_set():
                    break
                self._item_available.wait(timeout=0.05)
                continue

            # Append raw un-normalized, un-resampled float32 samples
            if self._rolling_buf.size == 0:
                self._rolling_buf = chunk.copy()
            else:
                self._rolling_buf = np.concatenate((self._rolling_buf, chunk))

            if self._rolling_buf.shape[0] > win_len:
                overflow = self._rolling_buf.shape[0] - win_len
                self._rolling_buf = self._rolling_buf[overflow:]

            self._samples_since_emit += int(chunk.shape[0])

            if self._rolling_buf.shape[0] < win_len:
                continue

            # Emit first full window immediately, then once per hop_len samples
            if self._window_seq > 0 and self._samples_since_emit < hop_len:
                continue

            self._samples_since_emit = 0
            window_copy = self._rolling_buf.copy()
            window_id = self._window_seq
            self._window_seq += 1
            disc_before = self._last_window_had_discontinuity
            self._last_window_had_discontinuity = False

            self._process_window(window_id, window_copy, disc_before)

    def _process_window(
        self,
        window_id: int,
        window_copy: np.ndarray,
        discontinuity_before: bool,
    ) -> None:
        result: Optional[PipelineResult] = None
        err_msg: Optional[str] = None
        try:
            # Pass RAW audio at config.sample_rate directly to AudioPipeline so
            # AudioPreprocessor performs resampling (to 16 kHz) and peak
            # normalization EXACTLY ONCE.
            result = self.pipeline.analyze_waveform(
                window_copy,
                sample_rate=self.config.sample_rate,
                source_path=f"live_window_{window_id}",
                reset_temporal=self.config.reset_temporal_per_window,
            )
            with self._lock:
                self._processed_windows += 1
        except Exception as exc:
            err_msg = f"pipeline_error(window={window_id}): {exc}"
            self._record_error(err_msg)
            self._reset_temporal_safely()

        if self._on_result is not None:
            try:
                self._on_result(
                    CaptureResultRecord(
                        window_id=window_id,
                        result=result,
                        error=err_msg,
                        discontinuity_before=discontinuity_before,
                    )
                )
            except Exception as exc:
                self._record_error(f"on_result_error(window={window_id}): {exc}")


def wait_until(predicate: Callable[[], bool], timeout: float = 2.0, poll: float = 0.01) -> bool:
    """Small helper for deterministic polling without blind sleeps."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll)
    return predicate()
