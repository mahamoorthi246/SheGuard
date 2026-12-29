"""Deterministic offline unit tests for Stage A LiveCaptureHost.

Uses synthetic waveforms and mocked sounddevice backends only.
Does NOT access a physical microphone, record/play audio, or touch production files.
"""

import ast
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from audio.audio_pipeline import AudioPipeline
from audio.audio_preprocessor import AudioPreprocessor
from audio.config import PipelineConfig
from audio.yamnet_detector import YAMNetPrediction
from experiments.realtime.live_capture_host import (
    CaptureConfigError,
    CaptureResultRecord,
    LiveCaptureConfig,
    LiveCaptureHost,
    validate_input_device,
    wait_until,
)


class FakeYAMNetDetector:
    """Deterministic stub YAMNetDetector matching production return shape."""

    def __init__(self, distress_score: float = 0.0, top_label: str = "Speech") -> None:
        self.distress_score = float(distress_score)
        self.top_label = top_label
        self.calls: List[Tuple[int, int]] = []

    def predict(self, waveform: np.ndarray, sample_rate: int) -> YAMNetPrediction:
        self.calls.append((int(waveform.shape[0]), int(sample_rate)))
        distress_scores = {"Screaming": self.distress_score} if self.distress_score > 0.0 else {}
        top_preds = [(self.top_label, 0.9)]
        if self.distress_score > 0.0:
            top_preds.insert(0, ("Screaming", self.distress_score))
        return YAMNetPrediction(
            top_predictions=top_preds,
            distress_scores=distress_scores,
            context_scores={},
            max_distress_score=self.distress_score,
            mean_distress_score=self.distress_score,
            combined_distress_evidence=self.distress_score,
            top_distress_label="Screaming" if self.distress_score > 0.0 else None,
            num_frames=1,
            clip_scores=np.zeros(1, dtype=np.float32),
            frame_scores=np.zeros((1, 1), dtype=np.float32),
            available_distress_labels=["Screaming"],
        )


class FakeStream:
    """Minimal mock of sounddevice.InputStream."""

    def __init__(
        self,
        device: int,
        samplerate: int,
        channels: int,
        dtype: str,
        blocksize: int,
        callback: Any,
    ) -> None:
        self.device = device
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class FakeSoundDevice:
    """Minimal mock of sounddevice device validation functions."""

    def __init__(
        self,
        devices: Optional[Dict[int, Dict[str, Any]]] = None,
        supported_rates: Optional[Dict[int, set]] = None,
    ) -> None:
        self.devices = devices if devices is not None else {
            9: {"name": "Mock AMD Mic", "max_input_channels": 2, "default_samplerate": 48000.0},
        }
        self.supported_rates = supported_rates if supported_rates is not None else {
            9: {48000},
        }
        self.checked_calls: List[Dict[str, Any]] = []

    def query_devices(self, device: int) -> Dict[str, Any]:
        if device not in self.devices:
            raise ValueError(f"Unknown device {device}")
        return self.devices[device]

    def check_input_settings(
        self,
        device: int,
        samplerate: int,
        channels: int,
        dtype: str,
    ) -> None:
        self.checked_calls.append(
            {"device": device, "samplerate": samplerate, "channels": channels, "dtype": dtype}
        )
        if device not in self.devices:
            raise ValueError(f"Unknown device {device}")
        if channels > int(self.devices[device].get("max_input_channels", 0)):
            raise ValueError("Unsupported channel count")
        allowed = self.supported_rates.get(device, set())
        if samplerate not in allowed:
            raise ValueError(f"Unsupported sample rate {samplerate}")


def _make_sine_48k(duration_sec: float = 0.96, freq_hz: float = 440.0, amp: float = 0.2) -> np.ndarray:
    sr = 48000
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _feed_chunks(host: LiveCaptureHost, signal: np.ndarray, blocksize: int = 2048) -> None:
    for start in range(0, signal.shape[0], blocksize):
        chunk = signal[start : start + blocksize].reshape(-1, 1)
        host.audio_callback(chunk, chunk.shape[0], None, None)


def _make_pipeline(distress_score: float = 0.0, preprocessor: Optional[AudioPreprocessor] = None) -> AudioPipeline:
    cfg = PipelineConfig()
    return AudioPipeline(
        config=cfg,
        preprocessor=preprocessor or AudioPreprocessor(cfg.preprocessor),
        yamnet_detector=FakeYAMNetDetector(distress_score=distress_score),
    )


def test_no_shadow_observer_or_experimental_replay_imports() -> None:
    src = Path(__file__).with_name("live_capture_host.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = ("shadow_observer", "microphone_stream", "streaming_simulator", "ReplayOODGuard")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for token in forbidden:
                    assert token.lower() not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for token in forbidden:
                assert token.lower() not in mod.lower()


def test_synthetic_48k_preprocessing_and_decision_parity() -> None:
    """Verify exact parity with offline AudioPipeline and single resample/normalize."""
    signal = _make_sine_48k(duration_sec=0.96, freq_hz=440.0, amp=0.18)

    # Offline reference
    ref_pipeline = _make_pipeline(distress_score=0.72)
    ref_result = ref_pipeline.analyze_waveform(signal, sample_rate=48000, source_path="offline", reset_temporal=True)

    # Spy on AudioPreprocessor to prove resample and peak_normalize execute ONCE per window
    resample_calls = 0
    normalize_calls = 0

    class SpyPreprocessor(AudioPreprocessor):
        def _resample_if_needed(self, waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
            nonlocal resample_calls
            resample_calls += 1
            assert orig_sr == 48000
            assert target_sr == 16000
            return super()._resample_if_needed(waveform, orig_sr, target_sr)

        @staticmethod
        def _peak_normalize(waveform: np.ndarray, target_peak: float) -> np.ndarray:
            nonlocal normalize_calls
            normalize_calls += 1
            return AudioPreprocessor._peak_normalize(waveform, target_peak)

    live_pipeline = _make_pipeline(distress_score=0.72, preprocessor=SpyPreprocessor(PipelineConfig().preprocessor))
    records: List[CaptureResultRecord] = []
    cfg = LiveCaptureConfig(device=9, sample_rate=48000, blocksize=2048, window_duration_sec=0.96, hop_duration_sec=0.48)
    host = LiveCaptureHost(
        config=cfg,
        pipeline=live_pipeline,
        on_result=records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
    )

    with host:
        _feed_chunks(host, signal, blocksize=2048)
        assert wait_until(lambda: len(records) >= 1, timeout=2.0)

    assert len(records) == 1
    rec = records[0]
    assert rec.error is None
    assert rec.discontinuity_before is False
    assert rec.result is not None
    assert resample_calls == 1
    assert normalize_calls == 1

    # Exact preprocessing and decision parity
    assert rec.result.sample_rate == ref_result.sample_rate == 16000
    assert rec.result.original_sample_rate == ref_result.original_sample_rate == 48000
    assert rec.result.original_channels == ref_result.original_channels == 1
    assert rec.result.num_windows == ref_result.num_windows
    assert rec.result.is_silent == ref_result.is_silent
    assert np.isclose(rec.result.duration_sec, ref_result.duration_sec, atol=1e-6)
    assert np.isclose(rec.result.combined_distress_evidence, ref_result.combined_distress_evidence, atol=1e-7)
    assert rec.result.decision.assessment == ref_result.decision.assessment
    assert rec.result.decision.safety_override_applied == ref_result.decision.safety_override_applied
    assert rec.result.decision.explanation == ref_result.decision.explanation


def test_invalid_device_and_sample_rate_rejected() -> None:
    sd_mock = FakeSoundDevice(
        devices={
            9: {"name": "Mock AMD Mic", "max_input_channels": 2},
            3: {"name": "Output Only", "max_input_channels": 0},
        },
        supported_rates={9: {48000}, 3: set()},
    )

    # Missing device index
    with pytest.raises(CaptureConfigError):
        validate_input_device(LiveCaptureConfig(device=None, sample_rate=48000), sd_module=sd_mock)

    # Missing / zero sample rate (never silently assumes 48 kHz)
    with pytest.raises(CaptureConfigError):
        validate_input_device(LiveCaptureConfig(device=9, sample_rate=0), sd_module=sd_mock)

    # Unsupported sample rate rejected
    with pytest.raises(CaptureConfigError):
        validate_input_device(LiveCaptureConfig(device=9, sample_rate=44100), sd_module=sd_mock)

    # Non-existent device rejected
    with pytest.raises(CaptureConfigError):
        validate_input_device(LiveCaptureConfig(device=99, sample_rate=48000), sd_module=sd_mock)

    # Output-only device rejected
    with pytest.raises(CaptureConfigError):
        validate_input_device(LiveCaptureConfig(device=3, sample_rate=48000), sd_module=sd_mock)

    # Stereo and non-float32 rejected
    with pytest.raises(CaptureConfigError):
        LiveCaptureConfig(device=9, sample_rate=48000, channels=2).validate()
    with pytest.raises(CaptureConfigError):
        LiveCaptureConfig(device=9, sample_rate=48000, dtype="int16").validate()


def test_queue_overflow_and_discontinuity_recovery() -> None:
    pipeline = _make_pipeline(distress_score=0.0)
    records: List[CaptureResultRecord] = []

    cfg = LiveCaptureConfig(
        device=9,
        sample_rate=48000,
        blocksize=2048,
        window_duration_sec=0.96,
        hop_duration_sec=0.48,
        max_queue_chunks=2,
        max_queue_bytes=2 * 2048 * 4,
    )
    host = LiveCaptureHost(
        config=cfg,
        pipeline=pipeline,
        on_result=records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
    )

    # Overflow queue BEFORE starting worker so drop is deterministic
    chunk = np.full((2048, 1), 0.1, dtype=np.float32)
    host.audio_callback(chunk, 2048, None, None)
    host.audio_callback(chunk, 2048, None, None)
    host.audio_callback(chunk, 2048, None, None)  # triggers overflow + discontinuity

    stats_before = host.get_stats()
    assert stats_before.dropped_chunks == 1
    assert stats_before.discontinuities == 1
    assert stats_before.queued_chunks == 2
    assert stats_before.queued_bytes == 2 * 2048 * 4

    # Start host and feed fresh full window — verify discontinuity drains & recovers
    host._validated_device_info = {"name": "Mock AMD Mic"}
    host._stop_event.clear()
    host._item_available.set()
    worker = threading.Thread(target=host._worker_loop, daemon=True)
    host._worker = worker
    worker.start()

    try:
        assert wait_until(lambda: host.get_stats().queued_chunks == 0, timeout=1.0)
        fresh = _make_sine_48k(duration_sec=0.96, amp=0.25)
        for start in range(0, fresh.shape[0], 2048):
            chunk_i = fresh[start : start + 2048].reshape(-1, 1)
            host.audio_callback(chunk_i, chunk_i.shape[0], None, None)
            assert wait_until(lambda: host.get_stats().queued_chunks == 0, timeout=1.0)
        assert wait_until(lambda: len(records) >= 1, timeout=2.0)
    finally:
        host.close(timeout=2.0)

    assert records[0].error is None
    assert records[0].discontinuity_before is True
    assert records[0].result is not None
    assert host.get_stats().processed_windows == 1


def test_callback_is_non_blocking_when_lock_held() -> None:
    cfg = LiveCaptureConfig(device=9, sample_rate=48000, blocksize=2048)
    host = LiveCaptureHost(
        config=cfg,
        pipeline=_make_pipeline(),
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
    )
    chunk = np.zeros((2048, 1), dtype=np.float32)

    host._lock.acquire()
    try:
        t0 = time.monotonic()
        host.audio_callback(chunk, 2048, None, None)
        elapsed = time.monotonic() - t0
    finally:
        host._lock.release()

    assert elapsed < 0.05
    stats = host.get_stats()
    assert stats.dropped_chunks == 1
    assert stats.discontinuities == 1


def test_audio_buffer_immutability() -> None:
    seen_waveforms: List[np.ndarray] = []
    base_pipeline = _make_pipeline()

    class MutatingSpyPipeline(AudioPipeline):
        def analyze_waveform(
            self,
            waveform: np.ndarray,
            sample_rate: int,
            source_path: str = "<memory>",
            reset_temporal: bool = True,
        ) -> Any:
            seen_waveforms.append(waveform.copy())
            waveform[:] = -999.0  # attempt to corrupt caller/rolling buffer
            return base_pipeline.analyze_waveform(
                seen_waveforms[-1],
                sample_rate=sample_rate,
                source_path=source_path,
                reset_temporal=reset_temporal,
            )

    cfg = LiveCaptureConfig(device=9, sample_rate=48000, blocksize=2048, window_duration_sec=0.2, hop_duration_sec=0.2)
    records: List[CaptureResultRecord] = []
    host = LiveCaptureHost(
        config=cfg,
        pipeline=MutatingSpyPipeline(PipelineConfig(), yamnet_detector=FakeYAMNetDetector()),
        on_result=records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
    )

    caller_chunk = np.full((2048, 1), 0.25, dtype=np.float32)
    with host:
        for _ in range(5):
            host.audio_callback(caller_chunk, 2048, None, None)
        # Mutate caller array immediately after enqueue
        caller_chunk[:] = 0.99
        assert wait_until(lambda: len(records) >= 1, timeout=2.0)

    assert len(seen_waveforms) == 1
    assert np.allclose(seen_waveforms[0], 0.25)


def test_worker_exception_containment_and_recovery() -> None:
    base_pipeline = _make_pipeline()
    call_count = 0

    class FlakyPipeline(AudioPipeline):
        def analyze_waveform(
            self,
            waveform: np.ndarray,
            sample_rate: int,
            source_path: str = "<memory>",
            reset_temporal: bool = True,
        ) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("boom on first window")
            return base_pipeline.analyze_waveform(
                waveform,
                sample_rate=sample_rate,
                source_path=source_path,
                reset_temporal=reset_temporal,
            )

    records: List[CaptureResultRecord] = []
    cfg = LiveCaptureConfig(device=9, sample_rate=48000, blocksize=2048, window_duration_sec=0.2, hop_duration_sec=0.2)
    host = LiveCaptureHost(
        config=cfg,
        pipeline=FlakyPipeline(PipelineConfig(), yamnet_detector=FakeYAMNetDetector()),
        on_result=records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
    )

    with host:
        signal = _make_sine_48k(duration_sec=0.5, amp=0.2)
        _feed_chunks(host, signal, blocksize=2048)
        assert wait_until(lambda: len(records) >= 2, timeout=2.0)

    assert records[0].result is None
    assert records[0].error is not None and "boom on first window" in records[0].error
    assert records[1].error is None
    assert records[1].result is not None
    stats = host.get_stats()
    assert stats.worker_errors == 1
    assert stats.processed_windows == 1


def test_repeated_start_stop_no_thread_leaks_and_idempotent_close() -> None:
    cfg = LiveCaptureConfig(device=9, sample_rate=48000, blocksize=2048)
    host = LiveCaptureHost(
        config=cfg,
        pipeline=_make_pipeline(),
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
    )

    baseline_threads = threading.active_count()
    for _ in range(3):
        host.start()
        assert host.is_running is True
        host.close(timeout=2.0)
        assert host.is_running is False
        # Repeated close calls must be safe no-ops
        host.close(timeout=2.0)
        host.stop(timeout=2.0)

    assert threading.active_count() == baseline_threads


def test_diagnostic_runner_no_shadow_observer_imports() -> None:
    src = Path(__file__).with_name("run_stage_a_diagnostic.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = ("shadow_observer", "microphone_stream", "streaming_simulator", "ReplayOODGuard")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for token in forbidden:
                    assert token.lower() not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for token in forbidden:
                assert token.lower() not in mod.lower()


def test_diagnostic_summary_after_keyboard_interrupt() -> None:
    import io
    from experiments.realtime.run_stage_a_diagnostic import run_diagnostic

    out = io.StringIO()
    sd_mock = FakeSoundDevice(
        devices={9: {"name": "Mock AMD Mic", "max_input_channels": 2, "hostapi": 0}},
        supported_rates={9: {48000}},
    )
    sd_mock.query_hostapis = lambda idx: {"name": "Windows WASAPI"}  # type: ignore[attr-defined]

    def interrupt_immediately(_sec: float) -> None:
        raise KeyboardInterrupt

    exit_code = run_diagnostic(
        device=9,
        sample_rate=48000,
        blocksize=2048,
        pipeline=_make_pipeline(),
        sd_module=sd_mock,
        stream_factory=FakeStream,
        sleep_fn=interrupt_immediately,
        out_stream=out,
    )

    text = out.getvalue()
    assert exit_code == 0
    assert "=== STAGE A SHUTDOWN SUMMARY ===" in text
    assert "keyboard_interrupt=True" in text
    for key in (
        "received_chunks=",
        "enqueued_chunks=",
        "dropped_chunks=",
        "callback_overflows=",
        "discontinuities=",
        "processed_windows=",
        "worker_errors=",
        "last_error=",
        "worker_alive=False",
    ):
        assert key in text, f"Missing {key} in shutdown summary"


def test_diagnostic_summary_when_start_raises() -> None:
    import io
    from experiments.realtime.run_stage_a_diagnostic import run_diagnostic

    class FailingStream(FakeStream):
        def start(self) -> None:
            raise RuntimeError("mock stream start failure")

    out = io.StringIO()
    sd_mock = FakeSoundDevice(
        devices={9: {"name": "Mock AMD Mic", "max_input_channels": 2, "hostapi": 0}},
        supported_rates={9: {48000}},
    )
    sd_mock.query_hostapis = lambda idx: {"name": "Windows WASAPI"}  # type: ignore[attr-defined]

    exit_code = run_diagnostic(
        device=9,
        sample_rate=48000,
        blocksize=2048,
        pipeline=_make_pipeline(),
        sd_module=sd_mock,
        stream_factory=FailingStream,
        out_stream=out,
    )

    text = out.getvalue()
    assert exit_code == 1
    assert "=== STAGE A SHUTDOWN SUMMARY ===" in text
    assert "mock stream start failure" in text
    assert "worker_alive=False" in text
    assert "received_chunks=0" in text
    assert "processed_windows=0" in text


def test_diagnostic_summary_reports_true_worker_alive_on_timeout() -> None:
    import io
    from experiments.realtime.run_stage_a_diagnostic import format_shutdown_summary

    release = threading.Event()
    stuck_worker = threading.Thread(target=release.wait, daemon=True)
    stuck_worker.start()
    try:
        summary_alive = format_shutdown_summary(
            device=9,
            device_name="Mock AMD Mic",
            host_api="Windows WASAPI",
            sample_rate=48000,
            channels=1,
            dtype="float32",
            blocksize=2048,
            duration_sec=1.0,
            keyboard_interrupt=True,
            startup_error=None,
            close_error=None,
            worker_alive=stuck_worker.is_alive(),
            stats=None,
            latencies_ms=[],
        )
        assert "worker_alive=True" in summary_alive
    finally:
        release.set()
        stuck_worker.join(timeout=1.0)

    summary_stopped = format_shutdown_summary(
        device=9,
        device_name="Mock AMD Mic",
        host_api="Windows WASAPI",
        sample_rate=48000,
        channels=1,
        dtype="float32",
        blocksize=2048,
        duration_sec=1.0,
        keyboard_interrupt=True,
        startup_error=None,
        close_error=None,
        worker_alive=stuck_worker.is_alive(),
        stats=None,
        latencies_ms=[],
    )
    assert "worker_alive=False" in summary_stopped
    assert io.StringIO(summary_stopped).getvalue() == summary_stopped

