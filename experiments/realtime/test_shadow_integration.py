"""Stage B integration tests: optional isolated ShadowObserver + AudioPipeline.

Uses synthetic 48 kHz audio and mocked capture devices only.
Does NOT access a physical microphone, record/play audio, or modify production files.
"""

import ast
from pathlib import Path
import threading
from typing import Any, Dict, List

import numpy as np
import pytest

from experiments.realtime.live_capture_host import (
    CaptureConfigError,
    CaptureResultRecord,
    LiveCaptureConfig,
    LiveCaptureHost,
    wait_until,
)
from experiments.realtime.test_live_capture_host import (
    FakeSoundDevice,
    FakeStream,
    _feed_chunks,
    _make_pipeline,
    _make_sine_48k,
)
from experiments.replay_pilot.realtime.shadow_observer import (
    METADATA_WHITELIST,
    ShadowObserver,
    ShadowObserverConfig,
)
from ood_guard import ReplayOODGuard  # noqa: E402  (matches shadow_observer class identity)


class _DummyOODSimulator:
    """Minimal stub simulator with a real ReplayOODGuard for deterministic tests."""

    def __init__(self, ood_guard: ReplayOODGuard, *, raise_exc: bool = False) -> None:
        self.ood_guard = ood_guard
        self.raise_exc = raise_exc
        self.calls: int = 0

    def _evaluate_window(
        self,
        window_idx: int,
        window_audio: np.ndarray,
        start_sec: float,
        end_sec: float,
        smoother: Any,
    ) -> Any:
        del window_idx, start_sec, end_sec, smoother
        self.calls += 1
        if self.raise_exc:
            raise RuntimeError("simulated shadow worker boom")
        rms = float(np.sqrt(np.mean(np.square(window_audio, dtype=np.float64))))
        return (
            {
                "rms": rms,
                "gated_low_energy": rms < 0.015,
                "ood_flagged": True,
                "ood": {"is_ood": True, "max_abs_z": 9.9, "rms_z": 3.5},
                "smoothed_label": "UNCERTAIN",
                "primary_label": "UNCERTAIN",
            },
            1.0,
            0.0,
        )


def _make_dummy_ood_guard() -> ReplayOODGuard:
    rng = np.random.default_rng(42)
    X_ref = rng.normal(loc=0.0, scale=1.0, size=(12, 120)).astype(np.float64)
    return ReplayOODGuard(train_mean=X_ref.mean(axis=0), train_std=X_ref.std(axis=0))


def test_production_audio_modules_isolated_from_experimental_replay() -> None:
    audio_dir = Path(__file__).resolve().parents[2] / "audio"
    forbidden = (
        "experiments",
        "shadow_observer",
        "microphone_stream",
        "streaming_simulator",
        "replay_pilot",
        "ood_guard",
        "ReplayOODGuard",
    )
    py_files = sorted(audio_dir.glob("*.py"))
    assert py_files, "Expected production audio/*.py files"
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for token in forbidden:
                        assert token not in alias.name, f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for token in forbidden:
                    assert token not in mod, f"{path.name} imports from {mod}"


def test_shadow_disabled_by_default_ignores_observer() -> None:
    cfg = LiveCaptureConfig(device=9, sample_rate=48000, blocksize=2048)
    assert cfg.shadow_enabled is False

    shadow_records: List[Dict[str, Any]] = []
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True),
        simulator=_DummyOODSimulator(_make_dummy_ood_guard()),  # type: ignore[arg-type]
        on_record=shadow_records.append,
    )
    try:
        prod_records: List[CaptureResultRecord] = []
        host = LiveCaptureHost(
            config=cfg,
            pipeline=_make_pipeline(distress_score=0.65),
            on_result=prod_records.append,
            sd_module=FakeSoundDevice(),
            stream_factory=FakeStream,
            shadow_observer=obs,
        )
        with host:
            _feed_chunks(host, _make_sine_48k(duration_sec=0.96, amp=0.2), blocksize=2048)
            assert wait_until(lambda: len(prod_records) >= 1, timeout=2.0)

        assert host.get_shadow_stats().enabled is False
        assert host.get_shadow_stats().submitted_windows == 0
        assert shadow_records == []
    finally:
        obs.close(timeout=2.0)


def test_shadow_opt_in_48k_metadata_only_and_production_parity() -> None:
    # Use a 6.0s synthetic 48 kHz clip so both production (0.96s) and shadow (6.0s) trigger
    signal = _make_sine_48k(duration_sec=6.0, freq_hz=440.0, amp=0.2)

    # Reference production decision with shadow disabled
    ref_records: List[CaptureResultRecord] = []
    ref_host = LiveCaptureHost(
        config=LiveCaptureConfig(device=9, sample_rate=48000, blocksize=4096),
        pipeline=_make_pipeline(distress_score=0.72),
        on_result=ref_records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
    )
    with ref_host:
        for start in range(0, signal.shape[0], 4096):
            chunk = signal[start : start + 4096].reshape(-1, 1)
            ref_host.audio_callback(chunk, chunk.shape[0], None, None)
            assert wait_until(lambda: ref_host.get_stats().queued_chunks == 0, timeout=1.0)
        assert wait_until(lambda: len(ref_records) >= 1, timeout=2.0)

    # Shadow-enabled run with real ShadowObserver + stub simulator
    shadow_records: List[Dict[str, Any]] = []
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True, sample_rate=48000, window_sec=6.0),
        simulator=_DummyOODSimulator(_make_dummy_ood_guard()),  # type: ignore[arg-type]
        on_record=shadow_records.append,
    )
    prod_records: List[CaptureResultRecord] = []
    cfg = LiveCaptureConfig(
        device=9,
        sample_rate=48000,
        blocksize=4096,
        shadow_enabled=True,
        shadow_window_sec=6.0,
        shadow_hop_sec=1.5,
    )
    host = LiveCaptureHost(
        config=cfg,
        pipeline=_make_pipeline(distress_score=0.72),
        on_result=prod_records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
        shadow_observer=obs,
    )

    baseline_threads = threading.active_count()
    with host:
        assert host.shadow_is_running is True
        for start in range(0, signal.shape[0], 4096):
            chunk = signal[start : start + 4096].reshape(-1, 1)
            host.audio_callback(chunk, chunk.shape[0], None, None)
            assert wait_until(
                lambda: host.get_stats().queued_chunks == 0 and host.get_shadow_stats().queued_chunks == 0,
                timeout=1.0,
            )
        assert wait_until(lambda: len(shadow_records) >= 1 and len(prod_records) >= 1, timeout=3.0)

    # Reliable shutdown of both production and shadow workers
    assert host.is_running is False
    assert host.shadow_is_running is False
    assert obs.is_running is False
    assert threading.active_count() <= baseline_threads

    # Production YAMNet decision unchanged by shadow output (shadow returned UNCERTAIN)
    assert prod_records[0].result is not None and ref_records[0].result is not None
    assert prod_records[0].result.decision.assessment == ref_records[0].result.decision.assessment
    assert prod_records[0].result.decision.explanation == ref_records[0].result.decision.explanation

    # Shadow record strictly metadata-only, non-authoritative, and OOD -> UNCERTAIN
    s_rec = shadow_records[0]
    assert set(s_rec.keys()).issubset(METADATA_WHITELIST)
    assert s_rec["shadow_only"] is True
    assert s_rec["authoritative"] is False
    assert s_rec["experimental_label"] == "UNCERTAIN"
    assert s_rec["is_ood"] is True


def test_shadow_invalid_sample_rate_shape_dtype_fail_closed() -> None:
    # LiveCaptureConfig rejects non-48 kHz when shadow is enabled
    with pytest.raises(CaptureConfigError):
        LiveCaptureConfig(device=9, sample_rate=16000, shadow_enabled=True).validate()

    # ShadowObserver rejects wrong sample rate, wrong dtype, wrong channels
    records: List[Dict[str, Any]] = []
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True, sample_rate=48000, window_sec=6.0),
        simulator=_DummyOODSimulator(_make_dummy_ood_guard()),  # type: ignore[arg-type]
        on_record=records.append,
    )
    try:
        good_len = 48000 * 6
        assert obs.submit_nowait(np.zeros(good_len, dtype=np.float32), 16000, "bad_sr") is False
        assert obs.submit_nowait(np.zeros(good_len, dtype=np.float64), 48000, "bad_dtype") is False
        assert obs.submit_nowait(np.zeros((good_len, 2), dtype=np.float32), 48000, "bad_ch") is False
        assert obs.submit_nowait(np.zeros(100, dtype=np.float32), 48000, "bad_len") is False
    finally:
        obs.close(timeout=2.0)

    assert len(records) == 4
    assert all(r["experimental_label"] == "UNCERTAIN" for r in records)
    assert {r["skipped_reason"] for r in records} == {
        "UNSUPPORTED_SAMPLE_RATE",
        "INVALID_DTYPE",
        "INVALID_CHANNELS",
        "INVALID_WINDOW_LENGTH",
    }


def test_shadow_queue_overflow_isolated_from_production() -> None:
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True, sample_rate=48000, window_sec=6.0),
        simulator=_DummyOODSimulator(_make_dummy_ood_guard()),  # type: ignore[arg-type]
    )
    prod_records: List[CaptureResultRecord] = []
    cfg = LiveCaptureConfig(
        device=9,
        sample_rate=48000,
        blocksize=2048,
        window_duration_sec=0.96,
        hop_duration_sec=0.48,
        shadow_enabled=True,
        shadow_max_queue_chunks=2,
        shadow_max_queue_bytes=2 * 2048 * 4,
    )
    host = LiveCaptureHost(
        config=cfg,
        pipeline=_make_pipeline(distress_score=0.0),
        on_result=prod_records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
        shadow_observer=obs,
    )

    try:
        host.start()
        # Hold shadow lock so shadow queue overflows deterministically while live
        host._shadow_lock.acquire()
        try:
            _feed_chunks(host, _make_sine_48k(duration_sec=0.96, amp=0.2), blocksize=2048)
        finally:
            host._shadow_lock.release()

        # Production worker must still run normally with zero drops/discontinuities
        assert wait_until(lambda: len(prod_records) >= 1, timeout=2.0)
        prod_stats = host.get_stats()
        shadow_stats = host.get_shadow_stats()
        assert prod_stats.dropped_chunks == 0
        assert prod_stats.discontinuities == 0
        assert shadow_stats.dropped_chunks > 0
        assert shadow_stats.discontinuities > 0
    finally:
        host.close(timeout=2.0)


def test_shadow_worker_exception_does_not_affect_yamnet() -> None:
    shadow_records: List[Dict[str, Any]] = []
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True, sample_rate=48000, window_sec=6.0),
        simulator=_DummyOODSimulator(_make_dummy_ood_guard(), raise_exc=True),  # type: ignore[arg-type]
        on_record=shadow_records.append,
    )
    prod_records: List[CaptureResultRecord] = []
    cfg = LiveCaptureConfig(
        device=9,
        sample_rate=48000,
        blocksize=4096,
        shadow_enabled=True,
        shadow_window_sec=6.0,
        shadow_hop_sec=1.5,
    )
    host = LiveCaptureHost(
        config=cfg,
        pipeline=_make_pipeline(distress_score=0.72),
        on_result=prod_records.append,
        sd_module=FakeSoundDevice(),
        stream_factory=FakeStream,
        shadow_observer=obs,
    )

    signal = _make_sine_48k(duration_sec=6.0, amp=0.2)
    with host:
        for start in range(0, signal.shape[0], 4096):
            chunk = signal[start : start + 4096].reshape(-1, 1)
            host.audio_callback(chunk, chunk.shape[0], None, None)
            assert wait_until(
                lambda: host.get_stats().queued_chunks == 0 and host.get_shadow_stats().queued_chunks == 0,
                timeout=1.0,
            )
        assert wait_until(lambda: len(shadow_records) >= 1 and len(prod_records) >= 1, timeout=3.0)

    assert prod_records[0].error is None
    assert prod_records[0].result is not None
    assert shadow_records[0]["experimental_label"] == "UNCERTAIN"
    assert shadow_records[0]["skipped_reason"] == "WORKER_ERROR"
    assert obs.errors >= 1


def test_startup_failure_cleans_up_production_and_shadow() -> None:
    class FailingStream(FakeStream):
        def start(self) -> None:
            raise RuntimeError("mock start failure")

    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True, sample_rate=48000, window_sec=6.0),
        simulator=_DummyOODSimulator(_make_dummy_ood_guard()),  # type: ignore[arg-type]
    )
    host = LiveCaptureHost(
        config=LiveCaptureConfig(device=9, sample_rate=48000, shadow_enabled=True),
        pipeline=_make_pipeline(),
        sd_module=FakeSoundDevice(),
        stream_factory=FailingStream,
        shadow_observer=obs,
    )

    with pytest.raises(RuntimeError, match="mock start failure"):
        host.start()

    assert host.is_running is False
    assert host.shadow_is_running is False
    assert obs.is_running is False


def test_stage_b_runner_summary_contains_all_required_metrics() -> None:
    import io
    from experiments.realtime.run_stage_b_diagnostic import run_stage_b_diagnostic

    out = io.StringIO()
    sd_mock = FakeSoundDevice(
        devices={9: {"name": "Mock AMD Mic", "max_input_channels": 2, "hostapi": 0}},
        supported_rates={9: {48000}},
    )
    sd_mock.query_hostapis = lambda idx: {"name": "Windows WASAPI"}  # type: ignore[attr-defined]
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True, sample_rate=48000, window_sec=6.0),
        simulator=_DummyOODSimulator(_make_dummy_ood_guard()),  # type: ignore[arg-type]
    )

    def interrupt_immediately(_sec: float) -> None:
        raise KeyboardInterrupt

    exit_code = run_stage_b_diagnostic(
        device=9,
        sample_rate=48000,
        blocksize=2048,
        pipeline=_make_pipeline(),
        shadow_observer=obs,
        sd_module=sd_mock,
        stream_factory=FakeStream,
        sleep_fn=interrupt_immediately,
        out_stream=out,
    )

    text = out.getvalue()
    assert exit_code == 0
    assert "=== STAGE B SHUTDOWN SUMMARY ===" in text
    for key in (
        "prod_received_chunks=",
        "prod_enqueued_chunks=",
        "prod_dropped_chunks=",
        "prod_callback_overflows=",
        "prod_discontinuities=",
        "prod_processed_windows=",
        "prod_worker_errors=",
        "prod_worker_alive=False",
        "shadow_received_chunks=",
        "shadow_enqueued_chunks=",
        "shadow_dropped_chunks=",
        "shadow_callback_overflows=",
        "shadow_discontinuities=",
        "shadow_submitted_windows=",
        "shadow_processed_windows=",
        "shadow_errors=",
        "shadow_feeder_alive=False",
        "shadow_observer_alive=False",
    ):
        assert key in text, f"Missing {key} in Stage B summary"
