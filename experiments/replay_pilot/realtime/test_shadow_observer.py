"""Offline unit tests for experiments/replay_pilot/realtime/shadow_observer.py."""

import pathlib
import sys
import threading
import time
from typing import Any, Dict, List

import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from ood_guard import ReplayOODGuard  # noqa: E402
from shadow_observer import (  # noqa: E402
    EXPECTED_SAMPLE_RATE,
    EXPECTED_WINDOW_SAMPLES,
    METADATA_WHITELIST,
    ShadowObserver,
    ShadowObserverConfig,
)
from streaming_simulator import StreamingConfig, StreamingReplaySimulator  # noqa: E402


class _FakePipe:
    def __init__(self, prob_pb: float = 0.9) -> None:
        self.prob_pb = prob_pb
        self.calls = 0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.array([[1.0 - self.prob_pb, self.prob_pb]], dtype=np.float64)


class _StubSimulator:
    def __init__(
        self,
        *,
        is_ood: bool = False,
        label: str = "PLAYBACK_LIKELY",
        fail: bool = False,
        delay_sec: float = 0.0,
        gate: threading.Event = None,
    ) -> None:
        self.ood_guard = ReplayOODGuard(
            train_mean=np.zeros(4, dtype=np.float64),
            train_std=np.ones(4, dtype=np.float64),
        )
        self.is_ood = is_ood
        self.label = label
        self.fail = fail
        self.delay_sec = delay_sec
        self.gate = gate
        self.calls = 0

    def _evaluate_window(self, window_idx, window_audio, start_sec, end_sec, smoother):
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(timeout=2.0)
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        if self.fail:
            raise RuntimeError("mocked worker failure")
        rms = float(np.sqrt(np.mean(np.square(window_audio, dtype=np.float64))))
        if rms < 0.015:
            smoother.reset()
            return (
                {
                    "rms": rms,
                    "gated_low_energy": True,
                    "ood_flagged": False,
                    "ood": None,
                    "primary_label": "UNCERTAIN",
                    "smoothed_label": "UNCERTAIN",
                },
                0.0,
                0.0,
            )
        if self.is_ood:
            smoother.reset()
            return (
                {
                    "rms": rms,
                    "gated_low_energy": False,
                    "ood_flagged": True,
                    "ood": {"max_abs_z": 21.0, "rms_z": 3.5},
                    "primary_label": "UNCERTAIN",
                    "smoothed_label": "UNCERTAIN",
                },
                0.0,
                0.0,
            )
        sm = smoother.update(self.label, 0.9 if self.label == "PLAYBACK_LIKELY" else 0.1)
        return (
            {
                "rms": rms,
                "gated_low_energy": False,
                "ood_flagged": False,
                "ood": {"max_abs_z": 2.0, "rms_z": 0.9},
                "primary_label": self.label,
                "smoothed_label": sm["smoothed_label"],
            },
            1.0,
            0.2,
        )


def _make_window(amp: float = 0.1) -> np.ndarray:
    return np.full(EXPECTED_WINDOW_SAMPLES, amp, dtype=np.float32)


def test_disabled_by_default_starts_no_thread() -> None:
    records: List[Dict[str, Any]] = []
    obs = ShadowObserver(on_record=records.append)
    assert obs.config.enabled is False
    assert obs.is_running is False
    assert obs.simulator is None
    assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "w0") is False
    assert records == []
    obs.close()
    obs.close()


def test_fixed_window_and_format_validation() -> None:
    records: List[Dict[str, Any]] = []
    sim = _StubSimulator(label="LIVE_LIKELY")
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True),
        simulator=sim,  # type: ignore[arg-type]
        on_record=records.append,
    )
    try:
        # Wrong sample rate
        assert obs.submit_nowait(_make_window(), 16000, "bad_sr") is False
        # Wrong dtype (float64)
        assert obs.submit_nowait(np.zeros(EXPECTED_WINDOW_SAMPLES, dtype=np.float64), EXPECTED_SAMPLE_RATE, "bad_dt") is False
        # Wrong channels (stereo)
        assert obs.submit_nowait(np.zeros((EXPECTED_WINDOW_SAMPLES, 2), dtype=np.float32), EXPECTED_SAMPLE_RATE, "bad_ch") is False
        # Wrong window length
        assert obs.submit_nowait(np.zeros(1000, dtype=np.float32), EXPECTED_SAMPLE_RATE, "bad_len") is False
        # Non-finite audio
        bad = _make_window()
        bad[10] = np.nan
        assert obs.submit_nowait(bad, EXPECTED_SAMPLE_RATE, "bad_nan") is False

        # Valid 1D and (N, 1) float32 48kHz 6s windows accepted
        assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "ok_1d") is True
        assert obs.submit_nowait(_make_window().reshape(-1, 1), EXPECTED_SAMPLE_RATE, "ok_2d") is True
    finally:
        obs.close()

    reasons = {r["window_id"]: r["skipped_reason"] for r in records}
    assert reasons["bad_sr"] == "UNSUPPORTED_SAMPLE_RATE"
    assert reasons["bad_dt"] == "INVALID_DTYPE"
    assert reasons["bad_ch"] == "INVALID_CHANNELS"
    assert reasons["bad_len"] == "INVALID_WINDOW_LENGTH"
    assert reasons["bad_nan"] == "NON_FINITE_AUDIO"
    assert reasons["ok_1d"] is None
    assert reasons["ok_2d"] is None


def test_queue_full_and_memory_budget_trigger_discontinuity() -> None:
    records: List[Dict[str, Any]] = []
    blocker = threading.Event()
    sim = _StubSimulator(label="PLAYBACK_LIKELY", gate=blocker)
    one_win_bytes = EXPECTED_WINDOW_SAMPLES * 4
    obs = ShadowObserver(
        config=ShadowObserverConfig(
            enabled=True,
            max_queue_items=4,
            max_queue_bytes=one_win_bytes,  # Only 1 window allowed in queue at once
        ),
        simulator=sim,  # type: ignore[arg-type]
        on_record=records.append,
    )
    try:
        assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "w0") is True
        # Give worker a moment to dequeue w0 so we test both budget/queue overflow deterministically
        obs.smoother.update("PLAYBACK_LIKELY", 0.9)
        accepted_1 = obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "w1")
        accepted_2 = obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "w2")
        assert accepted_1 is False or accepted_2 is False
        assert obs.dropped_chunks >= 1
    finally:
        blocker.set()
        obs.close()

    assert any(r["discontinuity_reset"] is True and r["experimental_label"] == "UNCERTAIN" for r in records)


def test_ood_silence_and_worker_exception_fail_closed() -> None:
    records: List[Dict[str, Any]] = []
    # Deterministic per-window behavior (no race with background worker thread).
    sil_done = threading.Event()
    ood_done = threading.Event()
    sim = _StubSimulator(is_ood=True)

    def on_rec(rec: Dict[str, Any]) -> None:
        records.append(rec)
        if rec["window_id"] == "sil":
            sil_done.set()
        elif rec["window_id"] == "ood":
            ood_done.set()

    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True),
        simulator=sim,  # type: ignore[arg-type]
        on_record=on_rec,
    )
    try:
        assert obs.submit_nowait(_make_window(amp=1e-4), EXPECTED_SAMPLE_RATE, "sil") is True
        assert sil_done.wait(timeout=2.0)
        assert obs.submit_nowait(_make_window(amp=0.1), EXPECTED_SAMPLE_RATE, "ood") is True
        assert ood_done.wait(timeout=2.0)
        sim.is_ood = False
        sim.fail = True
        assert obs.submit_nowait(_make_window(amp=0.1), EXPECTED_SAMPLE_RATE, "err") is True
    finally:
        obs.close()

    by_id = {r["window_id"]: r for r in records}
    assert by_id["sil"]["gated_low_energy"] is True
    assert by_id["sil"]["experimental_label"] == "UNCERTAIN"
    assert by_id["ood"]["is_ood"] is True
    assert by_id["ood"]["experimental_label"] == "UNCERTAIN"
    assert by_id["err"]["skipped_reason"] == "WORKER_ERROR"
    assert by_id["err"]["experimental_label"] == "UNCERTAIN"
    assert obs.errors >= 1


def test_metadata_whitelist_privacy_and_idempotent_close() -> None:
    records: List[Dict[str, Any]] = []
    sim = _StubSimulator(label="LIVE_LIKELY")
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True),
        simulator=sim,  # type: ignore[arg-type]
        on_record=records.append,
    )
    assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "priv") is True
    obs.close(timeout=2.0)
    obs.close(timeout=2.0)  # idempotent
    assert obs.is_running is False
    assert len(records) == 1
    rec = records[0]
    assert set(rec.keys()).issubset(METADATA_WHITELIST)
    assert rec["shadow_only"] is True
    assert rec["authoritative"] is False
    for v in rec.values():
        assert isinstance(v, (bool, int, float, str)) or v is None


def test_discontinuity_drains_stale_windows_and_allows_fresh_window() -> None:
    records: List[Dict[str, Any]] = []
    started_first = threading.Event()
    release_first = threading.Event()
    disc_done = threading.Event()
    fresh_done = threading.Event()

    class _ControlledSim(_StubSimulator):
        def _evaluate_window(self, window_idx, window_audio, start_sec, end_sec, smoother):
            self.calls += 1
            if self.calls == 1:
                started_first.set()
                release_first.wait(timeout=2.0)
            return super()._evaluate_window(window_idx, window_audio, start_sec, end_sec, smoother)

    def on_rec(rec: Dict[str, Any]) -> None:
        records.append(rec)
        if rec["discontinuity_reset"] is True:
            disc_done.set()
        if rec["window_id"] == "fresh":
            fresh_done.set()

    sim = _ControlledSim(label="PLAYBACK_LIKELY")
    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True, max_queue_items=1, max_queue_bytes=EXPECTED_WINDOW_SAMPLES * 4),
        simulator=sim,  # type: ignore[arg-type]
        on_record=on_rec,
    )
    try:
        assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "w_first") is True
        assert started_first.wait(timeout=2.0)

        # Fill queue with stale pre-drop window, then overflow to trigger discontinuity
        assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "stale_pre_drop") is True
        assert obs.queued_bytes == EXPECTED_WINDOW_SAMPLES * 4
        assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "overflow_trigger") is False
        assert obs.dropped_chunks == 1

        release_first.set()
        assert disc_done.wait(timeout=2.0)
        assert obs.queued_bytes == 0

        # Fresh post-discontinuity window must process cleanly
        sim.label = "LIVE_LIKELY"
        assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "fresh") is True
        assert fresh_done.wait(timeout=2.0)
    finally:
        release_first.set()
        obs.close()

    ids = [r["window_id"] for r in records]
    assert "stale_pre_drop" not in ids
    assert "discontinuity" in ids
    by_id = {r["window_id"]: r for r in records}
    assert by_id["fresh"]["experimental_label"] == "LIVE_LIKELY"


def test_close_timeout_truthfulness_and_subsequent_clean_close() -> None:
    started = threading.Event()
    release = threading.Event()

    class _BlockingSim(_StubSimulator):
        def _evaluate_window(self, window_idx, window_audio, start_sec, end_sec, smoother):
            started.set()
            release.wait(timeout=5.0)
            return super()._evaluate_window(window_idx, window_audio, start_sec, end_sec, smoother)

    obs = ShadowObserver(
        config=ShadowObserverConfig(enabled=True),
        simulator=_BlockingSim(label="LIVE_LIKELY"),  # type: ignore[arg-type]
    )
    try:
        assert obs.submit_nowait(_make_window(), EXPECTED_SAMPLE_RATE, "blocked") is True
        assert started.wait(timeout=2.0)

        # Timeout while worker is still blocked -> is_running MUST stay True
        obs.close(timeout=0.05)
        assert obs.is_running is True
        assert obs._worker is not None

        # Release worker and close again -> completes cleanly and clears worker ref
        release.set()
        obs.close(timeout=2.0)
        assert obs.is_running is False
        assert obs._worker is None

        # Repeated close stays idempotent
        obs.close(timeout=2.0)
        assert obs.is_running is False
    finally:
        release.set()
        obs.close(timeout=2.0)
