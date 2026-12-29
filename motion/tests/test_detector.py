"""Deterministic synthetic-data unit tests for motion.detector.

NOTE: Synthetic tests verify rule behavior, temporal resets, and fail-closed
semantics only. They do NOT establish real-world detection accuracy.
"""

import math
from typing import List, Tuple

import pytest

from motion.config import MotionConfig
from motion.detector import (
    MotionDetector,
    MotionDetectorConfig,
    MotionDetectorError,
    MotionState,
)
from motion.feature_extractor import MotionFeatureExtractor
from motion.preprocessor import IMUPreprocessor
from motion.schema import IMUSample, MotionStatus, MotionWindow


def _cfg(sr: float = 50.0, win_sec: float = 2.0, hop_sec: float = 2.0) -> MotionConfig:
    return MotionConfig(
        sample_rate_hz=sr,
        window_duration_sec=win_sec,
        hop_duration_sec=hop_sec,
        max_timestamp_gap_sec=0.1,
        min_samples_per_window=10,
        min_data_completeness=0.80,
    )


def _eval_window(detector: MotionDetector, samples: List[IMUSample], window_id: str, cfg: MotionConfig, forced_status=None):
    win = MotionWindow.from_samples(samples, window_id=window_id, config=cfg, forced_status=forced_status)
    prep = IMUPreprocessor(config=cfg).process_window(win)
    feat = MotionFeatureExtractor().extract(win, preprocessed=prep)
    return detector.evaluate(prep, feat)


def _stationary(start_ts: float, dur: float = 2.0, sr: float = 50.0) -> List[IMUSample]:
    n = int(round(dur * sr))
    dt = 1.0 / sr
    return [IMUSample(timestamp_sec=start_ts + i * dt, accel_xyz=(0.0, 0.0, 9.81)) for i in range(n)]


def _periodic(start_ts: float, freq_hz: float, amp: float, dur: float = 2.0, sr: float = 50.0) -> List[IMUSample]:
    n = int(round(dur * sr))
    dt = 1.0 / sr
    return [
        IMUSample(
            timestamp_sec=start_ts + i * dt,
            accel_xyz=(0.0, 0.0, 9.81 + amp * math.sin(2.0 * math.pi * freq_hz * (i * dt))),
        )
        for i in range(n)
    ]


def _spike(start_ts: float, peak: float, spike_width: int = 1, dur: float = 2.0, sr: float = 50.0) -> List[IMUSample]:
    n = int(round(dur * sr))
    dt = 1.0 / sr
    samples: List[IMUSample] = []
    for i in range(n):
        z = peak if 40 <= i < 40 + spike_width else 9.81
        samples.append(IMUSample(timestamp_sec=start_ts + i * dt, accel_xyz=(0.0, 0.0, z)))
    return samples


def test_stationary_and_short_vs_prolonged_inactivity() -> None:
    cfg = _cfg()
    det = MotionDetector(MotionDetectorConfig(prolonged_inactivity_sec=5.5))

    r0 = _eval_window(det, _stationary(0.0), "w0", cfg)
    r1 = _eval_window(det, _stationary(2.0), "w1", cfg)
    r2 = _eval_window(det, _stationary(4.0), "w2", cfg)

    assert r0.state == MotionState.STATIONARY
    assert r0.is_calibrated is False
    assert r1.state == MotionState.STATIONARY  # ~3.98s < 5.5s
    assert r2.state == MotionState.PROLONGED_INACTIVITY  # ~5.98s >= 5.5s
    assert any("does NOT prove a person is inactive" in w for w in r2.quality_warnings)


def test_walking_and_running_synthetic_signals() -> None:
    cfg = _cfg()
    det = MotionDetector()

    walk = _eval_window(det, _periodic(0.0, freq_hz=1.8, amp=2.0), "w_walk", cfg)
    assert walk.state == MotionState.WALKING
    assert walk.is_calibrated is False

    run = _eval_window(det, _periodic(2.0, freq_hz=3.2, amp=4.2), "w_run", cfg)
    assert run.state == MotionState.RUNNING
    assert run.is_calibrated is False


def test_sudden_movement_and_high_jerk_not_fall_without_followup() -> None:
    cfg = _cfg()
    det = MotionDetector()

    # High peak accel (25 m/s^2) + high jerk ((25-9.81)/0.02 = 759.5 m/s^3) alone -> SUDDEN_MOVEMENT
    r = _eval_window(det, _spike(0.0, peak=25.0), "w_imp", cfg)
    assert r.state == MotionState.SUDDEN_MOVEMENT
    assert "IMPACT_CANDIDATE_AWAITING_FOLLOWUP" in r.triggered_rules

    # Subsequent low-motion window -> combined FALL_LIKE
    r_follow = _eval_window(det, _stationary(2.0), "w_low", cfg)
    assert r_follow.state == MotionState.FALL_LIKE
    assert r_follow.is_calibrated is False
    assert "PRIOR_HIGH_ACCEL_AND_JERK_IMPACT" in r_follow.triggered_rules
    assert "SUBSEQUENT_LOW_MOTION" in r_follow.triggered_rules


def test_insufficient_evidence_does_not_trigger_fall_like() -> None:
    cfg = _cfg()
    det = MotionDetector()

    # Peak 19.5 is >= sudden_min_peak_accel (18) but < fall_min_peak_accel (22)
    r = _eval_window(det, _spike(0.0, peak=19.5), "w_sudden_only", cfg)
    assert r.state == MotionState.SUDDEN_MOVEMENT
    r_next = _eval_window(det, _stationary(2.0), "w_low", cfg)
    assert r_next.state == MotionState.STATIONARY


def test_unknown_and_sensor_fault_preserved_and_reset_history() -> None:
    cfg = _cfg()
    det = MotionDetector()
    _eval_window(det, _stationary(0.0), "w0", cfg)
    assert det.history_length == 1

    # UNKNOWN window resets history
    r_unk = _eval_window(det, [], "w_empty", cfg)
    assert r_unk.state == MotionState.UNKNOWN
    assert r_unk.heuristic_score is None
    assert r_unk.discontinuity_reset is True
    assert det.history_length == 0

    _eval_window(det, _stationary(2.0), "w1", cfg)
    r_fault = _eval_window(det, _stationary(4.0), "w_fault", cfg, forced_status=MotionStatus.SENSOR_FAULT)
    assert r_fault.state == MotionState.UNKNOWN
    assert r_fault.input_status == MotionStatus.SENSOR_FAULT
    assert det.history_length == 0


def test_timestamp_discontinuity_resets_history() -> None:
    cfg = _cfg()
    det = MotionDetector(MotionDetectorConfig(max_window_gap_sec=2.0, prolonged_inactivity_sec=3.0))
    _eval_window(det, _stationary(0.0), "w0", cfg)
    assert det.history_length == 1

    # Jump ahead by 10 seconds -> discontinuity reset
    r_after = _eval_window(det, _stationary(12.0), "w1", cfg)
    assert r_after.discontinuity_reset is True
    assert r_after.state == MotionState.STATIONARY
    assert det.history_length == 1


def test_missing_gyro_and_missing_frequency_handled() -> None:
    cfg = MotionConfig(sample_rate_hz=20.0, window_duration_sec=0.5, hop_duration_sec=0.5, min_samples_per_window=10)
    det = MotionDetector()
    # 10 samples (< 16 FFT min) with moderate variation -> no frequency features -> UNKNOWN (not guessed as WALKING)
    samples = [IMUSample(timestamp_sec=i * 0.05, accel_xyz=(0.0, 0.0, 9.81 + 1.5 * math.sin(i))) for i in range(10)]
    r = _eval_window(det, samples, "w_nofreq", cfg)
    assert r.state == MotionState.UNKNOWN
    assert "GYROSCOPE_UNAVAILABLE" in r.unavailable_reasons
    assert "FREQUENCY_INSUFFICIENT_SAMPLES_FOR_FFT" in r.unavailable_reasons


def test_contradictory_evidence_returns_unknown() -> None:
    cfg = _cfg()
    # Overlapping walking & running match band -> contradictory -> UNKNOWN
    det = MotionDetector(
        MotionDetectorConfig(
            walking_min_std=1.0,
            walking_max_std=5.0,
            walking_min_freq_hz=1.0,
            walking_max_freq_hz=4.0,
            running_min_std=2.0,
            running_min_freq_hz=2.0,
            running_max_freq_hz=5.0,
        )
    )
    r = _eval_window(det, _periodic(0.0, freq_hz=2.5, amp=4.0), "w_contra", cfg)
    assert r.state == MotionState.UNKNOWN
    assert "CONTRADICTORY_EVIDENCE" in r.triggered_rules


def test_bounded_history_and_invalid_types_and_reproducibility() -> None:
    cfg = _cfg()
    det = MotionDetector(MotionDetectorConfig(max_history_windows=3))
    for i in range(6):
        _eval_window(det, _stationary(i * 2.0), f"w{i}", cfg)
    assert det.history_length == 3

    with pytest.raises(MotionDetectorError):
        det.evaluate("bad", "bad")  # type: ignore[arg-type]

    det_a = MotionDetector()
    det_b = MotionDetector()
    s = _periodic(0.0, freq_hz=1.8, amp=2.0)
    assert _eval_window(det_a, s, "w_rep", cfg).to_dict() == _eval_window(det_b, s, "w_rep", cfg).to_dict()
