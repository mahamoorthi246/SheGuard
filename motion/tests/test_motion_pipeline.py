"""Deterministic synthetic-data tests for motion.motion_pipeline.

NOTE: Synthetic tests verify orchestration, temporal continuity, error handling,
and serialization only. They do NOT establish real-world detection accuracy.
"""

import math
from typing import List

import pytest

from motion.config import MotionConfig
from motion.detector import MotionDetector, MotionDetectorConfig, MotionState
from motion.motion_pipeline import MotionPipeline, MotionPipelineError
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


def _spike(start_ts: float, peak: float, dur: float = 2.0, sr: float = 50.0) -> List[IMUSample]:
    n = int(round(dur * sr))
    dt = 1.0 / sr
    return [
        IMUSample(timestamp_sec=start_ts + i * dt, accel_xyz=(0.0, 0.0, peak if i == 40 else 9.81))
        for i in range(n)
    ]


def test_stationary_walking_running_and_sudden_movement() -> None:
    cfg = _cfg()
    pipe = MotionPipeline(config=cfg)

    r_stat = pipe.process_samples(_stationary(0.0), reset_temporal=True)
    assert r_stat.status == MotionStatus.VALID
    assert r_stat.window_count == 1
    assert r_stat.detection_results[0].state == MotionState.STATIONARY
    assert r_stat.is_calibrated is False

    r_walk = pipe.process_samples(_periodic(2.0, freq_hz=1.8, amp=2.0), reset_temporal=False)
    assert r_walk.detection_results[0].state == MotionState.WALKING

    r_run = pipe.process_samples(_periodic(4.0, freq_hz=3.2, amp=4.2), reset_temporal=False)
    assert r_run.detection_results[0].state == MotionState.RUNNING

    r_sudden = pipe.process_samples(_spike(6.0, peak=25.0), reset_temporal=False)
    assert r_sudden.detection_results[0].state == MotionState.SUDDEN_MOVEMENT


def test_fall_like_and_prolonged_inactivity_across_consecutive_batches() -> None:
    cfg = _cfg()
    pipe_fall = MotionPipeline(config=cfg)

    b1 = pipe_fall.process_samples(_spike(0.0, peak=25.0))
    assert b1.detection_results[0].state == MotionState.SUDDEN_MOVEMENT
    b2 = pipe_fall.process_samples(_stationary(2.0))
    assert b2.detection_results[0].state == MotionState.FALL_LIKE
    assert pipe_fall.detector.history_length == 2

    det = MotionDetector(MotionDetectorConfig(prolonged_inactivity_sec=5.5))
    pipe_inact = MotionPipeline(config=cfg, detector=det)
    p0 = pipe_inact.process_samples(_stationary(0.0))
    p1 = pipe_inact.process_samples(_stationary(2.0))
    p2 = pipe_inact.process_samples(_stationary(4.0))
    assert p0.detection_results[0].state == MotionState.STATIONARY
    assert p1.detection_results[0].state == MotionState.STATIONARY
    assert p2.detection_results[0].state == MotionState.PROLONGED_INACTIVITY


def test_empty_and_invalid_input_handled_safely() -> None:
    pipe = MotionPipeline(config=_cfg())

    empty_res = pipe.process_samples([])
    assert empty_res.status == MotionStatus.UNKNOWN
    assert empty_res.window_count == 0
    assert empty_res.error is None

    bad_res = pipe.process_samples(["not_a_sample"])  # type: ignore[list-item]
    assert bad_res.status == MotionStatus.UNKNOWN
    assert bad_res.error is not None
    assert bad_res.discontinuity_detected is True


def test_timestamp_gap_prevents_false_fall_or_inactivity() -> None:
    cfg = _cfg()
    det = MotionDetector(MotionDetectorConfig(prolonged_inactivity_sec=3.5, max_window_gap_sec=2.0))
    pipe = MotionPipeline(config=cfg, detector=det)

    pipe.process_samples(_spike(0.0, peak=25.0))
    # Large jump (> max_window_gap_sec) must reset history -> NOT FALL_LIKE
    after_gap = pipe.process_samples(_stationary(15.0))
    assert after_gap.discontinuity_detected is True
    assert after_gap.detection_results[0].state == MotionState.STATIONARY


def test_sensor_fault_and_unknown_propagation_via_process_window() -> None:
    cfg = _cfg()
    pipe = MotionPipeline(config=cfg)

    fault_win = MotionWindow.from_samples(
        _stationary(0.0),
        window_id="w_fault",
        config=cfg,
        forced_status=MotionStatus.SENSOR_FAULT,
    )
    res_fault = pipe.process_window(fault_win)
    assert res_fault.status == MotionStatus.SENSOR_FAULT
    assert res_fault.detection_results[0].state == MotionState.UNKNOWN
    assert res_fault.detection_results[0].input_status == MotionStatus.SENSOR_FAULT

    unk_win = MotionWindow.from_samples([], window_id="w_unk", config=cfg)
    res_unk = pipe.process_window(unk_win)
    assert res_unk.status == MotionStatus.UNKNOWN
    assert res_unk.detection_results[0].state == MotionState.UNKNOWN


def test_duplicate_window_skipped_and_serialization_independent() -> None:
    cfg = _cfg()
    pipe = MotionPipeline(config=cfg)
    batch = _stationary(0.0)

    r1 = pipe.process_samples(batch)
    assert r1.window_count == 1
    r_dup = pipe.process_samples(batch)
    assert r_dup.window_count == 0
    assert any("duplicate window" in w for w in r_dup.warnings)

    d = r1.to_dict()
    assert d["status"] == "VALID"
    assert d["is_calibrated"] is False
    d["warnings"].append("mutate_copy")
    assert "mutate_copy" not in r1.warnings


def test_processing_exception_contained_and_invalid_config_rejected() -> None:
    with pytest.raises(MotionPipelineError):
        MotionPipeline(config="not_a_config")  # type: ignore[arg-type]

    class ExplodingExtractor:
        def extract(self, window, preprocessed=None):
            raise RuntimeError("boom in feature extractor")

    pipe = MotionPipeline(config=_cfg(), feature_extractor=ExplodingExtractor())  # type: ignore[arg-type]
    res = pipe.process_samples(_stationary(0.0))
    assert res.status == MotionStatus.UNKNOWN
    assert res.error is not None and "boom in feature extractor" in res.error
    assert res.discontinuity_detected is True
    assert pipe.detector.history_length == 0
