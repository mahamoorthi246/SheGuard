"""Deterministic synthetic-data unit tests for motion.preprocessor.

NOTE: Synthetic walking-like and running-like waveforms verify preprocessing
math and software behavior only. They do NOT prove real-world activity detection.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import pytest

from motion.config import MotionConfig
from motion.preprocessor import IMUPreprocessor, MotionPreprocessingError
from motion.schema import (
    IMUSample,
    MotionSchemaError,
    MotionStatus,
    SensorAvailability,
)


def _cfg(
    sample_rate_hz: float = 20.0,
    window_duration_sec: float = 1.0,
    hop_duration_sec: float = 0.5,
    max_timestamp_gap_sec: float = 0.1,
    min_samples_per_window: int = 10,
    min_data_completeness: float = 0.80,
) -> MotionConfig:
    return MotionConfig(
        sample_rate_hz=sample_rate_hz,
        window_duration_sec=window_duration_sec,
        hop_duration_sec=hop_duration_sec,
        max_timestamp_gap_sec=max_timestamp_gap_sec,
        min_samples_per_window=min_samples_per_window,
        min_data_completeness=min_data_completeness,
    )


def _make_stationary(count: int = 20, dt: float = 0.05, with_gyro: bool = True, with_lin: bool = False) -> List[IMUSample]:
    samples: List[IMUSample] = []
    for i in range(count):
        ts = i * dt
        samples.append(
            IMUSample(
                timestamp_sec=ts,
                accel_xyz=(0.0, 0.0, 9.81),
                gyro_xyz=(0.0, 0.0, 0.0) if with_gyro else None,
                linear_accel_xyz=(0.0, 0.0, 0.0) if with_lin else None,
                source_id="synthetic_stationary",
            )
        )
    return samples


def _make_periodic_motion(
    count: int = 40,
    dt: float = 0.05,
    freq_hz: float = 1.8,
    amp: float = 2.0,
    include_lin: bool = True,
) -> List[IMUSample]:
    samples: List[IMUSample] = []
    for i in range(count):
        ts = i * dt
        dyn = amp * math.sin(2.0 * math.pi * freq_hz * ts)
        samples.append(
            IMUSample(
                timestamp_sec=ts,
                accel_xyz=(0.2 * dyn, 0.1 * dyn, 9.81 + dyn),
                gyro_xyz=(0.05 * dyn, -0.02 * dyn, 0.01 * dyn),
                linear_accel_xyz=(0.2 * dyn, 0.1 * dyn, dyn) if include_lin else None,
                source_id="synthetic_periodic",
            )
        )
    return samples


def test_valid_stationary_samples_and_stuck_warning() -> None:
    prep = IMUPreprocessor(config=_cfg())
    out = prep.process_samples(_make_stationary(count=20, dt=0.05, with_gyro=True, with_lin=True))

    assert len(out) == 1
    w = out[0]
    assert w.status == MotionStatus.VALID
    assert w.sample_count == 20
    assert w.data_completeness == pytest.approx(1.0)
    assert w.acceleration_features is not None
    assert w.acceleration_features.magnitude_mean == pytest.approx(9.81)
    assert w.acceleration_features.magnitude_std == pytest.approx(0.0)
    assert w.jerk_features.available is True
    assert w.jerk_features.magnitude_max == pytest.approx(0.0)
    assert w.linear_accel_info.gravity_removed is True
    assert w.possible_stuck_accel is True
    assert w.possible_stuck_gyro is True
    # Warning only; never automatically classified as hardware failure
    assert w.status != MotionStatus.SENSOR_FAULT
    assert any("not automatically classified as hardware failure" in m for m in w.quality_warnings)


def test_synthetic_walking_like_vs_running_like_magnitudes() -> None:
    prep = IMUPreprocessor(config=_cfg())
    walk = prep.process_samples(_make_periodic_motion(count=40, dt=0.05, freq_hz=1.8, amp=2.0))
    run = prep.process_samples(_make_periodic_motion(count=40, dt=0.05, freq_hz=3.0, amp=6.5))

    assert len(walk) >= 2 and len(run) >= 2
    assert walk[0].acceleration_features is not None
    assert run[0].acceleration_features is not None
    assert run[0].acceleration_features.magnitude_std > walk[0].acceleration_features.magnitude_std
    assert run[0].acceleration_features.magnitude_max > walk[0].acceleration_features.magnitude_max
    assert run[0].jerk_features.available and walk[0].jerk_features.available
    assert run[0].jerk_features.magnitude_max > walk[0].jerk_features.magnitude_max  # type: ignore[operator]


def test_missing_gyroscope_and_linear_acceleration_remain_unknown() -> None:
    prep = IMUPreprocessor(config=_cfg())
    samples = _make_periodic_motion(count=20, dt=0.05, include_lin=False)
    no_gyro = [
        IMUSample(timestamp_sec=s.timestamp_sec, accel_xyz=s.accel_xyz, gyro_xyz=None, linear_accel_xyz=None)
        for s in samples
    ]
    out = prep.process_samples(no_gyro)
    w = out[0]
    assert w.gyro_status == SensorAvailability.UNKNOWN
    assert w.gyro_availability == 0.0
    assert w.linear_accel_info.status == SensorAvailability.UNKNOWN
    assert w.linear_accel_info.gravity_removed is False
    assert w.linear_accel_info.magnitude_mean is None
    assert "gravity has NOT been removed" in w.linear_accel_info.limitation_note


def test_empty_input_handled_safely() -> None:
    prep = IMUPreprocessor(config=_cfg())
    assert prep.process_samples([]) == ()
    assert prep.segment_windows([]) == ()


def test_insufficient_samples_marked_unknown() -> None:
    prep = IMUPreprocessor(config=_cfg(min_samples_per_window=10, min_data_completeness=0.80))
    out = prep.process_samples(_make_periodic_motion(count=6, dt=0.05))
    assert len(out) == 1
    assert out[0].status == MotionStatus.UNKNOWN
    assert out[0].sample_count == 6
    assert out[0].missing_accel_samples == 14


def test_timestamp_gap_skips_jerk_across_gap_and_marks_unknown() -> None:
    prep = IMUPreprocessor(config=_cfg(max_timestamp_gap_sec=0.1))
    samples: List[IMUSample] = []
    for i in range(20):
        ts = i * 0.05 + (0.25 if i >= 10 else 0.0)
        samples.append(IMUSample(timestamp_sec=ts, accel_xyz=(0.0, 0.0, 9.81 + (i % 2))))

    out = prep.process_samples(samples)
    assert out[0].status == MotionStatus.UNKNOWN
    assert out[0].gap_count == 1
    assert out[0].jerk_features.skipped_gap_pairs == 1
    assert out[0].jerk_features.available is True


def test_non_monotonic_timestamps_rejected() -> None:
    prep = IMUPreprocessor(config=_cfg())
    bad = [
        IMUSample(timestamp_sec=0.10, accel_xyz=(0.0, 0.0, 9.81)),
        IMUSample(timestamp_sec=0.05, accel_xyz=(0.0, 0.0, 9.81)),
    ]
    with pytest.raises(MotionSchemaError, match="Non-monotonic"):
        prep.process_samples(bad)


def test_irregular_timestamp_intervals_and_exact_jerk_calculation() -> None:
    prep = IMUPreprocessor(config=_cfg(max_timestamp_gap_sec=0.2, min_samples_per_window=3, min_data_completeness=0.1))
    samples = [
        IMUSample(timestamp_sec=0.00, accel_xyz=(0.0, 0.0, 0.0)),
        IMUSample(timestamp_sec=0.05, accel_xyz=(1.0, 0.0, 0.0)),  # da/dt = 20.0
        IMUSample(timestamp_sec=0.15, accel_xyz=(3.0, 0.0, 0.0)),  # da/dt = 20.0 (dt=0.10)
    ]
    out = prep.process_samples(samples)
    w = out[0]
    assert w.jerk_features.available is True
    assert w.jerk_features.sample_count == 2
    assert w.jerk_features.magnitude_mean == pytest.approx(20.0)
    assert w.jerk_features.magnitude_std == pytest.approx(0.0)
    assert w.jerk_features.magnitude_max == pytest.approx(20.0)
    assert w.jerk_features.unit == "m/s^3"


def test_all_intervals_exceed_gap_makes_jerk_unavailable() -> None:
    prep = IMUPreprocessor(config=_cfg(max_timestamp_gap_sec=0.05, min_samples_per_window=2, min_data_completeness=0.1))
    samples = [
        IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 9.81)),
        IMUSample(timestamp_sec=0.2, accel_xyz=(0.0, 0.0, 10.81)),
        IMUSample(timestamp_sec=0.4, accel_xyz=(0.0, 0.0, 9.81)),
    ]
    out = prep.process_samples(samples)
    assert out[0].jerk_features.available is False
    assert out[0].jerk_features.sample_count == 0
    assert out[0].jerk_features.skipped_gap_pairs == 2
    assert out[0].jerk_features.unavailable_reason == "ALL_INTERVALS_EXCEED_MAX_TIMESTAMP_GAP"


def test_input_validation_rejects_bad_types_and_config() -> None:
    prep = IMUPreprocessor(config=_cfg())
    with pytest.raises(MotionSchemaError):
        prep.process_samples(["not_a_sample"])  # type: ignore[list-item]
    with pytest.raises(MotionPreprocessingError):
        prep.process_samples("raw_string")  # type: ignore[arg-type]
    with pytest.raises(MotionPreprocessingError):
        IMUPreprocessor(stuck_tolerance=-1.0)
    with pytest.raises(MotionPreprocessingError):
        IMUPreprocessor(min_samples_for_stuck_check=1)


def test_reproducible_output() -> None:
    prep = IMUPreprocessor(config=_cfg())
    samples = _make_periodic_motion(count=40, dt=0.05, freq_hz=2.0, amp=3.0)
    run_a = [w.to_dict() for w in prep.process_samples(samples)]
    run_b = [w.to_dict() for w in prep.process_samples(samples)]
    assert run_a == run_b
