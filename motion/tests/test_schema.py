"""Deterministic unit tests for motion.schema (IMUSample & MotionWindow)."""

import math
from typing import List, Optional, Tuple

import pytest

from motion.config import MotionConfig
from motion.schema import (
    IMUSample,
    MotionSchemaError,
    MotionStatus,
    MotionWindow,
    SensorAvailability,
)


def _make_samples(
    count: int = 20,
    dt: float = 0.05,
    start_ts: float = 0.0,
    gyro: Optional[Tuple[float, float, float]] = (0.01, -0.02, 0.0),
    linear_accel: Optional[Tuple[float, float, float]] = (0.0, 0.0, 0.0),
    orientation: Optional[Tuple[float, float, float]] = (0.1, 0.2, 0.3),
    config: MotionConfig = MotionConfig(sample_rate_hz=20.0, window_duration_sec=1.0, hop_duration_sec=0.5),
) -> List[IMUSample]:
    return [
        IMUSample(
            timestamp_sec=start_ts + i * dt,
            accel_xyz=(0.0, 0.0, 9.81),
            gyro_xyz=gyro,
            linear_accel_xyz=linear_accel,
            orientation_rpy=orientation,
            accel_unit=config.accel_unit,
            gyro_unit=config.gyro_unit,
            linear_accel_unit=config.linear_accel_unit,
            orientation_unit=config.orientation_unit,
            source_id="synthetic_imu",
        )
        for i in range(count)
    ]


def test_valid_imu_sample_and_serialization() -> None:
    s = IMUSample(
        timestamp_sec=1.25,
        accel_xyz=(0.1, -0.2, 9.8),
        gyro_xyz=(0.01, 0.02, -0.01),
        linear_accel_xyz=(0.05, 0.0, 0.0),
        orientation_rpy=(0.0, 0.1, 0.2),
        source_id="unit_test",
    )
    assert s.gyro_status == SensorAvailability.AVAILABLE
    assert s.linear_accel_status == SensorAvailability.AVAILABLE
    assert s.orientation_status == SensorAvailability.AVAILABLE

    d = s.to_dict()
    assert d["timestamp_sec"] == 1.25
    assert d["accel_xyz"] == [0.1, -0.2, 9.8]
    assert d["gyro_status"] == "AVAILABLE"


def test_missing_optional_sensors_remain_none_and_unknown() -> None:
    s = IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 9.81))
    assert s.gyro_xyz is None
    assert s.linear_accel_xyz is None
    assert s.orientation_rpy is None
    assert s.gyro_status == SensorAvailability.UNKNOWN
    assert s.linear_accel_status == SensorAvailability.UNKNOWN
    assert s.orientation_status == SensorAvailability.UNKNOWN

    d = s.to_dict()
    assert d["gyro_xyz"] is None
    assert d["gyro_status"] == "UNKNOWN"
    assert d["linear_accel_xyz"] is None
    assert d["linear_accel_status"] == "UNKNOWN"
    assert d["orientation_rpy"] is None
    assert d["orientation_status"] == "UNKNOWN"


@pytest.mark.parametrize(
    "bad_ts",
    [-0.001, math.nan, math.inf, -math.inf, True, "1.0"],
)
def test_invalid_sample_timestamps_rejected(bad_ts) -> None:
    with pytest.raises(MotionSchemaError):
        IMUSample(timestamp_sec=bad_ts, accel_xyz=(0.0, 0.0, 9.81))


@pytest.mark.parametrize(
    "bad_vec",
    [
        (math.nan, 0.0, 0.0),
        (0.0, math.inf, 0.0),
        (0.0, 0.0, -math.inf),
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        "0,0,0",
        (True, 0.0, 0.0),
    ],
)
def test_invalid_accel_values_rejected(bad_vec) -> None:
    with pytest.raises(MotionSchemaError):
        IMUSample(timestamp_sec=0.0, accel_xyz=bad_vec)  # type: ignore[arg-type]


def test_invalid_optional_sensor_values_and_units_rejected() -> None:
    with pytest.raises(MotionSchemaError):
        IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 9.81), gyro_xyz=(math.nan, 0.0, 0.0))
    with pytest.raises(MotionSchemaError):
        IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 9.81), accel_unit="invalid")
    with pytest.raises(MotionSchemaError):
        IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 9.81), gyro_unit="deg/min")


def test_valid_motion_window_with_missing_gyro_still_marks_gyro_unknown() -> None:
    cfg = MotionConfig(sample_rate_hz=20.0, window_duration_sec=1.0, hop_duration_sec=0.5, max_timestamp_gap_sec=0.1)
    samples = _make_samples(count=20, dt=0.05, gyro=None, linear_accel=None, orientation=None, config=cfg)
    win = MotionWindow.from_samples(samples, window_id="w_001", config=cfg)

    assert win.status == MotionStatus.VALID
    assert win.sample_count == 20
    assert win.gap_count == 0
    assert win.data_completeness == pytest.approx(1.0)
    assert win.gyro_availability == 0.0
    assert win.gyro_status == SensorAvailability.UNKNOWN
    assert win.linear_accel_status == SensorAvailability.UNKNOWN
    assert win.orientation_status == SensorAvailability.UNKNOWN
    assert any("Gyroscope unavailable" in c for c in win.caveats)


def test_non_monotonic_timestamps_rejected() -> None:
    cfg = MotionConfig(sample_rate_hz=20.0, window_duration_sec=1.0, hop_duration_sec=0.5)
    # Duplicate timestamp
    dup_samples = [
        IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 9.81)),
        IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 9.81)),
    ]
    with pytest.raises(MotionSchemaError, match="Non-monotonic"):
        MotionWindow.from_samples(dup_samples, window_id="w_dup", config=cfg)

    # Decreasing timestamp
    rev_samples = [
        IMUSample(timestamp_sec=0.10, accel_xyz=(0.0, 0.0, 9.81)),
        IMUSample(timestamp_sec=0.05, accel_xyz=(0.0, 0.0, 9.81)),
    ]
    with pytest.raises(MotionSchemaError, match="Non-monotonic"):
        MotionWindow.from_samples(rev_samples, window_id="w_rev", config=cfg)


def test_timestamp_gap_marks_window_unknown_and_exposes_details() -> None:
    cfg = MotionConfig(sample_rate_hz=20.0, window_duration_sec=1.0, hop_duration_sec=0.5, max_timestamp_gap_sec=0.1)
    samples = _make_samples(count=20, dt=0.05, config=cfg)
    # Introduce a 0.25s gap between index 9 and index 10
    gapped: List[IMUSample] = []
    for i, s in enumerate(samples):
        ts = s.timestamp_sec + (0.20 if i >= 10 else 0.0)
        gapped.append(IMUSample(timestamp_sec=ts, accel_xyz=s.accel_xyz, source_id=s.source_id))

    win = MotionWindow.from_samples(gapped, window_id="w_gap", config=cfg)
    assert win.status == MotionStatus.UNKNOWN
    assert win.gap_count == 1
    assert win.gap_indices == (10,)
    assert win.max_gap_sec == pytest.approx(0.25, abs=1e-6)
    summary = win.to_summary_dict()
    assert summary["status"] == "UNKNOWN"
    assert summary["gap_count"] == 1
    assert summary["gap_indices"] == [10]


def test_empty_window_and_low_completeness_are_unknown() -> None:
    cfg = MotionConfig(
        sample_rate_hz=20.0,
        window_duration_sec=1.0,
        hop_duration_sec=0.5,
        min_samples_per_window=10,
        min_data_completeness=0.80,
    )
    empty = MotionWindow.from_samples([], window_id="w_empty", config=cfg)
    assert empty.status == MotionStatus.UNKNOWN
    assert empty.data_completeness == 0.0
    assert empty.sample_count == 0

    partial = MotionWindow.from_samples(_make_samples(count=12, dt=0.05, config=cfg), window_id="w_part", config=cfg)
    assert partial.status == MotionStatus.UNKNOWN
    assert partial.data_completeness == pytest.approx(0.60)


def test_sensor_fault_status_preserved_and_unit_mismatch_rejected() -> None:
    cfg = MotionConfig(sample_rate_hz=20.0, window_duration_sec=1.0, hop_duration_sec=0.5, accel_unit="m/s^2")
    samples = _make_samples(count=20, dt=0.05, config=cfg)
    fault_win = MotionWindow.from_samples(
        samples,
        window_id="w_fault",
        config=cfg,
        forced_status=MotionStatus.SENSOR_FAULT,
    )
    assert fault_win.status == MotionStatus.SENSOR_FAULT

    bad_unit_samples = [
        IMUSample(timestamp_sec=0.0, accel_xyz=(0.0, 0.0, 1.0), accel_unit="g"),
    ]
    with pytest.raises(MotionSchemaError, match="accel_unit"):
        MotionWindow.from_samples(bad_unit_samples, window_id="w_unit", config=cfg)
