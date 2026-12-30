"""Comprehensive synthetic unit tests for motion.imu_adapter."""

import math
from typing import List

import pytest

from motion.imu_adapter import (
    DEG_TO_RAD,
    IMUAdapter,
    IMUAdapterConfig,
    IMUAdapterError,
    STANDARD_GRAVITY_M_S2,
)
from motion.schema import MotionStatus, SensorAvailability


def _raw(ts: float, accel=(0.0, 0.0, 9.81), **kwargs):
    d = {"timestamp": ts, "accel_xyz": accel}
    d.update(kwargs)
    return d


def test_accel_g_to_si_and_gyro_deg_to_rad_conversion() -> None:
    adapter = IMUAdapter(
        IMUAdapterConfig(
            accel_unit="g",
            gyro_unit="deg/s",
            linear_accel_unit="g",
            orientation_unit="deg",
            reorder_tolerance_sec=0.0,
        )
    )
    out = adapter.ingest(
        _raw(
            10.0,
            accel=(0.0, 0.0, 1.0),
            gyro_xyz=(180.0, -90.0, 0.0),
            linear_accel_xyz=(0.5, 0.0, 0.0),
            orientation_rpy=(45.0, 90.0, 180.0),
        )
    )
    assert len(out) == 1
    s = out[0]
    assert s.timestamp_sec == 0.0  # anchored at 10.0
    assert s.accel_unit == "m/s^2"
    assert s.accel_xyz[2] == pytest.approx(STANDARD_GRAVITY_M_S2)
    assert s.gyro_unit == "rad/s"
    assert s.gyro_xyz is not None
    assert s.gyro_xyz[0] == pytest.approx(math.pi)
    assert s.gyro_xyz[1] == pytest.approx(-math.pi / 2.0)
    assert s.linear_accel_xyz is not None
    assert s.linear_accel_xyz[0] == pytest.approx(0.5 * STANDARD_GRAVITY_M_S2)
    assert s.orientation_rpy is not None
    assert s.orientation_rpy[0] == pytest.approx(45.0 * DEG_TO_RAD)


def test_si_input_and_missing_optional_channels_remain_none() -> None:
    adapter = IMUAdapter(IMUAdapterConfig(reorder_tolerance_sec=0.0))
    out = adapter.ingest(_raw(5.0, accel=(0.1, 0.2, 9.8)))
    assert len(out) == 1
    s = out[0]
    assert s.gyro_xyz is None and s.gyro_status == SensorAvailability.UNKNOWN
    assert s.linear_accel_xyz is None and s.linear_accel_status == SensorAvailability.UNKNOWN
    assert s.orientation_rpy is None and s.orientation_status == SensorAvailability.UNKNOWN


def test_invalid_inputs_rejected_and_counted() -> None:
    adapter = IMUAdapter(IMUAdapterConfig(reorder_tolerance_sec=0.0))
    bad_inputs = [
        "not_a_dict",
        {"accel_xyz": (0.0, 0.0, 9.81)},  # missing timestamp
        _raw(-0.1),  # negative timestamp
        _raw(0.0, accel=(math.nan, 0.0, 9.81)),
        _raw(0.0, accel=(0.0, math.inf, 9.81)),
        _raw(0.0, accel=(0.0, 0.0)),  # wrong XYZ len
        _raw(0.0, accel="0,0,9.81"),  # wrong type
        _raw(True),  # bool timestamp
        _raw(0.0, accel_unit="mph/s"),  # unsupported unit
        _raw(0.0, gyro_xyz=(0.0, 0.0), gyro_unit="rad/s"),
    ]
    for item in bad_inputs:
        assert adapter.ingest(item) == ()  # type: ignore[arg-type]

    stats = adapter.get_stats()
    assert stats.received_samples == len(bad_inputs)
    assert stats.rejected_samples == len(bad_inputs)
    assert stats.emitted_samples == 0


def test_nanosecond_anchoring_reorder_duplicates_and_late_packets() -> None:
    adapter = IMUAdapter(
        IMUAdapterConfig(
            timestamp_unit="ns",
            reorder_tolerance_sec=0.20,
            max_reorder_buffer_size=64,
        )
    )
    t0 = 1_000_000_000_000
    emitted: List = []
    # Send slightly out of order
    emitted.extend(adapter.ingest(_raw(t0 + 0)))
    emitted.extend(adapter.ingest(_raw(t0 + 100_000_000)))
    emitted.extend(adapter.ingest(_raw(t0 + 50_000_000)))  # out of order, within 200ms
    emitted.extend(adapter.ingest(_raw(t0 + 50_000_000)))  # duplicate
    emitted.extend(adapter.ingest(_raw(t0 + 300_000_000)))  # pushes 0.0, 0.05, 0.10 out
    # Late packet older than already emitted 0.10s
    assert adapter.ingest(_raw(t0 + 20_000_000)) == ()
    emitted.extend(adapter.flush())

    ts_list = [s.timestamp_sec for s in emitted]
    assert ts_list == pytest.approx([0.0, 0.05, 0.10, 0.30])
    assert all(ts_list[i] > ts_list[i - 1] for i in range(1, len(ts_list)))

    stats = adapter.get_stats()
    assert stats.duplicate_samples == 1
    assert stats.late_samples == 1
    assert stats.emitted_samples == 4


def test_reorder_buffer_capacity_bounded() -> None:
    adapter = IMUAdapter(
        IMUAdapterConfig(reorder_tolerance_sec=10.0, max_reorder_buffer_size=3)
    )
    emitted = []
    for i in range(6):
        emitted.extend(adapter.ingest(_raw(i * 0.02)))
        assert adapter.get_stats().buffered_samples <= 3
    emitted.extend(adapter.flush())
    assert len(emitted) == 6
    assert all(emitted[i].timestamp_sec > emitted[i - 1].timestamp_sec for i in range(1, 6))


def test_dropout_detection_and_recovery_without_fabricating_zeros() -> None:
    adapter = IMUAdapter(IMUAdapterConfig(reorder_tolerance_sec=0.0, dropout_timeout_sec=1.0))
    assert adapter.check_dropout(5.0) is None  # no data yet

    adapter.ingest(_raw(10.0))
    assert adapter.check_dropout(10.5) is None
    fault_win = adapter.check_dropout(11.2, window_id="drop_1")
    assert fault_win is not None
    assert fault_win.status == MotionStatus.SENSOR_FAULT
    assert fault_win.sample_count == 0
    assert adapter.get_stats().dropout_events == 1

    # Recovery after temporary dropout
    recovered = adapter.ingest(_raw(12.0))
    assert len(recovered) == 1
    assert recovered[0].timestamp_sec == pytest.approx(2.0)


def test_invalid_adapter_config_rejected() -> None:
    with pytest.raises(IMUAdapterError):
        IMUAdapterConfig(accel_unit="bad")
    with pytest.raises(IMUAdapterError):
        IMUAdapterConfig(gyro_unit="bad")
    with pytest.raises(IMUAdapterError):
        IMUAdapterConfig(timestamp_unit="hours")
    with pytest.raises(IMUAdapterError):
        IMUAdapterConfig(reorder_tolerance_sec=-0.1)
    with pytest.raises(IMUAdapterError):
        IMUAdapterConfig(max_reorder_buffer_size=0)
    with pytest.raises(IMUAdapterError):
        IMUAdapterConfig(dropout_timeout_sec=0.0)
