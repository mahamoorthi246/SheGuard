"""Deterministic unit tests for motion.config.MotionConfig."""

import math
import pytest

from motion.config import MotionConfig, MotionConfigError


def test_default_motion_config_properties() -> None:
    cfg = MotionConfig()
    assert cfg.sample_rate_hz == 50.0
    assert cfg.window_duration_sec == 2.0
    assert cfg.hop_duration_sec == 1.0
    assert cfg.max_timestamp_gap_sec == 0.1
    assert cfg.expected_dt_sec == pytest.approx(0.02)
    assert cfg.expected_samples_per_window == 100
    assert cfg.hop_samples == 50


def test_motion_config_is_frozen() -> None:
    cfg = MotionConfig()
    with pytest.raises(AttributeError):
        cfg.sample_rate_hz = 100.0  # type: ignore[misc]


@pytest.mark.parametrize("bad_sr", [0, -10.0, float("nan"), float("inf"), True, "50"])
def test_invalid_sample_rate_rejected(bad_sr) -> None:
    with pytest.raises(MotionConfigError):
        MotionConfig(sample_rate_hz=bad_sr)


@pytest.mark.parametrize("bad_win", [0.0, -1.0, math.nan, math.inf, False])
def test_invalid_window_duration_rejected(bad_win) -> None:
    with pytest.raises(MotionConfigError):
        MotionConfig(window_duration_sec=bad_win)


@pytest.mark.parametrize("bad_hop", [0.0, -0.5, 2.5, math.nan, math.inf])
def test_invalid_hop_duration_rejected(bad_hop) -> None:
    with pytest.raises(MotionConfigError):
        MotionConfig(window_duration_sec=2.0, hop_duration_sec=bad_hop)


@pytest.mark.parametrize("bad_gap", [0.0, -0.01, math.nan, math.inf])
def test_invalid_max_timestamp_gap_rejected(bad_gap) -> None:
    with pytest.raises(MotionConfigError):
        MotionConfig(max_timestamp_gap_sec=bad_gap)


@pytest.mark.parametrize("bad_min_samples", [0, -5, 1.5, True])
def test_invalid_min_samples_rejected(bad_min_samples) -> None:
    with pytest.raises(MotionConfigError):
        MotionConfig(min_samples_per_window=bad_min_samples)


@pytest.mark.parametrize("bad_comp", [0.0, -0.2, 1.01, math.nan, math.inf])
def test_invalid_min_data_completeness_rejected(bad_comp) -> None:
    with pytest.raises(MotionConfigError):
        MotionConfig(min_data_completeness=bad_comp)


def test_invalid_units_rejected() -> None:
    with pytest.raises(MotionConfigError):
        MotionConfig(accel_unit="mph/s")
    with pytest.raises(MotionConfigError):
        MotionConfig(gyro_unit="rpm")
    with pytest.raises(MotionConfigError):
        MotionConfig(linear_accel_unit="unknown")
    with pytest.raises(MotionConfigError):
        MotionConfig(orientation_unit="turns")


def test_valid_alternate_units_accepted() -> None:
    cfg = MotionConfig(
        sample_rate_hz=25,
        accel_unit="g",
        gyro_unit="deg/s",
        linear_accel_unit="g",
        orientation_unit="deg",
    )
    assert cfg.sample_rate_hz == 25.0
    assert cfg.expected_samples_per_window == 50
