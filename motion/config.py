"""Frozen configuration dataclasses for the SheGuard AI Motion Module.

All tunable sampling, windowing, completeness, and unit parameters live here
so downstream preprocessing and detection stay decoupled from configuration.
"""

from dataclasses import dataclass
import math
from typing import Tuple


VALID_ACCEL_UNITS: Tuple[str, ...] = ("m/s^2", "g")
VALID_GYRO_UNITS: Tuple[str, ...] = ("rad/s", "deg/s")
VALID_LINEAR_ACCEL_UNITS: Tuple[str, ...] = ("m/s^2", "g")
VALID_ORIENTATION_UNITS: Tuple[str, ...] = ("rad", "deg")


class MotionConfigError(ValueError):
    """Raised when MotionConfig parameters are invalid or inconsistent."""


def _require_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MotionConfigError(f"{name} must be a real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise MotionConfigError(f"{name} must be finite and > 0, got {value!r}.")
    return fval


def _require_unit(unit: str, allowed: Tuple[str, ...], name: str) -> str:
    if not isinstance(unit, str) or unit not in allowed:
        raise MotionConfigError(f"{name} must be one of {allowed}, got {unit!r}.")
    return unit


@dataclass(frozen=True)
class MotionConfig:
    """Validated, immutable configuration for IMU windowing and validation."""

    sample_rate_hz: float = 50.0
    window_duration_sec: float = 2.0
    hop_duration_sec: float = 1.0
    max_timestamp_gap_sec: float = 0.1
    min_samples_per_window: int = 10
    min_data_completeness: float = 0.80
    accel_unit: str = "m/s^2"
    gyro_unit: str = "rad/s"
    linear_accel_unit: str = "m/s^2"
    orientation_unit: str = "rad"

    def __post_init__(self) -> None:
        sr = _require_positive_finite(self.sample_rate_hz, "sample_rate_hz")
        win_sec = _require_positive_finite(self.window_duration_sec, "window_duration_sec")
        hop_sec = _require_positive_finite(self.hop_duration_sec, "hop_duration_sec")
        max_gap = _require_positive_finite(self.max_timestamp_gap_sec, "max_timestamp_gap_sec")

        if hop_sec > win_sec:
            raise MotionConfigError(
                f"hop_duration_sec ({hop_sec}) must be <= window_duration_sec ({win_sec})."
            )

        if (
            isinstance(self.min_samples_per_window, bool)
            or not isinstance(self.min_samples_per_window, int)
            or self.min_samples_per_window < 1
        ):
            raise MotionConfigError(
                f"min_samples_per_window must be an integer >= 1, got {self.min_samples_per_window!r}."
            )

        comp = _require_positive_finite(self.min_data_completeness, "min_data_completeness")
        if comp > 1.0:
            raise MotionConfigError(
                f"min_data_completeness must be in (0.0, 1.0], got {self.min_data_completeness!r}."
            )

        _require_unit(self.accel_unit, VALID_ACCEL_UNITS, "accel_unit")
        _require_unit(self.gyro_unit, VALID_GYRO_UNITS, "gyro_unit")
        _require_unit(self.linear_accel_unit, VALID_LINEAR_ACCEL_UNITS, "linear_accel_unit")
        _require_unit(self.orientation_unit, VALID_ORIENTATION_UNITS, "orientation_unit")

        # Normalize integer-like float inputs consistently while remaining frozen
        object.__setattr__(self, "sample_rate_hz", sr)
        object.__setattr__(self, "window_duration_sec", win_sec)
        object.__setattr__(self, "hop_duration_sec", hop_sec)
        object.__setattr__(self, "max_timestamp_gap_sec", max_gap)
        object.__setattr__(self, "min_data_completeness", comp)

    @property
    def expected_dt_sec(self) -> float:
        """Nominal inter-sample period in seconds."""
        return 1.0 / self.sample_rate_hz

    @property
    def expected_samples_per_window(self) -> int:
        """Nominal sample count expected in one full window."""
        return max(1, int(round(self.window_duration_sec * self.sample_rate_hz)))

    @property
    def hop_samples(self) -> int:
        """Nominal sample count between consecutive windows."""
        return max(1, int(round(self.hop_duration_sec * self.sample_rate_hz)))
