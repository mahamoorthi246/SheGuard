"""Strict data schema and validation for the SheGuard AI Motion Module.

Design principles:
- Reject NaN, infinity, invalid units, negative/non-finite timestamps, and
  non-monotonic sample timestamps.
- Missing optional sensors (gyroscope, linear acceleration, orientation) are
  explicitly represented as ``None`` / ``SensorAvailability.UNKNOWN`` — NEVER
  silently filled with zeros.
- Empty, incomplete, or gapped windows are explicitly labeled ``UNKNOWN`` with
  ``data_completeness`` and human-readable caveats.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

from motion.config import (
    MotionConfig,
    VALID_ACCEL_UNITS,
    VALID_GYRO_UNITS,
    VALID_LINEAR_ACCEL_UNITS,
    VALID_ORIENTATION_UNITS,
)


class MotionSchemaError(ValueError):
    """Raised when an IMU sample or motion window fails schema validation."""


class MotionStatus(str, Enum):
    """Explicit validity status for motion observations and windows."""

    VALID = "VALID"
    UNKNOWN = "UNKNOWN"
    SENSOR_FAULT = "SENSOR_FAULT"


class SensorAvailability(str, Enum):
    """Explicit availability state for optional IMU sensor channels."""

    AVAILABLE = "AVAILABLE"
    UNKNOWN = "UNKNOWN"


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MotionSchemaError(f"{name} must be a real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise MotionSchemaError(f"{name} must be finite (no NaN/Inf), got {value!r}.")
    return fval


def _validate_vec3(value: Any, name: str) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise MotionSchemaError(f"{name} must be a 3-element tuple or list, got {type(value).__name__}.")
    if len(value) != 3:
        raise MotionSchemaError(f"{name} must have length 3, got length {len(value)}.")
    return (
        _validate_finite_float(value[0], f"{name}[0]"),
        _validate_finite_float(value[1], f"{name}[1]"),
        _validate_finite_float(value[2], f"{name}[2]"),
    )


def _validate_unit(unit: Any, allowed: Tuple[str, ...], name: str) -> str:
    if not isinstance(unit, str) or unit not in allowed:
        raise MotionSchemaError(f"{name} must be one of {allowed}, got {unit!r}.")
    return unit


@dataclass(frozen=True)
class IMUSample:
    """Single validated IMU reading.

    ``accel_xyz`` is required. Optional channels (``gyro_xyz``,
    ``linear_accel_xyz``, ``orientation_rpy``) remain ``None`` when unavailable
    and are never silently coerced to zero.
    """

    timestamp_sec: float
    accel_xyz: Tuple[float, float, float]
    gyro_xyz: Optional[Tuple[float, float, float]] = None
    linear_accel_xyz: Optional[Tuple[float, float, float]] = None
    orientation_rpy: Optional[Tuple[float, float, float]] = None
    accel_unit: str = "m/s^2"
    gyro_unit: str = "rad/s"
    linear_accel_unit: str = "m/s^2"
    orientation_unit: str = "rad"
    source_id: str = "unknown"

    def __post_init__(self) -> None:
        ts = _validate_finite_float(self.timestamp_sec, "timestamp_sec")
        if ts < 0.0:
            raise MotionSchemaError(f"timestamp_sec must be >= 0.0, got {ts!r}.")

        accel = _validate_vec3(self.accel_xyz, "accel_xyz")
        gyro = _validate_vec3(self.gyro_xyz, "gyro_xyz") if self.gyro_xyz is not None else None
        lin_acc = (
            _validate_vec3(self.linear_accel_xyz, "linear_accel_xyz")
            if self.linear_accel_xyz is not None
            else None
        )
        orient = (
            _validate_vec3(self.orientation_rpy, "orientation_rpy")
            if self.orientation_rpy is not None
            else None
        )

        _validate_unit(self.accel_unit, VALID_ACCEL_UNITS, "accel_unit")
        _validate_unit(self.gyro_unit, VALID_GYRO_UNITS, "gyro_unit")
        _validate_unit(self.linear_accel_unit, VALID_LINEAR_ACCEL_UNITS, "linear_accel_unit")
        _validate_unit(self.orientation_unit, VALID_ORIENTATION_UNITS, "orientation_unit")

        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise MotionSchemaError("source_id must be a non-empty string.")

        object.__setattr__(self, "timestamp_sec", ts)
        object.__setattr__(self, "accel_xyz", accel)
        object.__setattr__(self, "gyro_xyz", gyro)
        object.__setattr__(self, "linear_accel_xyz", lin_acc)
        object.__setattr__(self, "orientation_rpy", orient)

    @property
    def gyro_status(self) -> SensorAvailability:
        return SensorAvailability.AVAILABLE if self.gyro_xyz is not None else SensorAvailability.UNKNOWN

    @property
    def linear_accel_status(self) -> SensorAvailability:
        return (
            SensorAvailability.AVAILABLE
            if self.linear_accel_xyz is not None
            else SensorAvailability.UNKNOWN
        )

    @property
    def orientation_status(self) -> SensorAvailability:
        return (
            SensorAvailability.AVAILABLE
            if self.orientation_rpy is not None
            else SensorAvailability.UNKNOWN
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize sample while preserving ``None`` / ``UNKNOWN`` for missing channels."""
        return {
            "timestamp_sec": self.timestamp_sec,
            "accel_xyz": list(self.accel_xyz),
            "accel_unit": self.accel_unit,
            "gyro_xyz": list(self.gyro_xyz) if self.gyro_xyz is not None else None,
            "gyro_status": self.gyro_status.value,
            "gyro_unit": self.gyro_unit,
            "linear_accel_xyz": (
                list(self.linear_accel_xyz) if self.linear_accel_xyz is not None else None
            ),
            "linear_accel_status": self.linear_accel_status.value,
            "linear_accel_unit": self.linear_accel_unit,
            "orientation_rpy": (
                list(self.orientation_rpy) if self.orientation_rpy is not None else None
            ),
            "orientation_status": self.orientation_status.value,
            "orientation_unit": self.orientation_unit,
            "source_id": self.source_id,
        }


@dataclass(frozen=True)
class MotionWindow:
    """Validated, immutable collection of monotonically ordered IMU samples."""

    window_id: str
    samples: Tuple[IMUSample, ...]
    config: MotionConfig = field(default_factory=MotionConfig)
    forced_status: Optional[MotionStatus] = None

    status: MotionStatus = field(init=False)
    start_timestamp_sec: Optional[float] = field(init=False)
    end_timestamp_sec: Optional[float] = field(init=False)
    duration_sec: float = field(init=False)
    sample_count: int = field(init=False)
    gap_count: int = field(init=False)
    gap_indices: Tuple[int, ...] = field(init=False)
    max_gap_sec: float = field(init=False)
    data_completeness: float = field(init=False)
    gyro_availability: float = field(init=False)
    linear_accel_availability: float = field(init=False)
    orientation_availability: float = field(init=False)
    gyro_status: SensorAvailability = field(init=False)
    linear_accel_status: SensorAvailability = field(init=False)
    orientation_status: SensorAvailability = field(init=False)
    caveats: Tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or not self.window_id.strip():
            raise MotionSchemaError("window_id must be a non-empty string.")
        if not isinstance(self.config, MotionConfig):
            raise MotionSchemaError(
                f"config must be a MotionConfig instance, got {type(self.config).__name__}."
            )
        if not isinstance(self.samples, tuple):
            raise MotionSchemaError("samples must be a tuple of IMUSample objects.")
        if self.forced_status is not None and not isinstance(self.forced_status, MotionStatus):
            raise MotionSchemaError(
                f"forced_status must be a MotionStatus or None, got {self.forced_status!r}."
            )

        caveats: List[str] = []
        n = len(self.samples)

        if n == 0:
            caveats.append("Window contains zero IMU samples; status is UNKNOWN.")
            status = self.forced_status if self.forced_status is not None else MotionStatus.UNKNOWN
            object.__setattr__(self, "status", status)
            object.__setattr__(self, "start_timestamp_sec", None)
            object.__setattr__(self, "end_timestamp_sec", None)
            object.__setattr__(self, "duration_sec", 0.0)
            object.__setattr__(self, "sample_count", 0)
            object.__setattr__(self, "gap_count", 0)
            object.__setattr__(self, "gap_indices", ())
            object.__setattr__(self, "max_gap_sec", 0.0)
            object.__setattr__(self, "data_completeness", 0.0)
            object.__setattr__(self, "gyro_availability", 0.0)
            object.__setattr__(self, "linear_accel_availability", 0.0)
            object.__setattr__(self, "orientation_availability", 0.0)
            object.__setattr__(self, "gyro_status", SensorAvailability.UNKNOWN)
            object.__setattr__(self, "linear_accel_status", SensorAvailability.UNKNOWN)
            object.__setattr__(self, "orientation_status", SensorAvailability.UNKNOWN)
            object.__setattr__(self, "caveats", tuple(caveats))
            return

        # Validate element types, unit consistency, and strict timestamp monotonicity
        gap_indices: List[int] = []
        max_gap = 0.0
        prev_ts: Optional[float] = None
        for idx, sample in enumerate(self.samples):
            if not isinstance(sample, IMUSample):
                raise MotionSchemaError(
                    f"samples[{idx}] must be an IMUSample, got {type(sample).__name__}."
                )
            if sample.accel_unit != self.config.accel_unit:
                raise MotionSchemaError(
                    f"samples[{idx}].accel_unit={sample.accel_unit!r} does not match "
                    f"config.accel_unit={self.config.accel_unit!r}."
                )
            if sample.gyro_unit != self.config.gyro_unit:
                raise MotionSchemaError(
                    f"samples[{idx}].gyro_unit={sample.gyro_unit!r} does not match "
                    f"config.gyro_unit={self.config.gyro_unit!r}."
                )
            if sample.linear_accel_unit != self.config.linear_accel_unit:
                raise MotionSchemaError(
                    f"samples[{idx}].linear_accel_unit={sample.linear_accel_unit!r} does not match "
                    f"config.linear_accel_unit={self.config.linear_accel_unit!r}."
                )
            if sample.orientation_unit != self.config.orientation_unit:
                raise MotionSchemaError(
                    f"samples[{idx}].orientation_unit={sample.orientation_unit!r} does not match "
                    f"config.orientation_unit={self.config.orientation_unit!r}."
                )
            if prev_ts is not None:
                dt = sample.timestamp_sec - prev_ts
                if dt <= 0.0:
                    raise MotionSchemaError(
                        f"Non-monotonic timestamps at index {idx}: "
                        f"prev={prev_ts!r}, current={sample.timestamp_sec!r}."
                    )
                if dt > max_gap:
                    max_gap = dt
                if dt > self.config.max_timestamp_gap_sec:
                    gap_indices.append(idx)
            prev_ts = sample.timestamp_sec

        start_ts = self.samples[0].timestamp_sec
        end_ts = self.samples[-1].timestamp_sec
        duration = end_ts - start_ts

        expected_n = self.config.expected_samples_per_window
        completeness = min(1.0, float(n) / float(expected_n)) if expected_n > 0 else 0.0

        gyro_avail = sum(1 for s in self.samples if s.gyro_xyz is not None) / float(n)
        lin_avail = sum(1 for s in self.samples if s.linear_accel_xyz is not None) / float(n)
        orient_avail = sum(1 for s in self.samples if s.orientation_rpy is not None) / float(n)

        gyro_status = SensorAvailability.AVAILABLE if gyro_avail == 1.0 else SensorAvailability.UNKNOWN
        lin_status = SensorAvailability.AVAILABLE if lin_avail == 1.0 else SensorAvailability.UNKNOWN
        orient_status = (
            SensorAvailability.AVAILABLE if orient_avail == 1.0 else SensorAvailability.UNKNOWN
        )

        if gyro_avail < 1.0:
            caveats.append(f"Gyroscope unavailable for {(1.0 - gyro_avail):.0%} of samples (UNKNOWN).")
        if lin_avail < 1.0:
            caveats.append(
                f"Linear acceleration unavailable for {(1.0 - lin_avail):.0%} of samples (UNKNOWN)."
            )
        if orient_avail < 1.0:
            caveats.append(
                f"Orientation unavailable for {(1.0 - orient_avail):.0%} of samples (UNKNOWN)."
            )

        if gap_indices:
            caveats.append(
                f"Detected {len(gap_indices)} timestamp gap(s) exceeding "
                f"{self.config.max_timestamp_gap_sec}s (max_gap={max_gap:.4f}s)."
            )
        if n < self.config.min_samples_per_window:
            caveats.append(
                f"Insufficient samples ({n} < {self.config.min_samples_per_window})."
            )
        if completeness < self.config.min_data_completeness:
            caveats.append(
                f"Data completeness below threshold "
                f"({completeness:.2%} < {self.config.min_data_completeness:.0%})."
            )

        if self.forced_status is not None:
            status = self.forced_status
        elif gap_indices or n < self.config.min_samples_per_window or completeness < self.config.min_data_completeness:
            status = MotionStatus.UNKNOWN
        else:
            status = MotionStatus.VALID

        object.__setattr__(self, "status", status)
        object.__setattr__(self, "start_timestamp_sec", start_ts)
        object.__setattr__(self, "end_timestamp_sec", end_ts)
        object.__setattr__(self, "duration_sec", duration)
        object.__setattr__(self, "sample_count", n)
        object.__setattr__(self, "gap_count", len(gap_indices))
        object.__setattr__(self, "gap_indices", tuple(gap_indices))
        object.__setattr__(self, "max_gap_sec", max_gap)
        object.__setattr__(self, "data_completeness", completeness)
        object.__setattr__(self, "gyro_availability", gyro_avail)
        object.__setattr__(self, "linear_accel_availability", lin_avail)
        object.__setattr__(self, "orientation_availability", orient_avail)
        object.__setattr__(self, "gyro_status", gyro_status)
        object.__setattr__(self, "linear_accel_status", lin_status)
        object.__setattr__(self, "orientation_status", orient_status)
        object.__setattr__(self, "caveats", tuple(caveats))

    @classmethod
    def from_samples(
        cls,
        samples: Iterable[IMUSample],
        window_id: str,
        config: MotionConfig = MotionConfig(),
        forced_status: Optional[MotionStatus] = None,
    ) -> "MotionWindow":
        """Build an immutable MotionWindow from any iterable of IMUSample objects."""
        return cls(
            window_id=window_id,
            samples=tuple(samples),
            config=config,
            forced_status=forced_status,
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serialize window metadata and completeness without duplicating raw arrays."""
        return {
            "window_id": self.window_id,
            "status": self.status.value,
            "sample_count": self.sample_count,
            "start_timestamp_sec": self.start_timestamp_sec,
            "end_timestamp_sec": self.end_timestamp_sec,
            "duration_sec": self.duration_sec,
            "gap_count": self.gap_count,
            "gap_indices": list(self.gap_indices),
            "max_gap_sec": self.max_gap_sec,
            "data_completeness": round(self.data_completeness, 4),
            "gyro_availability": round(self.gyro_availability, 4),
            "gyro_status": self.gyro_status.value,
            "linear_accel_availability": round(self.linear_accel_availability, 4),
            "linear_accel_status": self.linear_accel_status.value,
            "orientation_availability": round(self.orientation_availability, 4),
            "orientation_status": self.orientation_status.value,
            "caveats": list(self.caveats),
        }
