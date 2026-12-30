"""Pure-Python smartphone IMU adapter for the SheGuard AI Motion Module.

Converts raw smartphone sensor dictionaries into validated SI-unit ``IMUSample``
objects compatible with the existing ``MotionPipeline`` (Tasks 2–6 untouched).

Design guarantees:
- Explicit unit normalization (g -> m/s^2, deg/s -> rad/s, deg -> rad, ns/ms -> s).
- Never silently assumes unknown units or uses PC arrival time for timestamps.
- Bounded reorder buffer with configurable tolerance for out-of-order packets.
- Drops duplicate and too-late samples safely without crashing monotonicity checks.
- Missing optional channels (gyro, linear accel, orientation) remain ``None``.
- Clock-injectable dropout detection returns ``MotionWindow(SENSOR_FAULT)`` with
  zero fabricated samples.
- No network access, physical sensor access, microphone access, or alerts.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from motion.config import MotionConfig
from motion.schema import IMUSample, MotionStatus, MotionWindow


STANDARD_GRAVITY_M_S2: float = 9.80665
DEG_TO_RAD: float = math.pi / 180.0

VALID_TIMESTAMP_UNITS: Tuple[str, ...] = ("s", "ms", "ns")
VALID_INPUT_ACCEL_UNITS: Tuple[str, ...] = ("m/s^2", "g")
VALID_INPUT_GYRO_UNITS: Tuple[str, ...] = ("rad/s", "deg/s")
VALID_INPUT_ORIENTATION_UNITS: Tuple[str, ...] = ("rad", "deg")


class IMUAdapterError(ValueError):
    """Raised when adapter configuration is invalid."""


@dataclass(frozen=True)
class IMUAdapterConfig:
    """Explicit configuration for unit conversion, ordering, and dropout checks."""

    accel_unit: str = "m/s^2"
    gyro_unit: str = "rad/s"
    linear_accel_unit: str = "m/s^2"
    orientation_unit: str = "rad"
    timestamp_unit: str = "s"
    reorder_tolerance_sec: float = 0.20
    max_reorder_buffer_size: int = 64
    dropout_timeout_sec: float = 1.0
    default_source_id: str = "smartphone_imu"

    def __post_init__(self) -> None:
        if self.accel_unit not in VALID_INPUT_ACCEL_UNITS:
            raise IMUAdapterError(
                f"Unsupported accel_unit {self.accel_unit!r}; allowed: {VALID_INPUT_ACCEL_UNITS}."
            )
        if self.gyro_unit not in VALID_INPUT_GYRO_UNITS:
            raise IMUAdapterError(
                f"Unsupported gyro_unit {self.gyro_unit!r}; allowed: {VALID_INPUT_GYRO_UNITS}."
            )
        if self.linear_accel_unit not in VALID_INPUT_ACCEL_UNITS:
            raise IMUAdapterError(
                f"Unsupported linear_accel_unit {self.linear_accel_unit!r}; "
                f"allowed: {VALID_INPUT_ACCEL_UNITS}."
            )
        if self.orientation_unit not in VALID_INPUT_ORIENTATION_UNITS:
            raise IMUAdapterError(
                f"Unsupported orientation_unit {self.orientation_unit!r}; "
                f"allowed: {VALID_INPUT_ORIENTATION_UNITS}."
            )
        if self.timestamp_unit not in VALID_TIMESTAMP_UNITS:
            raise IMUAdapterError(
                f"Unsupported timestamp_unit {self.timestamp_unit!r}; "
                f"allowed: {VALID_TIMESTAMP_UNITS}."
            )
        if (
            isinstance(self.reorder_tolerance_sec, bool)
            or not isinstance(self.reorder_tolerance_sec, (int, float))
            or not math.isfinite(float(self.reorder_tolerance_sec))
            or float(self.reorder_tolerance_sec) < 0.0
        ):
            raise IMUAdapterError(
                f"reorder_tolerance_sec must be finite and >= 0, got {self.reorder_tolerance_sec!r}."
            )
        if (
            isinstance(self.max_reorder_buffer_size, bool)
            or not isinstance(self.max_reorder_buffer_size, int)
            or self.max_reorder_buffer_size < 1
        ):
            raise IMUAdapterError(
                "max_reorder_buffer_size must be an integer >= 1, "
                f"got {self.max_reorder_buffer_size!r}."
            )
        if (
            isinstance(self.dropout_timeout_sec, bool)
            or not isinstance(self.dropout_timeout_sec, (int, float))
            or not math.isfinite(float(self.dropout_timeout_sec))
            or float(self.dropout_timeout_sec) <= 0.0
        ):
            raise IMUAdapterError(
                f"dropout_timeout_sec must be finite and > 0, got {self.dropout_timeout_sec!r}."
            )
        if not isinstance(self.default_source_id, str) or not self.default_source_id.strip():
            raise IMUAdapterError("default_source_id must be a non-empty string.")


@dataclass(frozen=True)
class AdapterStats:
    """Diagnostic counters exposed by ``IMUAdapter``."""

    received_samples: int
    emitted_samples: int
    rejected_samples: int
    duplicate_samples: int
    late_samples: int
    dropout_events: int
    buffered_samples: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "received_samples": self.received_samples,
            "emitted_samples": self.emitted_samples,
            "rejected_samples": self.rejected_samples,
            "duplicate_samples": self.duplicate_samples,
            "late_samples": self.late_samples,
            "dropout_events": self.dropout_events,
            "buffered_samples": self.buffered_samples,
        }


def _to_finite_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite number, got {value!r}.")
    return fval


def _to_vec3(value: Any) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValueError(f"Expected 3-element tuple/list, got {type(value).__name__}.")
    if len(value) != 3:
        raise ValueError(f"Expected vector of length 3, got {len(value)}.")
    return (
        _to_finite_float(value[0]),
        _to_finite_float(value[1]),
        _to_finite_float(value[2]),
    )


def _convert_timestamp_to_sec(raw_ts: float, unit: str) -> float:
    if unit == "s":
        return raw_ts
    if unit == "ms":
        return raw_ts / 1_000.0
    if unit == "ns":
        return raw_ts / 1_000_000_000.0
    raise ValueError(f"Unsupported timestamp_unit {unit!r}.")


def _convert_accel_to_si(vec: Tuple[float, float, float], unit: str) -> Tuple[float, float, float]:
    if unit == "m/s^2":
        return vec
    if unit == "g":
        return (
            vec[0] * STANDARD_GRAVITY_M_S2,
            vec[1] * STANDARD_GRAVITY_M_S2,
            vec[2] * STANDARD_GRAVITY_M_S2,
        )
    raise ValueError(f"Unsupported accel unit {unit!r}.")


def _convert_gyro_to_si(vec: Tuple[float, float, float], unit: str) -> Tuple[float, float, float]:
    if unit == "rad/s":
        return vec
    if unit == "deg/s":
        return (vec[0] * DEG_TO_RAD, vec[1] * DEG_TO_RAD, vec[2] * DEG_TO_RAD)
    raise ValueError(f"Unsupported gyro unit {unit!r}.")


def _convert_orientation_to_si(
    vec: Tuple[float, float, float], unit: str
) -> Tuple[float, float, float]:
    if unit == "rad":
        return vec
    if unit == "deg":
        return (vec[0] * DEG_TO_RAD, vec[1] * DEG_TO_RAD, vec[2] * DEG_TO_RAD)
    raise ValueError(f"Unsupported orientation unit {unit!r}.")


class IMUAdapter:
    """Thin, stateful pure-Python adapter producing strictly ordered SI ``IMUSample``s."""

    def __init__(self, config: IMUAdapterConfig = IMUAdapterConfig()) -> None:
        if not isinstance(config, IMUAdapterConfig):
            raise IMUAdapterError(
                f"config must be an IMUAdapterConfig instance, got {type(config).__name__}."
            )
        self.config = config
        self._anchor_ts_sec: Optional[float] = None
        self._max_seen_ts_sec: Optional[float] = None
        self._last_emitted_ts_sec: Optional[float] = None
        self._buffer: List[IMUSample] = []

        self._received: int = 0
        self._emitted: int = 0
        self._rejected: int = 0
        self._duplicates: int = 0
        self._late: int = 0
        self._dropouts: int = 0

    def reset(self) -> None:
        """Reset session timestamp anchor, reorder buffer, and diagnostic counters."""
        self._anchor_ts_sec = None
        self._max_seen_ts_sec = None
        self._last_emitted_ts_sec = None
        self._buffer.clear()
        self._received = 0
        self._emitted = 0
        self._rejected = 0
        self._duplicates = 0
        self._late = 0
        self._dropouts = 0

    def get_stats(self) -> AdapterStats:
        """Return an immutable snapshot of current diagnostic counters."""
        return AdapterStats(
            received_samples=self._received,
            emitted_samples=self._emitted,
            rejected_samples=self._rejected,
            duplicate_samples=self._duplicates,
            late_samples=self._late,
            dropout_events=self._dropouts,
            buffered_samples=len(self._buffer),
        )

    def ingest(self, raw: Mapping[str, Any]) -> Tuple[IMUSample, ...]:
        """Validate, normalize, buffer, and emit ready chronological ``IMUSample``s."""
        self._received += 1
        try:
            if not isinstance(raw, Mapping):
                raise ValueError(f"Expected mapping/dict, got {type(raw).__name__}.")
            if "timestamp" not in raw or "accel_xyz" not in raw:
                raise ValueError("Missing required keys 'timestamp' and/or 'accel_xyz'.")

            ts_unit = raw.get("timestamp_unit", self.config.timestamp_unit)
            if not isinstance(ts_unit, str) or ts_unit not in VALID_TIMESTAMP_UNITS:
                raise ValueError(f"Unsupported timestamp_unit {ts_unit!r}.")
            raw_ts = _to_finite_float(raw["timestamp"])
            if raw_ts < 0.0:
                raise ValueError(f"Negative timestamp rejected: {raw_ts!r}.")
            ts_sec_abs = _convert_timestamp_to_sec(raw_ts, ts_unit)

            accel_unit = raw.get("accel_unit", self.config.accel_unit)
            if not isinstance(accel_unit, str) or accel_unit not in VALID_INPUT_ACCEL_UNITS:
                raise ValueError(f"Unsupported accel_unit {accel_unit!r}.")
            accel_si = _convert_accel_to_si(_to_vec3(raw["accel_xyz"]), accel_unit)

            gyro_si: Optional[Tuple[float, float, float]] = None
            raw_gyro = raw.get("gyro_xyz", None)
            if raw_gyro is not None:
                gyro_unit = raw.get("gyro_unit", self.config.gyro_unit)
                if not isinstance(gyro_unit, str) or gyro_unit not in VALID_INPUT_GYRO_UNITS:
                    raise ValueError(f"Unsupported gyro_unit {gyro_unit!r}.")
                gyro_si = _convert_gyro_to_si(_to_vec3(raw_gyro), gyro_unit)

            lin_si: Optional[Tuple[float, float, float]] = None
            raw_lin = raw.get("linear_accel_xyz", None)
            if raw_lin is not None:
                lin_unit = raw.get("linear_accel_unit", self.config.linear_accel_unit)
                if not isinstance(lin_unit, str) or lin_unit not in VALID_INPUT_ACCEL_UNITS:
                    raise ValueError(f"Unsupported linear_accel_unit {lin_unit!r}.")
                lin_si = _convert_accel_to_si(_to_vec3(raw_lin), lin_unit)

            orient_si: Optional[Tuple[float, float, float]] = None
            raw_orient = raw.get("orientation_rpy", None)
            if raw_orient is not None:
                orient_unit = raw.get("orientation_unit", self.config.orientation_unit)
                if not isinstance(orient_unit, str) or orient_unit not in VALID_INPUT_ORIENTATION_UNITS:
                    raise ValueError(f"Unsupported orientation_unit {orient_unit!r}.")
                orient_si = _convert_orientation_to_si(_to_vec3(raw_orient), orient_unit)

            source_id = raw.get("source_id", self.config.default_source_id)
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("source_id must be a non-empty string.")
        except Exception:
            self._rejected += 1
            return ()

        # Anchor once per session using the first valid sensor timestamp
        if self._anchor_ts_sec is None:
            self._anchor_ts_sec = ts_sec_abs

        rel_ts = ts_sec_abs - self._anchor_ts_sec
        if rel_ts < 0.0:
            self._late += 1
            return ()

        if self._last_emitted_ts_sec is not None:
            if rel_ts == self._last_emitted_ts_sec:
                self._duplicates += 1
                return ()
            if rel_ts < self._last_emitted_ts_sec:
                self._late += 1
                return ()

        if any(s.timestamp_sec == rel_ts for s in self._buffer):
            self._duplicates += 1
            return ()

        sample = IMUSample(
            timestamp_sec=rel_ts,
            accel_xyz=accel_si,
            gyro_xyz=gyro_si,
            linear_accel_xyz=lin_si,
            orientation_rpy=orient_si,
            accel_unit="m/s^2",
            gyro_unit="rad/s",
            linear_accel_unit="m/s^2",
            orientation_unit="rad",
            source_id=source_id,
        )

        # Keep reorder buffer sorted by sensor timestamp
        self._buffer.append(sample)
        self._buffer.sort(key=lambda s: s.timestamp_sec)
        if self._max_seen_ts_sec is None or rel_ts > self._max_seen_ts_sec:
            self._max_seen_ts_sec = rel_ts

        return self._drain_ready()

    def _drain_ready(self) -> Tuple[IMUSample, ...]:
        emitted: List[IMUSample] = []
        assert self._max_seen_ts_sec is not None
        cutoff = self._max_seen_ts_sec - float(self.config.reorder_tolerance_sec)

        while self._buffer and (
            self._buffer[0].timestamp_sec <= cutoff
            or len(self._buffer) > self.config.max_reorder_buffer_size
        ):
            nxt = self._buffer.pop(0)
            if self._last_emitted_ts_sec is not None and nxt.timestamp_sec <= self._last_emitted_ts_sec:
                self._duplicates += 1
                continue
            self._last_emitted_ts_sec = nxt.timestamp_sec
            self._emitted += 1
            emitted.append(nxt)

        return tuple(emitted)

    def flush(self) -> Tuple[IMUSample, ...]:
        """Emit all remaining buffered samples in strictly increasing timestamp order."""
        self._buffer.sort(key=lambda s: s.timestamp_sec)
        emitted: List[IMUSample] = []
        while self._buffer:
            nxt = self._buffer.pop(0)
            if self._last_emitted_ts_sec is not None and nxt.timestamp_sec <= self._last_emitted_ts_sec:
                self._duplicates += 1
                continue
            self._last_emitted_ts_sec = nxt.timestamp_sec
            self._emitted += 1
            emitted.append(nxt)
        return tuple(emitted)

    def check_dropout(
        self,
        current_sensor_ts: float,
        motion_config: MotionConfig = MotionConfig(),
        window_id: str = "dropout_fault",
    ) -> Optional[MotionWindow]:
        """Detect sensor silence exceeding ``dropout_timeout_sec``.

        Returns an empty ``MotionWindow`` with ``forced_status=SENSOR_FAULT``
        when a dropout is detected — never fabricating zero readings.
        """
        ref_ts = self._max_seen_ts_sec
        if ref_ts is None or self._anchor_ts_sec is None:
            return None
        try:
            raw_now = _to_finite_float(current_sensor_ts)
            now_abs = _convert_timestamp_to_sec(raw_now, self.config.timestamp_unit)
        except Exception:
            return None

        now_rel = now_abs - self._anchor_ts_sec
        if (now_rel - ref_ts) >= self.config.dropout_timeout_sec:
            self._dropouts += 1
            return MotionWindow(
                window_id=window_id,
                samples=(),
                config=motion_config,
                forced_status=MotionStatus.SENSOR_FAULT,
            )
        return None
