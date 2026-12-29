"""Deterministic IMU preprocessing pipeline for the SheGuard AI Motion Module.

Converts validated collections of ``IMUSample`` records into structured,
immutable ``PreprocessedMotionWindow`` outputs with acceleration statistics,
timestamp-aware jerk, explicit optional-channel availability, and sensor-quality
warnings.

Design guarantees:
- Preserves original timestamps; rejects non-monotonic timestamps and invalid types.
- Never silently replaces missing gyroscope or linear acceleration with zeros.
- Does not compute jerk across excessive timestamp gaps.
- Does not assume a fixed gravity direction or claim gravity removal when
  ``linear_accel_xyz`` is unavailable.
- Flags constant/flat readings as *possible* stuck sensor issues (warnings),
  never automatically declaring hardware failure.
- No fall detection, ML training, or emergency alerting.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from motion.config import MotionConfig
from motion.schema import (
    IMUSample,
    MotionSchemaError,
    MotionStatus,
    MotionWindow,
    SensorAvailability,
)


GRAVITY_UNAVAILABLE_LIMITATION = (
    "Linear acceleration channel is unavailable or incomplete; gravity has NOT "
    "been removed and no fixed gravity direction is assumed."
)
GRAVITY_SUPPLIED_NOTE = (
    "Using supplied linear_accel_xyz channel directly; accuracy depends on the "
    "upstream sensor/fusion source."
)


class MotionPreprocessingError(ValueError):
    """Raised when preprocessing configuration or inputs are invalid."""


@dataclass(frozen=True)
class AccelerationFeatures:
    """Summary statistics computed from valid raw accelerometer XYZ samples."""

    magnitude_mean: float
    magnitude_std: float
    magnitude_min: float
    magnitude_max: float
    axis_mean_xyz: Tuple[float, float, float]
    axis_std_xyz: Tuple[float, float, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "magnitude_mean": self.magnitude_mean,
            "magnitude_std": self.magnitude_std,
            "magnitude_min": self.magnitude_min,
            "magnitude_max": self.magnitude_max,
            "axis_mean_xyz": list(self.axis_mean_xyz),
            "axis_std_xyz": list(self.axis_std_xyz),
        }


@dataclass(frozen=True)
class JerkFeatures:
    """Timestamp-aware jerk (da/dt) statistics excluding excessive gaps."""

    available: bool
    sample_count: int
    skipped_gap_pairs: int
    magnitude_mean: Optional[float]
    magnitude_std: Optional[float]
    magnitude_max: Optional[float]
    unit: str
    unavailable_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "sample_count": self.sample_count,
            "skipped_gap_pairs": self.skipped_gap_pairs,
            "magnitude_mean": self.magnitude_mean,
            "magnitude_std": self.magnitude_std,
            "magnitude_max": self.magnitude_max,
            "unit": self.unit,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True)
class LinearAccelInfo:
    """Explicit linear-acceleration availability and gravity-separation status."""

    status: SensorAvailability
    availability: float
    gravity_removed: bool
    magnitude_mean: Optional[float]
    magnitude_std: Optional[float]
    magnitude_max: Optional[float]
    limitation_note: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "availability": self.availability,
            "gravity_removed": self.gravity_removed,
            "magnitude_mean": self.magnitude_mean,
            "magnitude_std": self.magnitude_std,
            "magnitude_max": self.magnitude_max,
            "limitation_note": self.limitation_note,
        }


@dataclass(frozen=True)
class PreprocessedMotionWindow:
    """Immutable preprocessed output for one IMU motion window."""

    window_id: str
    start_timestamp_sec: Optional[float]
    end_timestamp_sec: Optional[float]
    duration_sec: float
    sample_count: int
    status: MotionStatus
    data_completeness: float
    gap_count: int
    gap_indices: Tuple[int, ...]
    max_gap_sec: float
    missing_accel_samples: int
    gyro_availability: float
    gyro_status: SensorAvailability
    linear_accel_info: LinearAccelInfo
    acceleration_features: Optional[AccelerationFeatures]
    jerk_features: JerkFeatures
    possible_stuck_accel: bool
    possible_stuck_gyro: bool
    quality_warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_timestamp_sec": self.start_timestamp_sec,
            "end_timestamp_sec": self.end_timestamp_sec,
            "duration_sec": self.duration_sec,
            "sample_count": self.sample_count,
            "status": self.status.value,
            "data_completeness": round(self.data_completeness, 4),
            "gap_count": self.gap_count,
            "gap_indices": list(self.gap_indices),
            "max_gap_sec": self.max_gap_sec,
            "missing_accel_samples": self.missing_accel_samples,
            "gyro_availability": round(self.gyro_availability, 4),
            "gyro_status": self.gyro_status.value,
            "linear_accel_info": self.linear_accel_info.to_dict(),
            "acceleration_features": (
                self.acceleration_features.to_dict()
                if self.acceleration_features is not None
                else None
            ),
            "jerk_features": self.jerk_features.to_dict(),
            "possible_stuck_accel": self.possible_stuck_accel,
            "possible_stuck_gyro": self.possible_stuck_gyro,
            "quality_warnings": list(self.quality_warnings),
        }


def _jerk_unit(accel_unit: str) -> str:
    if accel_unit == "m/s^2":
        return "m/s^3"
    return f"{accel_unit}/s"


class IMUPreprocessor:
    """Deterministic preprocessor converting IMU samples into structured windows."""

    def __init__(
        self,
        config: MotionConfig = MotionConfig(),
        stuck_tolerance: float = 1e-9,
        min_samples_for_stuck_check: int = 5,
    ) -> None:
        if not isinstance(config, MotionConfig):
            raise MotionPreprocessingError(
                f"config must be a MotionConfig instance, got {type(config).__name__}."
            )
        if isinstance(stuck_tolerance, bool) or not isinstance(stuck_tolerance, (int, float)):
            raise MotionPreprocessingError(
                f"stuck_tolerance must be a real number, got {stuck_tolerance!r}."
            )
        tol = float(stuck_tolerance)
        if not math.isfinite(tol) or tol < 0.0:
            raise MotionPreprocessingError(
                f"stuck_tolerance must be finite and >= 0, got {stuck_tolerance!r}."
            )
        if (
            isinstance(min_samples_for_stuck_check, bool)
            or not isinstance(min_samples_for_stuck_check, int)
            or min_samples_for_stuck_check < 2
        ):
            raise MotionPreprocessingError(
                "min_samples_for_stuck_check must be an integer >= 2, "
                f"got {min_samples_for_stuck_check!r}."
            )
        self.config = config
        self.stuck_tolerance = tol
        self.min_samples_for_stuck_check = min_samples_for_stuck_check

    def validate_samples(self, samples: Iterable[IMUSample]) -> Tuple[IMUSample, ...]:
        """Validate sample types, unit consistency, and strict timestamp monotonicity."""
        if isinstance(samples, (str, bytes)):
            raise MotionPreprocessingError("samples must be an iterable of IMUSample objects.")
        try:
            items = tuple(samples)
        except TypeError as exc:
            raise MotionPreprocessingError(f"samples is not iterable: {exc}") from exc

        prev_ts: Optional[float] = None
        for idx, sample in enumerate(items):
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
            if prev_ts is not None and sample.timestamp_sec <= prev_ts:
                raise MotionSchemaError(
                    f"Non-monotonic timestamps at index {idx}: "
                    f"prev={prev_ts!r}, current={sample.timestamp_sec!r}."
                )
            prev_ts = sample.timestamp_sec
        return items

    def segment_windows(self, samples: Iterable[IMUSample]) -> Tuple[MotionWindow, ...]:
        """Deterministically segment validated samples using window & hop duration."""
        validated = self.validate_samples(samples)
        if not validated:
            return ()

        eps = 1e-9
        win_sec = self.config.window_duration_sec
        hop_sec = self.config.hop_duration_sec
        t_start_all = validated[0].timestamp_sec
        t_end_all = validated[-1].timestamp_sec

        # Short stream: still emit one window so completeness/status is reported explicitly
        if (t_end_all - t_start_all) < (win_sec - eps):
            return (MotionWindow.from_samples(validated, window_id="w_000", config=self.config),)

        windows: List[MotionWindow] = []
        k = 0
        while True:
            w_start = t_start_all + k * hop_sec
            w_end = w_start + win_sec
            if w_start > t_end_all + eps:
                break
            chunk = [
                s
                for s in validated
                if (w_start - eps) <= s.timestamp_sec < (w_end - eps)
            ]
            if chunk:
                windows.append(
                    MotionWindow.from_samples(
                        chunk,
                        window_id=f"w_{len(windows):03d}",
                        config=self.config,
                    )
                )
            if w_end >= t_end_all + eps:
                break
            k += 1

        return tuple(windows)

    def process_window(self, window: MotionWindow) -> PreprocessedMotionWindow:
        """Compute acceleration, jerk, linear-accel info, and quality warnings for one window."""
        if not isinstance(window, MotionWindow):
            raise MotionPreprocessingError(
                f"window must be a MotionWindow instance, got {type(window).__name__}."
            )

        warnings: List[str] = list(window.caveats)
        expected_n = window.config.expected_samples_per_window
        missing_accel = max(0, expected_n - window.sample_count)
        if missing_accel > 0:
            warnings.append(
                f"Missing {missing_accel} accelerometer sample(s) relative to expected {expected_n}."
            )

        jerk_unit = _jerk_unit(window.config.accel_unit)

        if window.sample_count == 0:
            return PreprocessedMotionWindow(
                window_id=window.window_id,
                start_timestamp_sec=None,
                end_timestamp_sec=None,
                duration_sec=0.0,
                sample_count=0,
                status=window.status,
                data_completeness=0.0,
                gap_count=0,
                gap_indices=(),
                max_gap_sec=0.0,
                missing_accel_samples=missing_accel,
                gyro_availability=0.0,
                gyro_status=SensorAvailability.UNKNOWN,
                linear_accel_info=LinearAccelInfo(
                    status=SensorAvailability.UNKNOWN,
                    availability=0.0,
                    gravity_removed=False,
                    magnitude_mean=None,
                    magnitude_std=None,
                    magnitude_max=None,
                    limitation_note=GRAVITY_UNAVAILABLE_LIMITATION,
                ),
                acceleration_features=None,
                jerk_features=JerkFeatures(
                    available=False,
                    sample_count=0,
                    skipped_gap_pairs=0,
                    magnitude_mean=None,
                    magnitude_std=None,
                    magnitude_max=None,
                    unit=jerk_unit,
                    unavailable_reason="EMPTY_WINDOW",
                ),
                possible_stuck_accel=False,
                possible_stuck_gyro=False,
                quality_warnings=tuple(warnings),
            )

        timestamps = np.array([s.timestamp_sec for s in window.samples], dtype=np.float64)
        accel = np.array([s.accel_xyz for s in window.samples], dtype=np.float64)
        accel_mag = np.linalg.norm(accel, axis=1)

        accel_features = AccelerationFeatures(
            magnitude_mean=float(np.mean(accel_mag)),
            magnitude_std=float(np.std(accel_mag, ddof=0)),
            magnitude_min=float(np.min(accel_mag)),
            magnitude_max=float(np.max(accel_mag)),
            axis_mean_xyz=(
                float(np.mean(accel[:, 0])),
                float(np.mean(accel[:, 1])),
                float(np.mean(accel[:, 2])),
            ),
            axis_std_xyz=(
                float(np.std(accel[:, 0], ddof=0)),
                float(np.std(accel[:, 1], ddof=0)),
                float(np.std(accel[:, 2], ddof=0)),
            ),
        )

        # Timestamp-aware jerk calculation (skip pairs across excessive gaps)
        jerk_features = self._compute_jerk(
            timestamps=timestamps,
            accel=accel,
            max_gap_sec=window.config.max_timestamp_gap_sec,
            unit=jerk_unit,
        )
        if not jerk_features.available and jerk_features.unavailable_reason is not None:
            warnings.append(f"Jerk unavailable: {jerk_features.unavailable_reason}.")
        elif jerk_features.skipped_gap_pairs > 0:
            warnings.append(
                f"Skipped {jerk_features.skipped_gap_pairs} jerk pair(s) due to timestamp gaps "
                f"exceeding {window.config.max_timestamp_gap_sec}s."
            )

        # Gravity separation: use supplied linear_accel_xyz only; never assume fixed gravity
        linear_info = self._compute_linear_accel_info(window)

        # Constant / potentially stuck sensor warnings (never auto-declared hardware failure)
        possible_stuck_accel = False
        possible_stuck_gyro = False
        if window.sample_count >= self.min_samples_for_stuck_check:
            if bool(np.all(np.ptp(accel, axis=0) <= self.stuck_tolerance)):
                possible_stuck_accel = True
                warnings.append(
                    "Possible stuck or constant accelerometer reading detected "
                    "(sensor-quality warning only; not automatically classified as hardware failure)."
                )
            if window.gyro_status == SensorAvailability.AVAILABLE:
                gyro = np.array([s.gyro_xyz for s in window.samples], dtype=np.float64)
                if bool(np.all(np.ptp(gyro, axis=0) <= self.stuck_tolerance)):
                    possible_stuck_gyro = True
                    warnings.append(
                        "Possible stuck or constant gyroscope reading detected "
                        "(sensor-quality warning only; not automatically classified as hardware failure)."
                    )

        return PreprocessedMotionWindow(
            window_id=window.window_id,
            start_timestamp_sec=window.start_timestamp_sec,
            end_timestamp_sec=window.end_timestamp_sec,
            duration_sec=window.duration_sec,
            sample_count=window.sample_count,
            status=window.status,
            data_completeness=window.data_completeness,
            gap_count=window.gap_count,
            gap_indices=window.gap_indices,
            max_gap_sec=window.max_gap_sec,
            missing_accel_samples=missing_accel,
            gyro_availability=window.gyro_availability,
            gyro_status=window.gyro_status,
            linear_accel_info=linear_info,
            acceleration_features=accel_features,
            jerk_features=jerk_features,
            possible_stuck_accel=possible_stuck_accel,
            possible_stuck_gyro=possible_stuck_gyro,
            quality_warnings=tuple(warnings),
        )

    def process_samples(
        self, samples: Iterable[IMUSample]
    ) -> Tuple[PreprocessedMotionWindow, ...]:
        """Validate, segment, and preprocess a sequence of IMU samples."""
        windows = self.segment_windows(samples)
        return tuple(self.process_window(w) for w in windows)

    @staticmethod
    def _compute_jerk(
        timestamps: np.ndarray,
        accel: np.ndarray,
        max_gap_sec: float,
        unit: str,
    ) -> JerkFeatures:
        n = int(timestamps.shape[0])
        if n < 2:
            return JerkFeatures(
                available=False,
                sample_count=0,
                skipped_gap_pairs=0,
                magnitude_mean=None,
                magnitude_std=None,
                magnitude_max=None,
                unit=unit,
                unavailable_reason="INSUFFICIENT_SAMPLES_FOR_JERK",
            )

        dt = np.diff(timestamps)
        da = np.diff(accel, axis=0)
        valid_mask = (dt > 0.0) & (dt <= max_gap_sec)
        skipped = int(np.sum(~valid_mask))

        if not bool(np.any(valid_mask)):
            return JerkFeatures(
                available=False,
                sample_count=0,
                skipped_gap_pairs=skipped,
                magnitude_mean=None,
                magnitude_std=None,
                magnitude_max=None,
                unit=unit,
                unavailable_reason="ALL_INTERVALS_EXCEED_MAX_TIMESTAMP_GAP",
            )

        jerk_vecs = da[valid_mask] / dt[valid_mask, np.newaxis]
        jerk_mag = np.linalg.norm(jerk_vecs, axis=1)
        return JerkFeatures(
            available=True,
            sample_count=int(jerk_mag.shape[0]),
            skipped_gap_pairs=skipped,
            magnitude_mean=float(np.mean(jerk_mag)),
            magnitude_std=float(np.std(jerk_mag, ddof=0)),
            magnitude_max=float(np.max(jerk_mag)),
            unit=unit,
            unavailable_reason=None,
        )

    @staticmethod
    def _compute_linear_accel_info(window: MotionWindow) -> LinearAccelInfo:
        if window.linear_accel_status != SensorAvailability.AVAILABLE:
            return LinearAccelInfo(
                status=SensorAvailability.UNKNOWN,
                availability=window.linear_accel_availability,
                gravity_removed=False,
                magnitude_mean=None,
                magnitude_std=None,
                magnitude_max=None,
                limitation_note=GRAVITY_UNAVAILABLE_LIMITATION,
            )

        lin = np.array([s.linear_accel_xyz for s in window.samples], dtype=np.float64)
        lin_mag = np.linalg.norm(lin, axis=1)
        return LinearAccelInfo(
            status=SensorAvailability.AVAILABLE,
            availability=1.0,
            gravity_removed=True,
            magnitude_mean=float(np.mean(lin_mag)),
            magnitude_std=float(np.std(lin_mag, ddof=0)),
            magnitude_max=float(np.max(lin_mag)),
            limitation_note=GRAVITY_SUPPLIED_NOTE,
        )
