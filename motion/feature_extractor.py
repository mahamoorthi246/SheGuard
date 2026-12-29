"""Deterministic time- and frequency-domain feature extraction for Motion Module.

Extracts orientation-invariant magnitude features and explicitly labeled
axis-dependent features from validated ``MotionWindow`` objects (and optionally
carries forward warnings from ``PreprocessedMotionWindow``).

Design guarantees:
- Reuses Task 2/3 data structures without modifying them.
- Never replaces missing gyroscope or linear acceleration with zeros.
- Never turns an ``UNKNOWN`` or ``SENSOR_FAULT`` window into a ``VALID`` result.
- Assesses actual timestamp regularity before applying FFT; refuses FFT on
  insufficient samples, timestamp gaps, severe irregularity, or zero AC energy.
- Clearly distinguishes orientation-invariant magnitude features from
  axis-dependent X/Y/Z features.
- No activity/fall classification, ML training, physical sensors, or alerts.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from motion.preprocessor import PreprocessedMotionWindow
from motion.schema import MotionStatus, MotionWindow, SensorAvailability


ORIENTATION_INVARIANCE_NOTE = (
    "Acceleration and gyroscope magnitude features (sqrt(x^2 + y^2 + z^2)) are "
    "orientation-invariant. Individual X/Y/Z axis features are axis-dependent "
    "and MUST NOT be treated as orientation-invariant. Gravity direction is not "
    "estimated when linear_accel_xyz is unavailable."
)


class MotionFeatureExtractionError(ValueError):
    """Raised when feature extractor configuration or inputs are invalid."""


@dataclass(frozen=True)
class TimeDomainFeatures:
    """Deterministic time-domain summary statistics for a 1D signal.

    ``zero_crossing_rate`` is computed on the mean-centered signal as
    ``(sign changes) / (n - 1)`` and is ``None`` when ``n < 2`` or the signal
    is constant (where zero crossings are not meaningful).
    """

    mean: float
    std: float
    variance: float
    rms: float
    min_val: float
    max_val: float
    peak_to_peak: float
    energy: float
    median: float
    mad: float
    zero_crossing_rate: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean,
            "std": self.std,
            "variance": self.variance,
            "rms": self.rms,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "peak_to_peak": self.peak_to_peak,
            "energy": self.energy,
            "median": self.median,
            "mad": self.mad,
            "zero_crossing_rate": self.zero_crossing_rate,
        }


@dataclass(frozen=True)
class FrequencyDomainFeatures:
    """Deterministic FFT-based spectral features (AC component, DC excluded)."""

    available: bool
    dominant_frequency_hz: Optional[float]
    spectral_energy: Optional[float]
    spectral_centroid_hz: Optional[float]
    spectral_bandwidth_hz: Optional[float]
    spectral_entropy: Optional[float]
    low_band_energy: Optional[float]
    mid_band_energy: Optional[float]
    high_band_energy: Optional[float]
    effective_sample_rate_hz: Optional[float]
    resampled: bool
    unavailable_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "dominant_frequency_hz": self.dominant_frequency_hz,
            "spectral_energy": self.spectral_energy,
            "spectral_centroid_hz": self.spectral_centroid_hz,
            "spectral_bandwidth_hz": self.spectral_bandwidth_hz,
            "spectral_entropy": self.spectral_entropy,
            "low_band_energy": self.low_band_energy,
            "mid_band_energy": self.mid_band_energy,
            "high_band_energy": self.high_band_energy,
            "effective_sample_rate_hz": self.effective_sample_rate_hz,
            "resampled": self.resampled,
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass(frozen=True)
class SensorAvailabilitySummary:
    """Explicit availability state for every sensor and spectral feature group."""

    accelerometer: SensorAvailability
    gyroscope: SensorAvailability
    linear_acceleration: SensorAvailability
    frequency: SensorAvailability

    def to_dict(self) -> Dict[str, str]:
        return {
            "accelerometer": self.accelerometer.value,
            "gyroscope": self.gyroscope.value,
            "linear_acceleration": self.linear_acceleration.value,
            "frequency": self.frequency.value,
        }


@dataclass(frozen=True)
class MotionFeatureResult:
    """Immutable feature-extraction output for a single MotionWindow."""

    window_id: str
    input_status: MotionStatus
    extraction_status: MotionStatus
    sample_count: int
    orientation_invariant_time: Optional[TimeDomainFeatures]
    orientation_invariant_freq: FrequencyDomainFeatures
    accel_axis_time: Optional[Dict[str, TimeDomainFeatures]]
    gyro_magnitude_time: Optional[TimeDomainFeatures]
    gyro_axis_time: Optional[Dict[str, TimeDomainFeatures]]
    linear_accel_magnitude_time: Optional[TimeDomainFeatures]
    sensor_availability: SensorAvailabilitySummary
    quality_warnings: Tuple[str, ...]
    unavailable_reasons: Tuple[str, ...]
    orientation_invariance_note: str = ORIENTATION_INVARIANCE_NOTE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_id": self.window_id,
            "input_status": self.input_status.value,
            "extraction_status": self.extraction_status.value,
            "sample_count": self.sample_count,
            "orientation_invariant_time": (
                self.orientation_invariant_time.to_dict()
                if self.orientation_invariant_time is not None
                else None
            ),
            "orientation_invariant_freq": self.orientation_invariant_freq.to_dict(),
            "accel_axis_time": (
                {axis: feat.to_dict() for axis, feat in self.accel_axis_time.items()}
                if self.accel_axis_time is not None
                else None
            ),
            "gyro_magnitude_time": (
                self.gyro_magnitude_time.to_dict()
                if self.gyro_magnitude_time is not None
                else None
            ),
            "gyro_axis_time": (
                {axis: feat.to_dict() for axis, feat in self.gyro_axis_time.items()}
                if self.gyro_axis_time is not None
                else None
            ),
            "linear_accel_magnitude_time": (
                self.linear_accel_magnitude_time.to_dict()
                if self.linear_accel_magnitude_time is not None
                else None
            ),
            "sensor_availability": self.sensor_availability.to_dict(),
            "quality_warnings": list(self.quality_warnings),
            "unavailable_reasons": list(self.unavailable_reasons),
            "orientation_invariance_note": self.orientation_invariance_note,
        }


def _unavailable_freq(reason: str, effective_sr: Optional[float] = None) -> FrequencyDomainFeatures:
    return FrequencyDomainFeatures(
        available=False,
        dominant_frequency_hz=None,
        spectral_energy=None,
        spectral_centroid_hz=None,
        spectral_bandwidth_hz=None,
        spectral_entropy=None,
        low_band_energy=None,
        mid_band_energy=None,
        high_band_energy=None,
        effective_sample_rate_hz=effective_sr,
        resampled=False,
        unavailable_reason=reason,
    )


def _compute_time_features(signal: np.ndarray) -> TimeDomainFeatures:
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise MotionFeatureExtractionError("Signal must be a non-empty 1D array.")
    if not np.all(np.isfinite(x)):
        raise MotionFeatureExtractionError("Signal contains NaN or infinite values.")

    mean_v = float(np.mean(x))
    var_v = float(np.var(x, ddof=0))
    std_v = float(math.sqrt(var_v))
    rms_v = float(math.sqrt(float(np.mean(np.square(x)))))
    min_v = float(np.min(x))
    max_v = float(np.max(x))
    ptp_v = float(max_v - min_v)
    energy_v = float(np.sum(np.square(x)))
    median_v = float(np.median(x))
    mad_v = float(np.median(np.abs(x - median_v)))

    zcr: Optional[float]
    if x.size < 2 or ptp_v <= 0.0:
        zcr = None
    else:
        centered = x - mean_v
        signs = np.signbit(centered)
        crossings = int(np.sum(signs[1:] != signs[:-1]))
        zcr = float(crossings) / float(x.size - 1)

    return TimeDomainFeatures(
        mean=mean_v,
        std=std_v,
        variance=var_v,
        rms=rms_v,
        min_val=min_v,
        max_val=max_v,
        peak_to_peak=ptp_v,
        energy=energy_v,
        median=median_v,
        mad=mad_v,
        zero_crossing_rate=zcr,
    )


class MotionFeatureExtractor:
    """Deterministic time- and frequency-domain extractor for MotionWindow inputs."""

    def __init__(
        self,
        min_samples_for_fft: int = 16,
        max_dt_cv_for_direct_fft: float = 0.05,
        max_dt_cv_for_resample: float = 0.25,
        low_band_max_hz: float = 1.5,
        mid_band_max_hz: float = 4.0,
        min_ac_energy: float = 1e-18,
    ) -> None:
        if isinstance(min_samples_for_fft, bool) or not isinstance(min_samples_for_fft, int) or min_samples_for_fft < 4:
            raise MotionFeatureExtractionError(
                f"min_samples_for_fft must be an integer >= 4, got {min_samples_for_fft!r}."
            )
        if not (0.0 <= max_dt_cv_for_direct_fft <= max_dt_cv_for_resample):
            raise MotionFeatureExtractionError(
                "Must satisfy 0 <= max_dt_cv_for_direct_fft <= max_dt_cv_for_resample."
            )
        if not (0.0 < low_band_max_hz < mid_band_max_hz):
            raise MotionFeatureExtractionError(
                "Must satisfy 0 < low_band_max_hz < mid_band_max_hz."
            )
        if not math.isfinite(min_ac_energy) or min_ac_energy < 0.0:
            raise MotionFeatureExtractionError("min_ac_energy must be finite and >= 0.")

        self.min_samples_for_fft = min_samples_for_fft
        self.max_dt_cv_for_direct_fft = float(max_dt_cv_for_direct_fft)
        self.max_dt_cv_for_resample = float(max_dt_cv_for_resample)
        self.low_band_max_hz = float(low_band_max_hz)
        self.mid_band_max_hz = float(mid_band_max_hz)
        self.min_ac_energy = float(min_ac_energy)

    def extract(
        self,
        window: MotionWindow,
        preprocessed: Optional[PreprocessedMotionWindow] = None,
    ) -> MotionFeatureResult:
        """Extract features from a validated ``MotionWindow``.

        ``UNKNOWN`` and ``SENSOR_FAULT`` inputs are never silently promoted to
        ``VALID``.
        """
        if not isinstance(window, MotionWindow):
            raise MotionFeatureExtractionError(
                f"window must be a MotionWindow instance, got {type(window).__name__}."
            )
        if preprocessed is not None:
            if not isinstance(preprocessed, PreprocessedMotionWindow):
                raise MotionFeatureExtractionError(
                    "preprocessed must be a PreprocessedMotionWindow or None, "
                    f"got {type(preprocessed).__name__}."
                )
            if preprocessed.window_id != window.window_id:
                raise MotionFeatureExtractionError(
                    f"preprocessed.window_id ({preprocessed.window_id!r}) does not match "
                    f"window.window_id ({window.window_id!r})."
                )

        warnings: List[str] = list(
            preprocessed.quality_warnings if preprocessed is not None else window.caveats
        )
        reasons: List[str] = []

        # Empty or invalid-status windows never silently produce VALID features
        if window.sample_count == 0:
            reasons.append("EMPTY_WINDOW")
            freq = _unavailable_freq("EMPTY_WINDOW")
            return MotionFeatureResult(
                window_id=window.window_id,
                input_status=window.status,
                extraction_status=window.status,
                sample_count=0,
                orientation_invariant_time=None,
                orientation_invariant_freq=freq,
                accel_axis_time=None,
                gyro_magnitude_time=None,
                gyro_axis_time=None,
                linear_accel_magnitude_time=None,
                sensor_availability=SensorAvailabilitySummary(
                    accelerometer=SensorAvailability.UNKNOWN,
                    gyroscope=SensorAvailability.UNKNOWN,
                    linear_acceleration=SensorAvailability.UNKNOWN,
                    frequency=SensorAvailability.UNKNOWN,
                ),
                quality_warnings=tuple(warnings),
                unavailable_reasons=tuple(reasons),
            )

        if window.status != MotionStatus.VALID:
            reason_tag = f"INPUT_STATUS_{window.status.value}"
            reasons.append(reason_tag)
            warnings.append(
                f"Input window status is {window.status.value}; feature extraction preserves "
                f"{window.status.value} and skips frequency-domain features."
            )
            return MotionFeatureResult(
                window_id=window.window_id,
                input_status=window.status,
                extraction_status=window.status,
                sample_count=window.sample_count,
                orientation_invariant_time=None,
                orientation_invariant_freq=_unavailable_freq(reason_tag),
                accel_axis_time=None,
                gyro_magnitude_time=None,
                gyro_axis_time=None,
                linear_accel_magnitude_time=None,
                sensor_availability=SensorAvailabilitySummary(
                    accelerometer=SensorAvailability.UNKNOWN,
                    gyroscope=window.gyro_status,
                    linear_acceleration=window.linear_accel_status,
                    frequency=SensorAvailability.UNKNOWN,
                ),
                quality_warnings=tuple(warnings),
                unavailable_reasons=tuple(reasons),
            )

        timestamps = np.array([s.timestamp_sec for s in window.samples], dtype=np.float64)
        accel = np.array([s.accel_xyz for s in window.samples], dtype=np.float64)
        if not np.all(np.isfinite(timestamps)) or not np.all(np.isfinite(accel)):
            raise MotionFeatureExtractionError("Input window contains NaN or infinite values.")

        accel_mag = np.linalg.norm(accel, axis=1)
        mag_time = _compute_time_features(accel_mag)
        axis_time = {
            "x": _compute_time_features(accel[:, 0]),
            "y": _compute_time_features(accel[:, 1]),
            "z": _compute_time_features(accel[:, 2]),
        }

        freq = self._compute_frequency_features(
            timestamps=timestamps,
            signal=accel_mag,
            gap_count=window.gap_count,
        )
        if not freq.available and freq.unavailable_reason is not None:
            reasons.append(f"FREQUENCY_{freq.unavailable_reason}")
        elif freq.resampled:
            warnings.append(
                "Moderate sampling-rate jitter detected; linearly resampled to uniform grid "
                f"({freq.effective_sample_rate_hz:.2f} Hz) before FFT."
            )

        gyro_mag_time: Optional[TimeDomainFeatures] = None
        gyro_axis_time: Optional[Dict[str, TimeDomainFeatures]] = None
        if window.gyro_status == SensorAvailability.AVAILABLE:
            gyro = np.array([s.gyro_xyz for s in window.samples], dtype=np.float64)
            if not np.all(np.isfinite(gyro)):
                raise MotionFeatureExtractionError("Gyroscope data contains NaN or infinite values.")
            gyro_mag_time = _compute_time_features(np.linalg.norm(gyro, axis=1))
            gyro_axis_time = {
                "x": _compute_time_features(gyro[:, 0]),
                "y": _compute_time_features(gyro[:, 1]),
                "z": _compute_time_features(gyro[:, 2]),
            }
        else:
            reasons.append("GYROSCOPE_UNAVAILABLE")

        lin_mag_time: Optional[TimeDomainFeatures] = None
        if window.linear_accel_status == SensorAvailability.AVAILABLE:
            lin = np.array([s.linear_accel_xyz for s in window.samples], dtype=np.float64)
            if not np.all(np.isfinite(lin)):
                raise MotionFeatureExtractionError(
                    "Linear acceleration data contains NaN or infinite values."
                )
            lin_mag_time = _compute_time_features(np.linalg.norm(lin, axis=1))
        else:
            reasons.append("LINEAR_ACCEL_UNAVAILABLE")

        return MotionFeatureResult(
            window_id=window.window_id,
            input_status=window.status,
            extraction_status=MotionStatus.VALID,
            sample_count=window.sample_count,
            orientation_invariant_time=mag_time,
            orientation_invariant_freq=freq,
            accel_axis_time=axis_time,
            gyro_magnitude_time=gyro_mag_time,
            gyro_axis_time=gyro_axis_time,
            linear_accel_magnitude_time=lin_mag_time,
            sensor_availability=SensorAvailabilitySummary(
                accelerometer=SensorAvailability.AVAILABLE,
                gyroscope=window.gyro_status,
                linear_acceleration=window.linear_accel_status,
                frequency=(
                    SensorAvailability.AVAILABLE if freq.available else SensorAvailability.UNKNOWN
                ),
            ),
            quality_warnings=tuple(warnings),
            unavailable_reasons=tuple(reasons),
        )

    def _compute_frequency_features(
        self,
        timestamps: np.ndarray,
        signal: np.ndarray,
        gap_count: int,
    ) -> FrequencyDomainFeatures:
        n = int(signal.shape[0])
        if gap_count > 0:
            return _unavailable_freq("TIMESTAMP_GAPS_PRESENT")
        if n < self.min_samples_for_fft:
            return _unavailable_freq("INSUFFICIENT_SAMPLES_FOR_FFT")

        dt = np.diff(timestamps)
        if np.any(dt <= 0.0) or not np.all(np.isfinite(dt)):
            return _unavailable_freq("INVALID_TIMESTAMPS")

        median_dt = float(np.median(dt))
        mean_dt = float(np.mean(dt))
        dt_cv = float(np.std(dt, ddof=0) / mean_dt) if mean_dt > 0.0 else float("inf")
        eff_sr = 1.0 / median_dt if median_dt > 0.0 else 0.0
        if not math.isfinite(eff_sr) or eff_sr <= 0.0:
            return _unavailable_freq("INVALID_SAMPLE_RATE")

        if dt_cv > self.max_dt_cv_for_resample:
            return _unavailable_freq("IRREGULAR_TIMESTAMPS", effective_sr=eff_sr)

        resampled = False
        sig = np.asarray(signal, dtype=np.float64)
        if dt_cv > self.max_dt_cv_for_direct_fft:
            t0 = float(timestamps[0])
            t1 = float(timestamps[-1])
            uniform_t = np.linspace(t0, t1, n)
            sig = np.interp(uniform_t, timestamps, sig)
            eff_sr = float(n - 1) / float(t1 - t0)
            resampled = True

        ac = sig - float(np.mean(sig))
        window_fn = np.hanning(n)
        spec = np.fft.rfft(ac * window_fn)
        freqs = np.fft.rfftfreq(n, d=1.0 / eff_sr)
        power = np.abs(spec) ** 2

        # Exclude DC component (bin 0)
        if freqs.size <= 1:
            return _unavailable_freq("INSUFFICIENT_FREQUENCY_BINS", effective_sr=eff_sr)
        ac_freqs = freqs[1:]
        ac_power = power[1:]
        total_energy = float(np.sum(ac_power))
        if total_energy <= self.min_ac_energy or not math.isfinite(total_energy):
            return _unavailable_freq("ZERO_AC_ENERGY", effective_sr=eff_sr)

        dom_idx = int(np.argmax(ac_power))
        dom_freq = float(ac_freqs[dom_idx])

        norm_p = ac_power / total_energy
        centroid = float(np.sum(ac_freqs * norm_p))
        bandwidth = float(math.sqrt(float(np.sum(((ac_freqs - centroid) ** 2) * norm_p))))

        nz_p = norm_p[norm_p > 0.0]
        raw_entropy = -float(np.sum(nz_p * np.log2(nz_p)))
        max_entropy = math.log2(float(ac_power.size)) if ac_power.size > 1 else 1.0
        norm_entropy = raw_entropy / max_entropy if max_entropy > 0.0 else 0.0

        low_mask = ac_freqs <= self.low_band_max_hz
        mid_mask = (ac_freqs > self.low_band_max_hz) & (ac_freqs <= self.mid_band_max_hz)
        high_mask = ac_freqs > self.mid_band_max_hz

        return FrequencyDomainFeatures(
            available=True,
            dominant_frequency_hz=dom_freq,
            spectral_energy=total_energy,
            spectral_centroid_hz=centroid,
            spectral_bandwidth_hz=bandwidth,
            spectral_entropy=norm_entropy,
            low_band_energy=float(np.sum(ac_power[low_mask])),
            mid_band_energy=float(np.sum(ac_power[mid_mask])),
            high_band_energy=float(np.sum(ac_power[high_mask])),
            effective_sample_rate_hz=eff_sr,
            resampled=resampled,
            unavailable_reason=None,
        )
