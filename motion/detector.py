"""Interpretable, deterministic rule-based motion detector for SheGuard AI.

Consumes validated ``PreprocessedMotionWindow`` and ``MotionFeatureResult``
outputs (Tasks 3 and 4) and produces explicit, uncalibrated heuristic
``MotionDetectionResult`` indicators.

Safety guarantees:
- All outputs carry ``is_calibrated=False``. Heuristic scores are NOT
  statistically calibrated probabilities or confidence percentages.
- Never converts ``UNKNOWN`` or ``SENSOR_FAULT`` into a positive state.
- Never classifies ``FALL_LIKE`` from a single acceleration threshold alone.
- Resets bounded temporal history on invalid input or timestamp discontinuity.
- Calculates prolonged inactivity strictly from timestamps, never window counts.
- Does NOT trigger SMS, SOS, calls, notifications, or external actions.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

from motion.feature_extractor import MotionFeatureResult
from motion.preprocessor import PreprocessedMotionWindow
from motion.schema import MotionStatus


DEVICE_INACTIVITY_CAVEAT = (
    "Low device motion does NOT prove a person is inactive or distressed "
    "(e.g., device placed on a table)."
)
FALL_LIMITATION_CAVEAT = (
    "Heuristic FALL_LIKE indicator only; NOT verified real-world fall detection "
    "and cannot independently identify an emergency."
)


class MotionDetectorError(ValueError):
    """Raised when detector configuration or input types are invalid."""


class MotionState(str, Enum):
    """Heuristic motion-pattern indicator states (uncalibrated)."""

    UNKNOWN = "UNKNOWN"
    STATIONARY = "STATIONARY"
    WALKING = "WALKING"
    RUNNING = "RUNNING"
    SUDDEN_MOVEMENT = "SUDDEN_MOVEMENT"
    FALL_LIKE = "FALL_LIKE"
    PROLONGED_INACTIVITY = "PROLONGED_INACTIVITY"


def _require_pos_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise MotionDetectorError(f"{name} must be a real number, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise MotionDetectorError(f"{name} must be finite and > 0, got {val!r}.")
    return fval


@dataclass(frozen=True)
class MotionDetectorConfig:
    """Named heuristic thresholds and temporal bounds for ``MotionDetector``."""

    # Low-motion / stationary thresholds (m/s^2, m/s^3)
    stationary_max_std: float = 0.35
    stationary_max_ptp: float = 1.2
    stationary_max_jerk: float = 5.0

    # Periodic walking-like thresholds
    walking_min_std: float = 0.6
    walking_max_std: float = 3.5
    walking_min_freq_hz: float = 1.0
    walking_max_freq_hz: float = 2.6
    walking_max_spectral_entropy: float = 0.85

    # Periodic running-like thresholds
    running_min_std: float = 2.5
    running_min_freq_hz: float = 2.3
    running_max_freq_hz: float = 6.0
    running_max_spectral_entropy: float = 0.85

    # Sudden movement thresholds
    sudden_min_peak_accel: float = 18.0
    sudden_min_ptp: float = 10.0
    sudden_min_jerk: float = 120.0

    # Combined FALL_LIKE thresholds (requires peak + jerk + subsequent low motion)
    fall_min_peak_accel: float = 22.0
    fall_min_jerk: float = 60.0
    fall_low_motion_window_sec: float = 6.0

    # Timestamp-based inactivity and temporal bounds
    prolonged_inactivity_sec: float = 10.0
    max_history_windows: int = 16
    max_window_gap_sec: float = 2.0

    def __post_init__(self) -> None:
        _require_pos_finite(self.stationary_max_std, "stationary_max_std")
        _require_pos_finite(self.stationary_max_ptp, "stationary_max_ptp")
        _require_pos_finite(self.stationary_max_jerk, "stationary_max_jerk")
        _require_pos_finite(self.walking_min_std, "walking_min_std")
        _require_pos_finite(self.walking_max_std, "walking_max_std")
        _require_pos_finite(self.walking_min_freq_hz, "walking_min_freq_hz")
        _require_pos_finite(self.walking_max_freq_hz, "walking_max_freq_hz")
        _require_pos_finite(self.walking_max_spectral_entropy, "walking_max_spectral_entropy")
        _require_pos_finite(self.running_min_std, "running_min_std")
        _require_pos_finite(self.running_min_freq_hz, "running_min_freq_hz")
        _require_pos_finite(self.running_max_freq_hz, "running_max_freq_hz")
        _require_pos_finite(self.running_max_spectral_entropy, "running_max_spectral_entropy")
        _require_pos_finite(self.sudden_min_peak_accel, "sudden_min_peak_accel")
        _require_pos_finite(self.sudden_min_ptp, "sudden_min_ptp")
        _require_pos_finite(self.sudden_min_jerk, "sudden_min_jerk")
        _require_pos_finite(self.fall_min_peak_accel, "fall_min_peak_accel")
        _require_pos_finite(self.fall_min_jerk, "fall_min_jerk")
        _require_pos_finite(self.fall_low_motion_window_sec, "fall_low_motion_window_sec")
        _require_pos_finite(self.prolonged_inactivity_sec, "prolonged_inactivity_sec")
        _require_pos_finite(self.max_window_gap_sec, "max_window_gap_sec")

        if self.walking_min_std > self.walking_max_std:
            raise MotionDetectorError("walking_min_std must be <= walking_max_std.")
        if self.walking_min_freq_hz > self.walking_max_freq_hz:
            raise MotionDetectorError("walking_min_freq_hz must be <= walking_max_freq_hz.")
        if self.running_min_freq_hz > self.running_max_freq_hz:
            raise MotionDetectorError("running_min_freq_hz must be <= running_max_freq_hz.")
        if (
            isinstance(self.max_history_windows, bool)
            or not isinstance(self.max_history_windows, int)
            or self.max_history_windows < 1
        ):
            raise MotionDetectorError(
                f"max_history_windows must be an integer >= 1, got {self.max_history_windows!r}."
            )


@dataclass(frozen=True)
class MotionDetectionResult:
    """Immutable, explicitly uncalibrated output from ``MotionDetector``."""

    window_id: str
    state: MotionState
    input_status: MotionStatus
    heuristic_score: Optional[float]
    is_calibrated: bool
    evidence_indicators: Tuple[str, ...]
    triggered_rules: Tuple[str, ...]
    features_used: Dict[str, Any]
    quality_warnings: Tuple[str, ...]
    unavailable_reasons: Tuple[str, ...]
    discontinuity_reset: bool
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_id": self.window_id,
            "state": self.state.value,
            "input_status": self.input_status.value,
            "heuristic_score": self.heuristic_score,
            "is_calibrated": False,
            "evidence_indicators": list(self.evidence_indicators),
            "triggered_rules": list(self.triggered_rules),
            "features_used": dict(self.features_used),
            "quality_warnings": list(self.quality_warnings),
            "unavailable_reasons": list(self.unavailable_reasons),
            "discontinuity_reset": self.discontinuity_reset,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class _HistoryEntry:
    window_id: str
    start_ts: float
    end_ts: float
    is_low_motion: bool
    is_impact_candidate: bool
    impact_peak_accel: Optional[float]
    impact_jerk: Optional[float]


class MotionDetector:
    """Deterministic rule-based detector with bounded temporal history."""

    def __init__(self, config: MotionDetectorConfig = MotionDetectorConfig()) -> None:
        if not isinstance(config, MotionDetectorConfig):
            raise MotionDetectorError(
                f"config must be a MotionDetectorConfig instance, got {type(config).__name__}."
            )
        self.config = config
        self._history: Deque[_HistoryEntry] = deque(maxlen=config.max_history_windows)

    @property
    def history_length(self) -> int:
        """Current number of valid entries retained in bounded temporal history."""
        return len(self._history)

    def reset(self) -> None:
        """Clear accumulated temporal history."""
        self._history.clear()

    def _unknown_result(
        self,
        *,
        window_id: str,
        input_status: MotionStatus,
        reason: str,
        warnings: Tuple[str, ...],
        unavailable_reasons: Tuple[str, ...],
        discontinuity_reset: bool,
        features_used: Optional[Dict[str, Any]] = None,
    ) -> MotionDetectionResult:
        return MotionDetectionResult(
            window_id=window_id,
            state=MotionState.UNKNOWN,
            input_status=input_status,
            heuristic_score=None,
            is_calibrated=False,
            evidence_indicators=(),
            triggered_rules=(reason,),
            features_used=features_used or {},
            quality_warnings=warnings,
            unavailable_reasons=unavailable_reasons,
            discontinuity_reset=discontinuity_reset,
            explanation=f"Returned UNKNOWN ({reason}); uncalibrated heuristic detector.",
        )

    def evaluate(
        self,
        preprocessed: PreprocessedMotionWindow,
        features: MotionFeatureResult,
    ) -> MotionDetectionResult:
        """Evaluate one aligned window and return an uncalibrated heuristic result."""
        if not isinstance(preprocessed, PreprocessedMotionWindow):
            raise MotionDetectorError(
                "preprocessed must be a PreprocessedMotionWindow, "
                f"got {type(preprocessed).__name__}."
            )
        if not isinstance(features, MotionFeatureResult):
            raise MotionDetectorError(
                f"features must be a MotionFeatureResult, got {type(features).__name__}."
            )
        if preprocessed.window_id != features.window_id:
            raise MotionDetectorError(
                f"window_id mismatch: preprocessed={preprocessed.window_id!r}, "
                f"features={features.window_id!r}."
            )

        warnings: List[str] = list(preprocessed.quality_warnings)
        for w in features.quality_warnings:
            if w not in warnings:
                warnings.append(w)
        unavail: List[str] = list(features.unavailable_reasons)

        # Reject invalid / empty / faulted inputs and clear temporal history
        if (
            preprocessed.status != MotionStatus.VALID
            or features.extraction_status != MotionStatus.VALID
            or preprocessed.sample_count == 0
            or preprocessed.gap_count > 0
            or preprocessed.start_timestamp_sec is None
            or preprocessed.end_timestamp_sec is None
            or features.orientation_invariant_time is None
        ):
            had_history = len(self._history) > 0
            self.reset()
            effective_status = (
                MotionStatus.SENSOR_FAULT
                if (
                    preprocessed.status == MotionStatus.SENSOR_FAULT
                    or features.extraction_status == MotionStatus.SENSOR_FAULT
                )
                else MotionStatus.UNKNOWN
            )
            reason = (
                "INPUT_SENSOR_FAULT"
                if effective_status == MotionStatus.SENSOR_FAULT
                else "INPUT_UNKNOWN_OR_INCOMPLETE"
            )
            if reason not in unavail:
                unavail.append(reason)
            return self._unknown_result(
                window_id=preprocessed.window_id,
                input_status=effective_status,
                reason=reason,
                warnings=tuple(warnings),
                unavailable_reasons=tuple(unavail),
                discontinuity_reset=had_history,
            )

        start_ts = float(preprocessed.start_timestamp_sec)
        end_ts = float(preprocessed.end_timestamp_sec)

        # Check temporal continuity against previous valid window
        discontinuity_reset = False
        if self._history:
            prev = self._history[-1]
            if start_ts < prev.start_ts or (start_ts - prev.end_ts) > self.config.max_window_gap_sec:
                self.reset()
                discontinuity_reset = True
                warnings.append(
                    "Timestamp discontinuity detected between windows; temporal history reset."
                )

        tf = features.orientation_invariant_time
        ff = features.orientation_invariant_freq
        jf = preprocessed.jerk_features
        cfg = self.config

        mag_std = float(tf.std)
        mag_ptp = float(tf.peak_to_peak)
        mag_max = float(tf.max_val)
        jerk_max = float(jf.magnitude_max) if (jf.available and jf.magnitude_max is not None) else None
        dom_freq = float(ff.dominant_frequency_hz) if (ff.available and ff.dominant_frequency_hz is not None) else None
        spec_ent = float(ff.spectral_entropy) if (ff.available and ff.spectral_entropy is not None) else None

        features_used: Dict[str, Any] = {
            "start_timestamp_sec": start_ts,
            "end_timestamp_sec": end_ts,
            "mag_std": mag_std,
            "mag_ptp": mag_ptp,
            "mag_max": mag_max,
            "jerk_max": jerk_max,
            "dominant_frequency_hz": dom_freq,
            "spectral_entropy": spec_ent,
        }

        if jerk_max is None and "JERK_UNAVAILABLE" not in unavail:
            unavail.append("JERK_UNAVAILABLE")

        is_low_motion = (
            mag_std <= cfg.stationary_max_std
            and mag_ptp <= cfg.stationary_max_ptp
            and (jerk_max is None or jerk_max <= cfg.stationary_max_jerk)
        )
        has_high_peak = mag_max >= cfg.sudden_min_peak_accel
        has_high_ptp = mag_ptp >= cfg.sudden_min_ptp
        has_high_jerk = jerk_max is not None and jerk_max >= cfg.sudden_min_jerk
        is_sudden = has_high_peak or has_high_ptp or has_high_jerk

        is_impact_candidate = (
            mag_max >= cfg.fall_min_peak_accel
            and jerk_max is not None
            and jerk_max >= cfg.fall_min_jerk
        )

        # Periodic locomotion rules require valid frequency-domain evidence
        walking_match = (
            ff.available
            and dom_freq is not None
            and spec_ent is not None
            and cfg.walking_min_std <= mag_std <= cfg.walking_max_std
            and cfg.walking_min_freq_hz <= dom_freq <= cfg.walking_max_freq_hz
            and spec_ent <= cfg.walking_max_spectral_entropy
        )
        running_match = (
            ff.available
            and dom_freq is not None
            and spec_ent is not None
            and mag_std >= cfg.running_min_std
            and cfg.running_min_freq_hz <= dom_freq <= cfg.running_max_freq_hz
            and spec_ent <= cfg.running_max_spectral_entropy
        )

        # Contradictory evidence guard
        contradictory_low_and_high_freq = (
            is_low_motion
            and ff.available
            and dom_freq is not None
            and dom_freq >= cfg.walking_min_freq_hz
            and ff.spectral_energy is not None
            and ff.spectral_energy > 1.0
        )
        if (walking_match and running_match) or contradictory_low_and_high_freq:
            # Record non-impact entry without resetting continuity abruptly
            return self._unknown_result(
                window_id=preprocessed.window_id,
                input_status=preprocessed.status,
                reason="CONTRADICTORY_EVIDENCE",
                warnings=tuple(warnings),
                unavailable_reasons=tuple(unavail),
                discontinuity_reset=discontinuity_reset,
                features_used=features_used,
            )

        # Check for recent impact candidate followed by current low-motion window -> FALL_LIKE
        recent_impact: Optional[_HistoryEntry] = None
        if is_low_motion:
            for prev in reversed(self._history):
                elapsed = end_ts - prev.end_ts
                if elapsed > cfg.fall_low_motion_window_sec:
                    break
                if prev.is_impact_candidate:
                    recent_impact = prev
                    break

        # Compute contiguous low-motion duration from timestamps (never window counts)
        inactivity_span_sec = 0.0
        if is_low_motion:
            earliest_start = start_ts
            for prev in reversed(self._history):
                if not prev.is_low_motion:
                    break
                earliest_start = min(earliest_start, prev.start_ts)
            inactivity_span_sec = max(0.0, end_ts - earliest_start)
        features_used["inactivity_span_sec"] = inactivity_span_sec

        # Append current valid window to bounded history
        self._history.append(
            _HistoryEntry(
                window_id=preprocessed.window_id,
                start_ts=start_ts,
                end_ts=end_ts,
                is_low_motion=is_low_motion,
                is_impact_candidate=is_impact_candidate,
                impact_peak_accel=mag_max if is_impact_candidate else None,
                impact_jerk=jerk_max if is_impact_candidate else None,
            )
        )

        evidence: List[str] = []
        rules: List[str] = []
        score: float
        state: MotionState

        if recent_impact is not None:
            state = MotionState.FALL_LIKE
            rules.extend(("PRIOR_HIGH_ACCEL_AND_JERK_IMPACT", "SUBSEQUENT_LOW_MOTION"))
            evidence.extend(
                (
                    f"prior_impact_window={recent_impact.window_id}",
                    f"prior_peak_accel={recent_impact.impact_peak_accel:.2f}",
                    f"prior_jerk={recent_impact.impact_jerk:.2f}",
                    "subsequent_low_motion_detected",
                )
            )
            score = 0.70
            warnings.append(FALL_LIMITATION_CAVEAT)
            explanation = (
                "Heuristic FALL_LIKE indicator: prior window showed both high acceleration "
                "and large jerk followed by low motion (uncalibrated, not verified fall detection)."
            )
        elif is_sudden:
            state = MotionState.SUDDEN_MOVEMENT
            if has_high_peak:
                rules.append("HIGH_PEAK_ACCEL")
                evidence.append(f"mag_max={mag_max:.2f}>={cfg.sudden_min_peak_accel:.2f}")
            if has_high_ptp:
                rules.append("HIGH_PTP_ACCEL")
                evidence.append(f"mag_ptp={mag_ptp:.2f}>={cfg.sudden_min_ptp:.2f}")
            if has_high_jerk:
                rules.append("HIGH_JERK")
                evidence.append(f"jerk_max={jerk_max:.2f}>={cfg.sudden_min_jerk:.2f}")
            if is_impact_candidate:
                rules.append("IMPACT_CANDIDATE_AWAITING_FOLLOWUP")
                evidence.append("requires_subsequent_low_motion_for_fall_like")
            score = min(0.85, 0.45 + 0.15 * len(rules))
            explanation = (
                "Heuristic SUDDEN_MOVEMENT indicator from elevated acceleration/jerk "
                "(uncalibrated; insufficient alone for FALL_LIKE)."
            )
        elif running_match:
            state = MotionState.RUNNING
            rules.append("PERIODIC_HIGH_ENERGY_RUNNING_BAND")
            evidence.extend(
                (
                    f"mag_std={mag_std:.2f}>={cfg.running_min_std:.2f}",
                    f"dom_freq_hz={dom_freq:.2f}",
                    f"spectral_entropy={spec_ent:.2f}",
                )
            )
            score = 0.65
            explanation = (
                "Heuristic RUNNING indicator from periodic higher-frequency acceleration "
                "(uncalibrated)."
            )
        elif walking_match:
            state = MotionState.WALKING
            rules.append("PERIODIC_WALKING_BAND")
            evidence.extend(
                (
                    f"mag_std={mag_std:.2f}",
                    f"dom_freq_hz={dom_freq:.2f}",
                    f"spectral_entropy={spec_ent:.2f}",
                )
            )
            score = 0.60
            explanation = (
                "Heuristic WALKING indicator from periodic acceleration pattern "
                "(uncalibrated)."
            )
        elif is_low_motion and inactivity_span_sec >= cfg.prolonged_inactivity_sec:
            state = MotionState.PROLONGED_INACTIVITY
            rules.append("CONSECUTIVE_LOW_MOTION_DURATION")
            evidence.append(
                f"inactivity_span_sec={inactivity_span_sec:.2f}>={cfg.prolonged_inactivity_sec:.2f}"
            )
            warnings.append(DEVICE_INACTIVITY_CAVEAT)
            score = 0.55
            explanation = (
                "Heuristic PROLONGED_INACTIVITY indicator from timestamp-measured low device "
                "motion (does NOT prove person inactivity; uncalibrated)."
            )
        elif is_low_motion:
            state = MotionState.STATIONARY
            rules.append("LOW_MOTION_VARIABILITY")
            evidence.extend(
                (
                    f"mag_std={mag_std:.2f}<={cfg.stationary_max_std:.2f}",
                    f"mag_ptp={mag_ptp:.2f}<={cfg.stationary_max_ptp:.2f}",
                )
            )
            score = 0.50
            explanation = (
                "Heuristic STATIONARY indicator from low acceleration variability (uncalibrated)."
            )
        else:
            # Ambiguous / no rule matched (e.g., non-stationary without frequency features)
            return self._unknown_result(
                window_id=preprocessed.window_id,
                input_status=preprocessed.status,
                reason="INSUFFICIENT_OR_AMBIGUOUS_EVIDENCE",
                warnings=tuple(warnings),
                unavailable_reasons=tuple(unavail),
                discontinuity_reset=discontinuity_reset,
                features_used=features_used,
            )

        return MotionDetectionResult(
            window_id=preprocessed.window_id,
            state=state,
            input_status=preprocessed.status,
            heuristic_score=score,
            is_calibrated=False,
            evidence_indicators=tuple(evidence),
            triggered_rules=tuple(rules),
            features_used=features_used,
            quality_warnings=tuple(warnings),
            unavailable_reasons=tuple(unavail),
            discontinuity_reset=discontinuity_reset,
            explanation=explanation,
        )
