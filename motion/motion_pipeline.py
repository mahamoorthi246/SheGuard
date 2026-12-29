"""End-to-end orchestration layer for the SheGuard AI Motion Module.

Connects the existing validated components in chronological order without
duplicating their logic or modifying their thresholds:

    Raw IMU Samples -> IMUPreprocessor -> MotionFeatureExtractor
                    -> MotionDetector  -> MotionPipelineResult

Safety guarantees:
- Preserves ``UNKNOWN`` and ``SENSOR_FAULT`` states; never promotes missing or
  invalid data into a valid motion classification.
- Does not fabricate missing sensor values or treat missing windows as stationary.
- Preserves detector temporal history across consecutive valid batches and
  skips exact duplicate windows.
- Always marks outputs ``is_calibrated=False``.
- No SMS, SOS, calls, notifications, network calls, or Audio/Location integration.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from motion.config import MotionConfig
from motion.detector import MotionDetectionResult, MotionDetector
from motion.feature_extractor import MotionFeatureExtractor, MotionFeatureResult
from motion.preprocessor import IMUPreprocessor, PreprocessedMotionWindow
from motion.schema import IMUSample, MotionStatus, MotionWindow


class MotionPipelineError(ValueError):
    """Raised when MotionPipeline configuration is invalid."""


@dataclass(frozen=True)
class MotionPipelineResult:
    """Immutable end-to-end result returned by ``MotionPipeline``."""

    status: MotionStatus
    window_count: int
    preprocessed_windows: Tuple[PreprocessedMotionWindow, ...]
    feature_results: Tuple[MotionFeatureResult, ...]
    detection_results: Tuple[MotionDetectionResult, ...]
    warnings: Tuple[str, ...]
    error: Optional[str] = None
    discontinuity_detected: bool = False
    is_calibrated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the pipeline result into fresh JSON-friendly dicts."""
        return {
            "status": self.status.value,
            "window_count": self.window_count,
            "is_calibrated": False,
            "discontinuity_detected": self.discontinuity_detected,
            "error": self.error,
            "warnings": list(self.warnings),
            "preprocessed_windows": [w.to_dict() for w in self.preprocessed_windows],
            "feature_results": [f.to_dict() for f in self.feature_results],
            "detection_results": [d.to_dict() for d in self.detection_results],
        }


def _aggregate_status(
    preprocessed_windows: List[PreprocessedMotionWindow],
    detection_results: List[MotionDetectionResult],
    error: Optional[str],
) -> MotionStatus:
    if error is not None or not preprocessed_windows:
        return MotionStatus.UNKNOWN
    if any(
        w.status == MotionStatus.SENSOR_FAULT or d.input_status == MotionStatus.SENSOR_FAULT
        for w, d in zip(preprocessed_windows, detection_results)
    ):
        return MotionStatus.SENSOR_FAULT
    if all(
        w.status == MotionStatus.VALID and d.input_status == MotionStatus.VALID
        for w, d in zip(preprocessed_windows, detection_results)
    ):
        return MotionStatus.VALID
    return MotionStatus.UNKNOWN


class MotionPipeline:
    """Orchestrates preprocessing, feature extraction, and rule-based detection."""

    def __init__(
        self,
        config: MotionConfig = MotionConfig(),
        preprocessor: Optional[IMUPreprocessor] = None,
        feature_extractor: Optional[MotionFeatureExtractor] = None,
        detector: Optional[MotionDetector] = None,
    ) -> None:
        if not isinstance(config, MotionConfig):
            raise MotionPipelineError(
                f"config must be a MotionConfig instance, got {type(config).__name__}."
            )
        self.config = config
        self.preprocessor = preprocessor if preprocessor is not None else IMUPreprocessor(config=config)
        self.feature_extractor = feature_extractor if feature_extractor is not None else MotionFeatureExtractor()
        self.detector = detector if detector is not None else MotionDetector()
        self._window_seq: int = 0
        self._last_window_span: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        """Reset pipeline duplicate tracking and detector temporal history."""
        self._last_window_span = None
        self.detector.reset()

    def process_samples(
        self,
        samples: Iterable[IMUSample],
        reset_temporal: bool = False,
    ) -> MotionPipelineResult:
        """Process a chronological batch of raw ``IMUSample`` records end-to-end."""
        if reset_temporal:
            self.reset()

        warnings: List[str] = []
        try:
            raw_windows = self.preprocessor.segment_windows(samples)
        except Exception as exc:
            self.reset()
            err = f"{type(exc).__name__}: {exc}"
            return MotionPipelineResult(
                status=MotionStatus.UNKNOWN,
                window_count=0,
                preprocessed_windows=(),
                feature_results=(),
                detection_results=(),
                warnings=(f"Input validation/segmentation failed: {err}",),
                error=err,
                discontinuity_detected=True,
                is_calibrated=False,
            )

        if not raw_windows:
            warnings.append("Empty IMU sample batch; no windows produced.")
            return MotionPipelineResult(
                status=MotionStatus.UNKNOWN,
                window_count=0,
                preprocessed_windows=(),
                feature_results=(),
                detection_results=(),
                warnings=tuple(warnings),
                error=None,
                discontinuity_detected=False,
                is_calibrated=False,
            )

        # Ensure chronological order by first timestamp when present
        ordered_windows = sorted(
            raw_windows,
            key=lambda w: w.start_timestamp_sec if w.start_timestamp_sec is not None else -1.0,
        )

        # Re-assign globally unique sequential window_ids across batches
        unique_windows: List[MotionWindow] = []
        for win in ordered_windows:
            span = (
                (float(win.start_timestamp_sec), float(win.end_timestamp_sec))
                if (win.start_timestamp_sec is not None and win.end_timestamp_sec is not None)
                else None
            )
            if span is not None and span == self._last_window_span:
                warnings.append(
                    f"Skipped duplicate window spanning [{span[0]:.4f}, {span[1]:.4f}]s."
                )
                continue
            unique_id = f"pipe_w_{self._window_seq:04d}"
            self._window_seq += 1
            unique_windows.append(
                MotionWindow(
                    window_id=unique_id,
                    samples=win.samples,
                    config=win.config,
                    forced_status=win.forced_status,
                )
            )
            if span is not None:
                self._last_window_span = span

        return self._run_windows(unique_windows, initial_warnings=warnings)

    def process_window(
        self,
        window: MotionWindow,
        reset_temporal: bool = False,
    ) -> MotionPipelineResult:
        """Process a single pre-built ``MotionWindow`` (e.g., ``SENSOR_FAULT`` test input)."""
        if reset_temporal:
            self.reset()
        if not isinstance(window, MotionWindow):
            self.reset()
            err = f"MotionPipelineError: window must be a MotionWindow, got {type(window).__name__}."
            return MotionPipelineResult(
                status=MotionStatus.UNKNOWN,
                window_count=0,
                preprocessed_windows=(),
                feature_results=(),
                detection_results=(),
                warnings=(err,),
                error=err,
                discontinuity_detected=True,
                is_calibrated=False,
            )
        return self._run_windows([window], initial_warnings=[])

    def _run_windows(
        self,
        windows: List[MotionWindow],
        initial_warnings: List[str],
    ) -> MotionPipelineResult:
        prep_list: List[PreprocessedMotionWindow] = []
        feat_list: List[MotionFeatureResult] = []
        det_list: List[MotionDetectionResult] = []
        warnings: List[str] = list(initial_warnings)
        discontinuity = False
        error: Optional[str] = None

        for win in windows:
            try:
                prep = self.preprocessor.process_window(win)
                feat = self.feature_extractor.extract(win, preprocessed=prep)
                det = self.detector.evaluate(prep, feat)
            except Exception as exc:
                self.reset()
                error = f"{type(exc).__name__}: {exc}"
                warnings.append(f"Processing failed on window '{win.window_id}': {error}")
                discontinuity = True
                break

            prep_list.append(prep)
            feat_list.append(feat)
            det_list.append(det)
            if det.discontinuity_reset or prep.gap_count > 0:
                discontinuity = True
            for w_msg in det.quality_warnings:
                if w_msg not in warnings:
                    warnings.append(w_msg)

        status = _aggregate_status(prep_list, det_list, error)
        return MotionPipelineResult(
            status=status,
            window_count=len(det_list),
            preprocessed_windows=tuple(prep_list),
            feature_results=tuple(feat_list),
            detection_results=tuple(det_list),
            warnings=tuple(warnings),
            error=error,
            discontinuity_detected=discontinuity,
            is_calibrated=False,
        )
