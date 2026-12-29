"""End-to-end SheGuard AI audio intelligence pipeline.

Integrates preprocessing, Librosa acoustic analysis, pretrained YAMNet
sound-event detection, rule-based live vs. playback heuristics, temporal
verification, and the safety-first decision engine.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from audio.acoustic_analyzer import AcousticAnalyzer
from audio.audio_preprocessor import AudioPreprocessor, PreprocessedAudio
from audio.config import PipelineConfig
from audio.decision_engine import DecisionEngine, DecisionResult
from audio.playback_analyzer import PlaybackAnalyzer, PlaybackAssessment
from audio.temporal_verifier import TemporalAssessment, TemporalVerifier
from audio.yamnet_detector import YAMNetDetector, YAMNetPrediction


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    """Structured end-to-end result returned by AudioPipeline."""

    source_path: str
    duration_sec: float
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    is_silent: bool
    num_windows: int
    top_predictions: List[Tuple[str, float]]
    distress_scores: Dict[str, float]
    combined_distress_evidence: float
    acoustic_features: Dict[str, Any]
    playback_assessment: PlaybackAssessment
    temporal_assessment: TemporalAssessment
    decision: DecisionResult

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the complete pipeline result to a JSON-friendly dictionary."""
        return {
            "source_path": self.source_path,
            "duration_sec": float(self.duration_sec),
            "sample_rate": int(self.sample_rate),
            "original_sample_rate": int(self.original_sample_rate),
            "original_channels": int(self.original_channels),
            "is_silent": bool(self.is_silent),
            "num_windows": int(self.num_windows),
            "top_predictions": [
                {"label": label, "score": float(score)}
                for label, score in self.top_predictions
            ],
            "distress_scores": {k: float(v) for k, v in self.distress_scores.items()},
            "combined_distress_evidence": float(self.combined_distress_evidence),
            "acoustic_features": self.acoustic_features,
            "playback_assessment": self.playback_assessment.to_dict(),
            "temporal_assessment": self.temporal_assessment.to_dict(),
            "final_assessment": self.decision.assessment.value,
            "safety_override_applied": bool(self.decision.safety_override_applied),
            "explanation": self.decision.explanation,
        }


class AudioPipeline:
    """Orchestrates all six SheGuard AI audio intelligence modules."""

    def __init__(
        self,
        config: PipelineConfig = PipelineConfig(),
        preprocessor: Optional[AudioPreprocessor] = None,
        acoustic_analyzer: Optional[AcousticAnalyzer] = None,
        yamnet_detector: Optional[YAMNetDetector] = None,
        playback_analyzer: Optional[PlaybackAnalyzer] = None,
        temporal_verifier: Optional[TemporalVerifier] = None,
        decision_engine: Optional[DecisionEngine] = None,
    ) -> None:
        self.config = config
        self.preprocessor = preprocessor or AudioPreprocessor(config.preprocessor)
        self.acoustic_analyzer = acoustic_analyzer or AcousticAnalyzer(config.acoustic)
        self.yamnet_detector = yamnet_detector or YAMNetDetector(config.yamnet)
        self.playback_analyzer = playback_analyzer or PlaybackAnalyzer(config.playback)
        self.temporal_verifier = temporal_verifier or TemporalVerifier(config.temporal)
        self.decision_engine = decision_engine or DecisionEngine(config.decision)

    def analyze_file(
        self,
        file_path: Union[str, Path],
        reset_temporal: bool = True,
    ) -> PipelineResult:
        """Analyze a WAV file end-to-end and return a structured PipelineResult."""
        preprocessed = self.preprocessor.process_file(file_path)
        return self._run_on_preprocessed(preprocessed, reset_temporal=reset_temporal)

    def analyze_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        source_path: str = "<memory>",
        reset_temporal: bool = True,
    ) -> PipelineResult:
        """Analyze an in-memory waveform end-to-end and return a PipelineResult."""
        preprocessed = self.preprocessor.process_waveform(
            waveform,
            sample_rate=sample_rate,
            source_path=source_path,
        )
        return self._run_on_preprocessed(preprocessed, reset_temporal=reset_temporal)

    def _run_on_preprocessed(
        self,
        audio: PreprocessedAudio,
        reset_temporal: bool,
    ) -> PipelineResult:
        if reset_temporal:
            self.temporal_verifier.reset()

        # Clip-level acoustic features and heuristic playback assessment
        clip_features = self.acoustic_analyzer.analyze(audio.waveform, audio.sample_rate)
        clip_playback = self.playback_analyzer.analyze(clip_features)

        # Clip-level YAMNet prediction (when audio is active)
        window_predictions: List[YAMNetPrediction] = []
        temporal_assessment: Optional[TemporalAssessment] = None

        for window in audio.windows:
            if window.is_silent:
                distress_ev = 0.0
                pb_label = "UNCERTAIN"
            else:
                w_pred = self.yamnet_detector.predict(window.waveform, audio.sample_rate)
                window_predictions.append(w_pred)
                distress_ev = w_pred.combined_distress_evidence
                w_features = self.acoustic_analyzer.analyze(window.waveform, audio.sample_rate)
                w_playback = self.playback_analyzer.analyze(w_features)
                pb_label = w_playback.label.value

            temporal_assessment = self.temporal_verifier.update(
                window_index=window.index,
                start_sec=window.start_sec,
                end_sec=window.end_sec,
                distress_evidence=distress_ev,
                playback_label=pb_label,
                is_silent=window.is_silent,
            )

        assert temporal_assessment is not None

        if audio.is_silent or not window_predictions:
            top_predictions: List[Tuple[str, float]] = [("Silence", 1.0)] if audio.is_silent else []
            distress_scores: Dict[str, float] = {}
            combined_distress = 0.0
        else:
            clip_pred = self.yamnet_detector.predict(audio.waveform, audio.sample_rate)
            top_predictions = clip_pred.top_predictions
            distress_scores = clip_pred.distress_scores
            combined_distress = clip_pred.combined_distress_evidence

        decision = self.decision_engine.decide(
            top_predictions=top_predictions,
            distress_scores=distress_scores,
            combined_distress_evidence=combined_distress,
            playback=clip_playback,
            temporal=temporal_assessment,
        )

        logger.info(
            "Processed '%s' (%d windows): assessment=%s",
            audio.source_path,
            len(audio.windows),
            decision.assessment.value,
        )

        return PipelineResult(
            source_path=audio.source_path,
            duration_sec=audio.duration_sec,
            sample_rate=audio.sample_rate,
            original_sample_rate=audio.original_sample_rate,
            original_channels=audio.original_channels,
            is_silent=audio.is_silent,
            num_windows=len(audio.windows),
            top_predictions=top_predictions,
            distress_scores=distress_scores,
            combined_distress_evidence=combined_distress,
            acoustic_features=clip_features,
            playback_assessment=clip_playback,
            temporal_assessment=temporal_assessment,
            decision=decision,
        )
