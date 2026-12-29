"""Decision engine combining YAMNet distress, playback clues, and temporal evidence.

Safety principle: A high distress score must NEVER be rejected solely because
playback clues are strong. When distress evidence is high and playback clues
are strong, the engine preserves the alert (POSSIBLE_DISTRESS when temporally
confirmed, or UNCERTAIN when only briefly observed) and documents the caution.
"""

from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any, Dict, List, Tuple

from audio.config import DecisionConfig
from audio.playback_analyzer import PlaybackAssessment, PlaybackLabel
from audio.temporal_verifier import TemporalAssessment, TemporalState


logger = logging.getLogger(__name__)


class FinalAssessment(str, Enum):
    """Safe final audio assessment produced by the decision engine."""

    NORMAL = "NORMAL"
    POSSIBLE_DISTRESS = "POSSIBLE_DISTRESS"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class DecisionResult:
    """Structured final decision with full supporting evidence and explanation."""

    assessment: FinalAssessment
    combined_distress_evidence: float
    distress_scores: Dict[str, float]
    top_predictions: List[Tuple[str, float]]
    playback_assessment: PlaybackAssessment
    temporal_assessment: TemporalAssessment
    safety_override_applied: bool
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize decision result to a JSON-friendly dictionary."""
        return {
            "assessment": self.assessment.value,
            "combined_distress_evidence": float(self.combined_distress_evidence),
            "distress_scores": {k: float(v) for k, v in self.distress_scores.items()},
            "top_predictions": [
                {"label": label, "score": float(score)}
                for label, score in self.top_predictions
            ],
            "playback_assessment": self.playback_assessment.to_dict(),
            "temporal_assessment": self.temporal_assessment.to_dict(),
            "safety_override_applied": bool(self.safety_override_applied),
            "explanation": self.explanation,
        }


class DecisionEngine:
    """Combines sound-event detection, heuristic playback analysis, and temporal evidence."""

    def __init__(self, config: DecisionConfig = DecisionConfig()) -> None:
        self.config = config

    def decide(
        self,
        top_predictions: List[Tuple[str, float]],
        distress_scores: Dict[str, float],
        combined_distress_evidence: float,
        playback: PlaybackAssessment,
        temporal: TemporalAssessment,
    ) -> DecisionResult:
        """Produce a safe final assessment with a human-readable explanation."""
        cfg = self.config
        top_label = top_predictions[0][0] if top_predictions else "None"
        top_score = top_predictions[0][1] if top_predictions else 0.0
        strong_playback_clues = (
            playback.label == PlaybackLabel.PLAYBACK_LIKELY
            and playback.playback_evidence >= cfg.playback_caution_threshold
        )
        high_distress = (
            combined_distress_evidence >= cfg.high_distress_override_threshold
            or temporal.peak_evidence >= cfg.high_distress_override_threshold
        )

        reasons: List[str] = [
            f"Top sound class: '{top_label}' ({top_score:.3f}).",
            f"Combined distress evidence: {combined_distress_evidence:.3f} "
            f"(temporal peak={temporal.peak_evidence:.3f}, "
            f"aggregated={temporal.aggregated_evidence:.3f}, "
            f"state={temporal.state.value}, "
            f"consecutive_windows={temporal.consecutive_distress_windows}).",
            f"Playback heuristic: {playback.label.value} "
            f"(live={playback.live_evidence:.3f}, playback={playback.playback_evidence:.3f}).",
        ]

        safety_override = False

        if temporal.state == TemporalState.CONFIRMED_DISTRESS:
            if high_distress and strong_playback_clues:
                assessment = FinalAssessment.POSSIBLE_DISTRESS
                safety_override = True
                reasons.append(
                    "Safety override applied: strong distress evidence was confirmed across "
                    "multiple windows, so strong playback clues do NOT suppress the alert."
                )
            elif strong_playback_clues:
                assessment = FinalAssessment.UNCERTAIN
                reasons.append(
                    "Moderate distress evidence was confirmed alongside strong playback clues; "
                    "returning UNCERTAIN for human/downstream review rather than discarding."
                )
            else:
                assessment = FinalAssessment.POSSIBLE_DISTRESS
                reasons.append(
                    "Distress evidence was confirmed across multiple consecutive windows "
                    "without overriding counter-evidence."
                )
        elif high_distress:
            assessment = FinalAssessment.UNCERTAIN
            safety_override = strong_playback_clues
            reasons.append(
                "High distress evidence occurred without multi-window confirmation; returning "
                "UNCERTAIN instead of NORMAL to avoid missing a brief genuine distress event."
            )
            if strong_playback_clues:
                reasons.append(
                    "Safety override applied: strong playback clues did NOT reject high distress evidence."
                )
        elif (
            temporal.state == TemporalState.ELEVATED
            or combined_distress_evidence >= cfg.uncertain_distress_threshold
        ):
            assessment = FinalAssessment.UNCERTAIN
            reasons.append(
                "Elevated or single-window distress evidence observed below confirmation criteria; "
                "returning UNCERTAIN to guard against one-window false alarms while staying cautious."
            )
        else:
            assessment = FinalAssessment.NORMAL
            reasons.append(
                "Low distress evidence across analyzed windows; assessment is NORMAL."
            )

        return DecisionResult(
            assessment=assessment,
            combined_distress_evidence=float(combined_distress_evidence),
            distress_scores=dict(distress_scores),
            top_predictions=list(top_predictions),
            playback_assessment=playback,
            temporal_assessment=temporal,
            safety_override_applied=safety_override,
            explanation=" ".join(reasons),
        )
