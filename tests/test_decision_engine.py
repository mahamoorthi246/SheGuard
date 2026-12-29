"""Unit tests for audio.decision_engine."""

from audio.decision_engine import DecisionEngine, FinalAssessment
from audio.playback_analyzer import PlaybackAssessment, PlaybackLabel
from audio.temporal_verifier import TemporalAssessment, TemporalState


def _playback(label: PlaybackLabel, p_score: float = 0.2, l_score: float = 0.2) -> PlaybackAssessment:
    return PlaybackAssessment(
        label=label,
        live_evidence=l_score,
        playback_evidence=p_score,
        cue_breakdown={},
        explanation="test playback",
        is_heuristic=True,
    )


def _temporal(state: TemporalState, agg: float, peak: float, consec: int = 0) -> TemporalAssessment:
    return TemporalAssessment(
        state=state,
        aggregated_evidence=agg,
        mean_evidence=agg,
        peak_evidence=peak,
        consecutive_distress_windows=consec,
        active_window_count=3,
        history=[],
    )


def test_normal_when_low_distress() -> None:
    engine = DecisionEngine()
    decision = engine.decide(
        top_predictions=[("Speech", 0.7)],
        distress_scores={"Screaming": 0.02},
        combined_distress_evidence=0.04,
        playback=_playback(PlaybackLabel.LIVE_LIKELY, p_score=0.1, l_score=0.6),
        temporal=_temporal(TemporalState.NORMAL, agg=0.04, peak=0.05),
    )
    assert decision.assessment == FinalAssessment.NORMAL
    assert decision.safety_override_applied is False


def test_high_distress_not_rejected_by_strong_playback_clues() -> None:
    engine = DecisionEngine()
    decision = engine.decide(
        top_predictions=[("Screaming", 0.88)],
        distress_scores={"Screaming": 0.88},
        combined_distress_evidence=0.88,
        playback=_playback(PlaybackLabel.PLAYBACK_LIKELY, p_score=0.85, l_score=0.05),
        temporal=_temporal(TemporalState.CONFIRMED_DISTRESS, agg=0.80, peak=0.88, consec=3),
    )
    assert decision.assessment == FinalAssessment.POSSIBLE_DISTRESS
    assert decision.safety_override_applied is True
    assert "playback" in decision.explanation.lower()


def test_single_window_high_distress_returns_uncertain_for_safety() -> None:
    engine = DecisionEngine()
    decision = engine.decide(
        top_predictions=[("Screaming", 0.72)],
        distress_scores={"Screaming": 0.72},
        combined_distress_evidence=0.72,
        playback=_playback(PlaybackLabel.PLAYBACK_LIKELY, p_score=0.80, l_score=0.05),
        temporal=_temporal(TemporalState.ELEVATED, agg=0.25, peak=0.72, consec=1),
    )
    assert decision.assessment == FinalAssessment.UNCERTAIN
    assert decision.safety_override_applied is True


def test_moderate_confirmed_distress_with_playback_returns_uncertain() -> None:
    engine = DecisionEngine()
    decision = engine.decide(
        top_predictions=[("Shout", 0.42)],
        distress_scores={"Shout": 0.42},
        combined_distress_evidence=0.42,
        playback=_playback(PlaybackLabel.PLAYBACK_LIKELY, p_score=0.70, l_score=0.10),
        temporal=_temporal(TemporalState.CONFIRMED_DISTRESS, agg=0.40, peak=0.44, consec=2),
    )
    assert decision.assessment == FinalAssessment.UNCERTAIN
    assert "playback" in decision.explanation.lower()


def test_confirmed_distress_live_returns_possible_distress() -> None:
    engine = DecisionEngine()
    decision = engine.decide(
        top_predictions=[("Screaming", 0.50)],
        distress_scores={"Screaming": 0.50},
        combined_distress_evidence=0.50,
        playback=_playback(PlaybackLabel.LIVE_LIKELY, p_score=0.10, l_score=0.65),
        temporal=_temporal(TemporalState.CONFIRMED_DISTRESS, agg=0.48, peak=0.52, consec=2),
    )
    assert decision.assessment == FinalAssessment.POSSIBLE_DISTRESS
