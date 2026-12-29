"""Unit and regression tests for audio.playback_analyzer."""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from audio.acoustic_analyzer import AcousticAnalyzer
from audio.audio_preprocessor import AudioPreprocessor
from audio.decision_engine import DecisionEngine, FinalAssessment
from audio.playback_analyzer import (
    PlaybackAnalyzer,
    PlaybackLabel,
)
from audio.temporal_verifier import TemporalAssessment, TemporalState


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _base_features(**overrides: Any) -> Dict[str, Any]:
    features: Dict[str, Any] = {
        "is_silent": False,
        "rms_mean": 0.15,
        "spectral_flatness_mean": 0.025,
        "crest_factor": 4.5,
        "dynamic_range_db": 20.0,
        "low_band_energy_ratio": 0.02,
        "mid_band_energy_ratio": 0.97,
        "high_band_energy_ratio": 0.002,
        "reverb": {
            "available": False,
            "num_valid_offsets": 0,
            "decay_slope_db_per_sec": None,
            "tail_energy_ratio": None,
            "estimated_decay_time_sec": None,
            "peak_position_ratio": None,
            "reason": "No valid isolated sound-offset decay region found.",
        },
    }
    features.update(overrides)
    return features


def test_silent_audio_is_uncertain() -> None:
    result = PlaybackAnalyzer().analyze(_base_features(is_silent=True, rms_mean=0.0))
    assert result.label == PlaybackLabel.UNCERTAIN
    assert result.is_heuristic is True
    assert "insufficient" in result.explanation.lower() or "silent" in result.explanation.lower()


def test_narrowband_harmonic_speech_does_not_trigger_playback() -> None:
    """Low bass, low treble, and harmonic low flatness must NOT cause PLAYBACK_LIKELY."""
    features = _base_features(
        low_band_energy_ratio=0.002,
        high_band_energy_ratio=0.0005,
        spectral_flatness_mean=0.012,
        crest_factor=4.8,
    )
    result = PlaybackAnalyzer().analyze(features)

    assert result.label != PlaybackLabel.PLAYBACK_LIKELY
    assert result.playback_evidence == 0.0


def test_missing_live_evidence_does_not_become_playback_evidence() -> None:
    """Neutral crest factor and unavailable reverb must not add playback evidence."""
    result = PlaybackAnalyzer().analyze(_base_features(crest_factor=3.5))
    assert result.label == PlaybackLabel.UNCERTAIN
    assert result.playback_evidence == 0.0
    assert result.live_evidence == 0.0


def test_insufficient_available_evidence_returns_uncertain() -> None:
    features = _base_features(crest_factor=None)
    result = PlaybackAnalyzer().analyze(features)
    assert result.label == PlaybackLabel.UNCERTAIN
    assert result.live_evidence == 0.0
    assert result.playback_evidence == 0.0


def test_playback_like_features_yield_playback_likely() -> None:
    features = _base_features(
        crest_factor=2.0,
        reverb={
            "available": True,
            "num_valid_offsets": 2,
            "decay_slope_db_per_sec": -10.0,
            "tail_energy_ratio": 0.60,
        },
    )
    result = PlaybackAnalyzer().analyze(features)

    assert result.label == PlaybackLabel.PLAYBACK_LIKELY
    assert result.playback_evidence > result.live_evidence
    assert result.is_heuristic is True
    assert len(result.cue_breakdown) == 5


def test_live_like_features_yield_live_likely() -> None:
    features = _base_features(
        crest_factor=8.0,
        reverb={
            "available": True,
            "num_valid_offsets": 2,
            "decay_slope_db_per_sec": -55.0,
            "tail_energy_ratio": 0.05,
        },
    )
    result = PlaybackAnalyzer().analyze(features)

    assert result.label == PlaybackLabel.LIVE_LIKELY
    assert result.live_evidence > result.playback_evidence


def test_scores_are_flagged_as_uncalibrated_heuristics() -> None:
    data = PlaybackAnalyzer().analyze(_base_features()).to_dict()
    assert data["is_heuristic"] is True
    assert "calibrated" in data["disclaimer"].lower()


def test_continuous_synthetic_speech_like_signal_not_playback_likely() -> None:
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    # Multi-harmonic voiced signal modulated like continuous syllables
    carrier = (
        0.5 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    mod = (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)) ** 2
    wav = (0.5 * carrier * mod).astype(np.float32)

    features = AcousticAnalyzer().analyze(wav, sample_rate=sr)
    result = PlaybackAnalyzer().analyze(features)

    assert result.label != PlaybackLabel.PLAYBACK_LIKELY


def test_real_phone_live_recordings_not_classified_playback_likely() -> None:
    pre = AudioPreprocessor()
    ac = AcousticAnalyzer()
    pb = PlaybackAnalyzer()

    for filename in ("aud.wav", "aud2.wav"):
        wav_path = PROJECT_ROOT / "datasets" / "live" / filename
        if not wav_path.exists():
            pytest.skip(f"Local sample not present: {wav_path}")
        audio = pre.process_file(wav_path)
        features = ac.analyze(audio.waveform, audio.sample_rate)
        result = pb.analyze(features)
        assert result.label != PlaybackLabel.PLAYBACK_LIKELY, (
            f"{filename} was misclassified as {result.label.value} "
            f"(pb={result.playback_evidence:.3f}, live={result.live_evidence:.3f})"
        )


def test_strong_distress_still_preserved_with_playback_like_cues() -> None:
    pb_result = PlaybackAnalyzer().analyze(
        _base_features(
            crest_factor=2.0,
            reverb={
                "available": True,
                "num_valid_offsets": 2,
                "decay_slope_db_per_sec": -10.0,
                "tail_energy_ratio": 0.65,
            },
        )
    )
    assert pb_result.label == PlaybackLabel.PLAYBACK_LIKELY

    temporal = TemporalAssessment(
        state=TemporalState.CONFIRMED_DISTRESS,
        aggregated_evidence=0.80,
        mean_evidence=0.80,
        peak_evidence=0.88,
        consecutive_distress_windows=3,
        active_window_count=3,
        history=[],
    )
    decision = DecisionEngine().decide(
        top_predictions=[("Screaming", 0.88)],
        distress_scores={"Screaming": 0.88},
        combined_distress_evidence=0.88,
        playback=pb_result,
        temporal=temporal,
    )
    assert decision.assessment == FinalAssessment.POSSIBLE_DISTRESS
    assert decision.safety_override_applied is True
