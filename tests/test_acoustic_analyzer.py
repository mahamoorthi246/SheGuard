"""Unit tests for audio.acoustic_analyzer using synthetic signals."""

import numpy as np
import pytest

from audio.acoustic_analyzer import AcousticAnalysisError, AcousticAnalyzer


def _sine(freq: float, duration: float, sr: int = 16000, amp: float = 0.5) -> np.ndarray:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_extract_features_structure_and_values() -> None:
    wav = _sine(600.0, 1.0, 16000, amp=0.5)
    analyzer = AcousticAnalyzer()

    features = analyzer.analyze(wav, sample_rate=16000)

    required_keys = {
        "rms_mean",
        "rms_std",
        "rms_max",
        "spectral_centroid_mean",
        "spectral_centroid_std",
        "spectral_flatness_mean",
        "spectral_flatness_std",
        "spectral_contrast_mean",
        "spectral_contrast_std",
        "mfcc_mean",
        "mfcc_std",
        "zcr_mean",
        "zcr_std",
        "crest_factor",
        "dynamic_range_db",
        "low_band_energy_ratio",
        "mid_band_energy_ratio",
        "high_band_energy_ratio",
        "reverb",
        "is_silent",
        "duration_sec",
        "sample_rate",
    }
    assert required_keys.issubset(features.keys())
    assert features["is_silent"] is False
    assert len(features["mfcc_mean"]) == 13
    assert len(features["mfcc_std"]) == 13
    assert len(features["spectral_contrast_mean"]) == 6  # 5 valid bands at 16 kHz + 1
    assert features["spectral_centroid_mean"] == pytest.approx(600.0, abs=150.0)
    assert features["rms_mean"] > 0.1


def test_extract_features_silence() -> None:
    silence = np.zeros(16000, dtype=np.float32)
    analyzer = AcousticAnalyzer()

    features = analyzer.analyze(silence, sample_rate=16000)

    assert features["is_silent"] is True
    assert features["rms_mean"] == pytest.approx(0.0, abs=1e-8)
    assert features["reverb"]["available"] is False
    assert features["reverb"]["decay_slope_db_per_sec"] is None


def test_reverb_analysis_distinguishes_decaying_vs_sustained() -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(sr).astype(np.float32)

    fast_decay = noise * np.exp(-12.0 * t)
    slow_decay = noise * np.exp(-4.0 * t)

    analyzer = AcousticAnalyzer()
    reverb_fast = analyzer.analyze_reverberation(fast_decay, sample_rate=sr)
    reverb_slow = analyzer.analyze_reverberation(slow_decay, sample_rate=sr)

    assert reverb_fast["available"] is True
    assert reverb_slow["available"] is True
    assert reverb_fast["decay_slope_db_per_sec"] < reverb_slow["decay_slope_db_per_sec"]
    assert reverb_slow["tail_energy_ratio"] > reverb_fast["tail_energy_ratio"]


def test_reverb_unavailable_on_steady_continuous_signal() -> None:
    sr = 16000
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    steady = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    reverb = AcousticAnalyzer().analyze_reverberation(steady, sample_rate=sr)
    assert reverb["available"] is False
    assert reverb["decay_slope_db_per_sec"] is None
    assert reverb["num_valid_offsets"] == 0


def test_short_clip_handled_safely() -> None:
    short = _sine(440.0, 0.015, 16000)
    analyzer = AcousticAnalyzer()

    features = analyzer.analyze(short, sample_rate=16000)

    assert np.isfinite(features["rms_mean"])
    assert np.isfinite(features["spectral_centroid_mean"])
    assert "reverb" in features


def test_invalid_inputs_raise() -> None:
    analyzer = AcousticAnalyzer()

    with pytest.raises(AcousticAnalysisError):
        analyzer.analyze(np.array([], dtype=np.float32), sample_rate=16000)

    with pytest.raises(AcousticAnalysisError):
        analyzer.analyze(np.zeros(1000, dtype=np.float32), sample_rate=0)

    bad = np.array([0.0, np.inf, 0.2] * 200, dtype=np.float32)
    with pytest.raises(AcousticAnalysisError):
        analyzer.analyze(bad, sample_rate=16000)
