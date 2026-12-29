"""Configuration dataclasses for the SheGuard AI audio intelligence pipeline.

All tunable thresholds and signal-processing parameters live here so core logic
remains cleanly decoupled from configuration and easy to test or calibrate.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_YAMNET_CACHE_DIR: Path = PROJECT_ROOT / "models" / "yamnet_cache"
DEFAULT_YAMNET_MODEL_URL: str = "https://tfhub.dev/google/yamnet/1"


@dataclass(frozen=True)
class PreprocessorConfig:
    """Parameters for audio loading, normalization, and window segmentation."""

    target_sample_rate: int = 16000
    window_duration_sec: float = 0.96  # Matches YAMNet's ~0.96 s analysis frame
    hop_duration_sec: float = 0.48
    normalize: bool = True
    target_peak: float = 0.95
    silence_rms_threshold: float = 1e-4
    min_duration_sec: float = 0.1
    pad_short_clips: bool = True
    supported_extensions: Tuple[str, ...] = (".wav",)


@dataclass(frozen=True)
class AcousticConfig:
    """Parameters for Librosa acoustic feature and reverberation extraction."""

    sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 256
    n_mfcc: int = 13
    n_contrast_bands: int = 6
    contrast_fmin: float = 200.0
    silence_rms_threshold: float = 1e-4
    min_samples_for_features: int = 64
    reverb_energy_decay_db: float = 20.0
    high_freq_cutoff_hz: float = 6000.0
    low_freq_cutoff_hz: float = 200.0


@dataclass(frozen=True)
class YAMNetConfig:
    """Parameters for pretrained YAMNet loading and class scoring."""

    model_url: str = DEFAULT_YAMNET_MODEL_URL
    cache_dir: str = str(DEFAULT_YAMNET_CACHE_DIR)
    sample_rate: int = 16000
    top_k: int = 10
    distress_labels: Tuple[str, ...] = (
        "Screaming",
        "Crying, sobbing",
        "Wail, moan",
        "Whimper",
        "Shout",
        "Yell",
        "Bellow",
        "Groan",
        "Gasp",
        "Pant",
    )
    context_labels: Tuple[str, ...] = (
        "Speech",
        "Music",
        "Singing",
        "Laughter",
        "Silence",
        "Noise",
        "Television",
        "Radio",
    )


@dataclass(frozen=True)
class PlaybackConfig:
    """Heuristic thresholds for cautious, non-complementary playback analysis.

    IMPORTANT: Scores produced from these thresholds are uncalibrated heuristic
    evidence indicators, NOT calibrated probabilities. Acoustic features alone
    cannot reliably prove whether a sound is live or played back from a speaker.

    Key design rule:
    - Positive ``live_evidence`` and positive ``playback_evidence`` are scored
      independently. Missing live evidence MUST NOT automatically become
      playback evidence.
    - Features that are unreliable for phone-microphone speech (low-band energy,
      high-band energy, spectral flatness) are computed and reported for
      diagnostics, but excluded from decision scoring by default until paired
      real-world live/playback data validates them.
    """

    # Sub-band energy ratio thresholds (diagnostic only by default for phone speech)
    low_band_rolloff_playback_threshold: float = 0.01
    low_band_rolloff_live_threshold: float = 0.12
    high_band_rolloff_playback_threshold: float = 0.0005
    high_band_rolloff_live_threshold: float = 0.03

    # Reverberation / local sound-offset decay heuristics
    reverb_decay_slope_playback_threshold: float = -16.0  # dB/s (very smeared/slow offset decay)
    reverb_decay_slope_live_threshold: float = -35.0      # dB/s (crisp offset decay)
    reverb_tail_ratio_playback_threshold: float = 0.40

    # Spectral flatness (diagnostic only by default; harmonic speech is naturally low)
    flatness_low_threshold: float = 0.008
    flatness_high_threshold: float = 0.12

    # Dynamic range / crest factor (conservative supporting cue)
    # Normal phone speech easily spans 4.0-10.0; only heavily squashed signals
    # (< 2.5) add weak playback evidence.
    crest_factor_compressed_threshold: float = 2.5
    crest_factor_neutral_low: float = 3.5
    crest_factor_live_threshold: float = 6.0

    # Feature participation flags (documented per feature in playback_analyzer.py)
    enabled_cues: Dict[str, bool] = field(
        default_factory=lambda: {
            "reverb_decay": True,
            "dynamic_range": True,
            "low_band_rolloff": False,
            "high_band_rolloff": False,
            "spectral_flatness": False,
        }
    )

    # Relative weights among enabled/available cues
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "reverb_decay": 0.60,
            "dynamic_range": 0.40,
            "low_band_rolloff": 0.0,
            "high_band_rolloff": 0.0,
            "spectral_flatness": 0.0,
        }
    )

    # Cautious decision thresholds: require BOTH positive evidence AND margin
    min_positive_evidence: float = 0.45
    decision_margin: float = 0.25
    min_active_rms: float = 1e-3
    min_available_weight: float = 0.40


@dataclass(frozen=True)
class TemporalConfig:
    """Parameters for multi-window rolling verification and hysteresis."""

    history_size: int = 5
    min_windows_for_confirmation: int = 2
    window_distress_threshold: float = 0.35
    aggregated_distress_threshold: float = 0.30
    uncertain_distress_threshold: float = 0.15
    hysteresis_release_threshold: float = 0.20
    consecutive_required: int = 2
    recency_decay: float = 0.85


@dataclass(frozen=True)
class DecisionConfig:
    """Thresholds combining YAMNet distress, playback clues, and temporal evidence."""

    high_distress_override_threshold: float = 0.55
    possible_distress_threshold: float = 0.35
    uncertain_distress_threshold: float = 0.15
    playback_caution_threshold: float = 0.55


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration bundle for the complete AudioPipeline."""

    preprocessor: PreprocessorConfig = field(default_factory=PreprocessorConfig)
    acoustic: AcousticConfig = field(default_factory=AcousticConfig)
    yamnet: YAMNetConfig = field(default_factory=YAMNetConfig)
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
