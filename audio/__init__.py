"""SheGuard AI audio intelligence package."""

from audio.acoustic_analyzer import AcousticAnalysisError, AcousticAnalyzer
from audio.audio_pipeline import AudioPipeline, PipelineResult
from audio.audio_preprocessor import (
    AudioPreprocessingError,
    AudioPreprocessor,
    AudioWindow,
    PreprocessedAudio,
)
from audio.config import (
    AcousticConfig,
    DecisionConfig,
    PipelineConfig,
    PlaybackConfig,
    PreprocessorConfig,
    TemporalConfig,
    YAMNetConfig,
)
from audio.decision_engine import DecisionEngine, DecisionResult, FinalAssessment
from audio.playback_analyzer import PlaybackAnalyzer, PlaybackAssessment, PlaybackLabel
from audio.temporal_verifier import (
    TemporalAssessment,
    TemporalState,
    TemporalVerifier,
    WindowRecord,
)
from audio.yamnet_detector import YAMNetDetector, YAMNetError, YAMNetPrediction

__all__ = [
    "AcousticAnalysisError",
    "AcousticAnalyzer",
    "AcousticConfig",
    "AudioPipeline",
    "AudioPreprocessingError",
    "AudioPreprocessor",
    "AudioWindow",
    "DecisionConfig",
    "DecisionEngine",
    "DecisionResult",
    "FinalAssessment",
    "PipelineConfig",
    "PipelineResult",
    "PlaybackAnalyzer",
    "PlaybackAssessment",
    "PlaybackConfig",
    "PlaybackLabel",
    "PreprocessedAudio",
    "PreprocessorConfig",
    "TemporalAssessment",
    "TemporalConfig",
    "TemporalState",
    "TemporalVerifier",
    "WindowRecord",
    "YAMNetConfig",
    "YAMNetDetector",
    "YAMNetError",
    "YAMNetPrediction",
]
