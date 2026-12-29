"""Integration tests for AudioPipeline using a lightweight stub detector.

Note: Real pretrained YAMNet inference is verified separately in end-to-end
smoke verification so unit tests remain fast and deterministic.
"""

from pathlib import Path

import numpy as np
import soundfile as sf

from audio.audio_pipeline import AudioPipeline
from audio.decision_engine import FinalAssessment
from audio.yamnet_detector import YAMNetPrediction


class _StubYAMNetDetector:
    def __init__(self, label: str, score: float) -> None:
        self._label = label
        self._score = score

    def predict(self, waveform: np.ndarray, sample_rate: int, top_k=None) -> YAMNetPrediction:
        scores = np.zeros(521, dtype=np.float32)
        scores[0] = self._score
        return YAMNetPrediction(
            top_predictions=[(self._label, self._score)],
            distress_scores={"Screaming": self._score} if self._label == "Screaming" else {"Screaming": 0.0},
            context_scores={"Speech": self._score} if self._label == "Speech" else {},
            max_distress_score=self._score if self._label == "Screaming" else 0.0,
            mean_distress_score=self._score if self._label == "Screaming" else 0.0,
            combined_distress_evidence=self._score if self._label == "Screaming" else 0.0,
            top_distress_label="Screaming" if self._label == "Screaming" else None,
            num_frames=2,
            clip_scores=scores,
            frame_scores=scores[None, :],
            available_distress_labels=["Screaming"],
        )


def _write_sine(path: Path, freq: float = 440.0, duration: float = 2.0, sr: int = 16000) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    wav = (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


def test_pipeline_confirmed_distress(tmp_path: Path) -> None:
    wav_path = _write_sine(tmp_path / "scream_stub.wav", freq=1000.0, duration=2.0)
    pipeline = AudioPipeline(yamnet_detector=_StubYAMNetDetector("Screaming", 0.85))  # type: ignore[arg-type]

    result = pipeline.analyze_file(wav_path)
    as_dict = result.to_dict()

    assert result.decision.assessment == FinalAssessment.POSSIBLE_DISTRESS
    assert as_dict["final_assessment"] == "POSSIBLE_DISTRESS"
    assert as_dict["num_windows"] >= 2
    assert len(as_dict["temporal_assessment"]["history"]) == result.num_windows
    assert "explanation" in as_dict


def test_pipeline_normal_speech(tmp_path: Path) -> None:
    wav_path = _write_sine(tmp_path / "speech_stub.wav", freq=300.0, duration=2.0)
    pipeline = AudioPipeline(yamnet_detector=_StubYAMNetDetector("Speech", 0.80))  # type: ignore[arg-type]

    result = pipeline.analyze_file(wav_path)
    assert result.decision.assessment == FinalAssessment.NORMAL


def test_pipeline_silence(tmp_path: Path) -> None:
    wav_path = tmp_path / "silence.wav"
    sf.write(str(wav_path), np.zeros(24000, dtype=np.float32), 16000, subtype="PCM_16")
    pipeline = AudioPipeline(yamnet_detector=_StubYAMNetDetector("Screaming", 0.99))  # type: ignore[arg-type]

    result = pipeline.analyze_file(wav_path)
    assert result.is_silent is True
    assert result.decision.assessment == FinalAssessment.NORMAL
