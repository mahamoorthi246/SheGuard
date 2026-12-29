"""Unit tests for audio.audio_preprocessor using synthetic waveforms."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio.audio_preprocessor import (
    AudioPreprocessingError,
    AudioPreprocessor,
)
from audio.config import PreprocessorConfig


def _write_wav(path: Path, data: np.ndarray, sr: int) -> Path:
    sf.write(str(path), data, sr, subtype="PCM_16")
    return path


def _sine(freq: float, duration: float, sr: int, amp: float = 0.5) -> np.ndarray:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_load_valid_mono_wav(tmp_path: Path) -> None:
    wav_path = _write_wav(tmp_path / "mono.wav", _sine(440.0, 2.0, 16000), 16000)
    processor = AudioPreprocessor()

    result = processor.process_file(wav_path)

    assert result.sample_rate == 16000
    assert result.original_sample_rate == 16000
    assert result.original_channels == 1
    assert result.is_silent is False
    assert result.waveform.ndim == 1
    assert result.waveform.dtype == np.float32
    assert len(result.windows) >= 2
    assert np.max(np.abs(result.waveform)) <= 0.95 + 1e-5


def test_stereo_to_mono_conversion(tmp_path: Path) -> None:
    left = _sine(440.0, 1.5, 16000, amp=0.4)
    right = _sine(880.0, 1.5, 16000, amp=0.4)
    stereo = np.stack([left, right], axis=1)
    wav_path = _write_wav(tmp_path / "stereo.wav", stereo, 16000)

    processor = AudioPreprocessor()
    result = processor.process_file(wav_path)

    assert result.original_channels == 2
    assert result.waveform.ndim == 1
    assert result.duration_sec == pytest.approx(1.5, abs=1e-3)


def test_resampling_to_16khz(tmp_path: Path) -> None:
    sr_in = 44100
    wav_path = _write_wav(tmp_path / "44k.wav", _sine(440.0, 1.0, sr_in), sr_in)

    processor = AudioPreprocessor()
    result = processor.process_file(wav_path)

    assert result.original_sample_rate == sr_in
    assert result.sample_rate == 16000
    assert len(result.waveform) == pytest.approx(16000, abs=10)


def test_silence_detection(tmp_path: Path) -> None:
    silence = np.zeros(16000, dtype=np.float32)
    wav_path = _write_wav(tmp_path / "silence.wav", silence, 16000)

    processor = AudioPreprocessor()
    result = processor.process_file(wav_path)

    assert result.is_silent is True
    assert result.rms == pytest.approx(0.0, abs=1e-8)
    assert len(result.windows) >= 1
    assert all(w.is_silent for w in result.windows)


def test_very_short_clip_padded_safely(tmp_path: Path) -> None:
    short = _sine(440.0, 0.2, 16000)
    wav_path = _write_wav(tmp_path / "short.wav", short, 16000)

    cfg = PreprocessorConfig(window_duration_sec=0.96, pad_short_clips=True)
    processor = AudioPreprocessor(cfg)
    result = processor.process_file(wav_path)

    assert len(result.windows) == 1
    assert len(result.windows[0].waveform) == int(round(0.96 * 16000))
    assert result.windows[0].is_padded is True


def test_too_short_clip_raises(tmp_path: Path) -> None:
    tiny = _sine(440.0, 0.02, 16000)
    wav_path = _write_wav(tmp_path / "tiny.wav", tiny, 16000)

    cfg = PreprocessorConfig(min_duration_sec=0.1)
    processor = AudioPreprocessor(cfg)
    with pytest.raises(AudioPreprocessingError):
        processor.process_file(wav_path)


def test_invalid_and_missing_files_raise(tmp_path: Path) -> None:
    processor = AudioPreprocessor()

    with pytest.raises(FileNotFoundError):
        processor.process_file(tmp_path / "does_not_exist.wav")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    with pytest.raises(AudioPreprocessingError):
        processor.process_file(bad_ext)

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"RIFFbadbytesnotarealwav")
    with pytest.raises(AudioPreprocessingError):
        processor.process_file(corrupt_wav)


def test_non_finite_waveform_raises() -> None:
    processor = AudioPreprocessor()
    bad = np.array([0.0, np.nan, 0.1] * 2000, dtype=np.float32)
    with pytest.raises(AudioPreprocessingError):
        processor.process_waveform(bad, sample_rate=16000)
