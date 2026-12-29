"""Audio preprocessing module for SheGuard AI.

Handles WAV loading, mono conversion, resampling to 16 kHz, peak normalization,
silence detection, validation, and overlapping window segmentation.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List, Tuple, Union

import librosa
import numpy as np
import soundfile as sf

from audio.config import PreprocessorConfig


logger = logging.getLogger(__name__)


class AudioPreprocessingError(ValueError):
    """Raised when an audio file or waveform cannot be preprocessed safely."""


@dataclass(frozen=True)
class AudioWindow:
    """Single contiguous analysis window extracted from a preprocessed clip."""

    index: int
    start_sec: float
    end_sec: float
    waveform: np.ndarray
    rms: float
    is_silent: bool
    is_padded: bool


@dataclass(frozen=True)
class PreprocessedAudio:
    """Container for preprocessed audio metadata, waveform, and windows."""

    source_path: str
    waveform: np.ndarray
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    duration_sec: float
    rms: float
    is_silent: bool
    windows: List[AudioWindow]


class AudioPreprocessor:
    """Loads, validates, normalizes, and segments WAV audio for downstream analysis."""

    def __init__(self, config: PreprocessorConfig = PreprocessorConfig()) -> None:
        self.config = config

    def process_file(self, file_path: Union[str, Path]) -> PreprocessedAudio:
        """Load a WAV file and run the full preprocessing pipeline."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if not path.is_file():
            raise AudioPreprocessingError(f"Audio path is not a file: {path}")
        if path.suffix.lower() not in self.config.supported_extensions:
            raise AudioPreprocessingError(
                f"Unsupported audio format '{path.suffix}'. "
                f"Supported extensions: {self.config.supported_extensions}"
            )

        try:
            raw_data, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception as exc:
            raise AudioPreprocessingError(f"Failed to read audio file '{path}': {exc}") from exc

        logger.debug("Loaded '%s' with shape=%s sr=%d", path, getattr(raw_data, "shape", None), sample_rate)
        return self.process_waveform(
            raw_data,
            sample_rate=int(sample_rate),
            source_path=str(path),
        )

    def process_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        source_path: str = "<memory>",
    ) -> PreprocessedAudio:
        """Validate, convert to mono, resample, normalize, and segment a waveform."""
        if sample_rate <= 0:
            raise AudioPreprocessingError(f"Sample rate must be positive, got {sample_rate}")
        if waveform is None or not isinstance(waveform, np.ndarray):
            raise AudioPreprocessingError("Waveform must be a non-empty numpy ndarray.")
        if waveform.size == 0:
            raise AudioPreprocessingError("Waveform is empty.")

        mono, original_channels = self._to_mono(waveform)
        if not np.all(np.isfinite(mono)):
            raise AudioPreprocessingError("Waveform contains NaN or infinite values.")

        duration_sec = float(mono.shape[0]) / float(sample_rate)
        if duration_sec < self.config.min_duration_sec:
            raise AudioPreprocessingError(
                f"Audio duration ({duration_sec:.4f}s) is shorter than minimum "
                f"allowed duration ({self.config.min_duration_sec:.4f}s)."
            )

        target_sr = self.config.target_sample_rate
        resampled = self._resample_if_needed(mono, sample_rate, target_sr)

        rms = self._compute_rms(resampled)
        is_silent = rms < self.config.silence_rms_threshold

        normalized = resampled.copy()
        if self.config.normalize and not is_silent:
            normalized = self._peak_normalize(normalized, self.config.target_peak)
            rms = self._compute_rms(normalized)

        windows = self._segment_windows(normalized, target_sr)

        return PreprocessedAudio(
            source_path=source_path,
            waveform=normalized.astype(np.float32, copy=False),
            sample_rate=target_sr,
            original_sample_rate=sample_rate,
            original_channels=original_channels,
            duration_sec=float(normalized.shape[0]) / float(target_sr),
            rms=rms,
            is_silent=is_silent,
            windows=windows,
        )

    def _to_mono(self, waveform: np.ndarray) -> Tuple[np.ndarray, int]:
        """Convert 1D or 2D (samples, channels) waveform to 1D float32 mono."""
        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim == 1:
            return arr, 1
        if arr.ndim == 2:
            if arr.shape[1] == 0:
                raise AudioPreprocessingError("Audio array has zero channels.")
            channels = int(arr.shape[1])
            mono = np.mean(arr, axis=1, dtype=np.float32)
            return mono, channels
        raise AudioPreprocessingError(
            f"Unsupported waveform dimensionality: {arr.ndim}. Expected 1D or 2D array."
        )

    def _resample_if_needed(
        self,
        waveform: np.ndarray,
        orig_sr: int,
        target_sr: int,
    ) -> np.ndarray:
        """Resample waveform to target sample rate using librosa."""
        if orig_sr == target_sr:
            return waveform.astype(np.float32, copy=False)
        resampled = librosa.resample(
            y=waveform.astype(np.float32, copy=False),
            orig_sr=orig_sr,
            target_sr=target_sr,
        )
        return np.asarray(resampled, dtype=np.float32)

    @staticmethod
    def _compute_rms(waveform: np.ndarray) -> float:
        """Compute root-mean-square amplitude of a 1D waveform."""
        if waveform.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))

    @staticmethod
    def _peak_normalize(waveform: np.ndarray, target_peak: float) -> np.ndarray:
        """Scale waveform so peak absolute amplitude matches target_peak."""
        peak = float(np.max(np.abs(waveform)))
        if peak <= 0.0:
            return waveform
        return (waveform * (target_peak / peak)).astype(np.float32)

    def _segment_windows(self, waveform: np.ndarray, sample_rate: int) -> List[AudioWindow]:
        """Segment waveform into overlapping fixed-length analysis windows."""
        window_samples = max(1, int(round(self.config.window_duration_sec * sample_rate)))
        hop_samples = max(1, int(round(self.config.hop_duration_sec * sample_rate)))
        total_samples = int(waveform.shape[0])

        windows: List[AudioWindow] = []
        if total_samples < window_samples:
            padded = waveform.astype(np.float32, copy=True)
            is_padded = False
            if self.config.pad_short_clips:
                pad_len = window_samples - total_samples
                padded = np.pad(padded, (0, pad_len), mode="constant")
                is_padded = True
            w_rms = self._compute_rms(padded)
            windows.append(
                AudioWindow(
                    index=0,
                    start_sec=0.0,
                    end_sec=float(total_samples) / float(sample_rate),
                    waveform=padded,
                    rms=w_rms,
                    is_silent=w_rms < self.config.silence_rms_threshold,
                    is_padded=is_padded,
                )
            )
            return windows

        idx = 0
        start = 0
        while start + window_samples <= total_samples:
            chunk = waveform[start : start + window_samples].astype(np.float32, copy=False)
            w_rms = self._compute_rms(chunk)
            windows.append(
                AudioWindow(
                    index=idx,
                    start_sec=float(start) / float(sample_rate),
                    end_sec=float(start + window_samples) / float(sample_rate),
                    waveform=chunk,
                    rms=w_rms,
                    is_silent=w_rms < self.config.silence_rms_threshold,
                    is_padded=False,
                )
            )
            idx += 1
            start += hop_samples

        # Include a final padded tail window only if a substantial tail remains
        remainder_start = start
        if remainder_start < total_samples and (total_samples - remainder_start) >= (window_samples // 2):
            tail = waveform[remainder_start:].astype(np.float32, copy=True)
            is_padded = False
            if self.config.pad_short_clips and tail.shape[0] < window_samples:
                tail = np.pad(tail, (0, window_samples - tail.shape[0]), mode="constant")
                is_padded = True
            w_rms = self._compute_rms(tail)
            windows.append(
                AudioWindow(
                    index=idx,
                    start_sec=float(remainder_start) / float(sample_rate),
                    end_sec=float(total_samples) / float(sample_rate),
                    waveform=tail,
                    rms=w_rms,
                    is_silent=w_rms < self.config.silence_rms_threshold,
                    is_padded=is_padded,
                )
            )

        return windows
