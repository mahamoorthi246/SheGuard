"""Librosa acoustic feature extraction and signal-processing reverb analysis.

Note: Librosa does NOT provide a reliable direct function to classify live vs.
speaker playback. This module extracts descriptive spectral, cepstral, energy,
temporal, sub-band, and envelope-decay reverberation features as structured data.
"""

import logging
from typing import Any, Dict

import librosa
import numpy as np
from scipy.signal import hilbert

from audio.config import AcousticConfig


logger = logging.getLogger(__name__)


class AcousticAnalysisError(ValueError):
    """Raised when acoustic feature extraction receives invalid input."""


class AcousticAnalyzer:
    """Extracts acoustic and signal-processing reverberation features."""

    def __init__(self, config: AcousticConfig = AcousticConfig()) -> None:
        self.config = config

    def analyze(self, waveform: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Extract a structured dictionary of acoustic features for a 1D waveform."""
        wav = self._validate_waveform(waveform, sample_rate)
        duration_sec = float(wav.shape[0]) / float(sample_rate)
        rms_global = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
        is_silent = rms_global < self.config.silence_rms_threshold

        if is_silent:
            return self._silent_features(sample_rate, duration_sec)

        # Adapt FFT/hop sizes safely for short clips
        n_fft = min(self.config.n_fft, int(wav.shape[0]))
        n_fft = max(16, n_fft)
        # Round down to power of 2 when possible for FFT efficiency
        hop_length = min(self.config.hop_length, max(1, n_fft // 4))

        stft_mag = np.abs(librosa.stft(wav, n_fft=n_fft, hop_length=hop_length))

        rms_frames = librosa.feature.rms(S=stft_mag, frame_length=n_fft, hop_length=hop_length)[0]
        centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sample_rate)[0]
        flatness = librosa.feature.spectral_flatness(S=stft_mag)[0]
        zcr = librosa.feature.zero_crossing_rate(y=wav, frame_length=n_fft, hop_length=hop_length)[0]

        # Spectral contrast requires Nyquist > fmin * 2^(n_bands - 1)
        n_bands = self.config.n_contrast_bands
        fmin = self.config.contrast_fmin
        nyquist = sample_rate / 2.0
        while n_bands > 1 and fmin * (2.0 ** n_bands) >= nyquist:
            n_bands -= 1
        contrast = librosa.feature.spectral_contrast(
            S=stft_mag,
            sr=sample_rate,
            n_bands=n_bands,
            fmin=fmin,
        )

        # Pad MFCC signal if extremely short so mel filterbank remains stable
        mel_input = wav
        if mel_input.shape[0] < n_fft:
            mel_input = np.pad(mel_input, (0, n_fft - mel_input.shape[0]), mode="constant")
        n_mels = min(64, max(self.config.n_mfcc, n_fft // 4))
        mfcc = librosa.feature.mfcc(
            y=mel_input,
            sr=sample_rate,
            n_mfcc=self.config.n_mfcc,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )

        peak = float(np.max(np.abs(wav)))
        crest_factor = float(peak / max(rms_global, 1e-12))
        dynamic_range_db = self._compute_dynamic_range_db(rms_frames)

        low_ratio, mid_ratio, high_ratio = self._compute_band_energy_ratios(
            stft_mag=stft_mag,
            sample_rate=sample_rate,
            n_fft=n_fft,
        )
        reverb = self.analyze_reverberation(wav, sample_rate)

        return {
            "sample_rate": int(sample_rate),
            "duration_sec": duration_sec,
            "is_silent": False,
            "rms_mean": float(np.mean(rms_frames)),
            "rms_std": float(np.std(rms_frames)),
            "rms_max": float(np.max(rms_frames)),
            "spectral_centroid_mean": float(np.mean(centroid)),
            "spectral_centroid_std": float(np.std(centroid)),
            "spectral_flatness_mean": float(np.mean(flatness)),
            "spectral_flatness_std": float(np.std(flatness)),
            "spectral_contrast_mean": [float(v) for v in np.mean(contrast, axis=1)],
            "spectral_contrast_std": [float(v) for v in np.std(contrast, axis=1)],
            "mfcc_mean": [float(v) for v in np.mean(mfcc, axis=1)],
            "mfcc_std": [float(v) for v in np.std(mfcc, axis=1)],
            "zcr_mean": float(np.mean(zcr)),
            "zcr_std": float(np.std(zcr)),
            "crest_factor": crest_factor,
            "dynamic_range_db": dynamic_range_db,
            "low_band_energy_ratio": low_ratio,
            "mid_band_energy_ratio": mid_ratio,
            "high_band_energy_ratio": high_ratio,
            "reverb": reverb,
        }

    def analyze_reverberation(self, waveform: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Estimate local reverberation/decay characteristics from valid sound offsets.

        Unlike whole-clip Schroeder integration (which mistakenly treats ongoing
        continuous speech after the global peak as a reverberation tail), this
        method searches for isolated sound-offset regions where energy peaks and
        then decays monotonically/cleanly toward the background floor without
        being immediately interrupted by another loud burst.

        If no valid offset decay region exists (e.g., silence, sustained steady
        tones, very short clips, or continuous uninterrupted speech), the result
        is marked unavailable (``available=False`` and metric values ``None``).
        """
        wav = self._validate_waveform(waveform, sample_rate)
        if wav.shape[0] < self.config.min_samples_for_features:
            return self._unavailable_reverb("Waveform too short for decay analysis.")

        rms_global = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
        if rms_global < self.config.silence_rms_threshold:
            return self._unavailable_reverb("Waveform is silent.")

        # Compute short-time RMS envelope (10 ms frame, 5 ms hop)
        frame_len = max(16, int(0.01 * sample_rate))
        hop_len = max(8, frame_len // 2)
        if wav.shape[0] < frame_len * 4:
            return self._unavailable_reverb("Waveform too short for offset segmentation.")

        env_rms = librosa.feature.rms(
            y=wav.astype(np.float32),
            frame_length=frame_len,
            hop_length=hop_len,
            center=True,
        )[0].astype(np.float64)

        peak_global = float(np.max(env_rms))
        if peak_global <= self.config.silence_rms_threshold:
            return self._unavailable_reverb("Envelope peak below silence threshold.")

        frame_rate = float(sample_rate) / float(hop_len)
        noise_floor = float(np.percentile(env_rms, 15))
        active_threshold = max(noise_floor * 2.5, peak_global * 0.12)

        # Find contiguous active segments separated by brief dips
        is_active = env_rms >= active_threshold
        segments = self._find_active_segments(is_active)

        # If the waveform is a single decaying burst (starts high or peaks early
        # and drops cleanly), still validate it through the same offset checks.
        min_tail_frames = max(6, int(0.06 * frame_rate))   # >= 60 ms decay region
        max_tail_frames = max(min_tail_frames + 1, int(0.80 * frame_rate))
        min_drop_db = 12.0  # Require at least 12 dB energy drop to count as decay

        slopes: list = []
        tail_ratios: list = []
        decay_times: list = []
        peak_positions: list = []

        for seg_start, seg_end in segments:
            seg_env = env_rms[seg_start:seg_end]
            if seg_env.size < 3:
                continue

            # Local peak inside this active burst
            local_peak_offset = int(np.argmax(seg_env))
            peak_idx = seg_start + local_peak_offset
            peak_val = float(env_rms[peak_idx])

            # Extend analysis window past seg_end up to next segment or max_tail_frames
            next_seg_start = len(env_rms)
            for other_start, _ in segments:
                if other_start > seg_end:
                    next_seg_start = other_start
                    break

            tail_end = min(next_seg_start, peak_idx + max_tail_frames, len(env_rms))
            tail_env = env_rms[peak_idx:tail_end]
            if tail_env.size < min_tail_frames:
                continue

            # Reject segments that rebound sharply (another syllable/burst started)
            end_val = float(np.min(tail_env[-max(2, tail_env.size // 5) :]))
            if peak_val <= 1e-12:
                continue
            drop_db = float(20.0 * np.log10(peak_val / max(end_val, 1e-12)))
            if drop_db < min_drop_db:
                continue

            # Check monotonicity loosely: allow minor fluctuations, reject strong re-attacks
            if self._has_strong_reattack(tail_env, peak_val):
                continue

            energy_post = np.square(tail_env)
            total_energy = float(np.sum(energy_post))
            if total_energy <= 1e-18:
                continue

            # Tail energy occurring after 100 ms past the local peak
            early_frames = min(len(energy_post), int(0.1 * frame_rate))
            tail_energy = float(np.sum(energy_post[early_frames:]))
            tail_ratio = float(np.clip(tail_energy / total_energy, 0.0, 1.0))

            # Local Schroeder backward energy decay curve in dB
            edc = np.cumsum(energy_post[::-1])[::-1]
            edc_norm = np.maximum(edc / max(edc[0], 1e-18), 1e-12)
            edc_db = 10.0 * np.log10(edc_norm)

            times = np.arange(len(edc_db), dtype=np.float64) / frame_rate
            valid_mask = (edc_db <= -1.0) & (edc_db >= -self.config.reverb_energy_decay_db)
            if np.sum(valid_mask) >= 4:
                slope, _ = np.polyfit(times[valid_mask], edc_db[valid_mask], 1)
                decay_slope = float(slope)
            else:
                duration_post = max(times[-1], 1e-6)
                decay_slope = float((edc_db[-1] - edc_db[0]) / duration_post)

            drop_indices = np.where(edc_db <= -self.config.reverb_energy_decay_db)[0]
            decay_time_sec = float(times[int(drop_indices[0])]) if drop_indices.size > 0 else float(times[-1])

            slopes.append(decay_slope)
            tail_ratios.append(tail_ratio)
            decay_times.append(decay_time_sec)
            peak_positions.append(float(peak_idx) / float(len(env_rms)))

        if not slopes:
            return self._unavailable_reverb(
                "No valid isolated sound-offset decay region found (continuous speech or sustained sound)."
            )

        return {
            "available": True,
            "num_valid_offsets": len(slopes),
            "decay_slope_db_per_sec": float(np.median(slopes)),
            "tail_energy_ratio": float(np.median(tail_ratios)),
            "estimated_decay_time_sec": float(np.median(decay_times)),
            "peak_position_ratio": float(np.median(peak_positions)),
            "reason": "Computed from median of valid local sound-offset decay regions.",
        }

    @staticmethod
    def _unavailable_reverb(reason: str) -> Dict[str, Any]:
        return {
            "available": False,
            "num_valid_offsets": 0,
            "decay_slope_db_per_sec": None,
            "tail_energy_ratio": None,
            "estimated_decay_time_sec": None,
            "peak_position_ratio": None,
            "reason": reason,
        }

    @staticmethod
    def _find_active_segments(is_active: np.ndarray) -> list:
        """Return list of (start, end) index pairs for contiguous True runs."""
        segments = []
        in_seg = False
        start = 0
        for idx, flag in enumerate(is_active):
            if flag and not in_seg:
                start = idx
                in_seg = True
            elif not flag and in_seg:
                segments.append((start, idx))
                in_seg = False
        if in_seg:
            segments.append((start, len(is_active)))
        return segments

    @staticmethod
    def _has_strong_reattack(tail_env: np.ndarray, peak_val: float) -> bool:
        """Return True if envelope rises substantially after falling, indicating a new burst."""
        if tail_env.size < 4:
            return False
        running_min = float(tail_env[0])
        for val in tail_env[1:]:
            v = float(val)
            if v < running_min:
                running_min = v
            elif (v - running_min) > (0.35 * peak_val):
                return True
        return False

    def _compute_band_energy_ratios(
        self,
        stft_mag: np.ndarray,
        sample_rate: int,
        n_fft: int,
    ) -> tuple:
        """Compute low (<200 Hz), mid, and high (>6 kHz) power ratios."""
        power = np.square(stft_mag)
        total = float(np.sum(power))
        if total <= 1e-18:
            return 0.0, 0.0, 0.0

        freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
        low_mask = freqs < self.config.low_freq_cutoff_hz
        high_mask = freqs > self.config.high_freq_cutoff_hz
        mid_mask = ~(low_mask | high_mask)

        low_ratio = float(np.sum(power[low_mask, :]) / total) if np.any(low_mask) else 0.0
        mid_ratio = float(np.sum(power[mid_mask, :]) / total) if np.any(mid_mask) else 0.0
        high_ratio = float(np.sum(power[high_mask, :]) / total) if np.any(high_mask) else 0.0
        return low_ratio, mid_ratio, high_ratio

    @staticmethod
    def _compute_dynamic_range_db(rms_frames: np.ndarray) -> float:
        """Compute 95th-to-5th percentile RMS dynamic range in decibels."""
        if rms_frames.size < 2:
            return 0.0
        p95 = float(np.percentile(rms_frames, 95))
        p05 = float(np.percentile(rms_frames, 5))
        if p95 <= 1e-12:
            return 0.0
        return float(20.0 * np.log10(p95 / max(p05, 1e-6)))

    def _validate_waveform(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate <= 0:
            raise AcousticAnalysisError(f"Sample rate must be positive, got {sample_rate}")
        if waveform is None or not isinstance(waveform, np.ndarray):
            raise AcousticAnalysisError("Waveform must be a numpy ndarray.")
        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim != 1:
            raise AcousticAnalysisError(f"Expected 1D mono waveform, got shape {arr.shape}")
        if arr.size == 0:
            raise AcousticAnalysisError("Waveform is empty.")
        if not np.all(np.isfinite(arr)):
            raise AcousticAnalysisError("Waveform contains NaN or infinite values.")
        return arr

    def _effective_contrast_bands(self, sample_rate: int) -> int:
        """Compute safe spectral contrast n_bands for the given sample rate."""
        n_bands = self.config.n_contrast_bands
        fmin = self.config.contrast_fmin
        nyquist = sample_rate / 2.0
        while n_bands > 1 and fmin * (2.0 ** n_bands) >= nyquist:
            n_bands -= 1
        return n_bands

    def _silent_features(self, sample_rate: int, duration_sec: float) -> Dict[str, Any]:
        num_contrast = self._effective_contrast_bands(sample_rate) + 1
        return {
            "sample_rate": int(sample_rate),
            "duration_sec": duration_sec,
            "is_silent": True,
            "rms_mean": 0.0,
            "rms_std": 0.0,
            "rms_max": 0.0,
            "spectral_centroid_mean": 0.0,
            "spectral_centroid_std": 0.0,
            "spectral_flatness_mean": 0.0,
            "spectral_flatness_std": 0.0,
            "spectral_contrast_mean": [0.0] * num_contrast,
            "spectral_contrast_std": [0.0] * num_contrast,
            "mfcc_mean": [0.0] * self.config.n_mfcc,
            "mfcc_std": [0.0] * self.config.n_mfcc,
            "zcr_mean": 0.0,
            "zcr_std": 0.0,
            "crest_factor": 0.0,
            "dynamic_range_db": 0.0,
            "low_band_energy_ratio": 0.0,
            "mid_band_energy_ratio": 0.0,
            "high_band_energy_ratio": 0.0,
            "reverb": self._unavailable_reverb("Waveform is silent."),
        }
