"""Cautious, non-complementary rule-based live vs. speaker-playback analysis.

IMPORTANT DISCLAIMER:
Acoustic features alone CANNOT reliably prove whether a scream or distress sound
is live or played back through a speaker. Every score returned by this module is
an uncalibrated heuristic evidence indicator — NOT a calibrated probability —
and must never be used to silently discard a possible genuine distress event.

Key Scoring Principle (Fixed)
-----------------------------
Positive ``live_evidence`` and positive ``playback_evidence`` are scored
**independently** in ``[0, 1]`` instead of forcing ``playback_cue = 1 - live_cue``.
Missing live evidence is treated as **uninformative (0.0)**, NOT as positive
playback evidence. When evidence is unavailable or inconclusive, the analyzer
defaults safely to ``UNCERTAIN``.

Feature-by-Feature Diagnostic Table
-----------------------------------
1. ``reverb_decay`` (enabled=True, weight=0.60):
   - Measures: Median local sound-offset energy decay slope (dB/s) and tail
     energy ratio across isolated decaying offset regions.
   - Why it may indicate playback: Double-room playback (recording room +
     playback room) can smear transients and slow decay.
   - Phone-mic reliability: Moderate **only** when clean isolated offset decay
     regions exist; unreliable on continuous uninterrupted speech.
   - Handling unavailable: Marked ``available=False`` and excluded from weighted
     scoring when no valid offset decay exists.

2. ``dynamic_range`` (enabled=True, weight=0.40):
   - Measures: Waveform crest factor (peak / RMS).
   - Why it may indicate playback: Heavily loudness-normalized/compressed media
     may exhibit unusually low crest factors (< 2.5).
   - Phone-mic reliability: Moderate-to-low (phone AGC/limiters can also reduce
     crest factor). Used conservatively: mid-range values (3.5–6.0) stay neutral
     and contribute 0.0 to playback evidence.
   - Handling unavailable: Excluded if missing or non-finite.

3. ``low_band_rolloff`` (enabled=False by default, weight=0.0, diagnostic only):
   - Measures: Fraction of STFT power below 200 Hz.
   - Why it may indicate playback: Small speakers often attenuate bass.
   - Phone-mic reliability: **Low** — built-in phone mics and voice paths
     routinely high-pass filter below 150–200 Hz, and human speech has little
     sub-200 Hz energy even live.
   - Decision role: Excluded from scoring; reported for diagnostics only.

4. ``high_band_rolloff`` (enabled=False by default, weight=0.0, diagnostic only):
   - Measures: Fraction of STFT power above 6 kHz.
   - Why it may indicate playback: Small transducers/codecs may roll off highs.
   - Phone-mic reliability: **Low** — 98–99% of normal human speech energy
     naturally sits in 200 Hz–6 kHz even at native 48 kHz.
   - Decision role: Excluded from scoring; reported for diagnostics only.

5. ``spectral_flatness`` (enabled=False by default, weight=0.0, diagnostic only):
   - Measures: Geometric-to-arithmetic mean ratio of power spectrum.
   - Why it may indicate playback: Filtered/processed playback can appear smoother.
   - Phone-mic reliability: **Low** — voiced human speech is strongly harmonic
     (naturally low flatness ~0.015–0.04) and phone noise suppression lowers it
     further.
   - Decision role: Excluded from scoring; reported for diagnostics only.
"""

from dataclasses import dataclass
from enum import Enum
import logging
import math
from typing import Any, Dict, Optional, Tuple

from audio.config import PlaybackConfig


logger = logging.getLogger(__name__)

DISCLAIMER_TEXT = (
    "Heuristic assessment only: acoustic features cannot reliably prove whether "
    "audio is live or speaker playback. Scores are uncalibrated evidence indicators."
)


class PlaybackLabel(str, Enum):
    """Heuristic live vs. speaker-playback classification."""

    LIVE_LIKELY = "LIVE_LIKELY"
    PLAYBACK_LIKELY = "PLAYBACK_LIKELY"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class PlaybackAssessment:
    """Structured output of the rule-based playback analyzer."""

    label: PlaybackLabel
    live_evidence: float
    playback_evidence: float
    cue_breakdown: Dict[str, Dict[str, Any]]
    explanation: str
    is_heuristic: bool = True
    disclaimer: str = DISCLAIMER_TEXT

    def to_dict(self) -> Dict[str, Any]:
        """Serialize assessment to a JSON-friendly dictionary."""
        return {
            "label": self.label.value,
            "live_evidence": float(self.live_evidence),
            "playback_evidence": float(self.playback_evidence),
            "cue_breakdown": dict(self.cue_breakdown),
            "explanation": self.explanation,
            "is_heuristic": self.is_heuristic,
            "disclaimer": self.disclaimer,
        }


class PlaybackAnalyzer:
    """Cautious, non-complementary heuristic analyzer for live vs. playback clues."""

    def __init__(self, config: PlaybackConfig = PlaybackConfig()) -> None:
        self.config = config

    def analyze(self, features: Dict[str, Any]) -> PlaybackAssessment:
        """Compute independent heuristic live and playback evidence indicators."""
        is_silent = bool(features.get("is_silent", False))
        rms_mean = float(features.get("rms_mean", 0.0))

        if is_silent or rms_mean < self.config.min_active_rms:
            return PlaybackAssessment(
                label=PlaybackLabel.UNCERTAIN,
                live_evidence=0.0,
                playback_evidence=0.0,
                cue_breakdown={},
                explanation=(
                    "Insufficient active audio energy (silent or near-silent) to "
                    "evaluate live vs. playback acoustic cues."
                ),
            )

        cfg = self.config
        enabled = cfg.enabled_cues
        weights = cfg.weights
        cue_breakdown: Dict[str, Dict[str, Any]] = {}

        # 1. Local reverberation / offset decay
        reverb = features.get("reverb", {}) or {}
        reverb_available = self._is_reverb_available(reverb)
        if reverb_available:
            decay_slope = float(reverb["decay_slope_db_per_sec"])
            tail_ratio = float(reverb.get("tail_energy_ratio") or 0.0)
            reverb_live = self._ramp_up(
                value=-decay_slope,
                low=-cfg.reverb_decay_slope_playback_threshold,
                high=-cfg.reverb_decay_slope_live_threshold,
            )
            slope_pb = self._ramp_up(
                value=decay_slope,
                low=cfg.reverb_decay_slope_live_threshold,
                high=cfg.reverb_decay_slope_playback_threshold,
            )
            # Only treat slow decay as playback evidence when clearly slower than live range
            # and reinforced by a substantial late tail.
            reverb_pb = 0.0
            if decay_slope > cfg.reverb_decay_slope_playback_threshold:
                reverb_pb = min(1.0, slope_pb)
                if tail_ratio > cfg.reverb_tail_ratio_playback_threshold:
                    reverb_pb = min(
                        1.0,
                        reverb_pb + min(0.20, tail_ratio - cfg.reverb_tail_ratio_playback_threshold),
                    )
            elif tail_ratio > cfg.reverb_tail_ratio_playback_threshold + 0.15:
                reverb_pb = min(0.40, tail_ratio - cfg.reverb_tail_ratio_playback_threshold)

            cue_breakdown["reverb_decay"] = {
                "value": {
                    "decay_slope_db_per_sec": decay_slope,
                    "tail_energy_ratio": tail_ratio,
                    "num_valid_offsets": int(reverb.get("num_valid_offsets", 0)),
                },
                "available": True,
                "enabled": bool(enabled.get("reverb_decay", False)),
                "live_cue": reverb_live,
                "playback_cue": reverb_pb,
                "weight": float(weights.get("reverb_decay", 0.0)),
                "note": "Local sound-offset decay slope & tail ratio; double-room playback may smear decay.",
            }
        else:
            cue_breakdown["reverb_decay"] = {
                "value": None,
                "available": False,
                "enabled": bool(enabled.get("reverb_decay", False)),
                "live_cue": 0.0,
                "playback_cue": 0.0,
                "weight": 0.0,
                "note": str(reverb.get("reason", "No valid local offset decay region available.")),
            }

        # 2. Dynamic range / crest factor (non-complementary, conservative)
        crest_raw = features.get("crest_factor")
        if crest_raw is not None and math.isfinite(float(crest_raw)):
            crest = float(crest_raw)
            # Only unusually compressed audio (< crest_factor_neutral_low) adds playback evidence.
            dyn_pb = self._ramp_down(
                value=crest,
                low=cfg.crest_factor_compressed_threshold,
                high=cfg.crest_factor_neutral_low,
            )
            # Only clearly dynamic audio (> crest_factor_neutral_low) adds live evidence.
            dyn_live = self._ramp_up(
                value=crest,
                low=cfg.crest_factor_neutral_low,
                high=cfg.crest_factor_live_threshold,
            )
            cue_breakdown["dynamic_range"] = {
                "value": crest,
                "available": True,
                "enabled": bool(enabled.get("dynamic_range", False)),
                "live_cue": dyn_live,
                "playback_cue": dyn_pb,
                "weight": float(weights.get("dynamic_range", 0.0)),
                "note": (
                    "Conservative cue: only heavily compressed signals add playback evidence; "
                    "normal speech dynamics stay neutral or modestly live."
                ),
            }
        else:
            cue_breakdown["dynamic_range"] = {
                "value": None,
                "available": False,
                "enabled": bool(enabled.get("dynamic_range", False)),
                "live_cue": 0.0,
                "playback_cue": 0.0,
                "weight": 0.0,
                "note": "Crest factor unavailable or non-finite.",
            }

        # 3. Low-band energy ratio (<200 Hz) — diagnostic only by default
        low_ratio = float(features.get("low_band_energy_ratio", 0.0))
        low_live = self._ramp_up(
            value=low_ratio,
            low=0.04,
            high=cfg.low_band_rolloff_live_threshold,
        )
        low_pb = self._ramp_down(
            value=low_ratio,
            low=0.001,
            high=cfg.low_band_rolloff_playback_threshold,
        )
        cue_breakdown["low_band_rolloff"] = {
            "value": low_ratio,
            "available": True,
            "enabled": bool(enabled.get("low_band_rolloff", False)),
            "live_cue": low_live,
            "playback_cue": low_pb,
            "weight": float(weights.get("low_band_rolloff", 0.0)),
            "note": (
                "Diagnostic only by default: phone mics often high-pass filter <200 Hz "
                "and live speech naturally has little sub-200 Hz energy."
            ),
        }

        # 4. High-band energy ratio (>6 kHz) — diagnostic only by default
        high_ratio = float(features.get("high_band_energy_ratio", 0.0))
        high_live = self._ramp_up(
            value=high_ratio,
            low=0.008,
            high=cfg.high_band_rolloff_live_threshold,
        )
        high_pb = self._ramp_down(
            value=high_ratio,
            low=0.0001,
            high=cfg.high_band_rolloff_playback_threshold,
        )
        cue_breakdown["high_band_rolloff"] = {
            "value": high_ratio,
            "available": True,
            "enabled": bool(enabled.get("high_band_rolloff", False)),
            "live_cue": high_live,
            "playback_cue": high_pb,
            "weight": float(weights.get("high_band_rolloff", 0.0)),
            "note": (
                "Diagnostic only by default: 98-99% of normal human speech energy sits "
                "within 200 Hz-6 kHz even at native 48 kHz."
            ),
        }

        # 5. Spectral flatness — diagnostic only by default
        flatness = float(features.get("spectral_flatness_mean", 0.0))
        flat_live = self._ramp_up(
            value=flatness,
            low=0.03,
            high=cfg.flatness_high_threshold,
        )
        flat_pb = self._ramp_down(
            value=flatness,
            low=0.002,
            high=cfg.flatness_low_threshold,
        )
        cue_breakdown["spectral_flatness"] = {
            "value": flatness,
            "available": True,
            "enabled": bool(enabled.get("spectral_flatness", False)),
            "live_cue": flat_live,
            "playback_cue": flat_pb,
            "weight": float(weights.get("spectral_flatness", 0.0)),
            "note": (
                "Diagnostic only by default: voiced live speech is harmonic/tonal "
                "(naturally low flatness) and phone noise suppression lowers it further."
            ),
        }

        # Aggregate ONLY enabled AND available cues with positive weight
        active_cues = [
            info
            for info in cue_breakdown.values()
            if info.get("enabled") and info.get("available") and float(info.get("weight", 0.0)) > 0.0
        ]
        total_weight = sum(float(info["weight"]) for info in active_cues)

        if total_weight <= 0.0 or total_weight < cfg.min_available_weight:
            return PlaybackAssessment(
                label=PlaybackLabel.UNCERTAIN,
                live_evidence=0.0,
                playback_evidence=0.0,
                cue_breakdown=cue_breakdown,
                explanation=(
                    f"Insufficient reliable acoustic evidence (available_weight={total_weight:.2f} "
                    f"< min_available_weight={cfg.min_available_weight:.2f}); returning UNCERTAIN. "
                    f"{DISCLAIMER_TEXT}"
                ),
            )

        live_evidence = sum(info["live_cue"] * info["weight"] for info in active_cues) / total_weight
        playback_evidence = sum(info["playback_cue"] * info["weight"] for info in active_cues) / total_weight
        margin = live_evidence - playback_evidence

        if live_evidence >= cfg.min_positive_evidence and margin >= cfg.decision_margin:
            label = PlaybackLabel.LIVE_LIKELY
        elif playback_evidence >= cfg.min_positive_evidence and -margin >= cfg.decision_margin:
            label = PlaybackLabel.PLAYBACK_LIKELY
        else:
            label = PlaybackLabel.UNCERTAIN

        explanation = (
            f"Heuristic assessment: {label.value} "
            f"(live_evidence={live_evidence:.3f}, playback_evidence={playback_evidence:.3f}, "
            f"margin={margin:+.3f}, available_weight={total_weight:.2f}; "
            f"min_positive_evidence={cfg.min_positive_evidence:.2f}, "
            f"decision_margin={cfg.decision_margin:.2f}). "
            f"{DISCLAIMER_TEXT}"
        )

        return PlaybackAssessment(
            label=label,
            live_evidence=float(live_evidence),
            playback_evidence=float(playback_evidence),
            cue_breakdown=cue_breakdown,
            explanation=explanation,
        )

    @staticmethod
    def _is_reverb_available(reverb: Dict[str, Any]) -> bool:
        """Determine whether reverberation metrics contain a valid local offset measurement."""
        if not reverb:
            return False
        if "available" in reverb:
            if not bool(reverb["available"]):
                return False
        slope = reverb.get("decay_slope_db_per_sec")
        if slope is None:
            return False
        return math.isfinite(float(slope))

    @staticmethod
    def _ramp_up(value: float, low: float, high: float) -> float:
        """Linearly map value in [low, high] to [0.0, 1.0]."""
        span = high - low
        if span <= 1e-12:
            return 0.0
        return float(max(0.0, min(1.0, (value - low) / span)))

    @staticmethod
    def _ramp_down(value: float, low: float, high: float) -> float:
        """Linearly map value in [low, high] to [1.0, 0.0] (lower value = stronger cue)."""
        span = high - low
        if span <= 1e-12:
            return 0.0
        return float(max(0.0, min(1.0, (high - value) / span)))
