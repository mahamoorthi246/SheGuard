"""Temporal verification module for multi-window audio evidence aggregation.

Provides rolling-window history, exponentially recency-weighted evidence
aggregation, consecutive-window confirmation to guard against single-window
false alarms, and hysteresis to stabilize state transitions.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any, Deque, Dict, List, Optional

from audio.config import TemporalConfig


logger = logging.getLogger(__name__)


class TemporalState(str, Enum):
    """Aggregated multi-window verification state."""

    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    CONFIRMED_DISTRESS = "CONFIRMED_DISTRESS"


@dataclass(frozen=True)
class WindowRecord:
    """Summary of evidence observed in a single analysis window."""

    window_index: int
    start_sec: float
    end_sec: float
    distress_evidence: float
    playback_label: Optional[str]
    is_silent: bool
    above_threshold: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_index": int(self.window_index),
            "start_sec": float(self.start_sec),
            "end_sec": float(self.end_sec),
            "distress_evidence": float(self.distress_evidence),
            "playback_label": self.playback_label,
            "is_silent": bool(self.is_silent),
            "above_threshold": bool(self.above_threshold),
        }


@dataclass(frozen=True)
class TemporalAssessment:
    """Aggregated verification result over recent analysis windows."""

    state: TemporalState
    aggregated_evidence: float
    mean_evidence: float
    peak_evidence: float
    consecutive_distress_windows: int
    active_window_count: int
    history: List[WindowRecord]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "aggregated_evidence": float(self.aggregated_evidence),
            "mean_evidence": float(self.mean_evidence),
            "peak_evidence": float(self.peak_evidence),
            "consecutive_distress_windows": int(self.consecutive_distress_windows),
            "active_window_count": int(self.active_window_count),
            "history": [rec.to_dict() for rec in self.history],
        }


class TemporalVerifier:
    """Maintains rolling window evidence with smoothing and hysteresis."""

    def __init__(self, config: TemporalConfig = TemporalConfig()) -> None:
        self.config = config
        self._window_history: Deque[WindowRecord] = deque(maxlen=max(1, config.history_size))
        self._all_history: List[WindowRecord] = []
        self._current_state: TemporalState = TemporalState.NORMAL

    @property
    def history(self) -> List[WindowRecord]:
        """Return all window records observed since initialization or reset."""
        return list(self._all_history)

    def reset(self) -> None:
        """Clear accumulated window history and reset state to NORMAL."""
        self._window_history.clear()
        self._all_history.clear()
        self._current_state = TemporalState.NORMAL

    def update(
        self,
        window_index: int,
        start_sec: float,
        end_sec: float,
        distress_evidence: float,
        playback_label: Optional[str] = None,
        is_silent: bool = False,
    ) -> TemporalAssessment:
        """Ingest one window's evidence and return the updated temporal assessment."""
        if not (0.0 <= distress_evidence <= 1.0):
            raise ValueError(
                f"distress_evidence must be in [0.0, 1.0], got {distress_evidence}"
            )

        above_threshold = (
            not is_silent and distress_evidence >= self.config.window_distress_threshold
        )
        record = WindowRecord(
            window_index=window_index,
            start_sec=start_sec,
            end_sec=end_sec,
            distress_evidence=float(distress_evidence),
            playback_label=playback_label,
            is_silent=is_silent,
            above_threshold=above_threshold,
        )
        self._window_history.append(record)
        self._all_history.append(record)

        recent = list(self._window_history)
        active = [r for r in recent if not r.is_silent]

        if not active:
            self._current_state = TemporalState.NORMAL
            return TemporalAssessment(
                state=self._current_state,
                aggregated_evidence=0.0,
                mean_evidence=0.0,
                peak_evidence=0.0,
                consecutive_distress_windows=0,
                active_window_count=0,
                history=list(self._all_history),
            )

        # Recency-weighted average over the rolling window
        weights: List[float] = []
        values: List[float] = []
        decay = self.config.recency_decay
        n = len(recent)
        for idx, rec in enumerate(recent):
            if rec.is_silent:
                continue
            age = (n - 1) - idx
            weights.append(decay ** age)
            values.append(rec.distress_evidence)

        weight_sum = sum(weights)
        aggregated = sum(w * v for w, v in zip(weights, values)) / weight_sum if weight_sum > 0 else 0.0
        mean_ev = sum(values) / float(len(values))
        peak_ev = max(values)

        # Count trailing consecutive windows above distress threshold
        consecutive = 0
        for rec in reversed(recent):
            if rec.above_threshold:
                consecutive += 1
            else:
                break

        cfg = self.config
        if self._current_state == TemporalState.CONFIRMED_DISTRESS:
            # Hysteresis: remain confirmed until aggregated evidence drops below release threshold
            if aggregated < cfg.hysteresis_release_threshold:
                self._current_state = (
                    TemporalState.ELEVATED
                    if aggregated >= cfg.uncertain_distress_threshold
                    else TemporalState.NORMAL
                )
        else:
            if (
                len(active) >= cfg.min_windows_for_confirmation
                and consecutive >= cfg.consecutive_required
                and aggregated >= cfg.aggregated_distress_threshold
            ):
                self._current_state = TemporalState.CONFIRMED_DISTRESS
            elif (
                aggregated >= cfg.uncertain_distress_threshold
                or peak_ev >= cfg.window_distress_threshold
            ):
                self._current_state = TemporalState.ELEVATED
            else:
                self._current_state = TemporalState.NORMAL

        return TemporalAssessment(
            state=self._current_state,
            aggregated_evidence=float(aggregated),
            mean_evidence=float(mean_ev),
            peak_evidence=float(peak_ev),
            consecutive_distress_windows=consecutive,
            active_window_count=len(active),
            history=list(self._all_history),
        )
