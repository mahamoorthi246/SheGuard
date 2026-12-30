"""Immutable schemas for the read-only SheGuard AI Multimodal Fusion layer.

Design principles:
- Pure Python standard library (zero imports from audio/, location/, or motion/
  internals, so this layer has zero dependency or circular-import risk).
- Explicit timestamp contract: ``WALL_CLOCK_UTC`` and ``MONOTONIC`` timestamps
  are NEVER silently mixed or assumed interchangeable.
- Original module outputs are copied into immutable scalar/tuple/frozendict-like
  representations so callers cannot mutate inputs or outputs.
- All outputs are explicitly uncalibrated review indicators (``is_calibrated=False``),
  NEVER calibrated probabilities.
"""

from dataclasses import dataclass
from enum import Enum
import math
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple


class FusionSchemaError(ValueError):
    """Raised when a modality snapshot violates the fusion schema contract."""


class ModalityName(str, Enum):
    AUDIO = "AUDIO"
    LOCATION = "LOCATION"
    MOTION = "MOTION"


class ModalityAvailability(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNKNOWN = "UNKNOWN"
    FAULT = "FAULT"


class TimestampKind(str, Enum):
    """Explicit clock domain for a snapshot timestamp."""

    WALL_CLOCK_UTC = "WALL_CLOCK_UTC"
    MONOTONIC = "MONOTONIC"


class SyncStatus(str, Enum):
    SYNCHRONIZED = "SYNCHRONIZED"
    PARTIAL_SYNC = "PARTIAL_SYNC"
    OUT_OF_SYNC = "OUT_OF_SYNC"
    INCOMPATIBLE_CLOCKS = "INCOMPATIBLE_CLOCKS"
    INSUFFICIENT_TIMESTAMPS = "INSUFFICIENT_TIMESTAMPS"


class ReviewLevel(str, Enum):
    """Non-authoritative contextual review level (NOT a danger determination)."""

    UNKNOWN = "UNKNOWN"
    LOW_REVIEW = "LOW_REVIEW"
    MODERATE_REVIEW = "MODERATE_REVIEW"
    HIGH_REVIEW = "HIGH_REVIEW"


def _freeze_value(value: Any) -> Any:
    """Recursively convert dicts/lists/sets into immutable copies."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, set):
        return frozenset(_freeze_value(v) for v in value)
    if isinstance(value, Enum):
        return value.value
    return str(value)


def _thaw_value(value: Any) -> Any:
    """Convert frozen values back into plain JSON-serializable Python copies."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _thaw_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw_value(v) for v in value]
    if isinstance(value, frozenset):
        return sorted(_thaw_value(v) for v in value)
    return str(value)


def _validate_timestamp(ts: Any, kind: Any) -> Tuple[Optional[float], Optional[TimestampKind]]:
    if ts is None:
        return None, None
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        raise FusionSchemaError(f"timestamp_sec must be a real number or None, got {ts!r}.")
    fval = float(ts)
    if not math.isfinite(fval) or fval < 0.0:
        raise FusionSchemaError(f"timestamp_sec must be finite and >= 0, got {ts!r}.")
    if not isinstance(kind, TimestampKind):
        raise FusionSchemaError(
            f"timestamp_kind must be a TimestampKind when timestamp_sec is provided, got {kind!r}."
        )
    return fval, kind


@dataclass(frozen=True)
class ModalitySnapshot:
    """Independent immutable snapshot of one modality's latest output."""

    modality: ModalityName
    availability: ModalityAvailability
    timestamp_sec: Optional[float] = None
    timestamp_kind: Optional[TimestampKind] = None
    label: str = "UNKNOWN"
    raw_output: Optional[Mapping[str, Any]] = None
    is_calibrated: bool = False
    warnings: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.modality, ModalityName):
            raise FusionSchemaError(f"modality must be ModalityName, got {self.modality!r}.")
        if not isinstance(self.availability, ModalityAvailability):
            raise FusionSchemaError(
                f"availability must be ModalityAvailability, got {self.availability!r}."
            )
        ts, kind = _validate_timestamp(self.timestamp_sec, self.timestamp_kind)
        if not isinstance(self.label, str) or not self.label.strip():
            raise FusionSchemaError("label must be a non-empty string.")
        if self.raw_output is not None and not isinstance(self.raw_output, Mapping):
            raise FusionSchemaError(
                f"raw_output must be a mapping or None, got {type(self.raw_output).__name__}."
            )
        frozen_raw = _freeze_value(self.raw_output) if self.raw_output is not None else None
        frozen_warnings = tuple(str(w) for w in self.warnings)

        object.__setattr__(self, "timestamp_sec", ts)
        object.__setattr__(self, "timestamp_kind", kind)
        object.__setattr__(self, "label", self.label.strip())
        object.__setattr__(self, "raw_output", frozen_raw)
        object.__setattr__(self, "is_calibrated", bool(self.is_calibrated))
        object.__setattr__(self, "warnings", frozen_warnings)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality.value,
            "availability": self.availability.value,
            "timestamp_sec": self.timestamp_sec,
            "timestamp_kind": self.timestamp_kind.value if self.timestamp_kind is not None else None,
            "label": self.label,
            "raw_output": _thaw_value(self.raw_output) if self.raw_output is not None else None,
            "is_calibrated": self.is_calibrated,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ContextualRiskAssessment:
    """Immutable read-only review summary organizing available modality evidence.

    IMPORTANT: This is NOT a calibrated probability and does NOT determine
    whether a person is actually in danger.
    """

    review_level: ReviewLevel
    modality_availability: Mapping[str, str]
    original_labels: Mapping[str, str]
    triggered_rules: Tuple[str, ...]
    evidence: Tuple[str, ...]
    modality_completeness: float
    sync_status: SyncStatus
    is_calibrated: bool
    explanation: str
    warnings: Tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality_availability", _freeze_value(self.modality_availability))
        object.__setattr__(self, "original_labels", _freeze_value(self.original_labels))
        object.__setattr__(self, "is_calibrated", False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "review_level": self.review_level.value,
            "modality_availability": _thaw_value(self.modality_availability),
            "original_labels": _thaw_value(self.original_labels),
            "triggered_rules": list(self.triggered_rules),
            "evidence": list(self.evidence),
            "modality_completeness": round(self.modality_completeness, 4),
            "sync_status": self.sync_status.value,
            "is_calibrated": False,
            "explanation": self.explanation,
            "warnings": list(self.warnings),
        }
