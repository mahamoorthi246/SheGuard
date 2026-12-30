"""Frozen configuration for the read-only SheGuard AI Multimodal Fusion layer."""

from dataclasses import dataclass
import math


class FusionConfigError(ValueError):
    """Raised when FusionConfig parameters are invalid."""


@dataclass(frozen=True)
class FusionConfig:
    """Configurable timestamp alignment and staleness thresholds.

    All thresholds are unvalidated engineering defaults for review-level
    organization only — NOT clinically or scientifically calibrated values.
    """

    sync_tolerance_sec: float = 5.0
    max_snapshot_age_sec: float = 15.0

    def __post_init__(self) -> None:
        for name, val in (
            ("sync_tolerance_sec", self.sync_tolerance_sec),
            ("max_snapshot_age_sec", self.max_snapshot_age_sec),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise FusionConfigError(f"{name} must be a real number, got {val!r}.")
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0:
                raise FusionConfigError(f"{name} must be finite and >= 0, got {val!r}.")
            object.__setattr__(self, name, fval)
