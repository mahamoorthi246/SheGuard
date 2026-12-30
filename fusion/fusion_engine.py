"""Deterministic, read-only MultimodalFusionEngine for SheGuard AI.

Organizes immutable Audio, Location, and Motion snapshots into a transparent
``ContextualRiskAssessment`` for review ONLY.

Safety guarantees:
- Never mutates input snapshots or underlying module outputs.
- Never treats missing, UNKNOWN, FAULT, or stale data as zero risk.
- Never lets UNKNOWN Motion or Location suppress Audio POSSIBLE_DISTRESS.
- Never assumes wall-clock UTC and monotonic timestamps are interchangeable.
- Never elevates Motion FALL_LIKE alone to HIGH_REVIEW.
- Always marks output ``is_calibrated=False`` (never a probability).
- Zero SMS, SOS, calls, notifications, network calls, or side effects.
"""

from typing import Dict, List, Optional, Tuple

from fusion.config import FusionConfig
from fusion.schema import (
    ContextualRiskAssessment,
    ModalityAvailability,
    ModalityName,
    ModalitySnapshot,
    ReviewLevel,
    SyncStatus,
    TimestampKind,
)


UNCALIBRATED_DISCLAIMER = (
    "Read-only uncalibrated review summary only; NOT a probability of danger "
    "and NOT clinically or scientifically validated."
)


def _normalize_snapshot(
    snap: Optional[ModalitySnapshot],
    expected_modality: ModalityName,
    warnings: List[str],
) -> ModalitySnapshot:
    if snap is None:
        return ModalitySnapshot(
            modality=expected_modality,
            availability=ModalityAvailability.UNKNOWN,
            label="UNKNOWN",
            warnings=(f"{expected_modality.value} snapshot not provided.",),
        )
    if not isinstance(snap, ModalitySnapshot):
        warnings.append(
            f"Invalid {expected_modality.value} snapshot type ({type(snap).__name__}); treated as FAULT."
        )
        return ModalitySnapshot(
            modality=expected_modality,
            availability=ModalityAvailability.FAULT,
            label="INVALID_INPUT",
            warnings=(f"Invalid snapshot object type: {type(snap).__name__}.",),
        )
    if snap.modality != expected_modality:
        warnings.append(
            f"Mismatched modality {snap.modality.value} in {expected_modality.value} slot; treated as FAULT."
        )
        return ModalitySnapshot(
            modality=expected_modality,
            availability=ModalityAvailability.FAULT,
            label="MODALITY_MISMATCH",
            warnings=(f"Expected {expected_modality.value}, got {snap.modality.value}.",),
        )
    return snap


class MultimodalFusionEngine:
    """Read-only rule-based engine aligning Audio, Location, and Motion evidence."""

    def __init__(self, config: FusionConfig = FusionConfig()) -> None:
        if not isinstance(config, FusionConfig):
            raise TypeError(f"config must be a FusionConfig, got {type(config).__name__}.")
        self.config = config

    def fuse(
        self,
        *,
        audio: Optional[ModalitySnapshot] = None,
        location: Optional[ModalitySnapshot] = None,
        motion: Optional[ModalitySnapshot] = None,
        reference_timestamp_sec: Optional[float] = None,
        reference_timestamp_kind: Optional[TimestampKind] = None,
    ) -> ContextualRiskAssessment:
        """Organize available snapshots into an immutable ``ContextualRiskAssessment``."""
        warnings: List[str] = []
        rules: List[str] = []
        evidence: List[str] = []

        snaps: Dict[ModalityName, ModalitySnapshot] = {
            ModalityName.AUDIO: _normalize_snapshot(audio, ModalityName.AUDIO, warnings),
            ModalityName.LOCATION: _normalize_snapshot(location, ModalityName.LOCATION, warnings),
            ModalityName.MOTION: _normalize_snapshot(motion, ModalityName.MOTION, warnings),
        }

        original_labels = {m.value: s.label for m, s in snaps.items()}
        effective_avail: Dict[ModalityName, ModalityAvailability] = {
            m: s.availability for m, s in snaps.items()
        }

        for m, s in snaps.items():
            for w in s.warnings:
                msg = f"[{m.value}] {w}"
                if msg not in warnings:
                    warnings.append(msg)

        # Staleness check against explicit reference timestamp (same clock domain only!)
        if reference_timestamp_sec is not None and reference_timestamp_kind is not None:
            for m, s in snaps.items():
                if effective_avail[m] != ModalityAvailability.AVAILABLE:
                    continue
                if s.timestamp_sec is None or s.timestamp_kind is None:
                    continue
                if s.timestamp_kind != reference_timestamp_kind:
                    effective_avail[m] = ModalityAvailability.UNKNOWN
                    warnings.append(
                        f"[{m.value}] Clock domain mismatch ({s.timestamp_kind.value} vs "
                        f"{reference_timestamp_kind.value}); snapshot marked UNKNOWN."
                    )
                    continue
                age = reference_timestamp_sec - s.timestamp_sec
                if age > self.config.max_snapshot_age_sec:
                    effective_avail[m] = ModalityAvailability.UNKNOWN
                    rules.append(f"{m.value}_STALE_SNAPSHOT")
                    warnings.append(
                        f"[{m.value}] Snapshot age ({age:.2f}s) exceeds max_snapshot_age_sec "
                        f"({self.config.max_snapshot_age_sec:.2f}s); marked UNKNOWN."
                    )

        # Timestamp synchronization across available snapshots
        sync_status = self._assess_sync(snaps, effective_avail, warnings)

        avail_map = {m.value: effective_avail[m].value for m in ModalityName}
        avail_count = sum(1 for v in effective_avail.values() if v == ModalityAvailability.AVAILABLE)
        completeness = float(avail_count) / 3.0

        # Extract effective labels (only from AVAILABLE snapshots)
        a_lbl = snaps[ModalityName.AUDIO].label if effective_avail[ModalityName.AUDIO] == ModalityAvailability.AVAILABLE else "UNKNOWN"
        l_lbl = snaps[ModalityName.LOCATION].label if effective_avail[ModalityName.LOCATION] == ModalityAvailability.AVAILABLE else "UNKNOWN"
        m_lbl = snaps[ModalityName.MOTION].label if effective_avail[ModalityName.MOTION] == ModalityAvailability.AVAILABLE else "UNKNOWN"

        if avail_count == 0:
            rules.append("ALL_MODALITIES_UNAVAILABLE")
            warnings.append(UNCALIBRATED_DISCLAIMER)
            return ContextualRiskAssessment(
                review_level=ReviewLevel.UNKNOWN,
                modality_availability=avail_map,
                original_labels=original_labels,
                triggered_rules=tuple(rules),
                evidence=("no_available_modality",),
                modality_completeness=0.0,
                sync_status=sync_status,
                is_calibrated=False,
                explanation="All modalities are UNKNOWN, stale, or faulted; returning UNKNOWN.",
                warnings=tuple(warnings),
            )

        audio_distress = a_lbl == "POSSIBLE_DISTRESS"
        audio_uncertain = a_lbl == "UNCERTAIN"
        motion_high = m_lbl in ("FALL_LIKE", "SUDDEN_MOVEMENT", "PROLONGED_INACTIVITY")
        motion_fall = m_lbl == "FALL_LIKE"
        location_elevated = l_lbl == "ELEVATED_PROXY"
        location_moderate = l_lbl == "MODERATE_PROXY"

        if audio_distress:
            evidence.append(f"audio={a_lbl}")
        elif a_lbl != "UNKNOWN":
            evidence.append(f"audio={a_lbl}")
        if l_lbl != "UNKNOWN":
            evidence.append(f"location={l_lbl}")
        if m_lbl != "UNKNOWN":
            evidence.append(f"motion={m_lbl}")

        corroborating_count = int(motion_high) + int(location_elevated or location_moderate)

        # Transparent conservative review rules
        if audio_distress and corroborating_count >= 1:
            level = ReviewLevel.HIGH_REVIEW
            rules.append("AUDIO_DISTRESS_WITH_CORROBORATION")
            if motion_high:
                rules.append("MOTION_CORROBORATES_AUDIO")
            if location_elevated or location_moderate:
                rules.append("LOCATION_CORROBORATES_AUDIO")
            explanation = (
                "HIGH_REVIEW: Audio POSSIBLE_DISTRESS is corroborated by additional "
                "context (motion and/or location proxy). Uncalibrated review indicator only."
            )
        elif audio_distress:
            # Safety-first: UNKNOWN/STATIONARY Motion or LOW_PROXY Location NEVER suppresses Audio distress
            level = ReviewLevel.MODERATE_REVIEW
            rules.append("AUDIO_POSSIBLE_DISTRESS_PRESERVED")
            if m_lbl == "STATIONARY":
                rules.append("AUDIO_NOT_SUPPRESSED_BY_STATIONARY_MOTION")
            if l_lbl == "LOW_PROXY":
                rules.append("AUDIO_NOT_SUPPRESSED_BY_LOW_LOCATION_PROXY")
            if effective_avail[ModalityName.MOTION] != ModalityAvailability.AVAILABLE:
                rules.append("AUDIO_NOT_REDUCED_BY_UNKNOWN_MOTION")
            if effective_avail[ModalityName.LOCATION] != ModalityAvailability.AVAILABLE:
                rules.append("AUDIO_NOT_REDUCED_BY_UNKNOWN_LOCATION")
            explanation = (
                "MODERATE_REVIEW: Audio POSSIBLE_DISTRESS remains visible regardless of "
                "motion or location state. Uncalibrated review indicator only."
            )
        elif motion_fall and location_elevated:
            level = ReviewLevel.MODERATE_REVIEW
            rules.append("MOTION_FALL_LIKE_WITH_ELEVATED_LOCATION")
            explanation = (
                "MODERATE_REVIEW: Heuristic motion FALL_LIKE observed alongside elevated "
                "location proxy (without audio confirmation). Uncalibrated review indicator only."
            )
        elif motion_fall:
            # Never auto-produce HIGH_REVIEW from Motion FALL_LIKE alone
            level = ReviewLevel.MODERATE_REVIEW
            rules.append("MOTION_FALL_LIKE_ALONE_NO_HIGH_REVIEW")
            explanation = (
                "MODERATE_REVIEW: Motion FALL_LIKE indicator alone does NOT produce HIGH_REVIEW "
                "(requires corroboration; uncalibrated heuristic)."
            )
        elif audio_uncertain or motion_high or location_elevated:
            level = ReviewLevel.MODERATE_REVIEW
            rules.append("ELEVATED_SINGLE_MODALITY_FOR_REVIEW")
            explanation = (
                "MODERATE_REVIEW: One or more modalities show elevated/uncertain heuristic cues "
                "warranting review. Uncalibrated indicator only."
            )
        else:
            level = ReviewLevel.LOW_REVIEW
            rules.append("NO_ELEVATED_CUES_IN_AVAILABLE_MODALITIES")
            explanation = (
                "LOW_REVIEW: Available modalities show no elevated heuristic cues "
                f"(completeness={completeness:.0%}). Uncalibrated indicator only."
            )

        warnings.append(UNCALIBRATED_DISCLAIMER)
        return ContextualRiskAssessment(
            review_level=level,
            modality_availability=avail_map,
            original_labels=original_labels,
            triggered_rules=tuple(rules),
            evidence=tuple(evidence),
            modality_completeness=completeness,
            sync_status=sync_status,
            is_calibrated=False,
            explanation=explanation,
            warnings=tuple(warnings),
        )

    def _assess_sync(
        self,
        snaps: Dict[ModalityName, ModalitySnapshot],
        effective_avail: Dict[ModalityName, ModalityAvailability],
        warnings: List[str],
    ) -> SyncStatus:
        timed: List[Tuple[ModalityName, float, TimestampKind]] = []
        for m, s in snaps.items():
            if (
                effective_avail[m] == ModalityAvailability.AVAILABLE
                and s.timestamp_sec is not None
                and s.timestamp_kind is not None
            ):
                timed.append((m, s.timestamp_sec, s.timestamp_kind))

        if len(timed) < 2:
            return SyncStatus.INSUFFICIENT_TIMESTAMPS

        kinds = {t[2] for t in timed}
        if len(kinds) > 1:
            warnings.append(
                "Incompatible timestamp clock domains across modalities "
                "(WALL_CLOCK_UTC vs MONOTONIC); timestamps not compared."
            )
            return SyncStatus.INCOMPATIBLE_CLOCKS

        ts_vals = [t[1] for t in timed]
        span = max(ts_vals) - min(ts_vals)
        if span > self.config.sync_tolerance_sec:
            warnings.append(
                f"Modality timestamps differ by {span:.2f}s (> sync_tolerance_sec="
                f"{self.config.sync_tolerance_sec:.2f}s)."
            )
            return SyncStatus.OUT_OF_SYNC

        avail_total = sum(1 for v in effective_avail.values() if v == ModalityAvailability.AVAILABLE)
        if len(timed) == avail_total and avail_total == 3:
            return SyncStatus.SYNCHRONIZED
        return SyncStatus.PARTIAL_SYNC
