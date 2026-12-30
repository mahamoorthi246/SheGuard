"""Deterministic synthetic unit tests for fusion.fusion_engine (Task 14).

Tests all 10 required conservative fusion scenarios plus fault/malformed-input
isolation, clock-domain mismatch, staleness, and strict uncalibrated output.
"""

from fusion.config import FusionConfig
from fusion.fusion_engine import MultimodalFusionEngine
from fusion.schema import (
    ModalityAvailability,
    ModalityName,
    ModalitySnapshot,
    ReviewLevel,
    SyncStatus,
    TimestampKind,
)


def _audio(label: str, ts: float = 100.0, kind: TimestampKind = TimestampKind.WALL_CLOCK_UTC, avail: ModalityAvailability = ModalityAvailability.AVAILABLE) -> ModalitySnapshot:
    return ModalitySnapshot(
        modality=ModalityName.AUDIO,
        availability=avail,
        timestamp_sec=ts if avail == ModalityAvailability.AVAILABLE else None,
        timestamp_kind=kind if avail == ModalityAvailability.AVAILABLE else None,
        label=label,
        raw_output={"assessment": label},
    )


def _location(label: str, ts: float = 100.0, kind: TimestampKind = TimestampKind.WALL_CLOCK_UTC, avail: ModalityAvailability = ModalityAvailability.AVAILABLE) -> ModalitySnapshot:
    return ModalitySnapshot(
        modality=ModalityName.LOCATION,
        availability=avail,
        timestamp_sec=ts if avail == ModalityAvailability.AVAILABLE else None,
        timestamp_kind=kind if avail == ModalityAvailability.AVAILABLE else None,
        label=label,
        raw_output={"risk_level": label},
    )


def _motion(label: str, ts: float = 100.0, kind: TimestampKind = TimestampKind.WALL_CLOCK_UTC, avail: ModalityAvailability = ModalityAvailability.AVAILABLE) -> ModalitySnapshot:
    return ModalitySnapshot(
        modality=ModalityName.MOTION,
        availability=avail,
        timestamp_sec=ts if avail == ModalityAvailability.AVAILABLE else None,
        timestamp_kind=kind if avail == ModalityAvailability.AVAILABLE else None,
        label=label,
        raw_output={"state": label},
    )


def test_audio_distress_not_suppressed_by_stationary_motion_or_low_location() -> None:
    engine = MultimodalFusionEngine()
    res = engine.fuse(
        audio=_audio("POSSIBLE_DISTRESS"),
        location=_location("LOW_PROXY"),
        motion=_motion("STATIONARY"),
    )
    assert res.review_level == ReviewLevel.MODERATE_REVIEW
    assert res.is_calibrated is False
    assert "AUDIO_NOT_SUPPRESSED_BY_STATIONARY_MOTION" in res.triggered_rules
    assert "AUDIO_NOT_SUPPRESSED_BY_LOW_LOCATION_PROXY" in res.triggered_rules
    assert res.original_labels["AUDIO"] == "POSSIBLE_DISTRESS"
    assert res.sync_status == SyncStatus.SYNCHRONIZED


def test_unknown_motion_and_unknown_location_do_not_reduce_audio_evidence() -> None:
    engine = MultimodalFusionEngine()
    res = engine.fuse(
        audio=_audio("POSSIBLE_DISTRESS"),
        location=None,
        motion=_motion("UNKNOWN", avail=ModalityAvailability.UNKNOWN),
    )
    assert res.review_level == ReviewLevel.MODERATE_REVIEW
    assert "AUDIO_NOT_REDUCED_BY_UNKNOWN_MOTION" in res.triggered_rules
    assert "AUDIO_NOT_REDUCED_BY_UNKNOWN_LOCATION" in res.triggered_rules
    assert res.modality_completeness < 1.0


def test_all_missing_returns_unknown() -> None:
    engine = MultimodalFusionEngine()
    res = engine.fuse()
    assert res.review_level == ReviewLevel.UNKNOWN
    assert res.modality_completeness == 0.0
    assert "ALL_MODALITIES_UNAVAILABLE" in res.triggered_rules
    assert res.is_calibrated is False


def test_fault_and_malformed_inputs_isolated_without_crash() -> None:
    engine = MultimodalFusionEngine()
    res = engine.fuse(
        audio=_audio("POSSIBLE_DISTRESS"),
        location="malformed_object",  # type: ignore[arg-type]
        motion=_motion("SENSOR_FAULT", avail=ModalityAvailability.FAULT),
    )
    assert res.review_level == ReviewLevel.MODERATE_REVIEW
    assert res.modality_availability["LOCATION"] == "FAULT"
    assert res.modality_availability["MOTION"] == "FAULT"
    assert res.original_labels["AUDIO"] == "POSSIBLE_DISTRESS"


def test_stale_snapshots_marked_unknown() -> None:
    engine = MultimodalFusionEngine(FusionConfig(max_snapshot_age_sec=10.0))
    res = engine.fuse(
        audio=_audio("POSSIBLE_DISTRESS", ts=50.0),
        location=_location("LOW_PROXY", ts=100.0),
        motion=_motion("STATIONARY", ts=100.0),
        reference_timestamp_sec=100.0,
        reference_timestamp_kind=TimestampKind.WALL_CLOCK_UTC,
    )
    assert res.modality_availability["AUDIO"] == "UNKNOWN"
    assert "AUDIO_STALE_SNAPSHOT" in res.triggered_rules
    assert res.review_level == ReviewLevel.LOW_REVIEW


def test_incompatible_clock_domains_detected() -> None:
    engine = MultimodalFusionEngine()
    res = engine.fuse(
        audio=_audio("NORMAL", ts=100.0, kind=TimestampKind.WALL_CLOCK_UTC),
        motion=_motion("STATIONARY", ts=12.0, kind=TimestampKind.MONOTONIC),
    )
    assert res.sync_status == SyncStatus.INCOMPATIBLE_CLOCKS


def test_motion_fall_like_alone_never_produces_high_review() -> None:
    engine = MultimodalFusionEngine()
    res = engine.fuse(
        audio=_audio("NORMAL"),
        location=_location("LOW_PROXY"),
        motion=_motion("FALL_LIKE"),
    )
    assert res.review_level == ReviewLevel.MODERATE_REVIEW
    assert "MOTION_FALL_LIKE_ALONE_NO_HIGH_REVIEW" in res.triggered_rules
    assert res.is_calibrated is False


def test_corroborating_modalities_produce_high_review_with_transparent_rules() -> None:
    engine = MultimodalFusionEngine()
    res = engine.fuse(
        audio=_audio("POSSIBLE_DISTRESS"),
        location=_location("ELEVATED_PROXY"),
        motion=_motion("FALL_LIKE"),
    )
    assert res.review_level == ReviewLevel.HIGH_REVIEW
    assert "AUDIO_DISTRESS_WITH_CORROBORATION" in res.triggered_rules
    assert "MOTION_CORROBORATES_AUDIO" in res.triggered_rules
    assert "LOCATION_CORROBORATES_AUDIO" in res.triggered_rules
    assert res.is_calibrated is False
    d = res.to_dict()
    assert d["is_calibrated"] is False
    assert d["review_level"] == "HIGH_REVIEW"
    assert "probability" not in d
