"""Deterministic unit tests for fusion.config and fusion.schema."""

import math
import pytest

from fusion.config import FusionConfig, FusionConfigError
from fusion.schema import (
    FusionSchemaError,
    ModalityAvailability,
    ModalityName,
    ModalitySnapshot,
    TimestampKind,
)


def test_fusion_config_validation() -> None:
    cfg = FusionConfig()
    assert cfg.sync_tolerance_sec == 5.0
    assert cfg.max_snapshot_age_sec == 15.0

    with pytest.raises(FusionConfigError):
        FusionConfig(sync_tolerance_sec=-1.0)
    with pytest.raises(FusionConfigError):
        FusionConfig(max_snapshot_age_sec=math.nan)
    with pytest.raises(FusionConfigError):
        FusionConfig(sync_tolerance_sec=True)  # type: ignore[arg-type]


def test_snapshot_immutability_and_original_output_unmutated() -> None:
    raw = {"score": 0.7, "nested": ["a", "b"]}
    snap = ModalitySnapshot(
        modality=ModalityName.AUDIO,
        availability=ModalityAvailability.AVAILABLE,
        timestamp_sec=100.0,
        timestamp_kind=TimestampKind.WALL_CLOCK_UTC,
        label="POSSIBLE_DISTRESS",
        raw_output=raw,
    )
    # Mutate caller dict after snapshot creation
    raw["score"] = 0.0
    raw["nested"].append("c")

    assert snap.raw_output is not None
    assert snap.raw_output["score"] == 0.7
    assert snap.raw_output["nested"] == ("a", "b")

    with pytest.raises(TypeError):
        snap.raw_output["score"] = 999.0  # type: ignore[index]


def test_invalid_snapshot_timestamps_and_fields_rejected() -> None:
    with pytest.raises(FusionSchemaError):
        ModalitySnapshot(
            modality=ModalityName.MOTION,
            availability=ModalityAvailability.AVAILABLE,
            timestamp_sec=10.0,
            timestamp_kind=None,  # kind required when ts is given
        )
    with pytest.raises(FusionSchemaError):
        ModalitySnapshot(
            modality=ModalityName.MOTION,
            availability=ModalityAvailability.AVAILABLE,
            timestamp_sec=-1.0,
            timestamp_kind=TimestampKind.MONOTONIC,
        )
    with pytest.raises(FusionSchemaError):
        ModalitySnapshot(
            modality=ModalityName.MOTION,
            availability=ModalityAvailability.AVAILABLE,
            timestamp_sec=math.inf,
            timestamp_kind=TimestampKind.MONOTONIC,
        )
