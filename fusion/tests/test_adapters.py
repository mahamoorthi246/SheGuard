"""Deterministic unit tests for fusion.adapters using actual module result objects."""

import math

import pytest

from audio.decision_engine import DecisionEngine
from audio.playback_analyzer import PlaybackAssessment, PlaybackLabel
from audio.temporal_verifier import TemporalAssessment, TemporalState
from fusion.adapters import (
    FusionAdapterError,
    audio_to_snapshot,
    location_to_snapshot,
    motion_to_snapshot,
)
from fusion.fusion_engine import MultimodalFusionEngine
from fusion.schema import ModalityAvailability, ReviewLevel, TimestampKind
from location.risk_scorer import LocationRiskScorer
from motion.config import MotionConfig
from motion.motion_pipeline import MotionPipeline
from motion.schema import IMUSample, MotionStatus, MotionWindow


def _real_audio_decision(distress_ev: float = 0.72):
    playback = PlaybackAssessment(
        label=PlaybackLabel.LIVE_LIKELY,
        live_evidence=0.7,
        playback_evidence=0.1,
        cue_breakdown={},
        explanation="synthetic live",
    )
    temporal = TemporalAssessment(
        state=TemporalState.CONFIRMED_DISTRESS,
        aggregated_evidence=distress_ev,
        mean_evidence=distress_ev,
        peak_evidence=distress_ev,
        consecutive_distress_windows=2,
        active_window_count=2,
        history=[],
    )
    return DecisionEngine().decide(
        top_predictions=[("Screaming", distress_ev)],
        distress_scores={"Screaming": distress_ev},
        combined_distress_evidence=distress_ev,
        playback=playback,
        temporal=temporal,
    )


def _real_location_score(inside: bool = True):
    scorer = LocationRiskScorer()
    if not inside:
        return scorer.score({"inside_tamil_nadu": False, "coverage_status": "OUTSIDE"})
    return scorer.score(
        {
            "inside_tamil_nadu": True,
            "coverage_status": "INSIDE_TAMIL_NADU",
            "black_marble_2025": {"radiance_nW_cm2_sr": 0.5, "quality_flag": 0},
            "worldpop_2026": {"radius_500m_pop_sum": 50.0},
            "osm": {
                "status": "AVAILABLE",
                "pois": {
                    "police_stations": {"nearest_distance_m": 2500.0},
                    "hospitals": {"nearest_distance_m": 2500.0},
                    "shops": {"count_in_radius": 0},
                    "marketplaces": {"count_in_radius": 0},
                    "bus_stations": {"count_in_radius": 0},
                    "railway_stations": {"count_in_radius": 0},
                    "colleges": {"count_in_radius": 0},
                },
            },
            "district_crime_2023": {
                "status": "AVAILABLE_DISTRICT_AGGREGATE",
                "district_name": "SYNTHETIC",
                "rates_per_100k_or_reported": {"assault_modesty_rate": 18.0},
            },
        }
    )


def _real_motion_result(peak: float = 9.81, forced_status=None):
    cfg = MotionConfig(sample_rate_hz=50.0, window_duration_sec=2.0, hop_duration_sec=2.0)
    samples = [
        IMUSample(timestamp_sec=i * 0.02, accel_xyz=(0.0, 0.0, peak if i == 40 else 9.81))
        for i in range(100)
    ]
    pipe = MotionPipeline(config=cfg)
    if forced_status is not None:
        win = MotionWindow.from_samples(samples, window_id="w_fault", config=cfg, forced_status=forced_status)
        return pipe.process_window(win)
    return pipe.process_samples(samples)


def test_real_audio_location_motion_adapters_and_fusion_integration() -> None:
    audio_res = _real_audio_decision(0.75)
    loc_res = _real_location_score(inside=True)
    mot_res = _real_motion_result(peak=25.0)

    a_snap = audio_to_snapshot(audio_res, timestamp_sec=100.0, timestamp_kind=TimestampKind.WALL_CLOCK_UTC)
    l_snap = location_to_snapshot(loc_res, timestamp_sec=101.0, timestamp_kind=TimestampKind.WALL_CLOCK_UTC)
    m_snap = motion_to_snapshot(mot_res, timestamp_sec=100.5, timestamp_kind=TimestampKind.WALL_CLOCK_UTC)

    assert a_snap.label == "POSSIBLE_DISTRESS"
    assert a_snap.is_calibrated is False
    assert l_snap.label in ("MODERATE_PROXY", "ELEVATED_PROXY")
    assert l_snap.is_calibrated is False
    assert len(l_snap.warnings) >= 1
    assert m_snap.label == "SUDDEN_MOVEMENT"
    assert m_snap.is_calibrated is False

    fused = MultimodalFusionEngine().fuse(audio=a_snap, location=l_snap, motion=m_snap)
    assert fused.review_level == ReviewLevel.HIGH_REVIEW
    assert fused.is_calibrated is False
    assert "AUDIO_DISTRESS_WITH_CORROBORATION" in fused.triggered_rules


def test_unknown_and_fault_preservation() -> None:
    loc_unk = _real_location_score(inside=False)
    l_snap = location_to_snapshot(loc_unk, timestamp_sec=10.0, timestamp_kind=TimestampKind.MONOTONIC)
    assert l_snap.availability == ModalityAvailability.UNKNOWN
    assert l_snap.label == "UNKNOWN"

    mot_fault = _real_motion_result(forced_status=MotionStatus.SENSOR_FAULT)
    m_snap = motion_to_snapshot(mot_fault, timestamp_sec=10.0, timestamp_kind=TimestampKind.MONOTONIC)
    assert m_snap.availability == ModalityAvailability.FAULT

    bad_audio = audio_to_snapshot(None, timestamp_sec=10.0, timestamp_kind=TimestampKind.MONOTONIC)
    assert bad_audio.availability == ModalityAvailability.FAULT


def test_missing_and_invalid_timestamps_rejected() -> None:
    audio_res = _real_audio_decision()
    with pytest.raises(FusionAdapterError):
        audio_to_snapshot(audio_res, timestamp_sec=None, timestamp_kind=TimestampKind.WALL_CLOCK_UTC)  # type: ignore[arg-type]
    with pytest.raises(FusionAdapterError):
        audio_to_snapshot(audio_res, timestamp_sec=math.nan, timestamp_kind=TimestampKind.WALL_CLOCK_UTC)
    with pytest.raises(FusionAdapterError):
        audio_to_snapshot(audio_res, timestamp_sec=-1.0, timestamp_kind=TimestampKind.WALL_CLOCK_UTC)
    with pytest.raises(FusionAdapterError):
        audio_to_snapshot(audio_res, timestamp_sec=10.0, timestamp_kind="WALL")  # type: ignore[arg-type]


def test_source_immutability_and_nested_evidence_preserved() -> None:
    loc_res = _real_location_score(inside=True)
    snap = location_to_snapshot(loc_res, timestamp_sec=50.0, timestamp_kind=TimestampKind.WALL_CLOCK_UTC)
    orig_score = loc_res["risk_score"]
    loc_res["risk_score"] = 0.0
    loc_res["caveats"].append("mutated")

    assert snap.raw_output is not None
    assert snap.raw_output["risk_score"] == orig_score
    assert "mutated" not in snap.warnings
