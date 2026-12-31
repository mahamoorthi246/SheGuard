"""Deterministic synthetic tests for fusion.run_offline_demo (Task 23).

Verifies offline multimodal orchestration without live GPS, physical sensors,
or claiming real-world detection performance.
"""

import csv
import json
from pathlib import Path
from typing import List

import pytest

from fusion.config import FusionConfig
from fusion.run_offline_demo import main as demo_main, run_offline_demo
from fusion.schema import ReviewLevel, TimestampKind


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _write_motion_csv(path: Path, rows: List[List[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "ax", "ay", "az", "gx", "gy", "gz"])
        w.writerows(rows)
    return path


def _spike_rows(count: int = 100, peak: str = "25.0") -> List[List[str]]:
    return [
        [f"{i * 0.02:.4f}", "0.0", "0.0", peak if i == 40 else "9.81", "0.0", "0.0", "0.0"]
        for i in range(count)
    ]


def test_valid_offline_multimodal_input_and_cli_json(tmp_path: Path, capsys) -> None:
    audio_path = _write_json(
        tmp_path / "audio.json",
        {"assessment": "POSSIBLE_DISTRESS", "safety_override_applied": True, "explanation": "synthetic"},
    )
    loc_path = _write_json(
        tmp_path / "location.json",
        {"risk_level": "ELEVATED_PROXY", "risk_score": 0.72, "caveats": ["synthetic proxy"]},
    )
    mot_path = _write_motion_csv(tmp_path / "motion.csv", _spike_rows(100, peak="25.0"))

    res = run_offline_demo(
        audio_json=audio_path,
        audio_ts=100.0,
        location_json=loc_path,
        location_ts=101.0,
        motion_csv=mot_path,
        motion_ts=100.5,
        timestamp_kind=TimestampKind.WALL_CLOCK_UTC,
    )
    assert res.review_level == ReviewLevel.HIGH_REVIEW
    assert res.is_calibrated is False
    assert "AUDIO_DISTRESS_WITH_CORROBORATION" in res.triggered_rules

    # CLI outputs valid JSON
    rc = demo_main(
        [
            "--audio-json", str(audio_path), "--audio-ts", "100.0",
            "--location-json", str(loc_path), "--location-ts", "101.0",
            "--motion-csv", str(mot_path), "--motion-ts", "100.5",
        ]
    )
    assert rc == 0
    out_obj = json.loads(capsys.readouterr().out)
    assert out_obj["review_level"] == "HIGH_REVIEW"
    assert out_obj["is_calibrated"] is False
    assert "probability" not in out_obj


def test_missing_location_and_motion_preserve_audio_distress(tmp_path: Path) -> None:
    audio_path = _write_json(tmp_path / "audio.json", {"assessment": "POSSIBLE_DISTRESS"})
    res = run_offline_demo(audio_json=audio_path, audio_ts=100.0)
    assert res.review_level == ReviewLevel.MODERATE_REVIEW
    assert res.modality_availability["LOCATION"] == "UNKNOWN"
    assert res.modality_availability["MOTION"] == "UNKNOWN"
    assert "AUDIO_NOT_REDUCED_BY_UNKNOWN_LOCATION" in res.triggered_rules
    assert "AUDIO_NOT_REDUCED_BY_UNKNOWN_MOTION" in res.triggered_rules


def test_stale_timestamps_marked_unknown(tmp_path: Path) -> None:
    audio_path = _write_json(tmp_path / "audio.json", {"assessment": "POSSIBLE_DISTRESS"})
    res = run_offline_demo(
        audio_json=audio_path,
        audio_ts=50.0,
        reference_ts=100.0,
        fusion_config=FusionConfig(max_snapshot_age_sec=10.0),
    )
    assert res.modality_availability["AUDIO"] == "UNKNOWN"
    assert "AUDIO_STALE_SNAPSHOT" in res.triggered_rules
    assert res.review_level == ReviewLevel.UNKNOWN


def test_invalid_json_and_csv_produce_fault_snapshots_without_crash(tmp_path: Path) -> None:
    bad_audio = tmp_path / "bad_audio.json"
    bad_audio.write_text("{not json", encoding="utf-8")
    bad_loc = tmp_path / "bad_loc.json"
    bad_loc.write_text("[]", encoding="utf-8")
    bad_csv = tmp_path / "bad_motion.csv"
    bad_csv.write_text("wrong,headers\n1,2\n", encoding="utf-8")

    res = run_offline_demo(
        audio_json=bad_audio,
        audio_ts=100.0,
        location_json=bad_loc,
        location_ts=100.0,
        motion_csv=bad_csv,
        motion_ts=100.0,
    )
    assert res.review_level == ReviewLevel.UNKNOWN
    assert res.modality_availability["AUDIO"] == "FAULT"
    assert res.modality_availability["LOCATION"] == "FAULT"
    assert res.modality_availability["MOTION"] == "FAULT"
    assert res.is_calibrated is False


def test_original_inputs_not_mutated_and_missing_timestamp_rejected(tmp_path: Path) -> None:
    audio_path = _write_json(tmp_path / "audio.json", {"assessment": "NORMAL"})
    before = audio_path.read_text(encoding="utf-8")
    run_offline_demo(audio_json=audio_path, audio_ts=10.0)
    assert audio_path.read_text(encoding="utf-8") == before

    with pytest.raises(ValueError, match="Explicit audio_ts"):
        run_offline_demo(audio_json=audio_path, audio_ts=None)


def test_vendor_csv_column_map_and_invalid_map(tmp_path: Path, capsys) -> None:
    mot_path = tmp_path / "vendor_motion.csv"
    with mot_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "x_a", "y_a", "z_a"])
        for i in range(100):
            w.writerow([f"{i * 0.02:.4f}", "0.0", "0.0", "25.0" if i == 40 else "9.81"])

    cmap = {"t_s": "timestamp", "x_a": "ax", "y_a": "ay", "z_a": "az"}
    rc = demo_main(
        [
            "--motion-csv", str(mot_path),
            "--motion-ts", "100.0",
            "--column-map", json.dumps(cmap),
        ]
    )
    assert rc == 0
    out_obj = json.loads(capsys.readouterr().out)
    assert out_obj["original_labels"]["MOTION"] == "SUDDEN_MOVEMENT"
    assert out_obj["is_calibrated"] is False

    # Missing required column after mapping -> safe FAULT snapshot
    bad_res = run_offline_demo(
        motion_csv=mot_path,
        motion_ts=100.0,
        column_map={"t_s": "timestamp"},
    )
    assert bad_res.modality_availability["MOTION"] == "FAULT"

    # Malformed --column-map JSON rejected
    with pytest.raises(ValueError, match="Invalid --column-map JSON"):
        demo_main(["--motion-csv", str(mot_path), "--motion-ts", "100.0", "--column-map", "{bad"])
