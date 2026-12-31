"""Synthetic unit tests for motion_bridge.dataset_validator.

NOTE: These tests verify the validation utility ONLY using synthetic fixtures.
They do NOT constitute real smartphone dataset validation.
"""

import csv
from pathlib import Path
from typing import List

from motion.config import MotionConfig
from motion.experiments.motion_bridge.csv_replay import BridgeCSVReplayConfig
from motion.experiments.motion_bridge.dataset_validator import validate_recording_csv


def _write_csv(path: Path, header: List[str], rows: List[List[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_validator_computes_quality_metrics_and_uncalibrated_flag(tmp_path: Path) -> None:
    p = _write_csv(
        tmp_path / "synth_desk.csv",
        ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"],
        [[f"{i * 0.02:.4f}", "0.0", "0.0", "9.81", "0.0", "0.0", "0.0"] for i in range(100)],
    )
    cfg = BridgeCSVReplayConfig(
        timestamp_unit="s",
        accel_unit="m/s^2",
        gyro_unit="rad/s",
        reorder_tolerance_sec=0.0,
        batch_size=100,
        motion_config=MotionConfig(sample_rate_hz=50.0, window_duration_sec=2.0, hop_duration_sec=2.0),
    )
    summary = validate_recording_csv(
        p,
        category="stationary_desk",
        placement="desk",
        config=cfg,
        is_real_smartphone_data=False,
    )
    assert summary.is_real_smartphone_data is False
    assert summary.category == "stationary_desk"
    assert summary.placement == "desk"
    assert summary.total_rows == 100
    assert summary.emitted_samples == 100
    assert summary.gyro_availability_ratio == 1.0
    assert summary.all_uncalibrated is True
    assert summary.detected_state_counts == {"STATIONARY": 1}
    assert summary.unknown_window_rate == 0.0
    assert summary.to_dict()["all_uncalibrated"] is True


def test_validator_reports_unknown_rate_on_gapped_csv(tmp_path: Path) -> None:
    gap_rows = [
        [f"{i * 0.02 + (0.25 if i >= 50 else 0.0):.4f}", "0.0", "0.0", "9.81"]
        for i in range(100)
    ]
    p = _write_csv(tmp_path / "synth_gap.csv", ["timestamp", "ax", "ay", "az"], gap_rows)
    cfg = BridgeCSVReplayConfig(
        timestamp_unit="s",
        accel_unit="m/s^2",
        reorder_tolerance_sec=0.0,
        batch_size=100,
        motion_config=MotionConfig(sample_rate_hz=50.0, window_duration_sec=2.0, hop_duration_sec=2.0),
    )
    summary = validate_recording_csv(
        p,
        category="walking_normal",
        placement="pocket",
        config=cfg,
        is_real_smartphone_data=False,
    )
    assert summary.gyro_availability_ratio == 0.0
    assert summary.timestamp_gaps_detected == 1
    assert summary.unknown_window_count >= 1
    assert summary.unknown_window_rate == 1.0


def test_validator_cli_vendor_column_map_and_invalid_map(tmp_path: Path, capsys) -> None:
    import json
    import pytest
    from motion.experiments.motion_bridge.dataset_validator import (
        main as validator_main,
        parse_column_map,
    )

    p = _write_csv(
        tmp_path / "vendor.csv",
        ["t_ns", "accX", "accY", "accZ", "gyroX", "gyroY", "gyroZ"],
        [[f"{i * 20_000_000}", "0.0", "0.0", "9.81", "0.0", "0.0", "0.0"] for i in range(100)],
    )
    cmap = json.dumps(
        {
            "t_ns": "timestamp",
            "accX": "ax",
            "accY": "ay",
            "accZ": "az",
            "gyroX": "gx",
            "gyroY": "gy",
            "gyroZ": "gz",
        }
    )
    rc = validator_main(
        [
            "--csv", str(p),
            "--category", "stationary_desk",
            "--placement", "desk",
            "--timestamp-unit", "ns",
            "--accel-unit", "m/s^2",
            "--gyro-unit", "rad/s",
            "--column-map", cmap,
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["emitted_samples"] == 100
    assert out["gyro_availability_ratio"] == 1.0
    assert out["all_uncalibrated"] is True

    # Malformed column-map JSON rejected
    with pytest.raises(ValueError, match="Invalid --column-map JSON"):
        parse_column_map("{bad json")
    with pytest.raises(ValueError, match="non-empty JSON object"):
        parse_column_map("[]")
    with pytest.raises(ValueError, match="non-empty strings"):
        parse_column_map('{"": "timestamp"}')
