"""Comprehensive synthetic unit tests for motion.csv_replay."""

import csv
import hashlib
import math
from pathlib import Path
from typing import List

import pytest

from motion.config import MotionConfig
from motion.csv_replay import CSVReplayConfig, CSVReplayError, replay_csv
from motion.imu_adapter import IMUAdapterConfig, STANDARD_GRAVITY_M_S2
from motion.motion_pipeline import MotionPipeline
from motion.schema import MotionStatus


def _write_csv(path: Path, header: List[str], rows: List[List[str]]) -> str:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_valid_csv_replay_and_source_file_unchanged(tmp_path: Path) -> None:
    csv_path = tmp_path / "imu_valid.csv"
    rows = [
        [f"{i * 0.02:.4f}", "0.0", "0.0", "9.81", "0.01", "-0.01", "0.0"]
        for i in range(100)
    ]
    before_hash = _write_csv(csv_path, ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"], rows)

    pipe = MotionPipeline(config=MotionConfig(sample_rate_hz=50.0, window_duration_sec=2.0, hop_duration_sec=1.0))
    res = replay_csv(
        csv_path,
        pipeline=pipe,
        config=CSVReplayConfig(
            adapter_config=IMUAdapterConfig(reorder_tolerance_sec=0.0),
            batch_size=50,
        ),
    )

    after_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert after_hash == before_hash
    assert res.total_rows == 100
    assert res.malformed_rows == 0
    assert res.emitted_samples == 100
    assert len(res.pipeline_results) == 2
    assert res.pipeline_results[0].status in (MotionStatus.VALID, MotionStatus.UNKNOWN)


def test_missing_optional_columns_and_unit_conversion(tmp_path: Path) -> None:
    csv_path = tmp_path / "imu_g.csv"
    rows = [[f"{i * 0.02:.4f}", "0.0", "0.0", "1.0"] for i in range(100)]
    _write_csv(csv_path, ["timestamp", "ax", "ay", "az"], rows)

    pipe = MotionPipeline(config=MotionConfig(sample_rate_hz=50.0, window_duration_sec=2.0, hop_duration_sec=2.0))
    res = replay_csv(
        csv_path,
        pipeline=pipe,
        config=CSVReplayConfig(
            adapter_config=IMUAdapterConfig(accel_unit="g", reorder_tolerance_sec=0.0),
            batch_size=100,
        ),
    )
    assert res.emitted_samples == 100
    assert len(res.pipeline_results) == 1
    prep = res.pipeline_results[0].preprocessed_windows[0]
    assert prep.gyro_status.value == "UNKNOWN"
    assert prep.acceleration_features is not None
    assert prep.acceleration_features.magnitude_mean == pytest.approx(STANDARD_GRAVITY_M_S2, rel=1e-4)


def test_invalid_headers_and_malformed_rows(tmp_path: Path) -> None:
    bad_hdr = tmp_path / "bad_header.csv"
    _write_csv(bad_hdr, ["timestamp", "ax", "ay"], [["0.0", "0.0", "0.0"]])
    with pytest.raises(CSVReplayError, match="missing required"):
        replay_csv(bad_hdr)

    malformed = tmp_path / "malformed.csv"
    _write_csv(
        malformed,
        ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"],
        [
            ["0.00", "0.0", "0.0", "9.81", "", "", ""],
            ["bad_ts", "0.0", "0.0", "9.81", "", "", ""],
            ["0.02", "0.0", "0.0", "9.81", "0.1", "", ""],  # partial optional vec3
            ["0.04", "0.0", "0.0", "9.81", "0.1", "0.2", "0.3"],
        ],
    )
    res = replay_csv(
        malformed,
        config=CSVReplayConfig(adapter_config=IMUAdapterConfig(reorder_tolerance_sec=0.0)),
    )
    assert res.total_rows == 4
    assert res.malformed_rows == 2
    assert res.emitted_samples == 2
    assert len(res.warnings) == 2


def test_empty_csv_and_chronological_reorder_replay(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("", encoding="utf-8")
    empty_res = replay_csv(empty_path)
    assert empty_res.total_rows == 0
    assert empty_res.emitted_samples == 0
    assert empty_res.pipeline_results == ()

    ooo_path = tmp_path / "ooo.csv"
    rows = [
        ["0.00", "0.0", "0.0", "9.81"],
        ["0.04", "0.0", "0.0", "9.81"],
        ["0.02", "0.0", "0.0", "9.81"],
        ["0.06", "0.0", "0.0", "9.81"],
    ]
    _write_csv(ooo_path, ["timestamp", "ax", "ay", "az"], rows)
    ooo_res = replay_csv(
        ooo_path,
        config=CSVReplayConfig(adapter_config=IMUAdapterConfig(reorder_tolerance_sec=0.10)),
    )
    assert ooo_res.emitted_samples == 4
    assert ooo_res.adapter_stats.late_samples == 0
    assert ooo_res.adapter_stats.duplicate_samples == 0


def test_invalid_config_and_missing_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(CSVReplayError):
        CSVReplayConfig(batch_size=0)
    with pytest.raises(FileNotFoundError):
        replay_csv(tmp_path / "does_not_exist.csv")
