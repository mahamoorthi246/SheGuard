"""Validation tests for motion_bridge.csv_replay using SYNTHETIC CSV fixtures.

IMPORTANT: These are synthetic CSV fixtures verifying software validation,
unit conversion, ordering, and safety invariants — NOT real smartphone data.
"""

import csv
import math
from pathlib import Path
from typing import List

import pytest

from motion.config import MotionConfig
from motion.experiments.motion_bridge.csv_replay import (
    BridgeCSVReplayConfig,
    BridgeCSVReplayError,
    replay_and_validate_csv,
)
from motion.schema import SensorAvailability


def _write_csv(path: Path, header: List[str], rows: List[List[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def _motion_cfg() -> MotionConfig:
    return MotionConfig(
        sample_rate_hz=50.0,
        window_duration_sec=2.0,
        hop_duration_sec=2.0,
        max_timestamp_gap_sec=0.1,
        min_samples_per_window=10,
        min_data_completeness=0.80,
    )


def _periodic_rows(freq_hz: float, amp: float, count: int = 100, dt: float = 0.02) -> List[List[str]]:
    return [
        [f"{i * dt:.4f}", "0.0", "0.0", f"{9.81 + amp * math.sin(2.0 * math.pi * freq_hz * i * dt):.6f}", "0.0", "0.0", "0.0"]
        for i in range(count)
    ]


def test_stationary_walking_running_and_sudden_csv_fixtures(tmp_path: Path) -> None:
    hdr = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz"]
    cfg = BridgeCSVReplayConfig(reorder_tolerance_sec=0.0, batch_size=100, motion_config=_motion_cfg())

    p_stat = _write_csv(tmp_path / "stat.csv", hdr, [[f"{i * 0.02:.4f}", "0.0", "0.0", "9.81", "0.0", "0.0", "0.0"] for i in range(100)])
    r_stat = replay_and_validate_csv(p_stat, config=cfg)
    assert r_stat.detected_state_counts == {"STATIONARY": 1}
    assert r_stat.all_uncalibrated is True
    assert r_stat.is_real_smartphone_data is False

    p_walk = _write_csv(tmp_path / "walk.csv", hdr, _periodic_rows(1.8, 2.0))
    assert replay_and_validate_csv(p_walk, config=cfg).detected_state_counts == {"WALKING": 1}

    p_run = _write_csv(tmp_path / "run.csv", hdr, _periodic_rows(3.2, 4.2))
    assert replay_and_validate_csv(p_run, config=cfg).detected_state_counts == {"RUNNING": 1}

    spike_rows = [[f"{i * 0.02:.4f}", "0.0", "0.0", "25.0" if i == 40 else "9.81", "0.0", "0.0", "0.0"] for i in range(100)]
    p_spike = _write_csv(tmp_path / "spike.csv", hdr, spike_rows)
    assert replay_and_validate_csv(p_spike, config=cfg).detected_state_counts == {"SUDDEN_MOVEMENT": 1}


def test_missing_gyroscope_and_missing_accelerometer(tmp_path: Path) -> None:
    cfg = BridgeCSVReplayConfig(reorder_tolerance_sec=0.0, batch_size=100, motion_config=_motion_cfg())

    # Missing gyroscope column stays UNKNOWN
    p_nog = _write_csv(
        tmp_path / "no_gyro.csv",
        ["timestamp", "ax", "ay", "az"],
        [[f"{i * 0.02:.4f}", "0.0", "0.0", "9.81"] for i in range(100)],
    )
    r_nog = replay_and_validate_csv(p_nog, config=cfg)
    assert r_nog.gyro_present_rows == 0
    assert r_nog.pipeline_results[0].preprocessed_windows[0].gyro_status == SensorAvailability.UNKNOWN

    # Missing accelerometer value in row is rejected cleanly
    p_noa = _write_csv(
        tmp_path / "no_accel.csv",
        ["timestamp", "ax", "ay", "az"],
        [["0.00", "0.0", "0.0", "9.81"], ["0.02", "", "0.0", "9.81"]],
    )
    r_noa = replay_and_validate_csv(p_noa, config=cfg)
    assert r_noa.missing_accel_rows == 1
    assert r_noa.malformed_rows == 1
    assert r_noa.emitted_samples == 1


def test_duplicate_and_out_of_order_timestamps(tmp_path: Path) -> None:
    p = _write_csv(
        tmp_path / "dup_ooo.csv",
        ["timestamp", "ax", "ay", "az"],
        [
            ["0.00", "0.0", "0.0", "9.81"],
            ["0.04", "0.0", "0.0", "9.81"],
            ["0.02", "0.0", "0.0", "9.81"],
            ["0.02", "0.0", "0.0", "9.81"],  # duplicate
            ["0.06", "0.0", "0.0", "9.81"],
        ],
    )
    rep = replay_and_validate_csv(
        p,
        config=BridgeCSVReplayConfig(reorder_tolerance_sec=0.20, motion_config=_motion_cfg()),
    )
    assert rep.duplicate_samples == 1
    assert rep.late_samples == 0
    assert rep.emitted_samples == 4


def test_invalid_numeric_nan_and_infinity_rejected(tmp_path: Path) -> None:
    p = _write_csv(
        tmp_path / "bad_nums.csv",
        ["timestamp", "ax", "ay", "az"],
        [
            ["0.00", "0.0", "0.0", "9.81"],
            ["0.02", "abc", "0.0", "9.81"],
            ["0.04", "nan", "0.0", "9.81"],
            ["0.06", "inf", "0.0", "9.81"],
            ["0.08", "-inf", "0.0", "9.81"],
        ],
    )
    rep = replay_and_validate_csv(p, config=BridgeCSVReplayConfig(reorder_tolerance_sec=0.0))
    assert rep.valid_rows == 1
    assert rep.malformed_rows == 4
    assert rep.nan_or_inf_rows == 3


def test_timestamp_gap_empty_csv_and_incorrect_units(tmp_path: Path) -> None:
    # Timestamp gap -> UNKNOWN window, gap recorded
    gap_rows = [[f"{i * 0.02 + (0.25 if i >= 50 else 0.0):.4f}", "0.0", "0.0", "9.81"] for i in range(100)]
    p_gap = _write_csv(tmp_path / "gap.csv", ["timestamp", "ax", "ay", "az"], gap_rows)
    r_gap = replay_and_validate_csv(
        p_gap,
        config=BridgeCSVReplayConfig(reorder_tolerance_sec=0.0, batch_size=100, motion_config=_motion_cfg()),
    )
    assert r_gap.timestamp_gaps_detected == 1
    assert set(r_gap.detected_state_counts.keys()) == {"UNKNOWN"}
    assert r_gap.detected_state_counts["UNKNOWN"] >= 1

    # Empty CSV
    p_empty = tmp_path / "empty.csv"
    p_empty.write_text("", encoding="utf-8")
    r_empty = replay_and_validate_csv(p_empty)
    assert r_empty.total_rows == 0
    assert r_empty.emitted_samples == 0
    assert r_empty.all_uncalibrated is True

    # Incorrect units rejected eagerly
    with pytest.raises(BridgeCSVReplayError):
        BridgeCSVReplayConfig(accel_unit="knots")
    with pytest.raises(ValueError):
        BridgeCSVReplayConfig(gyro_unit="rpm")


def test_unit_conversion_and_column_alias_mapping(tmp_path: Path) -> None:
    p = _write_csv(
        tmp_path / "phone_style.csv",
        ["t_ms", "acc_x", "acc_y", "acc_z"],
        [[f"{i * 20}", "0.0", "0.0", "1.0"] for i in range(100)],
    )
    rep = replay_and_validate_csv(
        p,
        config=BridgeCSVReplayConfig(
            timestamp_unit="ms",
            accel_unit="g",
            reorder_tolerance_sec=0.0,
            batch_size=100,
            motion_config=_motion_cfg(),
            column_map={"t_ms": "timestamp", "acc_x": "ax", "acc_y": "ay", "acc_z": "az"},
        ),
    )
    assert rep.emitted_samples == 100
    assert rep.detected_state_counts == {"STATIONARY": 1}
    assert rep.all_uncalibrated is True
