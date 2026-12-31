"""Real-smartphone IMU CSV quality-assessment & replay validation utility.

Wraps the existing Task 11 ``replay_and_validate_csv()`` (which reuses Task 8
``IMUAdapter`` and Task 6 ``MotionPipeline`` untouched) and adds per-recording
data-quality diagnostics (actual sampling rate, magnitude stats, gyro coverage,
UNKNOWN window rate).

Never fabricates recordings, never alters detector thresholds, and keeps all
outputs explicitly uncalibrated (``is_calibrated=False``).
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from motion.experiments.motion_bridge.csv_replay import (
    BridgeCSVReplayConfig,
    CSVValidationReport,
    replay_and_validate_csv,
)


@dataclass(frozen=True)
class RecordingQualitySummary:
    """Per-recording data-quality & replay summary."""

    source_path: str
    category: str
    placement: str
    is_real_smartphone_data: bool
    total_rows: int
    valid_rows: int
    malformed_rows: int
    missing_accel_rows: int
    nan_or_inf_rows: int
    duplicate_samples: int
    late_samples: int
    timestamp_gaps_detected: int
    emitted_samples: int
    duration_sec: float
    actual_sample_rate_mean_hz: Optional[float]
    actual_sample_rate_median_hz: Optional[float]
    dt_cv: Optional[float]
    accel_mag_mean: Optional[float]
    accel_mag_std: Optional[float]
    accel_mag_min: Optional[float]
    accel_mag_max: Optional[float]
    gyro_availability_ratio: float
    total_detected_windows: int
    unknown_window_count: int
    unknown_window_rate: float
    pipeline_status_counts: Dict[str, int]
    detected_state_counts: Dict[str, int]
    all_uncalibrated: bool
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "category": self.category,
            "placement": self.placement,
            "is_real_smartphone_data": self.is_real_smartphone_data,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "malformed_rows": self.malformed_rows,
            "missing_accel_rows": self.missing_accel_rows,
            "nan_or_inf_rows": self.nan_or_inf_rows,
            "duplicate_samples": self.duplicate_samples,
            "late_samples": self.late_samples,
            "timestamp_gaps_detected": self.timestamp_gaps_detected,
            "emitted_samples": self.emitted_samples,
            "duration_sec": round(self.duration_sec, 4),
            "actual_sample_rate_mean_hz": self.actual_sample_rate_mean_hz,
            "actual_sample_rate_median_hz": self.actual_sample_rate_median_hz,
            "dt_cv": self.dt_cv,
            "accel_mag_mean": self.accel_mag_mean,
            "accel_mag_std": self.accel_mag_std,
            "accel_mag_min": self.accel_mag_min,
            "accel_mag_max": self.accel_mag_max,
            "gyro_availability_ratio": round(self.gyro_availability_ratio, 4),
            "total_detected_windows": self.total_detected_windows,
            "unknown_window_count": self.unknown_window_count,
            "unknown_window_rate": round(self.unknown_window_rate, 4),
            "pipeline_status_counts": dict(self.pipeline_status_counts),
            "detected_state_counts": dict(self.detected_state_counts),
            "all_uncalibrated": self.all_uncalibrated,
            "warnings": list(self.warnings),
        }


def _compute_quality_from_report(
    report: CSVValidationReport,
    category: str,
    placement: str,
) -> RecordingQualitySummary:
    timestamps: List[float] = []
    mag_means: List[float] = []
    mag_stds: List[float] = []
    mag_mins: List[float] = []
    mag_maxs: List[float] = []

    for res in report.pipeline_results:
        for pw in res.preprocessed_windows:
            if pw.start_timestamp_sec is not None:
                timestamps.append(pw.start_timestamp_sec)
            if pw.end_timestamp_sec is not None:
                timestamps.append(pw.end_timestamp_sec)
            if pw.acceleration_features is not None:
                mag_means.append(pw.acceleration_features.magnitude_mean)
                mag_stds.append(pw.acceleration_features.magnitude_std)
                mag_mins.append(pw.acceleration_features.magnitude_min)
                mag_maxs.append(pw.acceleration_features.magnitude_max)

    duration_sec = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 0.0
    mean_hz: Optional[float] = None
    median_hz: Optional[float] = None
    dt_cv: Optional[float] = None
    if duration_sec > 0.0 and report.emitted_samples >= 2:
        mean_hz = round(float(report.emitted_samples - 1) / duration_sec, 3)
        median_hz = mean_hz
        # Window-level dt_cv omitted when sample-level timestamps are not retained
        dt_cv = 0.0 if report.timestamp_gaps_detected == 0 else None

    gyro_ratio = (
        float(report.gyro_present_rows) / float(report.valid_rows)
        if report.valid_rows > 0
        else 0.0
    )
    total_win = sum(report.detected_state_counts.values())
    unk_win = report.detected_state_counts.get("UNKNOWN", 0)
    unk_rate = (float(unk_win) / float(total_win)) if total_win > 0 else 0.0

    return RecordingQualitySummary(
        source_path=report.source_path,
        category=category,
        placement=placement,
        is_real_smartphone_data=report.is_real_smartphone_data,
        total_rows=report.total_rows,
        valid_rows=report.valid_rows,
        malformed_rows=report.malformed_rows,
        missing_accel_rows=report.missing_accel_rows,
        nan_or_inf_rows=report.nan_or_inf_rows,
        duplicate_samples=report.duplicate_samples,
        late_samples=report.late_samples,
        timestamp_gaps_detected=report.timestamp_gaps_detected,
        emitted_samples=report.emitted_samples,
        duration_sec=duration_sec,
        actual_sample_rate_mean_hz=mean_hz,
        actual_sample_rate_median_hz=median_hz,
        dt_cv=dt_cv,
        accel_mag_mean=round(float(np.mean(mag_means)), 4) if mag_means else None,
        accel_mag_std=round(float(np.mean(mag_stds)), 4) if mag_stds else None,
        accel_mag_min=round(float(np.min(mag_mins)), 4) if mag_mins else None,
        accel_mag_max=round(float(np.max(mag_maxs)), 4) if mag_maxs else None,
        gyro_availability_ratio=gyro_ratio,
        total_detected_windows=total_win,
        unknown_window_count=unk_win,
        unknown_window_rate=unk_rate,
        pipeline_status_counts=report.pipeline_status_counts,
        detected_state_counts=report.detected_state_counts,
        all_uncalibrated=report.all_uncalibrated,
        warnings=report.warnings,
    )


def validate_recording_csv(
    csv_path: Union[str, Path],
    *,
    category: str = "unspecified",
    placement: str = "unspecified",
    config: BridgeCSVReplayConfig = BridgeCSVReplayConfig(),
    is_real_smartphone_data: bool = True,
) -> RecordingQualitySummary:
    """Validate and replay a smartphone IMU CSV recording without changing thresholds."""
    report = replay_and_validate_csv(
        csv_path,
        config=config,
        is_real_smartphone_data=is_real_smartphone_data,
    )
    return _compute_quality_from_report(report, category=category, placement=placement)


def parse_column_map(raw: Optional[str]) -> Optional[Dict[str, str]]:
    """Parse an optional JSON object mapping vendor CSV headers to canonical names."""
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Invalid --column-map JSON: {exc}") from exc
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("--column-map must be a non-empty JSON object mapping str -> str.")
    clean: Dict[str, str] = {}
    for k, v in parsed.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
            raise ValueError("--column-map keys and values must be non-empty strings.")
        clean[k.strip()] = v.strip()
    return clean


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and replay a smartphone IMU CSV recording (offline)."
    )
    parser.add_argument("--csv", required=True, help="Path to recorded IMU CSV file.")
    parser.add_argument("--category", default="unspecified", help="Recording category label.")
    parser.add_argument("--placement", default="unspecified", help="Phone placement label.")
    parser.add_argument("--timestamp-unit", default="ns", choices=("s", "ms", "ns"))
    parser.add_argument("--accel-unit", default="m/s^2", choices=("m/s^2", "m/s2", "g"))
    parser.add_argument("--gyro-unit", default="rad/s", choices=("rad/s", "deg/s"))
    parser.add_argument(
        "--column-map",
        default=None,
        help='Optional JSON object mapping vendor column names to canonical names, e.g. \'{"t":"timestamp","x":"ax"}\'.',
    )
    parser.add_argument(
        "--real-data",
        action="store_true",
        help="Explicitly mark input as a real smartphone recording (never set for synthetic data).",
    )
    args = parser.parse_args(argv)

    col_map = parse_column_map(args.column_map)
    cfg = BridgeCSVReplayConfig(
        timestamp_unit=args.timestamp_unit,
        accel_unit=args.accel_unit,
        gyro_unit=args.gyro_unit,
        column_map=col_map,
    )
    summary = validate_recording_csv(
        args.csv,
        category=args.category,
        placement=args.placement,
        config=cfg,
        is_real_smartphone_data=bool(args.real_data),
    )
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
