"""Validation-focused offline CSV replay workflow for SheGuard AI Motion Bridge.

Documented CSV Schema (default profile)
---------------------------------------
Required columns:
    - ``timestamp`` : Non-negative monotonic sensor timestamp (unit configured explicitly)
    - ``ax``, ``ay``, ``az`` : Finite accelerometer axes (unit configured explicitly)

Optional columns (preserved as ``None`` / ``UNKNOWN`` when absent or empty):
    - ``gx``, ``gy``, ``gz`` : Gyroscope axes
    - ``lx``, ``ly``, ``lz`` : Linear acceleration axes
    - ``roll``, ``pitch``, ``yaw`` : Orientation angles
    - ``source_id`` : Opaque device identifier (no PII)

Supported units (explicit configuration; never guessed):
    - ``timestamp_unit`` : ``"s"``, ``"ms"``, ``"ns"``
    - ``accel_unit`` / ``linear_accel_unit`` : ``"m/s^2"`` (alias ``"m/s2"``), ``"g"``
    - ``gyro_unit`` : ``"rad/s"``, ``"deg/s"``
    - ``orientation_unit`` : ``"rad"``, ``"deg"``

Reuses Task 8 ``IMUAdapter`` and Task 6 ``MotionPipeline`` strictly read-only.
Never modifies source CSV files, never fabricates missing sensor values, and
keeps all outputs explicitly uncalibrated (``is_calibrated=False``).
"""

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from motion.config import MotionConfig
from motion.imu_adapter import AdapterStats, IMUAdapter, IMUAdapterConfig
from motion.motion_pipeline import MotionPipeline, MotionPipelineResult
from motion.schema import IMUSample


REQUIRED_ACCEL_FIELDS: Tuple[str, ...] = ("timestamp", "ax", "ay", "az")
OPTIONAL_GYRO_FIELDS: Tuple[str, ...] = ("gx", "gy", "gz")
OPTIONAL_LINEAR_FIELDS: Tuple[str, ...] = ("lx", "ly", "lz")
OPTIONAL_ORIENTATION_FIELDS: Tuple[str, ...] = ("roll", "pitch", "yaw")

UNIT_ALIASES: Dict[str, str] = {
    "m/s2": "m/s^2",
    "m/s^2": "m/s^2",
    "g": "g",
}


class BridgeCSVReplayError(ValueError):
    """Raised when CSV replay configuration, units, or required headers are invalid."""


@dataclass(frozen=True)
class BridgeCSVReplayConfig:
    """Explicit unit, ordering, and batching configuration for CSV validation replay."""

    timestamp_unit: str = "s"
    accel_unit: str = "m/s^2"
    gyro_unit: str = "rad/s"
    linear_accel_unit: str = "m/s^2"
    orientation_unit: str = "rad"
    reorder_tolerance_sec: float = 0.20
    max_reorder_buffer_size: int = 64
    dropout_timeout_sec: float = 1.0
    batch_size: int = 100
    source_id: str = "csv_validation"
    motion_config: MotionConfig = MotionConfig()
    column_map: Optional[Dict[str, str]] = None

    def __post_init__(self) -> None:
        if self.accel_unit not in UNIT_ALIASES:
            raise BridgeCSVReplayError(
                f"Unsupported accel_unit {self.accel_unit!r}; allowed: {tuple(UNIT_ALIASES.keys())}."
            )
        if self.linear_accel_unit not in UNIT_ALIASES:
            raise BridgeCSVReplayError(
                f"Unsupported linear_accel_unit {self.linear_accel_unit!r}; "
                f"allowed: {tuple(UNIT_ALIASES.keys())}."
            )
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise BridgeCSVReplayError(f"batch_size must be an integer >= 1, got {self.batch_size!r}.")
        # Validate remaining fields eagerly via IMUAdapterConfig
        IMUAdapterConfig(
            accel_unit=UNIT_ALIASES[self.accel_unit],
            gyro_unit=self.gyro_unit,
            linear_accel_unit=UNIT_ALIASES[self.linear_accel_unit],
            orientation_unit=self.orientation_unit,
            timestamp_unit=self.timestamp_unit,
            reorder_tolerance_sec=self.reorder_tolerance_sec,
            max_reorder_buffer_size=self.max_reorder_buffer_size,
            dropout_timeout_sec=self.dropout_timeout_sec,
            default_source_id=self.source_id,
        )

    def to_adapter_config(self) -> IMUAdapterConfig:
        return IMUAdapterConfig(
            accel_unit=UNIT_ALIASES[self.accel_unit],
            gyro_unit=self.gyro_unit,
            linear_accel_unit=UNIT_ALIASES[self.linear_accel_unit],
            orientation_unit=self.orientation_unit,
            timestamp_unit=self.timestamp_unit,
            reorder_tolerance_sec=self.reorder_tolerance_sec,
            max_reorder_buffer_size=self.max_reorder_buffer_size,
            dropout_timeout_sec=self.dropout_timeout_sec,
            default_source_id=self.source_id,
        )


@dataclass(frozen=True)
class CSVValidationReport:
    """Immutable validation summary produced by ``replay_and_validate_csv()``."""

    source_path: str
    is_real_smartphone_data: bool
    total_rows: int
    valid_rows: int
    malformed_rows: int
    missing_accel_rows: int
    nan_or_inf_rows: int
    gyro_present_rows: int
    duplicate_samples: int
    late_samples: int
    timestamp_gaps_detected: int
    emitted_samples: int
    pipeline_status_counts: Dict[str, int]
    detected_state_counts: Dict[str, int]
    all_uncalibrated: bool
    adapter_stats: AdapterStats
    pipeline_results: Tuple[MotionPipelineResult, ...]
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "is_real_smartphone_data": self.is_real_smartphone_data,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "malformed_rows": self.malformed_rows,
            "missing_accel_rows": self.missing_accel_rows,
            "nan_or_inf_rows": self.nan_or_inf_rows,
            "gyro_present_rows": self.gyro_present_rows,
            "duplicate_samples": self.duplicate_samples,
            "late_samples": self.late_samples,
            "timestamp_gaps_detected": self.timestamp_gaps_detected,
            "emitted_samples": self.emitted_samples,
            "pipeline_status_counts": dict(self.pipeline_status_counts),
            "detected_state_counts": dict(self.detected_state_counts),
            "all_uncalibrated": self.all_uncalibrated,
            "adapter_stats": self.adapter_stats.to_dict(),
            "pipeline_results": [r.to_dict() for r in self.pipeline_results],
            "warnings": list(self.warnings),
        }


def _parse_finite(raw: Any, field_name: str) -> float:
    if raw is None or not str(raw).strip():
        raise ValueError(f"Missing required field '{field_name}'.")
    val = float(str(raw).strip())
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value ({val!r}) in field '{field_name}'.")
    return val


def _parse_optional_vec3(
    row: Dict[str, Any],
    cols: Tuple[str, str, str],
    available_headers: set,
) -> Optional[Tuple[float, float, float]]:
    if not all(c in available_headers for c in cols):
        return None
    raw_vals = [row.get(c) for c in cols]
    if all(v is None or not str(v).strip() for v in raw_vals):
        return None
    if any(v is None or not str(v).strip() for v in raw_vals):
        raise ValueError(f"Partial optional sensor vector for columns {cols}.")
    parsed = tuple(float(str(v).strip()) for v in raw_vals)
    if not all(math.isfinite(x) for x in parsed):
        raise ValueError(f"Non-finite value in optional sensor vector {cols}.")
    return (parsed[0], parsed[1], parsed[2])


def replay_and_validate_csv(
    csv_path: Union[str, Path],
    config: BridgeCSVReplayConfig = BridgeCSVReplayConfig(),
    pipeline: Optional[MotionPipeline] = None,
    *,
    is_real_smartphone_data: bool = False,
) -> CSVValidationReport:
    """Read, validate, normalize, and replay a CSV recording through ``MotionPipeline``."""
    if not isinstance(config, BridgeCSVReplayConfig):
        raise BridgeCSVReplayError("config must be a BridgeCSVReplayConfig instance.")

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    active_pipeline = pipeline if pipeline is not None else MotionPipeline(config=config.motion_config)
    adapter = IMUAdapter(config=config.to_adapter_config())
    warnings: List[str] = []
    pipeline_results: List[MotionPipelineResult] = []
    pending_batch: List[IMUSample] = []

    total_rows = 0
    valid_rows = 0
    malformed_rows = 0
    missing_accel_rows = 0
    nan_or_inf_rows = 0
    gyro_present_rows = 0

    col_map = config.column_map or {}

    def _map_header(name: str) -> str:
        stripped = name.strip()
        return col_map.get(stripped, stripped)

    def _flush_batch(batch: List[IMUSample]) -> None:
        if not batch:
            return
        pipeline_results.append(active_pipeline.process_samples(batch, reset_temporal=False))
        batch.clear()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            warnings.append("Empty CSV file; no headers or rows found.")
            return CSVValidationReport(
                source_path=str(path),
                is_real_smartphone_data=is_real_smartphone_data,
                total_rows=0,
                valid_rows=0,
                malformed_rows=0,
                missing_accel_rows=0,
                nan_or_inf_rows=0,
                gyro_present_rows=0,
                duplicate_samples=0,
                late_samples=0,
                timestamp_gaps_detected=0,
                emitted_samples=0,
                pipeline_status_counts={},
                detected_state_counts={},
                all_uncalibrated=True,
                adapter_stats=adapter.get_stats(),
                pipeline_results=(),
                warnings=tuple(warnings),
            )

        mapped_headers = {_map_header(h) for h in reader.fieldnames if h is not None}
        missing_req = [c for c in REQUIRED_ACCEL_FIELDS if c not in mapped_headers]
        if missing_req:
            raise BridgeCSVReplayError(
                f"CSV '{path}' missing required column(s): {missing_req}."
            )

        for row_idx, raw_row in enumerate(reader, start=1):
            total_rows += 1
            row = {_map_header(k): v for k, v in raw_row.items() if k is not None}
            try:
                accel_raw = [row.get(c) for c in ("ax", "ay", "az")]
                if any(v is None or not str(v).strip() for v in accel_raw):
                    missing_accel_rows += 1
                    raise ValueError("Missing accelerometer XYZ value(s).")

                ts = _parse_finite(row.get("timestamp"), "timestamp")
                ax = _parse_finite(row.get("ax"), "ax")
                ay = _parse_finite(row.get("ay"), "ay")
                az = _parse_finite(row.get("az"), "az")
                gyro = _parse_optional_vec3(row, OPTIONAL_GYRO_FIELDS, mapped_headers)
                lin = _parse_optional_vec3(row, OPTIONAL_LINEAR_FIELDS, mapped_headers)
                orient = _parse_optional_vec3(row, OPTIONAL_ORIENTATION_FIELDS, mapped_headers)
                src = str(row["source_id"]).strip() if row.get("source_id") else config.source_id

                sample_dict: Dict[str, Any] = {
                    "timestamp": ts,
                    "accel_xyz": (ax, ay, az),
                    "gyro_xyz": gyro,
                    "linear_accel_xyz": lin,
                    "orientation_rpy": orient,
                    "source_id": src or config.source_id,
                }
            except Exception as exc:
                msg = str(exc)
                if "Non-finite" in msg:
                    nan_or_inf_rows += 1
                malformed_rows += 1
                warnings.append(f"Row {row_idx} skipped: {msg}")
                continue

            if gyro is not None:
                gyro_present_rows += 1
            valid_rows += 1
            emitted = adapter.ingest(sample_dict)
            if emitted:
                pending_batch.extend(emitted)
                while len(pending_batch) >= config.batch_size:
                    chunk = pending_batch[: config.batch_size]
                    del pending_batch[: config.batch_size]
                    _flush_batch(chunk)

    tail = adapter.flush()
    if tail:
        pending_batch.extend(tail)
    _flush_batch(pending_batch)

    stats = adapter.get_stats()
    status_counts: Dict[str, int] = {}
    state_counts: Dict[str, int] = {}
    gap_count = 0
    all_uncal = True

    for res in pipeline_results:
        status_counts[res.status.value] = status_counts.get(res.status.value, 0) + 1
        if res.is_calibrated:
            all_uncal = False
        for pw in res.preprocessed_windows:
            gap_count += pw.gap_count
        for det in res.detection_results:
            state_counts[det.state.value] = state_counts.get(det.state.value, 0) + 1
            if det.is_calibrated:
                all_uncal = False

    return CSVValidationReport(
        source_path=str(path),
        is_real_smartphone_data=is_real_smartphone_data,
        total_rows=total_rows,
        valid_rows=valid_rows,
        malformed_rows=malformed_rows,
        missing_accel_rows=missing_accel_rows,
        nan_or_inf_rows=nan_or_inf_rows,
        gyro_present_rows=gyro_present_rows,
        duplicate_samples=stats.duplicate_samples,
        late_samples=stats.late_samples,
        timestamp_gaps_detected=gap_count,
        emitted_samples=stats.emitted_samples,
        pipeline_status_counts=status_counts,
        detected_state_counts=state_counts,
        all_uncalibrated=all_uncal,
        adapter_stats=stats,
        pipeline_results=tuple(pipeline_results),
        warnings=tuple(warnings),
    )
