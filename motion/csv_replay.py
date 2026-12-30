"""Offline smartphone IMU CSV replay utility for the SheGuard AI Motion Module.

Reads recorded CSV files strictly read-only, normalizes and validates rows
through ``IMUAdapter``, and passes chronological batches directly into the
existing ``MotionPipeline.process_samples()`` (Tasks 2–6 untouched).

No network streaming, physical sensors, or emergency alerts.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from motion.imu_adapter import AdapterStats, IMUAdapter, IMUAdapterConfig
from motion.motion_pipeline import MotionPipeline, MotionPipelineResult
from motion.schema import IMUSample


REQUIRED_COLUMNS: Tuple[str, ...] = ("timestamp", "ax", "ay", "az")
OPTIONAL_GYRO_COLUMNS: Tuple[str, ...] = ("gx", "gy", "gz")
OPTIONAL_LINEAR_COLUMNS: Tuple[str, ...] = ("lx", "ly", "lz")
OPTIONAL_ORIENTATION_COLUMNS: Tuple[str, ...] = ("roll", "pitch", "yaw")


class CSVReplayError(ValueError):
    """Raised when CSV replay configuration or required headers are invalid."""


@dataclass(frozen=True)
class CSVReplayConfig:
    """Configuration for offline CSV replay into ``MotionPipeline``."""

    adapter_config: IMUAdapterConfig = IMUAdapterConfig()
    batch_size: int = 100
    source_id: str = "csv_replay"

    def __post_init__(self) -> None:
        if not isinstance(self.adapter_config, IMUAdapterConfig):
            raise CSVReplayError("adapter_config must be an IMUAdapterConfig instance.")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise CSVReplayError(f"batch_size must be an integer >= 1, got {self.batch_size!r}.")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise CSVReplayError("source_id must be a non-empty string.")


@dataclass(frozen=True)
class CSVReplayResult:
    """Structured summary of an offline CSV replay run."""

    source_path: str
    total_rows: int
    malformed_rows: int
    emitted_samples: int
    adapter_stats: AdapterStats
    pipeline_results: Tuple[MotionPipelineResult, ...]
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "total_rows": self.total_rows,
            "malformed_rows": self.malformed_rows,
            "emitted_samples": self.emitted_samples,
            "adapter_stats": self.adapter_stats.to_dict(),
            "pipeline_results": [r.to_dict() for r in self.pipeline_results],
            "warnings": list(self.warnings),
        }


def _parse_float_field(row: Dict[str, Any], key: str) -> float:
    raw = row.get(key)
    if raw is None or not str(raw).strip():
        raise ValueError(f"Missing required value for {key!r}.")
    return float(str(raw).strip())


def _parse_optional_vec3(
    row: Dict[str, Any],
    cols: Tuple[str, str, str],
    fieldnames: set,
) -> Optional[Tuple[float, float, float]]:
    if not all(c in fieldnames for c in cols):
        return None
    raw_vals = [row.get(c) for c in cols]
    if all(v is None or not str(v).strip() for v in raw_vals):
        return None
    if any(v is None or not str(v).strip() for v in raw_vals):
        raise ValueError(f"Partial optional sensor vector for columns {cols}.")
    return (float(str(raw_vals[0]).strip()), float(str(raw_vals[1]).strip()), float(str(raw_vals[2]).strip()))


def replay_csv(
    csv_path: Union[str, Path],
    pipeline: Optional[MotionPipeline] = None,
    config: CSVReplayConfig = CSVReplayConfig(),
) -> CSVReplayResult:
    """Replay a smartphone IMU CSV file strictly read-only into ``MotionPipeline``."""
    if not isinstance(config, CSVReplayConfig):
        raise CSVReplayError("config must be a CSVReplayConfig instance.")

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    active_pipeline = pipeline if pipeline is not None else MotionPipeline()
    adapter = IMUAdapter(config=config.adapter_config)
    warnings: List[str] = []
    pipeline_results: List[MotionPipelineResult] = []
    pending_batch: List[IMUSample] = []
    total_rows = 0
    malformed_rows = 0

    def _flush_batch(batch: List[IMUSample]) -> None:
        if not batch:
            return
        res = active_pipeline.process_samples(batch, reset_temporal=False)
        pipeline_results.append(res)
        batch.clear()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            warnings.append("Empty CSV file; no headers or rows found.")
            return CSVReplayResult(
                source_path=str(path),
                total_rows=0,
                malformed_rows=0,
                emitted_samples=0,
                adapter_stats=adapter.get_stats(),
                pipeline_results=(),
                warnings=tuple(warnings),
            )

        clean_headers = {h.strip() for h in reader.fieldnames if h is not None}
        missing_required = [c for c in REQUIRED_COLUMNS if c not in clean_headers]
        if missing_required:
            raise CSVReplayError(
                f"CSV '{path}' is missing required column(s): {missing_required}."
            )

        for row_idx, raw_row in enumerate(reader, start=1):
            total_rows += 1
            row = {k.strip(): v for k, v in raw_row.items() if k is not None}
            try:
                ts = _parse_float_field(row, "timestamp")
                ax = _parse_float_field(row, "ax")
                ay = _parse_float_field(row, "ay")
                az = _parse_float_field(row, "az")
                gyro = _parse_optional_vec3(row, OPTIONAL_GYRO_COLUMNS, clean_headers)
                lin = _parse_optional_vec3(row, OPTIONAL_LINEAR_COLUMNS, clean_headers)
                orient = _parse_optional_vec3(row, OPTIONAL_ORIENTATION_COLUMNS, clean_headers)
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
                malformed_rows += 1
                warnings.append(f"Row {row_idx} malformed and skipped: {exc}")
                continue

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
    return CSVReplayResult(
        source_path=str(path),
        total_rows=total_rows,
        malformed_rows=malformed_rows,
        emitted_samples=stats.emitted_samples,
        adapter_stats=stats,
        pipeline_results=tuple(pipeline_results),
        warnings=tuple(warnings),
    )
