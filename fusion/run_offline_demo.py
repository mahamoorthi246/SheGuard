"""Minimal offline multimodal demo runner for SheGuard AI (Task 23).

Connects existing Audio, Location (pre-serialized JSON snapshot), and Motion
(CSV replay) outputs through the existing read-only ``fusion/`` adapters and
``MultimodalFusionEngine``.

Design guarantees:
- Does NOT import ``location/`` or ``geopandas`` (keeps ``sheguard-geo``
  Python 3.15.3 completely separate from the main Python 3.9.5 venv).
- Imports ``AudioPipeline`` (TensorFlow/YAMNet) lazily ONLY when ``--audio-wav``
  is passed; JSON-only runs stay lightweight and pure Python stdlib.
- Never invents timestamps or GPS data; preserves explicit ``TimestampKind``.
- Preserves ``is_calibrated=False`` on all review outputs.
- Zero SMS, SOS, calls, notifications, network requests, or source mutations.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fusion.adapters import (
    audio_to_snapshot,
    location_to_snapshot,
    motion_to_snapshot,
)
from fusion.config import FusionConfig
from fusion.fusion_engine import MultimodalFusionEngine
from fusion.schema import (
    ContextualRiskAssessment,
    ModalityAvailability,
    ModalityName,
    ModalitySnapshot,
    TimestampKind,
)


def _load_json_mapping(path: Path, modality_name: str) -> Dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"{modality_name} JSON root must be an object, got {type(data).__name__}.")
    return data


def _fault_snapshot(
    modality: ModalityName,
    ts: Optional[float],
    kind: Optional[TimestampKind],
    reason: str,
) -> ModalitySnapshot:
    return ModalitySnapshot(
        modality=modality,
        availability=ModalityAvailability.FAULT,
        timestamp_sec=ts,
        timestamp_kind=kind if ts is not None else None,
        label="FAULT",
        raw_output={"runner_error": reason},
        is_calibrated=False,
        warnings=(reason,),
    )


def _build_audio_snapshot(
    *,
    audio_json: Optional[Union[str, Path]],
    audio_wav: Optional[Union[str, Path]],
    audio_ts: Optional[float],
    timestamp_kind: TimestampKind,
) -> Optional[ModalitySnapshot]:
    if audio_json is None and audio_wav is None:
        return None
    if audio_json is not None and audio_wav is not None:
        raise ValueError("Provide at most one of audio_json or audio_wav.")
    if audio_ts is None:
        raise ValueError("Explicit audio_ts is required when an audio input is supplied.")

    if audio_json is not None:
        try:
            data = _load_json_mapping(Path(audio_json), "AUDIO")
            # Support both DecisionResult.to_dict() ("assessment") and
            # PipelineResult.to_dict() ("final_assessment") without modifying audio/
            if "assessment" not in data and "final_assessment" in data:
                data = dict(data)
                data["assessment"] = data["final_assessment"]
            return audio_to_snapshot(data, timestamp_sec=audio_ts, timestamp_kind=timestamp_kind)
        except Exception as exc:
            return _fault_snapshot(
                ModalityName.AUDIO,
                audio_ts,
                timestamp_kind,
                f"Failed to load audio JSON '{audio_json}': {type(exc).__name__}: {exc}",
            )

    assert audio_wav is not None
    try:
        from audio.audio_pipeline import AudioPipeline  # lazy import

        pipeline = AudioPipeline()
        result = pipeline.analyze_file(audio_wav)
        return audio_to_snapshot(result.decision, timestamp_sec=audio_ts, timestamp_kind=timestamp_kind)
    except Exception as exc:
        return _fault_snapshot(
            ModalityName.AUDIO,
            audio_ts,
            timestamp_kind,
            f"Failed to analyze audio WAV '{audio_wav}': {type(exc).__name__}: {exc}",
        )


def _build_location_snapshot(
    *,
    location_json: Optional[Union[str, Path]],
    location_ts: Optional[float],
    timestamp_kind: TimestampKind,
) -> Optional[ModalitySnapshot]:
    if location_json is None:
        return None
    if location_ts is None:
        raise ValueError("Explicit location_ts is required when location_json is supplied.")
    try:
        data = _load_json_mapping(Path(location_json), "LOCATION")
        return location_to_snapshot(data, timestamp_sec=location_ts, timestamp_kind=timestamp_kind)
    except Exception as exc:
        return _fault_snapshot(
            ModalityName.LOCATION,
            location_ts,
            timestamp_kind,
            f"Failed to load location JSON '{location_json}': {type(exc).__name__}: {exc}",
        )


def _parse_column_map(raw: Optional[str]) -> Optional[Dict[str, str]]:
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


def _build_motion_snapshot(
    *,
    motion_csv: Optional[Union[str, Path]],
    motion_ts: Optional[float],
    timestamp_kind: TimestampKind,
    motion_timestamp_unit: str = "s",
    motion_accel_unit: str = "m/s^2",
    motion_gyro_unit: str = "rad/s",
    column_map: Optional[Dict[str, str]] = None,
) -> Optional[ModalitySnapshot]:
    if motion_csv is None:
        return None
    if motion_ts is None:
        raise ValueError("Explicit motion_ts is required when motion_csv is supplied.")
    try:
        from motion.experiments.motion_bridge.csv_replay import (
            BridgeCSVReplayConfig,
            replay_and_validate_csv,
        )

        cfg = BridgeCSVReplayConfig(
            timestamp_unit=motion_timestamp_unit,
            accel_unit=motion_accel_unit,
            gyro_unit=motion_gyro_unit,
            column_map=column_map,
        )
        report = replay_and_validate_csv(
            motion_csv,
            config=cfg,
            is_real_smartphone_data=False,
        )
        if not report.pipeline_results:
            return ModalitySnapshot(
                modality=ModalityName.MOTION,
                availability=ModalityAvailability.UNKNOWN,
                timestamp_sec=motion_ts,
                timestamp_kind=timestamp_kind,
                label="UNKNOWN",
                raw_output={"total_rows": report.total_rows, "emitted_samples": report.emitted_samples},
                is_calibrated=False,
                warnings=report.warnings or ("No motion pipeline windows produced from CSV.",),
            )
        latest = report.pipeline_results[-1]
        return motion_to_snapshot(latest, timestamp_sec=motion_ts, timestamp_kind=timestamp_kind)
    except Exception as exc:
        return _fault_snapshot(
            ModalityName.MOTION,
            motion_ts,
            timestamp_kind,
            f"Failed to replay motion CSV '{motion_csv}': {type(exc).__name__}: {exc}",
        )


def run_offline_demo(
    *,
    audio_json: Optional[Union[str, Path]] = None,
    audio_wav: Optional[Union[str, Path]] = None,
    audio_ts: Optional[float] = None,
    location_json: Optional[Union[str, Path]] = None,
    location_ts: Optional[float] = None,
    motion_csv: Optional[Union[str, Path]] = None,
    motion_ts: Optional[float] = None,
    motion_timestamp_unit: str = "s",
    motion_accel_unit: str = "m/s^2",
    motion_gyro_unit: str = "rad/s",
    column_map: Optional[Dict[str, str]] = None,
    timestamp_kind: TimestampKind = TimestampKind.WALL_CLOCK_UTC,
    reference_ts: Optional[float] = None,
    fusion_config: FusionConfig = FusionConfig(),
) -> ContextualRiskAssessment:
    """Run the offline Audio + Location(JSON) + Motion(CSV) -> Fusion demo."""
    a_snap = _build_audio_snapshot(
        audio_json=audio_json,
        audio_wav=audio_wav,
        audio_ts=audio_ts,
        timestamp_kind=timestamp_kind,
    )
    l_snap = _build_location_snapshot(
        location_json=location_json,
        location_ts=location_ts,
        timestamp_kind=timestamp_kind,
    )
    m_snap = _build_motion_snapshot(
        motion_csv=motion_csv,
        motion_ts=motion_ts,
        timestamp_kind=timestamp_kind,
        motion_timestamp_unit=motion_timestamp_unit,
        motion_accel_unit=motion_accel_unit,
        motion_gyro_unit=motion_gyro_unit,
        column_map=column_map,
    )

    engine = MultimodalFusionEngine(config=fusion_config)
    return engine.fuse(
        audio=a_snap,
        location=l_snap,
        motion=m_snap,
        reference_timestamp_sec=reference_ts,
        reference_timestamp_kind=timestamp_kind if reference_ts is not None else None,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline multimodal fusion demo runner (Audio WAV/JSON + Location JSON + Motion CSV)."
    )
    parser.add_argument("--audio-json", default=None, help="Path to serialized Audio DecisionResult/PipelineResult JSON.")
    parser.add_argument("--audio-wav", default=None, help="Path to Audio WAV file (lazy-loads AudioPipeline).")
    parser.add_argument("--audio-ts", type=float, default=None, help="Explicit Audio timestamp (seconds).")
    parser.add_argument("--location-json", default=None, help="Path to pre-extracted Location risk JSON snapshot.")
    parser.add_argument("--location-ts", type=float, default=None, help="Explicit Location timestamp (seconds).")
    parser.add_argument("--motion-csv", default=None, help="Path to Motion IMU CSV recording.")
    parser.add_argument("--motion-ts", type=float, default=None, help="Explicit Motion timestamp (seconds).")
    parser.add_argument("--motion-timestamp-unit", default="s", choices=("s", "ms", "ns"))
    parser.add_argument("--motion-accel-unit", default="m/s^2", choices=("m/s^2", "m/s2", "g"))
    parser.add_argument("--motion-gyro-unit", default="rad/s", choices=("rad/s", "deg/s"))
    parser.add_argument(
        "--column-map",
        default=None,
        help='Optional JSON object mapping vendor CSV columns to canonical names.',
    )
    parser.add_argument(
        "--timestamp-kind",
        default=TimestampKind.WALL_CLOCK_UTC.value,
        choices=(TimestampKind.WALL_CLOCK_UTC.value, TimestampKind.MONOTONIC.value),
    )
    parser.add_argument("--reference-ts", type=float, default=None, help="Optional reference timestamp for staleness checks.")
    parser.add_argument("--sync-tolerance-sec", type=float, default=5.0)
    parser.add_argument("--max-snapshot-age-sec", type=float, default=15.0)
    args = parser.parse_args(argv)

    col_map = _parse_column_map(args.column_map)
    result = run_offline_demo(
        audio_json=args.audio_json,
        audio_wav=args.audio_wav,
        audio_ts=args.audio_ts,
        location_json=args.location_json,
        location_ts=args.location_ts,
        motion_csv=args.motion_csv,
        motion_ts=args.motion_ts,
        motion_timestamp_unit=args.motion_timestamp_unit,
        motion_accel_unit=args.motion_accel_unit,
        motion_gyro_unit=args.motion_gyro_unit,
        column_map=col_map,
        timestamp_kind=TimestampKind(args.timestamp_kind),
        reference_ts=args.reference_ts,
        fusion_config=FusionConfig(
            sync_tolerance_sec=args.sync_tolerance_sec,
            max_snapshot_age_sec=args.max_snapshot_age_sec,
        ),
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
