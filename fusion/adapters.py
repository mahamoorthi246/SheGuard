"""Read-only modality snapshot adapters for SheGuard AI.

Converts actual Audio ``DecisionResult``, Location ``LocationRiskScorer.score()``
dict, and Motion ``MotionPipelineResult`` outputs into immutable
``fusion.schema.ModalitySnapshot`` instances without importing or modifying
those modules.

Safety guarantees:
- Pure Python standard library (zero imports from audio/, location/, or motion/).
- Requires an explicit ``timestamp_sec`` and ``timestamp_kind`` — NEVER reads
  the system clock or invents timestamps.
- Preserves original labels, nested evidence, warnings, and caveats untouched.
- Never mutates caller/source objects.
- Always sets ``is_calibrated=False`` (uncalibrated heuristic indicators only).
- Invalid/missing source payloads produce explicit ``FAULT`` snapshots rather
  than silently becoming ``NORMAL``, ``LOW_PROXY``, or ``STATIONARY``.
"""

import math
from typing import Any, List, Mapping, Tuple

from fusion.schema import (
    ModalityAvailability,
    ModalityName,
    ModalitySnapshot,
    TimestampKind,
)


VALID_AUDIO_LABELS: Tuple[str, ...] = ("NORMAL", "POSSIBLE_DISTRESS", "UNCERTAIN")
VALID_LOCATION_LABELS: Tuple[str, ...] = ("LOW_PROXY", "MODERATE_PROXY", "ELEVATED_PROXY", "UNKNOWN")
VALID_MOTION_STATUSES: Tuple[str, ...] = ("VALID", "UNKNOWN", "SENSOR_FAULT")


class FusionAdapterError(ValueError):
    """Raised when an explicit timestamp or clock domain contract is violated."""


def _validate_explicit_timestamp(
    timestamp_sec: Any,
    timestamp_kind: Any,
) -> Tuple[float, TimestampKind]:
    if timestamp_sec is None:
        raise FusionAdapterError("Explicit timestamp_sec is required (never auto-generated).")
    if isinstance(timestamp_sec, bool) or not isinstance(timestamp_sec, (int, float)):
        raise FusionAdapterError(f"timestamp_sec must be a real number, got {timestamp_sec!r}.")
    fval = float(timestamp_sec)
    if not math.isfinite(fval) or fval < 0.0:
        raise FusionAdapterError(f"timestamp_sec must be finite and >= 0, got {timestamp_sec!r}.")
    if not isinstance(timestamp_kind, TimestampKind):
        raise FusionAdapterError(
            f"Explicit TimestampKind is required, got {timestamp_kind!r}."
        )
    return fval, timestamp_kind


def _extract_mapping(source: Any, modality_name: str) -> Tuple[bool, Mapping[str, Any], str]:
    """Safely obtain a mapping view via ``to_dict()`` or direct ``Mapping``."""
    if source is None:
        return False, {}, f"{modality_name} source output is None."
    if isinstance(source, Mapping):
        return True, source, ""
    to_dict_fn = getattr(source, "to_dict", None)
    if callable(to_dict_fn):
        try:
            data = to_dict_fn()
        except Exception as exc:
            return False, {}, f"{modality_name}.to_dict() raised {type(exc).__name__}: {exc}"
        if isinstance(data, Mapping):
            return True, data, ""
        return False, {}, f"{modality_name}.to_dict() did not return a mapping."
    return False, {}, f"Unsupported {modality_name} input type: {type(source).__name__}."


def _fault_snapshot(
    modality: ModalityName,
    ts: float,
    kind: TimestampKind,
    reason: str,
) -> ModalitySnapshot:
    return ModalitySnapshot(
        modality=modality,
        availability=ModalityAvailability.FAULT,
        timestamp_sec=ts,
        timestamp_kind=kind,
        label="FAULT",
        raw_output={"adapter_error": reason},
        is_calibrated=False,
        warnings=(reason,),
    )


def audio_to_snapshot(
    decision_result: Any,
    *,
    timestamp_sec: float,
    timestamp_kind: TimestampKind,
) -> ModalitySnapshot:
    """Convert an Audio ``DecisionResult`` (or its ``to_dict()`` map) to a snapshot."""
    ts, kind = _validate_explicit_timestamp(timestamp_sec, timestamp_kind)
    ok, data, err = _extract_mapping(decision_result, "AUDIO")
    if not ok:
        return _fault_snapshot(ModalityName.AUDIO, ts, kind, err)

    raw_label = data.get("assessment")
    if not isinstance(raw_label, str) or raw_label not in VALID_AUDIO_LABELS:
        return _fault_snapshot(
            ModalityName.AUDIO,
            ts,
            kind,
            f"Invalid or missing audio assessment label: {raw_label!r}.",
        )

    warnings: List[str] = []
    if data.get("safety_override_applied"):
        warnings.append("Audio safety_override_applied=True (high distress preserved over playback cues).")
    if data.get("explanation"):
        warnings.append(str(data["explanation"]))

    return ModalitySnapshot(
        modality=ModalityName.AUDIO,
        availability=ModalityAvailability.AVAILABLE,
        timestamp_sec=ts,
        timestamp_kind=kind,
        label=raw_label,
        raw_output=data,
        is_calibrated=False,
        warnings=tuple(warnings),
    )


def location_to_snapshot(
    risk_result: Any,
    *,
    timestamp_sec: float,
    timestamp_kind: TimestampKind,
) -> ModalitySnapshot:
    """Convert a ``LocationRiskScorer.score()`` dict to a snapshot."""
    ts, kind = _validate_explicit_timestamp(timestamp_sec, timestamp_kind)
    ok, data, err = _extract_mapping(risk_result, "LOCATION")
    if not ok:
        return _fault_snapshot(ModalityName.LOCATION, ts, kind, err)

    raw_level = data.get("risk_level")
    if not isinstance(raw_level, str) or raw_level not in VALID_LOCATION_LABELS:
        return _fault_snapshot(
            ModalityName.LOCATION,
            ts,
            kind,
            f"Invalid or missing location risk_level: {raw_level!r}.",
        )

    warnings: List[str] = []
    raw_caveats = data.get("caveats")
    if isinstance(raw_caveats, (list, tuple)):
        warnings.extend(str(c) for c in raw_caveats)
    if data.get("disclaimer"):
        warnings.append(str(data["disclaimer"]))

    avail = (
        ModalityAvailability.UNKNOWN
        if raw_level == "UNKNOWN"
        else ModalityAvailability.AVAILABLE
    )
    return ModalitySnapshot(
        modality=ModalityName.LOCATION,
        availability=avail,
        timestamp_sec=ts,
        timestamp_kind=kind,
        label=raw_level,
        raw_output=data,
        is_calibrated=False,
        warnings=tuple(warnings),
    )


def motion_to_snapshot(
    pipeline_result: Any,
    *,
    timestamp_sec: float,
    timestamp_kind: TimestampKind,
) -> ModalitySnapshot:
    """Convert a Motion ``MotionPipelineResult`` (or its ``to_dict()`` map) to a snapshot."""
    ts, kind = _validate_explicit_timestamp(timestamp_sec, timestamp_kind)
    ok, data, err = _extract_mapping(pipeline_result, "MOTION")
    if not ok:
        return _fault_snapshot(ModalityName.MOTION, ts, kind, err)

    raw_status = data.get("status")
    if not isinstance(raw_status, str) or raw_status not in VALID_MOTION_STATUSES:
        return _fault_snapshot(
            ModalityName.MOTION,
            ts,
            kind,
            f"Invalid or missing motion status: {raw_status!r}.",
        )

    warnings: List[str] = []
    raw_warnings = data.get("warnings")
    if isinstance(raw_warnings, (list, tuple)):
        warnings.extend(str(w) for w in raw_warnings)
    if data.get("error"):
        warnings.append(f"Motion pipeline error: {data['error']}")
    if data.get("discontinuity_detected"):
        warnings.append("Motion discontinuity detected; prior temporal history may have been reset.")

    det_results = data.get("detection_results")
    latest_label = "UNKNOWN"
    if isinstance(det_results, (list, tuple)) and det_results:
        latest = det_results[-1]
        if isinstance(latest, Mapping) and isinstance(latest.get("state"), str):
            latest_label = latest["state"]
            q_warn = latest.get("quality_warnings")
            if isinstance(q_warn, (list, tuple)):
                for msg in q_warn:
                    s = str(msg)
                    if s not in warnings:
                        warnings.append(s)

    if raw_status == "SENSOR_FAULT":
        avail = ModalityAvailability.FAULT
        label = latest_label if latest_label != "UNKNOWN" else "SENSOR_FAULT"
    elif raw_status == "UNKNOWN" or data.get("error") is not None or not det_results:
        avail = ModalityAvailability.UNKNOWN
        label = latest_label if latest_label != "UNKNOWN" else "UNKNOWN"
    else:
        avail = ModalityAvailability.AVAILABLE
        label = latest_label

    return ModalitySnapshot(
        modality=ModalityName.MOTION,
        availability=avail,
        timestamp_sec=ts,
        timestamp_kind=kind,
        label=label,
        raw_output=data,
        is_calibrated=False,
        warnings=tuple(warnings),
    )
