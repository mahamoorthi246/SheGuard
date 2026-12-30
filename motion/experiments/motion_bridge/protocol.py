"""JSON message protocol & strict validator for the SheGuard AI Motion Bridge.

Protocol Specification (v1)
---------------------------
Transport:
    Local Wi-Fi / loopback WebSocket (RFC 6455), UTF-8 JSON text frames.
    Public internet exposure is NOT intended.

Required message fields (client -> server):
    - ``type`` (str): Must be ``"imu_batch"``.
    - ``session_id`` (str): Opaque identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
      Avoid personal information (names, emails, phone numbers, raw location).
    - ``timestamp_unit`` (str): One of ``"s"``, ``"ms"``, ``"ns"``.
      MUST represent the smartphone's monotonic hardware sensor clock (never PC arrival time).
    - ``accel_unit`` (str): One of ``"m/s^2"`` (alias ``"m/s2"``) or ``"g"``.
    - ``samples`` (list[dict]): 0..``max_batch_samples`` sample records.

Optional message-level unit fields:
    - ``gyro_unit`` (str): ``"rad/s"`` or ``"deg/s"`` (required if any sample supplies ``gyro_xyz``).
    - ``linear_accel_unit`` (str): ``"m/s^2"`` (alias ``"m/s2"``) or ``"g"``
      (required if any sample supplies ``linear_accel_xyz``).
    - ``orientation_unit`` (str): ``"rad"`` or ``"deg"``
      (required if any sample supplies ``orientation_rpy``).

Sample object fields:
    - ``timestamp`` (int|float, required): Non-negative finite sensor timestamp.
    - ``accel_xyz`` ([x, y, z], required): Three finite real numbers.
    - ``gyro_xyz`` ([x, y, z] | null, optional): Preserved as ``None`` when absent.
    - ``linear_accel_xyz`` ([x, y, z] | null, optional): Preserved as ``None`` when absent.
    - ``orientation_rpy`` ([r, p, y] | null, optional): Preserved as ``None`` when absent.
    - ``source_id`` (str, optional): Opaque device label.

Example batch message:
    {
      "type": "imu_batch",
      "session_id": "session_001",
      "timestamp_unit": "ns",
      "accel_unit": "m/s^2",
      "gyro_unit": "rad/s",
      "samples": [
        {
          "timestamp": 1000000000,
          "accel_xyz": [0.2, 0.1, 9.7],
          "gyro_xyz": [0.01, 0.02, 0.03]
        }
      ]
    }

Server responses (server -> client):
    ACK:
        {"type": "ack", "session_id": "...", "accepted_samples": N,
         "rejected_samples": M, "processed_windows": K}
    ERROR:
        {"type": "error", "code": "...", "message": "...", "session_id": "...|null"}

Session handling:
    One active sensor session per receiver instance. Starting a new ``session_id``
    or reconnecting resets adapter and temporal pipeline history cleanly.
"""

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple


PROTOCOL_VERSION = "1.0"
MESSAGE_TYPE_IMU_BATCH = "imu_batch"
DEFAULT_MAX_MESSAGE_BYTES = 256 * 1024  # 256 KiB
DEFAULT_MAX_BATCH_SAMPLES = 500

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

VALID_TIMESTAMP_UNITS: Tuple[str, ...] = ("s", "ms", "ns")
ACCEL_UNIT_ALIASES: Dict[str, str] = {
    "m/s^2": "m/s^2",
    "m/s2": "m/s^2",
    "g": "g",
}
VALID_GYRO_UNITS: Tuple[str, ...] = ("rad/s", "deg/s")
VALID_ORIENTATION_UNITS: Tuple[str, ...] = ("rad", "deg")


class ProtocolError(ValueError):
    """Structured validation error for incoming WebSocket messages."""

    def __init__(self, code: str, message: str, session_id: Optional[str] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.session_id = session_id


@dataclass(frozen=True)
class ParsedIMUBatch:
    """Validated batch ready to feed sample-by-sample into ``IMUAdapter.ingest()``."""

    session_id: str
    timestamp_unit: str
    accel_unit: str
    gyro_unit: Optional[str]
    linear_accel_unit: Optional[str]
    orientation_unit: Optional[str]
    samples: Tuple[Dict[str, Any], ...]
    rejected_sample_errors: Tuple[str, ...]


def _reject_json_constant(token: str) -> Any:
    raise ProtocolError("MALFORMED_JSON", f"Non-standard JSON numeric constant rejected: {token!r}.")


def _is_real_finite(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _validate_vec3(value: Any, name: str) -> Tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element JSON array.")
    for i, item in enumerate(value):
        if not _is_real_finite(item):
            raise ValueError(f"{name}[{i}] must be a finite real number.")
    return (float(value[0]), float(value[1]), float(value[2]))


def _validate_session_id(value: Any) -> str:
    if not isinstance(value, str) or not _SESSION_ID_RE.match(value):
        raise ProtocolError(
            "INVALID_SESSION_ID",
            "session_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$.",
        )
    return value


def parse_imu_batch_message(
    raw_message: Any,
    *,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES,
) -> ParsedIMUBatch:
    """Validate and parse a raw JSON WebSocket message into a ``ParsedIMUBatch``."""
    if isinstance(raw_message, bytes):
        raw_bytes = raw_message
        if len(raw_bytes) > max_message_bytes:
            raise ProtocolError(
                "OVERSIZED_MESSAGE",
                f"Message size ({len(raw_bytes)} bytes) exceeds limit ({max_message_bytes}).",
            )
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError("MALFORMED_JSON", f"Invalid UTF-8 payload: {exc}") from exc
    elif isinstance(raw_message, str):
        encoded_len = len(raw_message.encode("utf-8"))
        if encoded_len > max_message_bytes:
            raise ProtocolError(
                "OVERSIZED_MESSAGE",
                f"Message size ({encoded_len} bytes) exceeds limit ({max_message_bytes}).",
            )
        raw_text = raw_message
    else:
        raise ProtocolError("MALFORMED_JSON", f"Expected str or bytes, got {type(raw_message).__name__}.")

    try:
        payload = json.loads(raw_text, parse_constant=_reject_json_constant)
    except ProtocolError:
        raise
    except Exception as exc:
        raise ProtocolError("MALFORMED_JSON", f"Invalid JSON payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise ProtocolError("MALFORMED_JSON", "Top-level JSON payload must be an object.")

    msg_type = payload.get("type")
    if msg_type != MESSAGE_TYPE_IMU_BATCH:
        raise ProtocolError(
            "UNSUPPORTED_MESSAGE_TYPE",
            f"Unsupported message type {msg_type!r}; expected {MESSAGE_TYPE_IMU_BATCH!r}.",
        )

    if "session_id" not in payload:
        raise ProtocolError("MISSING_REQUIRED_FIELD", "Missing required field 'session_id'.")
    session_id = _validate_session_id(payload["session_id"])

    for req_key in ("timestamp_unit", "accel_unit", "samples"):
        if req_key not in payload:
            raise ProtocolError(
                "MISSING_REQUIRED_FIELD",
                f"Missing required field {req_key!r}.",
                session_id=session_id,
            )

    ts_unit = payload["timestamp_unit"]
    if not isinstance(ts_unit, str) or ts_unit not in VALID_TIMESTAMP_UNITS:
        raise ProtocolError(
            "INVALID_UNIT",
            f"Unsupported timestamp_unit {ts_unit!r}; allowed: {VALID_TIMESTAMP_UNITS}.",
            session_id=session_id,
        )

    raw_accel_unit = payload["accel_unit"]
    if not isinstance(raw_accel_unit, str) or raw_accel_unit not in ACCEL_UNIT_ALIASES:
        raise ProtocolError(
            "INVALID_UNIT",
            f"Unsupported accel_unit {raw_accel_unit!r}; allowed: {tuple(ACCEL_UNIT_ALIASES.keys())}.",
            session_id=session_id,
        )
    accel_unit = ACCEL_UNIT_ALIASES[raw_accel_unit]

    gyro_unit: Optional[str] = None
    if payload.get("gyro_unit") is not None:
        raw_gu = payload["gyro_unit"]
        if not isinstance(raw_gu, str) or raw_gu not in VALID_GYRO_UNITS:
            raise ProtocolError(
                "INVALID_UNIT",
                f"Unsupported gyro_unit {raw_gu!r}; allowed: {VALID_GYRO_UNITS}.",
                session_id=session_id,
            )
        gyro_unit = raw_gu

    lin_unit: Optional[str] = None
    if payload.get("linear_accel_unit") is not None:
        raw_lu = payload["linear_accel_unit"]
        if not isinstance(raw_lu, str) or raw_lu not in ACCEL_UNIT_ALIASES:
            raise ProtocolError(
                "INVALID_UNIT",
                f"Unsupported linear_accel_unit {raw_lu!r}; allowed: {tuple(ACCEL_UNIT_ALIASES.keys())}.",
                session_id=session_id,
            )
        lin_unit = ACCEL_UNIT_ALIASES[raw_lu]

    orient_unit: Optional[str] = None
    if payload.get("orientation_unit") is not None:
        raw_ou = payload["orientation_unit"]
        if not isinstance(raw_ou, str) or raw_ou not in VALID_ORIENTATION_UNITS:
            raise ProtocolError(
                "INVALID_UNIT",
                f"Unsupported orientation_unit {raw_ou!r}; allowed: {VALID_ORIENTATION_UNITS}.",
                session_id=session_id,
            )
        orient_unit = raw_ou

    raw_samples = payload["samples"]
    if not isinstance(raw_samples, list):
        raise ProtocolError(
            "MISSING_REQUIRED_FIELD",
            "'samples' must be a JSON array.",
            session_id=session_id,
        )
    if len(raw_samples) > max_batch_samples:
        raise ProtocolError(
            "BATCH_TOO_LARGE",
            f"Batch size ({len(raw_samples)}) exceeds limit ({max_batch_samples}).",
            session_id=session_id,
        )

    valid_samples: List[Dict[str, Any]] = []
    sample_errors: List[str] = []

    for idx, item in enumerate(raw_samples):
        try:
            if not isinstance(item, Mapping):
                raise ValueError("sample must be a JSON object.")
            if "timestamp" not in item or "accel_xyz" not in item:
                raise ValueError("sample missing 'timestamp' or 'accel_xyz'.")
            ts_val = item["timestamp"]
            if not _is_real_finite(ts_val) or float(ts_val) < 0.0:
                raise ValueError(f"invalid timestamp {ts_val!r}.")
            accel_vec = _validate_vec3(item["accel_xyz"], "accel_xyz")

            gyro_vec: Optional[Tuple[float, float, float]] = None
            if item.get("gyro_xyz") is not None:
                if gyro_unit is None:
                    raise ValueError("gyro_unit must be declared when gyro_xyz is provided.")
                gyro_vec = _validate_vec3(item["gyro_xyz"], "gyro_xyz")

            lin_vec: Optional[Tuple[float, float, float]] = None
            if item.get("linear_accel_xyz") is not None:
                if lin_unit is None:
                    raise ValueError(
                        "linear_accel_unit must be declared when linear_accel_xyz is provided."
                    )
                lin_vec = _validate_vec3(item["linear_accel_xyz"], "linear_accel_xyz")

            orient_vec: Optional[Tuple[float, float, float]] = None
            if item.get("orientation_rpy") is not None:
                if orient_unit is None:
                    raise ValueError(
                        "orientation_unit must be declared when orientation_rpy is provided."
                    )
                orient_vec = _validate_vec3(item["orientation_rpy"], "orientation_rpy")

            src = item.get("source_id", session_id)
            if not isinstance(src, str) or not src.strip():
                src = session_id

            valid_samples.append(
                {
                    "timestamp": float(ts_val),
                    "timestamp_unit": ts_unit,
                    "accel_xyz": accel_vec,
                    "accel_unit": accel_unit,
                    "gyro_xyz": gyro_vec,
                    "gyro_unit": gyro_unit if gyro_vec is not None else "rad/s",
                    "linear_accel_xyz": lin_vec,
                    "linear_accel_unit": lin_unit if lin_vec is not None else "m/s^2",
                    "orientation_rpy": orient_vec,
                    "orientation_unit": orient_unit if orient_vec is not None else "rad",
                    "source_id": src.strip(),
                }
            )
        except Exception as exc:
            sample_errors.append(f"sample[{idx}]: {exc}")

    return ParsedIMUBatch(
        session_id=session_id,
        timestamp_unit=ts_unit,
        accel_unit=accel_unit,
        gyro_unit=gyro_unit,
        linear_accel_unit=lin_unit,
        orientation_unit=orient_unit,
        samples=tuple(valid_samples),
        rejected_sample_errors=tuple(sample_errors),
    )


def format_ack_response(
    *,
    session_id: str,
    accepted_samples: int,
    rejected_samples: int,
    processed_windows: int,
) -> str:
    """Serialize a structured ACK JSON response."""
    return json.dumps(
        {
            "type": "ack",
            "session_id": session_id,
            "accepted_samples": int(accepted_samples),
            "rejected_samples": int(rejected_samples),
            "processed_windows": int(processed_windows),
        }
    )


def format_error_response(
    *,
    code: str,
    message: str,
    session_id: Optional[str] = None,
) -> str:
    """Serialize a structured ERROR JSON response."""
    return json.dumps(
        {
            "type": "error",
            "code": str(code),
            "message": str(message),
            "session_id": session_id,
        }
    )
