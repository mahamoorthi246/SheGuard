"""Deterministic synthetic IMU simulator & WebSocket client for Task 10 E2E tests.

Uses pure Python standard library only (zero third-party packages).
Produces timestamped JSON ``imu_batch`` messages matching ``protocol.py`` v1
strictly for local loopback integration testing — NOT real smartphone data.

Assumptions:
- Default sampling rate: 50 Hz (dt = 20,000,000 ns = 0.02 s).
- Default gravity baseline along +Z: 9.81 m/s^2.
- All scenarios are deterministic synthetic waveforms for verifying pipeline
  transport, validation, ordering, and temporal safety invariants only.
"""

import asyncio
import base64
import json
import math
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

from motion.experiments.motion_bridge.ws_receiver import (
    _OP_CLOSE,
    _OP_TEXT,
    _read_ws_frame,
)


DEFAULT_SR_HZ = 50.0
DEFAULT_DT_NS = 20_000_000  # 20 ms -> 50 Hz
GRAVITY_M_S2 = 9.81


def _encode_client_frame(payload: bytes, opcode: int = _OP_TEXT) -> bytes:
    """Encode a masked client->server RFC 6455 frame."""
    mask = os.urandom(4)
    header = bytearray([0x80 | opcode])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", n))
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(header) + masked


class SyntheticIMUClient:
    """Minimal async RFC 6455 WebSocket client for local loopback testing."""

    def __init__(self, host: str, port: int, timeout_sec: float = 2.0) -> None:
        self.host = host
        self.port = port
        self.timeout_sec = timeout_sec
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None

    async def connect(self) -> str:
        """Open TCP connection and complete RFC 6455 upgrade handshake."""
        reader, writer = await asyncio.open_connection(self.host, self.port)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET / HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        writer.write(req.encode("ascii"))
        await writer.drain()
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=self.timeout_sec)
        status_line = head.decode("latin-1").split("\r\n")[0]
        self._reader = reader
        self._writer = writer
        return status_line

    async def send_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Send one JSON batch message and return the parsed ACK/ERROR response."""
        return await self.send_raw_text(json.dumps(batch))

    async def send_raw_text(self, text: str) -> Dict[str, Any]:
        assert self._writer is not None and self._reader is not None
        self._writer.write(_encode_client_frame(text.encode("utf-8"), _OP_TEXT))
        await self._writer.drain()
        opcode, payload, _fin = await _read_ws_frame(
            self._reader,
            max_message_bytes=256 * 1024,
            timeout_sec=self.timeout_sec,
        )
        assert opcode == _OP_TEXT
        return json.loads(payload.decode("utf-8"))

    async def close(self) -> None:
        if self._writer is None:
            return
        try:
            self._writer.write(_encode_client_frame(struct.pack("!H", 1000), _OP_CLOSE))
            await self._writer.drain()
        except Exception:
            pass
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except Exception:
            pass
        self._writer = None
        self._reader = None


def _wrap_batch(
    session_id: str,
    samples: List[Dict[str, Any]],
    *,
    timestamp_unit: str = "ns",
    accel_unit: str = "m/s^2",
    gyro_unit: Optional[str] = "rad/s",
) -> Dict[str, Any]:
    msg: Dict[str, Any] = {
        "type": "imu_batch",
        "session_id": session_id,
        "timestamp_unit": timestamp_unit,
        "accel_unit": accel_unit,
        "samples": samples,
    }
    if gyro_unit is not None:
        msg["gyro_unit"] = gyro_unit
    return msg


def make_stationary_batch(
    session_id: str,
    start_ns: int = 1_000_000_000,
    count: int = 100,
    dt_ns: int = DEFAULT_DT_NS,
    include_gyro: bool = True,
) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    for i in range(count):
        s: Dict[str, Any] = {
            "timestamp": start_ns + i * dt_ns,
            "accel_xyz": [0.0, 0.0, GRAVITY_M_S2],
        }
        if include_gyro:
            s["gyro_xyz"] = [0.0, 0.0, 0.0]
        samples.append(s)
    return _wrap_batch(session_id, samples, gyro_unit="rad/s" if include_gyro else None)


def make_periodic_batch(
    session_id: str,
    freq_hz: float,
    amp: float,
    start_ns: int = 1_000_000_000,
    count: int = 100,
    dt_ns: int = DEFAULT_DT_NS,
    include_gyro: bool = True,
) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    dt_sec = dt_ns / 1_000_000_000.0
    for i in range(count):
        t = i * dt_sec
        dyn = amp * math.sin(2.0 * math.pi * freq_hz * t)
        s: Dict[str, Any] = {
            "timestamp": start_ns + i * dt_ns,
            "accel_xyz": [0.0, 0.0, GRAVITY_M_S2 + dyn],
        }
        if include_gyro:
            s["gyro_xyz"] = [0.05 * dyn, -0.02 * dyn, 0.01 * dyn]
        samples.append(s)
    return _wrap_batch(session_id, samples, gyro_unit="rad/s" if include_gyro else None)


def make_walking_batch(session_id: str, start_ns: int = 1_000_000_000, count: int = 100) -> Dict[str, Any]:
    return make_periodic_batch(session_id, freq_hz=1.8, amp=2.0, start_ns=start_ns, count=count)


def make_running_batch(session_id: str, start_ns: int = 1_000_000_000, count: int = 100) -> Dict[str, Any]:
    return make_periodic_batch(session_id, freq_hz=3.2, amp=4.2, start_ns=start_ns, count=count)


def make_sudden_spike_batch(
    session_id: str,
    peak: float = 25.0,
    spike_index: int = 40,
    start_ns: int = 1_000_000_000,
    count: int = 100,
    dt_ns: int = DEFAULT_DT_NS,
) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    for i in range(count):
        z = peak if i == spike_index else GRAVITY_M_S2
        samples.append(
            {
                "timestamp": start_ns + i * dt_ns,
                "accel_xyz": [0.0, 0.0, z],
                "gyro_xyz": [0.5 if i == spike_index else 0.0, 0.0, 0.0],
            }
        )
    return _wrap_batch(session_id, samples, gyro_unit="rad/s")


def make_invalid_samples_batch(session_id: str, start_ns: int = 1_000_000_000) -> Dict[str, Any]:
    samples = [
        {"timestamp": -50, "accel_xyz": [0.0, 0.0, GRAVITY_M_S2]},
        {"timestamp": start_ns, "accel_xyz": [0.0, 0.0]},  # wrong length
        {"timestamp": start_ns + 20_000_000, "accel_xyz": ["bad", 0.0, 9.81]},  # bad type
    ]
    return _wrap_batch(session_id, samples, gyro_unit=None)


def make_duplicate_and_reordered_batches(
    session_id: str,
    start_ns: int = 1_000_000_000,
    dt_ns: int = DEFAULT_DT_NS,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Batch 1: 0..49 with index 10 delayed into batch 2, plus duplicate of index 5
    b1_samples: List[Dict[str, Any]] = []
    for i in range(50):
        if i == 10:
            continue
        b1_samples.append({"timestamp": start_ns + i * dt_ns, "accel_xyz": [0.0, 0.0, GRAVITY_M_S2]})
        if i == 5:
            b1_samples.append({"timestamp": start_ns + i * dt_ns, "accel_xyz": [0.0, 0.0, GRAVITY_M_S2]})

    # Batch 2: delayed index 10 + 50..99
    b2_samples: List[Dict[str, Any]] = [
        {"timestamp": start_ns + 10 * dt_ns, "accel_xyz": [0.0, 0.0, GRAVITY_M_S2]},
    ]
    for i in range(50, 100):
        b2_samples.append({"timestamp": start_ns + i * dt_ns, "accel_xyz": [0.0, 0.0, GRAVITY_M_S2]})

    return (
        _wrap_batch(session_id, b1_samples, gyro_unit=None),
        _wrap_batch(session_id, b2_samples, gyro_unit=None),
    )
