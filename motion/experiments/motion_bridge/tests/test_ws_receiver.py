"""Deterministic loopback WebSocket tests for motion_bridge.ws_receiver.

Uses pure Python stdlib asyncio RFC 6455 client helper and synthetic IMU batches.
Does NOT access physical smartphone hardware, microphones, or external networks.
"""

import asyncio
import base64
import json
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

import pytest

from motion.config import MotionConfig
from motion.experiments.motion_bridge.ws_receiver import (
    MotionWebSocketReceiver,
    WebSocketReceiverConfig,
    _OP_CLOSE,
    _OP_TEXT,
    _read_ws_frame,
)
from motion.imu_adapter import IMUAdapterConfig


def _encode_client_frame(payload: bytes, opcode: int = _OP_TEXT) -> bytes:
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


async def _ws_connect(host: str, port: int) -> Tuple[asyncio.StreamReader, asyncio.StreamWriter, str]:
    reader, writer = await asyncio.open_connection(host, port)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (
        f"GET / HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n\r\n"
    )
    writer.write(req.encode("ascii"))
    await writer.drain()
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
    status_line = head.decode("latin-1").split("\r\n")[0]
    return reader, writer, status_line


async def _ws_send_json(writer: asyncio.StreamWriter, obj: Dict[str, Any]) -> None:
    writer.write(_encode_client_frame(json.dumps(obj).encode("utf-8"), _OP_TEXT))
    await writer.drain()


async def _ws_send_text(writer: asyncio.StreamWriter, text: str) -> None:
    writer.write(_encode_client_frame(text.encode("utf-8"), _OP_TEXT))
    await writer.drain()


async def _ws_recv_json(reader: asyncio.StreamReader) -> Dict[str, Any]:
    opcode, payload, _fin = await _read_ws_frame(reader, max_message_bytes=256 * 1024, timeout_sec=2.0)
    assert opcode == _OP_TEXT
    return json.loads(payload.decode("utf-8"))


async def _ws_close(writer: asyncio.StreamWriter) -> None:
    try:
        writer.write(_encode_client_frame(struct.pack("!H", 1000), _OP_CLOSE))
        await writer.drain()
    except Exception:
        pass
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass


def _make_batch(session_id: str, start_ns: int, count: int = 50, dt_ns: int = 20_000_000) -> Dict[str, Any]:
    return {
        "type": "imu_batch",
        "session_id": session_id,
        "timestamp_unit": "ns",
        "accel_unit": "m/s^2",
        "gyro_unit": "rad/s",
        "samples": [
            {
                "timestamp": start_ns + i * dt_ns,
                "accel_xyz": [0.0, 0.0, 9.81],
                "gyro_xyz": [0.0, 0.0, 0.0],
            }
            for i in range(count)
        ],
    }


def _cfg(port: int = 0, **overrides) -> WebSocketReceiverConfig:
    base = dict(
        host="127.0.0.1",
        port=port,
        receive_timeout_sec=1.5,
        adapter_config=IMUAdapterConfig(timestamp_unit="ns", reorder_tolerance_sec=0.0, dropout_timeout_sec=1.0),
        motion_config=MotionConfig(sample_rate_hz=50.0, window_duration_sec=1.0, hop_duration_sec=1.0),
    )
    base.update(overrides)
    return WebSocketReceiverConfig(**base)


def test_receiver_valid_batches_adapter_pipeline_and_counters() -> None:
    async def _run() -> None:
        receiver = MotionWebSocketReceiver(config=_cfg())
        await receiver.start()
        assert receiver.is_running and receiver.bound_port is not None
        try:
            reader, writer, status = await _ws_connect("127.0.0.1", receiver.bound_port)
            assert "101 Switching Protocols" in status

            # Send 2 valid chronological 50-sample batches (1.0s each at 50 Hz)
            await _ws_send_json(writer, _make_batch("sess_01", 1_000_000_000, count=50))
            ack1 = await _ws_recv_json(reader)
            assert ack1["type"] == "ack" and ack1["accepted_samples"] == 50

            await _ws_send_json(writer, _make_batch("sess_01", 2_000_000_000, count=50))
            ack2 = await _ws_recv_json(reader)
            assert ack2["type"] == "ack" and ack2["accepted_samples"] == 50

            # Malformed message rejected without killing session
            await _ws_send_text(writer, "{bad json")
            err = await _ws_recv_json(reader)
            assert err["type"] == "error" and err["code"] == "MALFORMED_JSON"

            await _ws_close(writer)
            await asyncio.sleep(0.15)
        finally:
            await receiver.stop()

        stats = receiver.get_stats()
        assert stats.total_connections == 1
        assert stats.active_connections == 0
        assert stats.received_messages == 3
        assert stats.accepted_samples == 100
        assert stats.rejected_messages == 1
        assert stats.malformed_messages == 1
        assert stats.processed_batches == 2
        assert stats.disconnected_sessions == 1
        assert len(receiver.get_recent_results()) == 2

    asyncio.run(_run())


def test_receiver_second_client_rejected_and_clean_reconnect_resets_session() -> None:
    async def _run() -> None:
        receiver = MotionWebSocketReceiver(config=_cfg())
        await receiver.start()
        assert receiver.bound_port is not None
        try:
            r1, w1, s1 = await _ws_connect("127.0.0.1", receiver.bound_port)
            assert "101 Switching Protocols" in s1

            # Concurrent second client must be rejected (409) without corrupting session 1
            _r2, w2, s2 = await _ws_connect("127.0.0.1", receiver.bound_port)
            assert "409 Conflict" in s2
            w2.close()
            await w2.wait_closed()

            await _ws_send_json(w1, _make_batch("sess_A", 5_000_000_000, count=50))
            assert (await _ws_recv_json(r1))["type"] == "ack"
            await _ws_close(w1)
            await asyncio.sleep(0.1)

            # Reconnect cleanly with a brand new session_id -> stale history reset
            r3, w3, s3 = await _ws_connect("127.0.0.1", receiver.bound_port)
            assert "101 Switching Protocols" in s3
            await _ws_send_json(w3, _make_batch("sess_B", 1_000_000_000, count=50))
            assert (await _ws_recv_json(r3))["type"] == "ack"
            await _ws_close(w3)
            await asyncio.sleep(0.1)
        finally:
            await receiver.stop()

        stats = receiver.get_stats()
        assert stats.total_connections == 2
        assert stats.disconnected_sessions == 2
        assert stats.accepted_samples == 100

    asyncio.run(_run())


def test_receiver_timeout_and_oversized_frame_handling() -> None:
    async def _run() -> None:
        receiver = MotionWebSocketReceiver(
            config=_cfg(receive_timeout_sec=0.25, max_message_bytes=128)
        )
        await receiver.start()
        assert receiver.bound_port is not None
        try:
            # Timeout test (client connects and stays silent)
            _r1, w1, s1 = await _ws_connect("127.0.0.1", receiver.bound_port)
            assert "101 Switching Protocols" in s1
            await asyncio.sleep(0.45)
            w1.close()
            await w1.wait_closed()

            # Oversized frame rejected cleanly
            r2, w2, s2 = await _ws_connect("127.0.0.1", receiver.bound_port)
            assert "101 Switching Protocols" in s2
            await _ws_send_text(w2, "x" * 200)
            err = await _ws_recv_json(r2)
            assert err["type"] == "error" and err["code"] == "OVERSIZED_MESSAGE"
            await _ws_close(w2)
            await asyncio.sleep(0.1)
        finally:
            await receiver.stop()

        stats = receiver.get_stats()
        assert stats.timeout_events >= 1
        assert stats.rejected_messages >= 1
        assert stats.active_connections == 0

    asyncio.run(_run())
