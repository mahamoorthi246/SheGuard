"""Local Wi-Fi / loopback WebSocket receiver for smartphone IMU streams.

Uses pure Python standard library ``asyncio`` + RFC 6455 framing (zero external
WebSocket dependencies required). Connects untrusted smartphone JSON batches
through ``protocol.parse_imu_batch_message()`` -> existing Task 8 ``IMUAdapter``
-> existing ``MotionPipeline.process_samples()``.

Safety & security guarantees:
- Binds only to the explicitly configured local interface (default ``127.0.0.1:8765``).
- Single active sensor session; additional concurrent clients are cleanly rejected.
- Enforces bounded message size, bounded batch size, bounded async queue, and
  bounded retained diagnostic results.
- Never substitutes PC arrival time for sensor timestamps.
- Resets adapter and temporal pipeline history on every new session/reconnect.
- No SMS, SOS, alerts, public internet exposure, or raw PII logging.
"""

import asyncio
import base64
from collections import deque
from dataclasses import dataclass
import hashlib
import logging
import struct
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from motion.config import MotionConfig
from motion.experiments.motion_bridge.protocol import (
    DEFAULT_MAX_BATCH_SAMPLES,
    DEFAULT_MAX_MESSAGE_BYTES,
    ParsedIMUBatch,
    ProtocolError,
    format_ack_response,
    format_error_response,
    parse_imu_batch_message,
)
from motion.imu_adapter import IMUAdapter, IMUAdapterConfig
from motion.motion_pipeline import MotionPipeline, MotionPipelineResult


logger = logging.getLogger(__name__)

_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_OP_CONT = 0x0
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA


@dataclass(frozen=True)
class WebSocketReceiverConfig:
    """Configuration for ``MotionWebSocketReceiver``."""

    host: str = "127.0.0.1"
    port: int = 8765
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES
    max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES
    max_queue_size: int = 32
    max_retained_results: int = 64
    receive_timeout_sec: float = 5.0
    adapter_config: IMUAdapterConfig = IMUAdapterConfig(
        timestamp_unit="ns",
        reorder_tolerance_sec=0.20,
        dropout_timeout_sec=1.0,
    )
    motion_config: MotionConfig = MotionConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a non-empty string.")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not (0 <= self.port <= 65535):
            raise ValueError(f"port must be an integer in [0, 65535], got {self.port!r}.")
        if self.max_message_bytes <= 0:
            raise ValueError("max_message_bytes must be > 0.")
        if self.max_batch_samples <= 0:
            raise ValueError("max_batch_samples must be > 0.")
        if self.max_queue_size <= 0:
            raise ValueError("max_queue_size must be > 0.")
        if self.max_retained_results <= 0:
            raise ValueError("max_retained_results must be > 0.")
        if self.receive_timeout_sec <= 0.0:
            raise ValueError("receive_timeout_sec must be > 0.")


@dataclass(frozen=True)
class ReceiverStats:
    """Read-only diagnostic counter snapshot."""

    total_connections: int
    active_connections: int
    received_messages: int
    received_samples: int
    accepted_samples: int
    rejected_messages: int
    rejected_samples: int
    dropped_batches: int
    processed_batches: int
    disconnected_sessions: int
    timeout_events: int
    malformed_messages: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "total_connections": self.total_connections,
            "active_connections": self.active_connections,
            "received_messages": self.received_messages,
            "received_samples": self.received_samples,
            "accepted_samples": self.accepted_samples,
            "rejected_messages": self.rejected_messages,
            "rejected_samples": self.rejected_samples,
            "dropped_batches": self.dropped_batches,
            "processed_batches": self.processed_batches,
            "disconnected_sessions": self.disconnected_sessions,
            "timeout_events": self.timeout_events,
            "malformed_messages": self.malformed_messages,
        }


def _compute_ws_accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key.strip() + _WS_MAGIC_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _encode_ws_frame(payload: bytes, opcode: int = _OP_TEXT) -> bytes:
    """Encode an unmasked server->client RFC 6455 frame."""
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


async def _read_ws_frame(
    reader: asyncio.StreamReader,
    max_message_bytes: int,
    timeout_sec: float,
) -> Tuple[int, bytes, bool]:
    """Read one RFC 6455 frame. Returns ``(opcode, payload, fin)``."""
    head = await asyncio.wait_for(reader.readexactly(2), timeout=timeout_sec)
    b0, b1 = head[0], head[1]
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F

    if length == 126:
        ext = await asyncio.wait_for(reader.readexactly(2), timeout=timeout_sec)
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = await asyncio.wait_for(reader.readexactly(8), timeout=timeout_sec)
        length = struct.unpack("!Q", ext)[0]

    if length > max_message_bytes:
        raise ProtocolError(
            "OVERSIZED_MESSAGE",
            f"Frame size ({length} bytes) exceeds max_message_bytes ({max_message_bytes}).",
        )

    mask_key = b""
    if masked:
        mask_key = await asyncio.wait_for(reader.readexactly(4), timeout=timeout_sec)

    payload = await asyncio.wait_for(reader.readexactly(length), timeout=timeout_sec) if length > 0 else b""
    if masked:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

    return opcode, payload, fin


class MotionWebSocketReceiver:
    """Async local WebSocket server feeding ``IMUAdapter`` -> ``MotionPipeline``."""

    def __init__(
        self,
        config: WebSocketReceiverConfig = WebSocketReceiverConfig(),
        pipeline: Optional[MotionPipeline] = None,
        on_result: Optional[Callable[[MotionPipelineResult], None]] = None,
    ) -> None:
        self.config = config
        self.pipeline = pipeline if pipeline is not None else MotionPipeline(config=config.motion_config)
        self.adapter = IMUAdapter(config=config.adapter_config)
        self._on_result = on_result

        self._server: Optional[asyncio.base_events.Server] = None
        self._consumer_task: Optional[asyncio.Task] = None
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=config.max_queue_size)
        self._results: Deque[MotionPipelineResult] = deque(maxlen=config.max_retained_results)
        self._active_session_id: Optional[str] = None
        self._active_client_present: bool = False
        self._stopping: bool = False
        self._bound_port: Optional[int] = None

        # Diagnostic counters
        self._total_connections = 0
        self._active_connections = 0
        self._received_messages = 0
        self._received_samples = 0
        self._accepted_samples = 0
        self._rejected_messages = 0
        self._rejected_samples = 0
        self._dropped_batches = 0
        self._processed_batches = 0
        self._disconnected_sessions = 0
        self._timeout_events = 0
        self._malformed_messages = 0

    @property
    def bound_port(self) -> Optional[int]:
        return self._bound_port

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server.is_serving()

    def get_stats(self) -> ReceiverStats:
        return ReceiverStats(
            total_connections=self._total_connections,
            active_connections=self._active_connections,
            received_messages=self._received_messages,
            received_samples=self._received_samples,
            accepted_samples=self._accepted_samples,
            rejected_messages=self._rejected_messages,
            rejected_samples=self._rejected_samples,
            dropped_batches=self._dropped_batches,
            processed_batches=self._processed_batches,
            disconnected_sessions=self._disconnected_sessions,
            timeout_events=self._timeout_events,
            malformed_messages=self._malformed_messages,
        )

    def get_recent_results(self) -> Tuple[MotionPipelineResult, ...]:
        """Return an immutable snapshot of recent ``MotionPipelineResult`` objects."""
        return tuple(self._results)

    def reset_session(self, new_session_id: Optional[str] = None) -> None:
        """Reset adapter and MotionPipeline temporal state for a clean new session."""
        self.adapter.reset()
        self.pipeline.reset()
        self._active_session_id = new_session_id

    async def start(self) -> None:
        if self._server is not None:
            return
        self._stopping = False
        self._queue = asyncio.Queue(maxsize=self.config.max_queue_size)
        self._consumer_task = asyncio.create_task(self._consume_loop())
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.config.host,
            port=self.config.port,
        )
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        logger.info(
            "MotionWebSocketReceiver listening on ws://%s:%s",
            self.config.host,
            self._bound_port,
        )

    async def stop(self) -> None:
        self._stopping = True
        server = self._server
        self._server = None
        if server is not None:
            server.close()
            try:
                await server.wait_closed()
            except Exception:
                pass

        consumer = self._consumer_task
        self._consumer_task = None
        if consumer is not None:
            # Drain sentinel
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                consumer.cancel()
            try:
                await asyncio.wait_for(consumer, timeout=2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                consumer.cancel()

    async def _send_text(self, writer: asyncio.StreamWriter, text: str) -> None:
        writer.write(_encode_ws_frame(text.encode("utf-8"), opcode=_OP_TEXT))
        await writer.drain()

    async def _send_close(self, writer: asyncio.StreamWriter, code: int = 1000) -> None:
        try:
            writer.write(_encode_ws_frame(struct.pack("!H", code), opcode=_OP_CLOSE))
            await writer.drain()
        except Exception:
            pass

    async def _perform_handshake(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> bool:
        try:
            header_bytes = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"),
                timeout=self.config.receive_timeout_sec,
            )
        except Exception:
            return False

        lines = header_bytes.decode("latin-1", errors="replace").split("\r\n")
        if not lines or "GET " not in lines[0]:
            return False

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        ws_key = headers.get("sec-websocket-key")
        if not ws_key or headers.get("upgrade", "").lower() != "websocket":
            return False

        if self._active_client_present:
            writer.write(
                b"HTTP/1.1 409 Conflict\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
            )
            await writer.drain()
            return False

        accept = _compute_ws_accept_key(ws_key)
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(response.encode("ascii"))
        await writer.drain()
        return True

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        ok = await self._perform_handshake(reader, writer)
        if not ok:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return

        self._active_client_present = True
        self._total_connections += 1
        self._active_connections += 1
        conn_session_id: Optional[str] = None
        # Fresh session state on every new client connection
        self.reset_session(None)

        try:
            while not self._stopping:
                try:
                    opcode, payload, fin = await _read_ws_frame(
                        reader,
                        max_message_bytes=self.config.max_message_bytes,
                        timeout_sec=self.config.receive_timeout_sec,
                    )
                except asyncio.TimeoutError:
                    self._timeout_events += 1
                    break
                except (asyncio.IncompleteReadError, ConnectionError):
                    break
                except ProtocolError as exc:
                    self._rejected_messages += 1
                    self._malformed_messages += 1
                    await self._send_text(
                        writer,
                        format_error_response(code=exc.code, message=exc.message, session_id=conn_session_id),
                    )
                    if exc.code == "OVERSIZED_MESSAGE":
                        await self._send_close(writer, 1009)
                        break
                    continue

                if opcode == _OP_CLOSE:
                    await self._send_close(writer, 1000)
                    break
                if opcode == _OP_PING:
                    writer.write(_encode_ws_frame(payload, opcode=_OP_PONG))
                    await writer.drain()
                    continue
                if opcode != _OP_TEXT or not fin:
                    self._rejected_messages += 1
                    self._malformed_messages += 1
                    await self._send_text(
                        writer,
                        format_error_response(
                            code="UNSUPPORTED_FRAME",
                            message="Only unfragmented UTF-8 JSON text frames are supported.",
                            session_id=conn_session_id,
                        ),
                    )
                    continue

                self._received_messages += 1
                try:
                    batch = parse_imu_batch_message(
                        payload,
                        max_message_bytes=self.config.max_message_bytes,
                        max_batch_samples=self.config.max_batch_samples,
                    )
                except ProtocolError as exc:
                    self._rejected_messages += 1
                    if exc.code in ("MALFORMED_JSON", "OVERSIZED_MESSAGE"):
                        self._malformed_messages += 1
                    await self._send_text(
                        writer,
                        format_error_response(code=exc.code, message=exc.message, session_id=exc.session_id),
                    )
                    continue

                if conn_session_id is None:
                    conn_session_id = batch.session_id
                    self._active_session_id = batch.session_id
                elif batch.session_id != conn_session_id:
                    # Explicit session change resets adapter & temporal history
                    conn_session_id = batch.session_id
                    self.reset_session(batch.session_id)

                self._received_samples += len(batch.samples) + len(batch.rejected_sample_errors)
                self._rejected_samples += len(batch.rejected_sample_errors)

                try:
                    self._queue.put_nowait(batch)
                except asyncio.QueueFull:
                    self._dropped_batches += 1
                    self._rejected_messages += 1
                    await self._send_text(
                        writer,
                        format_error_response(
                            code="BACKPRESSURE",
                            message="Receiver queue is full; batch dropped.",
                            session_id=batch.session_id,
                        ),
                    )
                    continue

                await self._send_text(
                    writer,
                    format_ack_response(
                        session_id=batch.session_id,
                        accepted_samples=len(batch.samples),
                        rejected_samples=len(batch.rejected_sample_errors),
                        processed_windows=0,
                    ),
                )
        finally:
            self._active_connections = max(0, self._active_connections - 1)
            self._active_client_present = False
            self._disconnected_sessions += 1
            # Flush remaining buffered adapter samples on disconnect
            try:
                tail = self.adapter.flush()
                if tail:
                    res = self.pipeline.process_samples(tail, reset_temporal=False)
                    self._results.append(res)
                    if self._on_result is not None:
                        self._on_result(res)
            except Exception:
                pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _consume_loop(self) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            batch: ParsedIMUBatch = item
            emitted_all: List[Any] = []
            for sample_dict in batch.samples:
                emitted = self.adapter.ingest(sample_dict)
                if emitted:
                    emitted_all.extend(emitted)
                    self._accepted_samples += len(emitted)
            if emitted_all:
                res = self.pipeline.process_samples(emitted_all, reset_temporal=False)
                self._results.append(res)
                self._processed_batches += 1
                if self._on_result is not None:
                    try:
                        self._on_result(res)
                    except Exception:
                        pass
            elif not batch.samples:
                # Empty valid batch still counted cleanly
                self._processed_batches += 1
