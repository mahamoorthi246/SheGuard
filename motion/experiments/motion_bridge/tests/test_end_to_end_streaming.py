"""End-to-end WebSocket-to-MotionPipeline integration tests (Task 10).

Uses deterministic synthetic IMU streams over real TCP loopback WebSocket.
Does NOT use Android/iOS, physical sensors, microphones, cameras, or alerts.
"""

import asyncio
from typing import List

from motion.config import MotionConfig
from motion.detector import MotionState
from motion.experiments.motion_bridge.synthetic_client import (
    SyntheticIMUClient,
    make_duplicate_and_reordered_batches,
    make_invalid_samples_batch,
    make_running_batch,
    make_stationary_batch,
    make_sudden_spike_batch,
    make_walking_batch,
)
from motion.experiments.motion_bridge.ws_receiver import (
    MotionWebSocketReceiver,
    WebSocketReceiverConfig,
)
from motion.imu_adapter import IMUAdapterConfig
from motion.motion_pipeline import MotionPipelineResult
from motion.schema import MotionStatus, SensorAvailability


def _receiver_cfg(reorder_tol: float = 0.0) -> WebSocketReceiverConfig:
    return WebSocketReceiverConfig(
        host="127.0.0.1",
        port=0,
        receive_timeout_sec=2.0,
        adapter_config=IMUAdapterConfig(
            timestamp_unit="ns",
            reorder_tolerance_sec=reorder_tol,
            dropout_timeout_sec=1.0,
        ),
        motion_config=MotionConfig(
            sample_rate_hz=50.0,
            window_duration_sec=2.0,
            hop_duration_sec=2.0,
            max_timestamp_gap_sec=0.1,
            min_samples_per_window=10,
            min_data_completeness=0.80,
        ),
    )


async def _wait_for_results(receiver: MotionWebSocketReceiver, count: int, timeout: float = 2.0) -> List[MotionPipelineResult]:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        results = list(receiver.get_recent_results())
        if len(results) >= count:
            return results
        await asyncio.sleep(0.02)
    return list(receiver.get_recent_results())


def test_e2e_stationary_walking_running_sudden_and_fall_like() -> None:
    async def _run() -> None:
        rx = MotionWebSocketReceiver(config=_receiver_cfg(reorder_tol=0.0))
        await rx.start()
        assert rx.bound_port is not None
        client = SyntheticIMUClient("127.0.0.1", rx.bound_port)
        try:
            assert "101 Switching Protocols" in await client.connect()

            t0 = 1_000_000_000
            batches = [
                make_stationary_batch("e2e_01", start_ns=t0, count=100),
                make_walking_batch("e2e_01", start_ns=t0 + 2_000_000_000, count=100),
                make_running_batch("e2e_01", start_ns=t0 + 4_000_000_000, count=100),
                make_sudden_spike_batch("e2e_01", peak=25.0, start_ns=t0 + 6_000_000_000, count=100),
                make_stationary_batch("e2e_01", start_ns=t0 + 8_000_000_000, count=100),
            ]
            for b in batches:
                ack = await client.send_batch(b)
                assert ack["type"] == "ack"
                assert ack["accepted_samples"] == 100
                assert ack["rejected_samples"] == 0

            results = await _wait_for_results(rx, count=5)
            assert len(results) == 5
            states = [r.detection_results[0].state for r in results]
            assert states == [
                MotionState.STATIONARY,
                MotionState.WALKING,
                MotionState.RUNNING,
                MotionState.SUDDEN_MOVEMENT,
                MotionState.FALL_LIKE,
            ]
            assert all(r.is_calibrated is False for r in results)
            assert all(r.detection_results[0].is_calibrated is False for r in results)
        finally:
            await client.close()
            await rx.stop()

    asyncio.run(_run())


def test_e2e_missing_gyro_and_invalid_samples_never_become_valid() -> None:
    async def _run() -> None:
        rx = MotionWebSocketReceiver(config=_receiver_cfg(reorder_tol=0.0))
        await rx.start()
        assert rx.bound_port is not None
        client = SyntheticIMUClient("127.0.0.1", rx.bound_port)
        try:
            assert "101 Switching Protocols" in await client.connect()

            # Valid batch without gyroscope -> gyro must stay UNKNOWN (not 0,0,0)
            ack_nog = await client.send_batch(
                make_stationary_batch("nog_01", start_ns=1_000_000_000, count=100, include_gyro=False)
            )
            assert ack_nog["type"] == "ack" and ack_nog["accepted_samples"] == 100

            results = await _wait_for_results(rx, count=1)
            assert len(results) == 1
            prep = results[0].preprocessed_windows[0]
            assert prep.gyro_status == SensorAvailability.UNKNOWN
            assert prep.gyro_availability == 0.0

            # Invalid samples batch -> 0 accepted, 3 rejected, no valid motion result produced
            ack_bad = await client.send_batch(make_invalid_samples_batch("nog_01", start_ns=4_000_000_000))
            assert ack_bad["type"] == "ack"
            assert ack_bad["accepted_samples"] == 0
            assert ack_bad["rejected_samples"] == 3

            # Non-standard NaN JSON rejected as error
            err_nan = await client.send_raw_text('{"type":"imu_batch","bad":NaN}')
            assert err_nan["type"] == "error" and err_nan["code"] == "MALFORMED_JSON"

            await asyncio.sleep(0.1)
            assert len(rx.get_recent_results()) == 1
        finally:
            await client.close()
            await rx.stop()

        stats = rx.get_stats()
        assert stats.rejected_samples == 3
        assert stats.rejected_messages == 1
        assert stats.malformed_messages == 1

    asyncio.run(_run())


def test_e2e_timestamp_gap_resets_history_and_prevents_false_fall() -> None:
    async def _run() -> None:
        rx = MotionWebSocketReceiver(config=_receiver_cfg(reorder_tol=0.0))
        await rx.start()
        assert rx.bound_port is not None
        client = SyntheticIMUClient("127.0.0.1", rx.bound_port)
        try:
            assert "101 Switching Protocols" in await client.connect()

            t0 = 1_000_000_000
            await client.send_batch(make_sudden_spike_batch("gap_01", peak=25.0, start_ns=t0, count=100))
            # Jump 15 seconds forward (> max_window_gap_sec) -> must reset history, NOT FALL_LIKE
            await client.send_batch(make_stationary_batch("gap_01", start_ns=t0 + 17_000_000_000, count=100))

            results = await _wait_for_results(rx, count=2)
            assert len(results) == 2
            assert results[0].detection_results[0].state == MotionState.SUDDEN_MOVEMENT
            assert results[1].detection_results[0].state == MotionState.STATIONARY
            assert results[1].discontinuity_detected is True
        finally:
            await client.close()
            await rx.stop()

    asyncio.run(_run())


def test_e2e_disconnect_reconnect_resets_session_state() -> None:
    async def _run() -> None:
        rx = MotionWebSocketReceiver(config=_receiver_cfg(reorder_tol=0.0))
        await rx.start()
        assert rx.bound_port is not None
        c1 = SyntheticIMUClient("127.0.0.1", rx.bound_port)
        c2 = SyntheticIMUClient("127.0.0.1", rx.bound_port)
        try:
            # Session 1 ends right after a high-accel impact candidate
            assert "101 Switching Protocols" in await c1.connect()
            await c1.send_batch(make_sudden_spike_batch("sess_1", peak=25.0, start_ns=1_000_000_000, count=100))
            await _wait_for_results(rx, count=1)
            await c1.close()
            await asyncio.sleep(0.1)

            # Session 2 reconnects and sends low motion -> stale impact must NOT carry over!
            assert "101 Switching Protocols" in await c2.connect()
            await c2.send_batch(make_stationary_batch("sess_2", start_ns=1_000_000_000, count=100))
            results = await _wait_for_results(rx, count=2)
            assert len(results) == 2
            assert results[0].detection_results[0].state == MotionState.SUDDEN_MOVEMENT
            assert results[1].detection_results[0].state == MotionState.STATIONARY
        finally:
            await c2.close()
            await asyncio.sleep(0.1)
            await rx.stop()

        stats = rx.get_stats()
        assert stats.total_connections == 2
        assert stats.disconnected_sessions == 2
        assert stats.active_connections == 0

    asyncio.run(_run())


def test_e2e_delayed_and_duplicate_batches_handled_safely() -> None:
    async def _run() -> None:
        rx = MotionWebSocketReceiver(config=_receiver_cfg(reorder_tol=0.25))
        await rx.start()
        assert rx.bound_port is not None
        client = SyntheticIMUClient("127.0.0.1", rx.bound_port)
        try:
            assert "101 Switching Protocols" in await client.connect()
            b1, b2 = make_duplicate_and_reordered_batches("dup_01", start_ns=1_000_000_000)
            assert (await client.send_batch(b1))["type"] == "ack"
            assert (await client.send_batch(b2))["type"] == "ack"
            await client.close()
            await asyncio.sleep(0.2)
        finally:
            await rx.stop()

        adapter_stats = rx.adapter.get_stats()
        assert adapter_stats.duplicate_samples == 1
        assert adapter_stats.emitted_samples > 0
        assert adapter_stats.buffered_samples == 0  # flushed cleanly on disconnect

    asyncio.run(_run())
