"""Comprehensive synthetic unit tests for motion_bridge.protocol."""

import json
import pytest

from motion.experiments.motion_bridge.protocol import (
    ProtocolError,
    format_ack_response,
    format_error_response,
    parse_imu_batch_message,
)


def _valid_payload(**overrides):
    base = {
        "type": "imu_batch",
        "session_id": "session_001",
        "timestamp_unit": "ns",
        "accel_unit": "m/s2",
        "gyro_unit": "rad/s",
        "samples": [
            {
                "timestamp": 1_000_000_000,
                "accel_xyz": [0.2, 0.1, 9.7],
                "gyro_xyz": [0.01, 0.02, 0.03],
            }
        ],
    }
    base.update(overrides)
    return base


def test_valid_json_batch_and_alias_normalization() -> None:
    parsed = parse_imu_batch_message(json.dumps(_valid_payload()))
    assert parsed.session_id == "session_001"
    assert parsed.accel_unit == "m/s^2"
    assert parsed.gyro_unit == "rad/s"
    assert len(parsed.samples) == 1
    assert parsed.samples[0]["accel_xyz"] == (0.2, 0.1, 9.7)
    assert parsed.samples[0]["gyro_xyz"] == (0.01, 0.02, 0.03)
    assert parsed.rejected_sample_errors == ()


def test_missing_required_fields() -> None:
    for key in ("session_id", "timestamp_unit", "accel_unit", "samples"):
        p = _valid_payload()
        del p[key]
        with pytest.raises(ProtocolError) as exc:
            parse_imu_batch_message(json.dumps(p))
        assert exc.value.code == "MISSING_REQUIRED_FIELD"


@pytest.mark.parametrize("bad_id", ["", "bad id", "../etc/passwd", "a" * 65, 123])
def test_invalid_session_id(bad_id) -> None:
    with pytest.raises(ProtocolError) as exc:
        parse_imu_batch_message(json.dumps(_valid_payload(session_id=bad_id)))
    assert exc.value.code == "INVALID_SESSION_ID"


def test_invalid_timestamp_and_sensor_values_rejected_per_sample() -> None:
    payload = _valid_payload(
        samples=[
            {"timestamp": -1, "accel_xyz": [0.0, 0.0, 9.8]},
            {"timestamp": 100, "accel_xyz": [0.0, 0.0]},
            {"timestamp": 200, "accel_xyz": [0.0, 0.0, 9.8]},
        ]
    )
    parsed = parse_imu_batch_message(json.dumps(payload))
    assert len(parsed.samples) == 1
    assert len(parsed.rejected_sample_errors) == 2


def test_invalid_sensor_units_rejected() -> None:
    with pytest.raises(ProtocolError) as exc:
        parse_imu_batch_message(json.dumps(_valid_payload(accel_unit="mph/s")))
    assert exc.value.code == "INVALID_UNIT"

    with pytest.raises(ProtocolError) as exc2:
        parse_imu_batch_message(json.dumps(_valid_payload(gyro_unit="rpm")))
    assert exc2.value.code == "INVALID_UNIT"

    with pytest.raises(ProtocolError) as exc3:
        parse_imu_batch_message(json.dumps(_valid_payload(timestamp_unit="days")))
    assert exc3.value.code == "INVALID_UNIT"


def test_missing_optional_channels_remain_none() -> None:
    payload = {
        "type": "imu_batch",
        "session_id": "sess_min",
        "timestamp_unit": "s",
        "accel_unit": "g",
        "samples": [{"timestamp": 0.0, "accel_xyz": [0.0, 0.0, 1.0]}],
    }
    parsed = parse_imu_batch_message(json.dumps(payload))
    assert len(parsed.samples) == 1
    s = parsed.samples[0]
    assert s["gyro_xyz"] is None
    assert s["linear_accel_xyz"] is None
    assert s["orientation_rpy"] is None


def test_empty_batch_accepted_safely() -> None:
    parsed = parse_imu_batch_message(json.dumps(_valid_payload(samples=[])))
    assert parsed.samples == ()
    assert parsed.rejected_sample_errors == ()


def test_malformed_json_and_non_standard_nan_rejected() -> None:
    with pytest.raises(ProtocolError) as exc:
        parse_imu_batch_message("{not valid json")
    assert exc.value.code == "MALFORMED_JSON"

    with pytest.raises(ProtocolError) as exc2:
        parse_imu_batch_message('{"type":"imu_batch","val":NaN}')
    assert exc2.value.code == "MALFORMED_JSON"


def test_unsupported_message_type_and_oversized_message() -> None:
    with pytest.raises(ProtocolError) as exc:
        parse_imu_batch_message(json.dumps(_valid_payload(type="unknown_cmd")))
    assert exc.value.code == "UNSUPPORTED_MESSAGE_TYPE"

    with pytest.raises(ProtocolError) as exc2:
        parse_imu_batch_message(json.dumps(_valid_payload()), max_message_bytes=32)
    assert exc2.value.code == "OVERSIZED_MESSAGE"


def test_ack_and_error_response_formats() -> None:
    ack = json.loads(
        format_ack_response(
            session_id="s1",
            accepted_samples=10,
            rejected_samples=1,
            processed_windows=2,
        )
    )
    assert ack["type"] == "ack"
    assert ack["accepted_samples"] == 10

    err = json.loads(format_error_response(code="BAD", message="oops", session_id="s1"))
    assert err["type"] == "error"
    assert err["code"] == "BAD"
