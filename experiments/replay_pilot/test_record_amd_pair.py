"""Offline unit tests for experiments/replay_pilot/record_amd_pair.py.

Uses a mocked sounddevice module and pytest tmp_path — never touches the
physical microphone, plays audio, or modifies real datasets/metadata.
"""

import csv
import os
import pathlib
from typing import Any, Dict, List

import numpy as np
import pytest
import soundfile as sf

from experiments.replay_pilot import record_amd_pair as rap


class FakeSoundDevice:
    def __init__(
        self,
        device_name: str = "Microphone Array (AMD Audio Device)",
        hostapi_name: str = "Windows WASAPI",
        max_input_channels: int = 2,
        amplitude: float = 0.1,
    ) -> None:
        self.device_name = device_name
        self.hostapi_name = hostapi_name
        self.max_input_channels = max_input_channels
        self.amplitude = amplitude
        self.rec_calls: List[Dict[str, Any]] = []

    def query_devices(self, index: int) -> Dict[str, Any]:
        if index != 9:
            raise ValueError(f"Unexpected device index {index}")
        return {
            "name": self.device_name,
            "hostapi": 2,
            "max_input_channels": self.max_input_channels,
            "default_samplerate": 48000.0,
        }

    def query_hostapis(self, index: int) -> Dict[str, Any]:
        return {"name": self.hostapi_name}

    def check_input_settings(
        self, device: int, channels: int, dtype: str, samplerate: int
    ) -> None:
        if channels > self.max_input_channels:
            raise ValueError("Too many channels")
        if dtype != "float32":
            raise ValueError("Expected float32")
        if samplerate != 48000:
            raise ValueError("Expected 48000")

    def rec(
        self,
        frames: int,
        samplerate: int,
        channels: int,
        dtype: str,
        device: int,
        blocking: bool,
    ) -> np.ndarray:
        self.rec_calls.append(
            {
                "frames": frames,
                "samplerate": samplerate,
                "channels": channels,
                "dtype": dtype,
                "device": device,
                "blocking": blocking,
            }
        )
        t = np.arange(frames, dtype=np.float32) / float(samplerate)
        sig = (self.amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        return sig.reshape(frames, channels)


def _seed_manifest(manifest_path: pathlib.Path, rows: List[Dict[str, str]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rap.MANIFEST_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _make_existing_pair_row(pair_id: str, status: str, enh_live: str, enh_pb: str) -> Dict[str, str]:
    return {
        "pair_id": pair_id,
        "live_file": f"datasets/amd_wasapi/live/amd_live_{pair_id[-3:]}.wav",
        "playback_file": f"datasets/amd_wasapi/playback/amd_pb_{pair_id[-3:]}.wav",
        "pair_status": status,
        "microphone_device": "UNKNOWN",
        "host_api": "UNKNOWN",
        "sample_rate": "48000",
        "channels": "1",
        "subtype": "PCM_16",
        "audio_enhancements_live": enh_live,
        "audio_enhancements_playback": enh_pb,
        "speaker_device": "UNKNOWN",
        "speaker_volume": "UNKNOWN",
        "microphone_distance": "UNKNOWN",
        "room_conditions": "UNKNOWN",
        "recording_date": "2026-12-27",
        "notes": "seed_row",
    }


def test_dry_run_creates_no_files_and_does_not_record(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    sd = FakeSoundDevice()

    result = rap.record_one_clip(
        pair_num=6,
        role="live",
        enhancements="OFF",
        dataset_root=ds_root,
        manifest_path=manifest,
        dry_run=True,
        sd_module=sd,
        input_fn=lambda _: "NO",
        sleep_fn=lambda _: None,
    )

    assert result["status"] == "DRY_RUN"
    assert sd.rec_calls == []
    assert not manifest.exists()
    assert not (ds_root / "live" / "amd_live_006.wav").exists()


def test_refuses_capture_without_exact_record_confirmation(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    sd = FakeSoundDevice()

    with pytest.raises(rap.RecordingError, match="cancelled"):
        rap.record_one_clip(
            pair_num=6,
            role="live",
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=sd,
            input_fn=lambda _: "yes",
            sleep_fn=lambda _: None,
        )

    assert sd.rec_calls == []
    assert not (ds_root / "live" / "amd_live_006.wav").exists()


def test_refuses_wrong_host_api(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    sd = FakeSoundDevice(hostapi_name="MME")

    with pytest.raises(rap.RecordingError, match="Windows WASAPI"):
        rap.record_one_clip(
            pair_num=6,
            role="live",
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=sd,
            input_fn=lambda _: "RECORD",
            sleep_fn=lambda _: None,
        )
    assert sd.rec_calls == []


def test_refuses_to_overwrite_existing_wav(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    existing_wav = ds_root / "live" / "amd_live_006.wav"
    existing_wav.parent.mkdir(parents=True, exist_ok=True)
    existing_wav.write_bytes(b"KEEP_ME")
    sd = FakeSoundDevice()

    with pytest.raises(rap.RecordingError, match="Refusing to overwrite"):
        rap.record_one_clip(
            pair_num=6,
            role="live",
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=sd,
            input_fn=lambda _: "RECORD",
            sleep_fn=lambda _: None,
        )

    assert existing_wav.read_bytes() == b"KEEP_ME"
    assert sd.rec_calls == []


def test_preserves_existing_rows_and_refuses_populated_slot(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    seed = [
        _make_existing_pair_row("amd_pair_001", "METADATA_INCOMPLETE", "UNKNOWN", "UNKNOWN"),
        _make_existing_pair_row("amd_pair_003", "POTENTIALLY_CONFOUNDED", "DEFAULT_EFFECTS", "UNKNOWN"),
    ]
    _seed_manifest(manifest, seed)
    sd = FakeSoundDevice()

    with pytest.raises(rap.RecordingError, match="already-populated slot"):
        rap.record_one_clip(
            pair_num=1,
            role="live",
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=sd,
            input_fn=lambda _: "RECORD",
            sleep_fn=lambda _: None,
        )

    # Record a brand-new pair 006 and verify seed rows remain intact.
    res = rap.record_one_clip(
        pair_num=6,
        role="live",
        enhancements="OFF",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        sd_module=sd,
        input_fn=lambda _: "RECORD",
        sleep_fn=lambda _: None,
    )
    assert res["pair_status"] == "INCOMPLETE_PAIR"

    rows = rap.load_manifest(manifest)
    assert len(rows) == 3
    assert rows[0] == seed[0]
    assert rows[1] == seed[1]
    assert rows[2]["pair_id"] == "amd_pair_006"
    assert rows[2]["audio_enhancements_live"] == "OFF"
    assert rows[2]["audio_enhancements_playback"] == "UNKNOWN"
    assert rows[2]["speaker_device"] == "UNKNOWN"
    assert rows[2]["speaker_volume"] == "UNKNOWN"
    assert rows[2]["microphone_distance"] == "UNKNOWN"
    assert rows[2]["room_conditions"] == "UNKNOWN"


def test_pair_status_complete_requires_all_metadata_and_matching_enhancements(
    tmp_path: pathlib.Path,
) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    sd = FakeSoundDevice()

    # Step 1: LIVE with OFF and no room/speaker metadata -> INCOMPLETE_PAIR
    r1 = rap.record_one_clip(
        pair_num=7,
        role="live",
        enhancements="OFF",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        sd_module=sd,
        input_fn=lambda _: "RECORD",
        sleep_fn=lambda _: None,
    )
    assert r1["pair_status"] == "INCOMPLETE_PAIR"

    # Step 2: PLAYBACK with OFF, but missing room/distance/volume -> METADATA_INCOMPLETE (NOT COMPLETE!)
    r2 = rap.record_one_clip(
        pair_num=7,
        role="playback",
        enhancements="OFF",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        sd_module=sd,
        input_fn=lambda _: "RECORD",
        sleep_fn=lambda _: None,
    )
    assert r2["pair_status"] == "METADATA_INCOMPLETE"

    # Verify saved WAV header matches 48 kHz mono PCM_16
    wav_path = ds_root / "playback" / "amd_pb_007.wav"
    info = sf.info(str(wav_path))
    assert info.samplerate == 48000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert info.frames == 4800


def test_pair_status_complete_when_all_conditions_met(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    sd = FakeSoundDevice()

    rap.record_one_clip(
        pair_num=8,
        role="live",
        enhancements="OFF",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        speaker_device="laptop_speaker",
        speaker_volume="50%",
        microphone_distance="30cm",
        room_conditions="quiet_room",
        sd_module=sd,
        input_fn=lambda _: "RECORD",
        sleep_fn=lambda _: None,
    )
    r2 = rap.record_one_clip(
        pair_num=8,
        role="playback",
        enhancements="OFF",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        speaker_device="laptop_speaker",
        speaker_volume="50%",
        microphone_distance="30cm",
        room_conditions="quiet_room",
        sd_module=sd,
        input_fn=lambda _: "RECORD",
        sleep_fn=lambda _: None,
    )
    assert r2["pair_status"] == "COMPLETE"


def test_enhancement_mismatch_marks_potentially_confounded(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    sd = FakeSoundDevice()

    rap.record_one_clip(
        pair_num=9,
        role="live",
        enhancements="DEFAULT_EFFECTS",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        speaker_device="laptop_speaker",
        speaker_volume="50%",
        microphone_distance="30cm",
        room_conditions="quiet_room",
        sd_module=sd,
        input_fn=lambda _: "RECORD",
        sleep_fn=lambda _: None,
    )
    r2 = rap.record_one_clip(
        pair_num=9,
        role="playback",
        enhancements="OFF",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        speaker_device="laptop_speaker",
        speaker_volume="50%",
        microphone_distance="30cm",
        room_conditions="quiet_room",
        sd_module=sd,
        input_fn=lambda _: "RECORD",
        sleep_fn=lambda _: None,
    )
    assert r2["pair_status"] == "POTENTIALLY_CONFOUNDED"
    assert r2["row"]["audio_enhancements_live"] == "DEFAULT_EFFECTS"
    assert r2["row"]["audio_enhancements_playback"] == "OFF"


def test_capture_failure_leaves_no_files_and_preserves_manifest(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    seed = [_make_existing_pair_row("amd_pair_001", "METADATA_INCOMPLETE", "UNKNOWN", "UNKNOWN")]
    _seed_manifest(manifest, seed)
    orig_bytes = manifest.read_bytes()

    class FailingSoundDevice(FakeSoundDevice):
        def rec(self, *args: Any, **kwargs: Any) -> np.ndarray:
            raise RuntimeError("mocked microphone disconnect")

    with pytest.raises(RuntimeError, match="mocked microphone disconnect"):
        rap.record_one_clip(
            pair_num=10,
            role="live",
            enhancements="OFF",
            duration_sec=0.1,
            countdown_sec=0,
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=FailingSoundDevice(),
            input_fn=lambda _: "RECORD",
            sleep_fn=lambda _: None,
        )

    assert not (ds_root / "live" / "amd_live_010.wav").exists()
    assert manifest.read_bytes() == orig_bytes


def test_non_finite_audio_rejected_without_saving(tmp_path: pathlib.Path) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"

    class NaNSoundDevice(FakeSoundDevice):
        def rec(self, frames: int, samplerate: int, channels: int, **kwargs: Any) -> np.ndarray:
            arr = np.zeros((frames, channels), dtype=np.float32)
            arr[10, 0] = np.nan
            return arr

    with pytest.raises(rap.RecordingError, match="NaN or Inf"):
        rap.record_one_clip(
            pair_num=11,
            role="live",
            enhancements="OFF",
            duration_sec=0.1,
            countdown_sec=0,
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=NaNSoundDevice(),
            input_fn=lambda _: "RECORD",
            sleep_fn=lambda _: None,
        )

    assert not (ds_root / "live" / "amd_live_011.wav").exists()
    assert not manifest.exists()


def test_wav_write_failure_cleans_up_partial_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    out_wav = ds_root / "live" / "amd_live_012.wav"

    def broken_write(fh: Any, *args: Any, **kwargs: Any) -> None:
        fh.write(b"PARTIAL")
        raise IOError("mocked disk full")

    monkeypatch.setattr(rap.sf, "write", broken_write)

    with pytest.raises(IOError, match="mocked disk full"):
        rap.record_one_clip(
            pair_num=12,
            role="live",
            enhancements="OFF",
            duration_sec=0.1,
            countdown_sec=0,
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=FakeSoundDevice(),
            input_fn=lambda _: "RECORD",
            sleep_fn=lambda _: None,
        )

    assert not out_wav.exists()
    assert not manifest.exists()


def test_post_write_validation_failure_removes_only_new_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    seed = [_make_existing_pair_row("amd_pair_001", "METADATA_INCOMPLETE", "UNKNOWN", "UNKNOWN")]
    _seed_manifest(manifest, seed)
    orig_bytes = manifest.read_bytes()
    out_wav = ds_root / "live" / "amd_live_013.wav"

    monkeypatch.setattr(rap, "validate_wav_format", lambda *args, **kwargs: False)

    with pytest.raises(rap.RecordingError, match="failed header validation"):
        rap.record_one_clip(
            pair_num=13,
            role="live",
            enhancements="OFF",
            duration_sec=0.1,
            countdown_sec=0,
            dataset_root=ds_root,
            manifest_path=manifest,
            sd_module=FakeSoundDevice(),
            input_fn=lambda _: "RECORD",
            sleep_fn=lambda _: None,
        )

    assert not out_wav.exists()
    assert manifest.read_bytes() == orig_bytes


def test_manifest_replace_failure_preserves_original_and_cleans_tmp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "metadata.csv"
    seed = [_make_existing_pair_row("amd_pair_001", "METADATA_INCOMPLETE", "UNKNOWN", "UNKNOWN")]
    _seed_manifest(manifest, seed)
    orig_bytes = manifest.read_bytes()

    def broken_replace(src: str, dst: str) -> None:
        raise OSError("mocked replace failure")

    monkeypatch.setattr(os, "replace", broken_replace)

    with pytest.raises(OSError, match="mocked replace failure"):
        rap.write_manifest_atomic(manifest, seed)

    assert manifest.read_bytes() == orig_bytes
    leftover_tmps = list(tmp_path.glob(".metadata_tmp_*.csv"))
    assert leftover_tmps == []


def test_concurrent_exclusive_wav_collision_preserves_existing(
    tmp_path: pathlib.Path,
) -> None:
    out_wav = tmp_path / "live" / "amd_live_014.wav"
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    out_wav.write_bytes(b"CONCURRENT_WINNER")
    audio = np.zeros((4800, 1), dtype=np.float32)

    with pytest.raises(rap.RecordingError, match="Refusing to overwrite"):
        rap.save_pcm16_wav_exclusive(out_wav, audio, samplerate=48000, channels=1)

    assert out_wav.read_bytes() == b"CONCURRENT_WINNER"


def test_corrupted_manifest_header_rejected(tmp_path: pathlib.Path) -> None:
    manifest = tmp_path / "metadata.csv"
    manifest.write_text("bad_col1,bad_col2\nfoo,bar\n", encoding="utf-8")

    with pytest.raises(rap.RecordingError, match="Manifest header mismatch"):
        rap.load_manifest(manifest)


def test_manifest_uses_lf_line_endings_and_rereads_under_lock(
    tmp_path: pathlib.Path,
) -> None:
    ds_root = tmp_path / "amd_wasapi"
    manifest = ds_root / "metadata.csv"
    seed = [_make_existing_pair_row("amd_pair_001", "METADATA_INCOMPLETE", "UNKNOWN", "UNKNOWN")]
    # Write seed with explicit LF endings (matching datasets/amd_wasapi/metadata.csv)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rap.MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerow(seed[0])
    seed_bytes = manifest.read_bytes()
    assert b"\r\n" not in seed_bytes

    concurrent_row = _make_existing_pair_row("amd_pair_005", "METADATA_INCOMPLETE", "OFF", "UNKNOWN")

    # Inject a concurrent row during user confirmation, simulating another process finishing first.
    def confirm_and_inject_concurrent_row(_: str) -> str:
        with open(manifest, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=rap.MANIFEST_COLUMNS, lineterminator="\n")
            w.writerow(concurrent_row)
        return "RECORD"

    rap.record_one_clip(
        pair_num=15,
        role="live",
        enhancements="OFF",
        duration_sec=0.1,
        countdown_sec=0,
        dataset_root=ds_root,
        manifest_path=manifest,
        sd_module=FakeSoundDevice(),
        input_fn=confirm_and_inject_concurrent_row,
        sleep_fn=lambda _: None,
    )

    final_bytes = manifest.read_bytes()
    assert b"\r\n" not in final_bytes
    assert final_bytes.startswith(seed_bytes)

    rows = rap.load_manifest(manifest)
    assert [r["pair_id"] for r in rows] == ["amd_pair_001", "amd_pair_005", "amd_pair_015"]
    assert not manifest.with_suffix(manifest.suffix + ".lock").exists()
