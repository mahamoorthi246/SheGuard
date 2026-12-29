"""Reusable manual pair-recording utility for AMD WASAPI replay experiments.

Captures 10-second 48 kHz mono float32 audio from Windows WASAPI device 9,
saves PCM_16 WAV without overwriting existing files, and safely updates
`datasets/amd_wasapi/metadata.csv` using the verified 17-column per-pair schema.

Never records or plays audio on import or during `--dry-run`.
Requires explicit user confirmation (`RECORD`) before opening the input stream.
"""

import argparse
import contextlib
import csv
import datetime
import math
import os
import pathlib
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf

DEFAULT_DEVICE_INDEX = 9
DEFAULT_HOST_API = "Windows WASAPI"
DEFAULT_SAMPLERATE = 48000
DEFAULT_CHANNELS = 1
DEFAULT_DTYPE = "float32"
DEFAULT_SUBTYPE = "PCM_16"
DEFAULT_DURATION_SEC = 10.0
DEFAULT_DATASET_ROOT = pathlib.Path("datasets/amd_wasapi")
DEFAULT_MANIFEST_PATH = DEFAULT_DATASET_ROOT / "metadata.csv"

MANIFEST_COLUMNS: Tuple[str, ...] = (
    "pair_id",
    "live_file",
    "playback_file",
    "pair_status",
    "microphone_device",
    "host_api",
    "sample_rate",
    "channels",
    "subtype",
    "audio_enhancements_live",
    "audio_enhancements_playback",
    "speaker_device",
    "speaker_volume",
    "microphone_distance",
    "room_conditions",
    "recording_date",
    "notes",
)

KNOWN_ENHANCEMENT_STATES = ("OFF", "DEFAULT_EFFECTS")
VALID_ENHANCEMENT_STATES = ("OFF", "DEFAULT_EFFECTS", "UNKNOWN")
REQUIRED_METADATA_FIELDS = (
    "microphone_device",
    "host_api",
    "speaker_device",
    "speaker_volume",
    "microphone_distance",
    "room_conditions",
    "recording_date",
)
UNKNOWN = "UNKNOWN"
MISSING = "MISSING"


class RecordingError(RuntimeError):
    """Raised when device validation, safety checks, or capture fails."""


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except Exception as exc:
        raise RecordingError(f"Failed to import sounddevice: {exc}") from exc
    return sd


def format_pair_id(pair_num: int) -> str:
    if pair_num < 1:
        raise ValueError("pair_num must be >= 1")
    return f"amd_pair_{pair_num:03d}"


def build_wav_path(
    pair_num: int,
    role: str,
    dataset_root: pathlib.Path = DEFAULT_DATASET_ROOT,
) -> pathlib.Path:
    if role == "live":
        return dataset_root / "live" / f"amd_live_{pair_num:03d}.wav"
    if role == "playback":
        return dataset_root / "playback" / f"amd_pb_{pair_num:03d}.wav"
    raise ValueError(f"Unsupported role: {role!r} (expected 'live' or 'playback')")


def to_posix_rel_path(path: pathlib.Path, base: Optional[pathlib.Path] = None) -> str:
    if base is not None:
        try:
            return path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def validate_wasapi_device(
    device_index: int = DEFAULT_DEVICE_INDEX,
    samplerate: int = DEFAULT_SAMPLERATE,
    channels: int = DEFAULT_CHANNELS,
    dtype: str = DEFAULT_DTYPE,
    expected_host_api: str = DEFAULT_HOST_API,
    sd_module: Optional[Any] = None,
) -> Dict[str, str]:
    """Validate target input device without opening a recording stream."""
    sd = sd_module if sd_module is not None else _import_sounddevice()
    try:
        dev = sd.query_devices(device_index)
    except Exception as exc:
        raise RecordingError(
            f"Unable to query audio device index {device_index}: {exc}"
        ) from exc

    hostapi_idx = dev.get("hostapi")
    hostapi_info = sd.query_hostapis(hostapi_idx)
    hostapi_name = str(hostapi_info.get("name", UNKNOWN))
    dev_name = str(dev.get("name", UNKNOWN))
    max_in = int(dev.get("max_input_channels", 0))

    if hostapi_name != expected_host_api:
        raise RecordingError(
            f"Device {device_index} ({dev_name!r}) uses host API {hostapi_name!r}, "
            f"expected {expected_host_api!r}. Refusing to capture."
        )
    if max_in < channels:
        raise RecordingError(
            f"Device {device_index} ({dev_name!r}) supports {max_in} input channel(s), "
            f"requested {channels}."
        )

    try:
        sd.check_input_settings(
            device=device_index,
            channels=channels,
            dtype=dtype,
            samplerate=samplerate,
        )
    except Exception as exc:
        raise RecordingError(
            f"Device {device_index} rejected {samplerate} Hz / {channels} ch / {dtype}: {exc}"
        ) from exc

    return {
        "device_index": str(device_index),
        "microphone_device": dev_name,
        "host_api": hostapi_name,
    }


def validate_wav_format(
    wav_path: pathlib.Path,
    expected_samplerate: int = DEFAULT_SAMPLERATE,
    expected_channels: int = DEFAULT_CHANNELS,
    expected_subtype: str = DEFAULT_SUBTYPE,
    expected_frames: Optional[int] = None,
) -> bool:
    """Return True iff `wav_path` exists and matches expected WAV header fields."""
    if not wav_path.is_file():
        return False
    try:
        info = sf.info(str(wav_path))
    except Exception:
        return False
    if info.format != "WAV":
        return False
    if info.samplerate != expected_samplerate:
        return False
    if info.channels != expected_channels:
        return False
    if info.subtype != expected_subtype:
        return False
    if info.frames <= 0:
        return False
    if expected_frames is not None and info.frames != expected_frames:
        return False
    return True


def _resolve_manifest_wav_path(
    rel_or_abs: str,
    manifest_dir: pathlib.Path,
) -> pathlib.Path:
    p = pathlib.Path(rel_or_abs)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    # Also support paths relative to project root when manifest is in datasets/amd_wasapi/
    return manifest_dir / p.name if p.parts == (p.name,) else p


def _is_known_nonempty(value: Optional[str]) -> bool:
    if value is None:
        return False
    stripped = str(value).strip()
    return bool(stripped) and stripped.upper() != UNKNOWN and stripped.upper() != MISSING


def compute_pair_status(
    row: Dict[str, str],
    live_valid: bool,
    playback_valid: bool,
) -> str:
    """Compute strict `pair_status` for a manifest row.

    A pair is COMPLETE only when:
      1. Both LIVE and PLAYBACK WAVs exist and pass format validation.
      2. Both enhancement states are explicitly known and match.
      3. All required metadata fields are verified and non-UNKNOWN.

    Otherwise:
      - Only one recording (or neither) -> INCOMPLETE_PAIR
      - Enhancement mismatch (both known and unequal) -> POTENTIALLY_CONFOUNDED
      - Missing/UNKNOWN enhancement or required metadata (or format fail) -> METADATA_INCOMPLETE
    """
    live_file = row.get("live_file", MISSING)
    pb_file = row.get("playback_file", MISSING)
    has_live_entry = bool(live_file) and live_file.upper() != MISSING
    has_pb_entry = bool(pb_file) and pb_file.upper() != MISSING

    if not (has_live_entry and has_pb_entry):
        return "INCOMPLETE_PAIR"

    live_enh = str(row.get("audio_enhancements_live", UNKNOWN)).strip().upper()
    pb_enh = str(row.get("audio_enhancements_playback", UNKNOWN)).strip().upper()

    if live_enh in KNOWN_ENHANCEMENT_STATES and pb_enh in KNOWN_ENHANCEMENT_STATES:
        if live_enh != pb_enh:
            return "POTENTIALLY_CONFOUNDED"
    else:
        return "METADATA_INCOMPLETE"

    if not (live_valid and playback_valid):
        return "METADATA_INCOMPLETE"

    for field in REQUIRED_METADATA_FIELDS:
        if not _is_known_nonempty(row.get(field)):
            return "METADATA_INCOMPLETE"

    return "COMPLETE"


def compute_signal_summary(audio: np.ndarray) -> Dict[str, float]:
    """Compute read-only signal quality statistics for captured audio."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return {
            "rms": 0.0,
            "rms_dbfs": float("-inf"),
            "peak": 0.0,
            "peak_dbfs": float("-inf"),
            "clip_count": 0.0,
            "exact_zero_pct": 100.0,
            "lt_1e4_pct": 100.0,
        }
    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(abs_x))
    return {
        "rms": rms,
        "rms_dbfs": (20.0 * math.log10(rms)) if rms > 0.0 else float("-inf"),
        "peak": peak,
        "peak_dbfs": (20.0 * math.log10(peak)) if peak > 0.0 else float("-inf"),
        "clip_count": float(int(np.sum(abs_x >= 1.0))),
        "exact_zero_pct": float(np.mean(x == 0.0) * 100.0),
        "lt_1e4_pct": float(np.mean(abs_x < 1e-4) * 100.0),
    }


def save_pcm16_wav_exclusive(
    out_path: pathlib.Path,
    audio: np.ndarray,
    samplerate: int = DEFAULT_SAMPLERATE,
    channels: int = DEFAULT_CHANNELS,
) -> Dict[str, float]:
    """Write a PCM_16 WAV using exclusive creation (never overwrites existing files)."""
    arr = np.asarray(audio)
    if arr.dtype != np.float32:
        raise RecordingError(f"Expected float32 capture buffer, got {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise RecordingError("Captured audio contains NaN or Inf samples.")
    if channels == 1:
        if arr.ndim == 2 and arr.shape[1] == 1:
            mono = arr[:, 0]
        elif arr.ndim == 1:
            mono = arr
        else:
            raise RecordingError(f"Unexpected mono capture shape: {arr.shape}")
        data_to_write = np.clip(mono, -1.0, 1.0)
    else:
        data_to_write = np.clip(arr, -1.0, 1.0)

    summary = compute_signal_summary(arr)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Atomic non-overwrite guard using mode 'xb'
    try:
        with open(out_path, "xb") as fh:
            try:
                sf.write(fh, data_to_write, samplerate, subtype=DEFAULT_SUBTYPE, format="WAV")
            except Exception:
                # Close happens on context exit; remove incomplete newly created file.
                raise
    except FileExistsError as exc:
        raise RecordingError(f"Refusing to overwrite existing file: {out_path}") from exc
    except Exception:
        if out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        raise

    return summary


def load_manifest(manifest_path: pathlib.Path) -> List[Dict[str, str]]:
    """Read manifest CSV and enforce exact 17-column header."""
    if not manifest_path.is_file():
        return []
    with open(manifest_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = tuple(reader.fieldnames or ())
        if cols != MANIFEST_COLUMNS:
            raise RecordingError(
                f"Manifest header mismatch in {manifest_path}.\n"
                f"Expected: {MANIFEST_COLUMNS}\n"
                f"Actual:   {cols}"
            )
        return [dict(row) for row in reader]


@contextlib.contextmanager
def manifest_lock(
    manifest_path: pathlib.Path,
    timeout_sec: float = 10.0,
    poll_interval_sec: float = 0.05,
) -> Iterator[None]:
    """Cross-process exclusive lock file for atomic manifest read-modify-write."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest_path.with_suffix(manifest_path.suffix + ".lock")
    deadline = time.monotonic() + timeout_sec
    acquired = False
    while not acquired:
        try:
            with open(lock_path, "x", encoding="utf-8") as fh:
                fh.write(f"pid={os.getpid()}\n")
            acquired = True
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RecordingError(
                    f"Timed out waiting for manifest lock: {lock_path}"
                )
            time.sleep(poll_interval_sec)
    try:
        yield
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass


def write_manifest_atomic(manifest_path: pathlib.Path, rows: List[Dict[str, str]]) -> None:
    """Write manifest atomically via temp file + os.replace using LF endings."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".metadata_tmp_",
        suffix=".csv",
        dir=str(manifest_path.parent),
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=MANIFEST_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, UNKNOWN) for col in MANIFEST_COLUMNS})
        os.replace(tmp_name, str(manifest_path))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _append_note(existing: str, new_note: str) -> str:
    if not new_note:
        return existing
    if not existing or existing.upper() == UNKNOWN:
        return new_note
    parts = [p for p in existing.split(";") if p]
    if new_note not in parts:
        parts.append(new_note)
    return ";".join(parts)


def upsert_pair_row(
    rows: List[Dict[str, str]],
    pair_id: str,
    role: str,
    wav_rel_path: str,
    wav_abs_path: pathlib.Path,
    enhancements: str,
    microphone_device: str,
    host_api: str,
    samplerate: int,
    channels: int,
    subtype: str,
    speaker_device: str,
    speaker_volume: str,
    microphone_distance: str,
    room_conditions: str,
    recording_date: str,
    note: str,
    expected_frames: Optional[int],
    manifest_dir: pathlib.Path,
) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
    """Return updated rows list without mutating unrelated existing rows."""
    if enhancements not in VALID_ENHANCEMENT_STATES:
        raise ValueError(f"Invalid enhancements value: {enhancements!r}")

    updated_rows = [dict(r) for r in rows]
    target_idx: Optional[int] = None
    for idx, r in enumerate(updated_rows):
        if r.get("pair_id") == pair_id:
            target_idx = idx
            break

    file_col = "live_file" if role == "live" else "playback_file"
    enh_col = "audio_enhancements_live" if role == "live" else "audio_enhancements_playback"

    if target_idx is None:
        new_row: Dict[str, str] = {
            "pair_id": pair_id,
            "live_file": MISSING,
            "playback_file": MISSING,
            "pair_status": "INCOMPLETE_PAIR",
            "microphone_device": microphone_device or UNKNOWN,
            "host_api": host_api or UNKNOWN,
            "sample_rate": str(samplerate),
            "channels": str(channels),
            "subtype": subtype,
            "audio_enhancements_live": UNKNOWN,
            "audio_enhancements_playback": UNKNOWN,
            "speaker_device": speaker_device or UNKNOWN,
            "speaker_volume": speaker_volume or UNKNOWN,
            "microphone_distance": microphone_distance or UNKNOWN,
            "room_conditions": room_conditions or UNKNOWN,
            "recording_date": recording_date or UNKNOWN,
            "notes": note,
        }
        new_row[file_col] = wav_rel_path
        new_row[enh_col] = enhancements
        live_valid = validate_wav_format(wav_abs_path, samplerate, channels, subtype, expected_frames) if role == "live" else False
        pb_valid = validate_wav_format(wav_abs_path, samplerate, channels, subtype, expected_frames) if role == "playback" else False
        new_row["pair_status"] = compute_pair_status(new_row, live_valid, pb_valid)
        updated_rows.append(new_row)
        return updated_rows, new_row

    existing = updated_rows[target_idx]
    current_slot = existing.get(file_col, MISSING)
    if current_slot and current_slot.upper() != MISSING:
        raise RecordingError(
            f"Refusing to overwrite already-recorded {file_col} for {pair_id}: {current_slot}"
        )

    existing[file_col] = wav_rel_path
    existing[enh_col] = enhancements
    existing["sample_rate"] = str(samplerate)
    existing["channels"] = str(channels)
    existing["subtype"] = subtype

    # Populate only fields that are currently UNKNOWN when caller supplies a verified value.
    for col, val in (
        ("microphone_device", microphone_device),
        ("host_api", host_api),
        ("speaker_device", speaker_device),
        ("speaker_volume", speaker_volume),
        ("microphone_distance", microphone_distance),
        ("room_conditions", room_conditions),
        ("recording_date", recording_date),
    ):
        if _is_known_nonempty(val) and not _is_known_nonempty(existing.get(col)):
            existing[col] = val

    existing["notes"] = _append_note(existing.get("notes", ""), note)

    live_path = wav_abs_path if role == "live" else _resolve_manifest_wav_path(existing["live_file"], manifest_dir)
    pb_path = wav_abs_path if role == "playback" else _resolve_manifest_wav_path(existing["playback_file"], manifest_dir)
    live_valid = validate_wav_format(live_path, samplerate, channels, subtype, expected_frames)
    pb_valid = validate_wav_format(pb_path, samplerate, channels, subtype, expected_frames)
    existing["pair_status"] = compute_pair_status(existing, live_valid, pb_valid)
    updated_rows[target_idx] = existing
    return updated_rows, existing


def record_one_clip(
    pair_num: int,
    role: str,
    enhancements: str = UNKNOWN,
    device_index: int = DEFAULT_DEVICE_INDEX,
    samplerate: int = DEFAULT_SAMPLERATE,
    channels: int = DEFAULT_CHANNELS,
    duration_sec: float = DEFAULT_DURATION_SEC,
    dataset_root: pathlib.Path = DEFAULT_DATASET_ROOT,
    manifest_path: pathlib.Path = DEFAULT_MANIFEST_PATH,
    speaker_device: str = UNKNOWN,
    speaker_volume: str = UNKNOWN,
    microphone_distance: str = UNKNOWN,
    room_conditions: str = UNKNOWN,
    recording_date: Optional[str] = None,
    note: str = "",
    countdown_sec: int = 3,
    dry_run: bool = False,
    sd_module: Optional[Any] = None,
    input_fn: Callable[[str], str] = input,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Run one validated, confirmation-gated manual capture and manifest update."""
    pair_id = format_pair_id(pair_num)
    out_path = build_wav_path(pair_num, role, dataset_root=dataset_root)
    expected_frames = int(round(duration_sec * samplerate))
    if expected_frames <= 0:
        raise ValueError("duration_sec * samplerate must produce >= 1 frame")

    if enhancements not in VALID_ENHANCEMENT_STATES:
        raise ValueError(f"enhancements must be one of {VALID_ENHANCEMENT_STATES}")

    if out_path.exists():
        raise RecordingError(f"Refusing to overwrite existing WAV file: {out_path}")

    existing_rows = load_manifest(manifest_path)
    file_col = "live_file" if role == "live" else "playback_file"
    for r in existing_rows:
        if r.get("pair_id") == pair_id:
            slot = r.get(file_col, MISSING)
            if slot and slot.upper() != MISSING:
                raise RecordingError(
                    f"Refusing to modify already-populated slot {pair_id}.{file_col}: {slot}"
                )

    dev_info = validate_wasapi_device(
        device_index=device_index,
        samplerate=samplerate,
        channels=channels,
        dtype=DEFAULT_DTYPE,
        expected_host_api=DEFAULT_HOST_API,
        sd_module=sd_module,
    )

    rec_date = recording_date if recording_date else datetime.date.today().isoformat()
    wav_rel = to_posix_rel_path(out_path)

    print("=== AMD WASAPI Manual Capture Plan ===")
    print(f"  pair_id:       {pair_id}")
    print(f"  role:          {role.upper()}")
    print(f"  output WAV:    {wav_rel}")
    print(f"  manifest:      {to_posix_rel_path(manifest_path)}")
    print(f"  device:        [{device_index}] {dev_info['microphone_device']} ({dev_info['host_api']})")
    print(f"  capture:       {samplerate} Hz | {channels} ch | {DEFAULT_DTYPE} -> {DEFAULT_SUBTYPE} | {duration_sec:.2f} s ({expected_frames} frames)")
    print(f"  enhancements:  {enhancements} (stored for {role.upper()} only)")
    print(f"  speaker:       {speaker_device} | volume: {speaker_volume}")
    print(f"  distance:      {microphone_distance} | room: {room_conditions}")

    if dry_run:
        return {
            "status": "DRY_RUN",
            "pair_id": pair_id,
            "role": role,
            "output_path": str(out_path),
            "device": dev_info,
        }

    answer = input_fn("Type RECORD to start capture (anything else cancels): ").strip()
    if answer != "RECORD":
        raise RecordingError("Capture cancelled by user (confirmation did not match 'RECORD').")

    for remaining in range(max(0, countdown_sec), 0, -1):
        print(f"  Starting in {remaining}...")
        sleep_fn(1.0)

    sd = sd_module if sd_module is not None else _import_sounddevice()
    print("  RECORDING...")
    audio = sd.rec(
        frames=expected_frames,
        samplerate=samplerate,
        channels=channels,
        dtype=DEFAULT_DTYPE,
        device=device_index,
        blocking=True,
    )
    print("  Capture complete. Validating and saving...")

    if len(audio) != expected_frames:
        raise RecordingError(
            f"Captured frame count mismatch: expected {expected_frames}, got {len(audio)}."
        )

    summary = save_pcm16_wav_exclusive(out_path, audio, samplerate=samplerate, channels=channels)

    # `save_pcm16_wav_exclusive` only returns if THIS invocation exclusively created `out_path`.
    if not validate_wav_format(out_path, samplerate, channels, DEFAULT_SUBTYPE, expected_frames):
        try:
            out_path.unlink()
        except OSError:
            pass
        raise RecordingError(f"Saved WAV failed header validation (removed invalid file): {out_path}")

    with manifest_lock(manifest_path):
        latest_rows = load_manifest(manifest_path)
        updated_rows, pair_row = upsert_pair_row(
            rows=latest_rows,
            pair_id=pair_id,
            role=role,
            wav_rel_path=wav_rel,
            wav_abs_path=out_path,
            enhancements=enhancements,
            microphone_device=dev_info["microphone_device"],
            host_api=dev_info["host_api"],
            samplerate=samplerate,
            channels=channels,
            subtype=DEFAULT_SUBTYPE,
            speaker_device=speaker_device,
            speaker_volume=speaker_volume,
            microphone_distance=microphone_distance,
            room_conditions=room_conditions,
            recording_date=rec_date,
            note=note,
            expected_frames=expected_frames,
            manifest_dir=manifest_path.parent,
        )
        write_manifest_atomic(manifest_path, updated_rows)

    print(
        f"  Saved {wav_rel} | RMS={summary['rms']:.6f} ({summary['rms_dbfs']:.2f} dBFS) | "
        f"Peak={summary['peak']:.6f} ({summary['peak_dbfs']:.2f} dBFS) | "
        f"Zero={summary['exact_zero_pct']:.2f}% | Clip={int(summary['clip_count'])}"
    )
    print(f"  Manifest updated: {pair_id} -> pair_status={pair_row['pair_status']}")

    return {
        "status": "SAVED",
        "pair_id": pair_id,
        "role": role,
        "output_path": str(out_path),
        "pair_status": pair_row["pair_status"],
        "summary": summary,
        "row": pair_row,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manual AMD WASAPI paired audio capture utility (never auto-records)."
    )
    parser.add_argument("--pair-num", type=int, required=True, help="Numeric pair ID (e.g. 6 -> amd_pair_006).")
    parser.add_argument("--role", choices=("live", "playback"), required=True, help="Recording role.")
    parser.add_argument(
        "--enhancements",
        choices=VALID_ENHANCEMENT_STATES,
        default=UNKNOWN,
        help="Verified Windows Audio Enhancements state for THIS role only.",
    )
    parser.add_argument("--device", type=int, default=DEFAULT_DEVICE_INDEX, help="Input device index (default: 9).")
    parser.add_argument("--samplerate", type=int, default=DEFAULT_SAMPLERATE, help="Sample rate in Hz (default: 48000).")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SEC, help="Duration in seconds (default: 10.0).")
    parser.add_argument("--dataset-root", type=pathlib.Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--speaker-device", default=UNKNOWN, help="Playback speaker device (default: UNKNOWN).")
    parser.add_argument("--speaker-volume", default=UNKNOWN, help="Playback speaker volume (default: UNKNOWN).")
    parser.add_argument("--distance", default=UNKNOWN, help="Microphone distance (default: UNKNOWN).")
    parser.add_argument("--room", default=UNKNOWN, help="Room conditions (default: UNKNOWN).")
    parser.add_argument("--note", default="", help="Optional note appended to manifest notes.")
    parser.add_argument("--countdown", type=int, default=3, help="Countdown seconds after confirmation.")
    parser.add_argument("--dry-run", action="store_true", help="Validate device/paths and exit without recording.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        record_one_clip(
            pair_num=args.pair_num,
            role=args.role,
            enhancements=args.enhancements,
            device_index=args.device,
            samplerate=args.samplerate,
            channels=DEFAULT_CHANNELS,
            duration_sec=args.duration,
            dataset_root=args.dataset_root,
            manifest_path=args.manifest,
            speaker_device=args.speaker_device,
            speaker_volume=args.speaker_volume,
            microphone_distance=args.distance,
            room_conditions=args.room,
            note=args.note,
            countdown_sec=args.countdown,
            dry_run=args.dry_run,
        )
    except RecordingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
