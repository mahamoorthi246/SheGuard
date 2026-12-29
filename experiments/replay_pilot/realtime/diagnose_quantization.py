r"""Isolated READ-ONLY diagnostic for MME vs WASAPI exact-zero & int16 quantization checks.

Does NOT modify existing scripts, models, datasets, thresholds, or Windows settings.
Does NOT save audio recordings, play audio automatically, or record on import.

Usage (explicit user trigger only):
    # Silent-room check (sequential: MME device 1, then WASAPI device 9)
    .\venv\Scripts\python.exe -m experiments.replay_pilot.realtime.diagnose_quantization --mode silent

    # Optional low-level known-tone check (user plays an external low-level tone manually)
    .\venv\Scripts\python.exe -m experiments.replay_pilot.realtime.diagnose_quantization --mode tone
"""

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from microphone_stream import validate_input_device  # noqa: E402

INT16_STEP = 1.0 / 32768.0


def _compute_per_second(arr: np.ndarray, sr: int) -> list:
    """Compute full-precision RMS, peak, crest factor, and exact-zero % per 1-second segment."""
    if sr <= 0 or arr.size == 0:
        return []
    n_secs = arr.size // sr
    segments = []
    for s in range(n_secs):
        seg = arr[s * sr : (s + 1) * sr]
        seg_rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
        seg_peak = float(np.max(np.abs(seg)))
        crest = float(seg_peak / seg_rms) if seg_rms > 0.0 else None
        z_pct = 100.0 * float(np.sum(seg == 0.0)) / float(seg.size)
        segments.append(
            {
                "sec": f"{s}-{s + 1}",
                "rms": seg_rms,
                "peak": seg_peak,
                "crest_factor": crest,
                "exact_zero_pct": z_pct,
            }
        )
    return segments


def analyze_quantization_and_zeros(mono: np.ndarray, sr: int = 48000) -> Dict[str, Any]:
    """Compute exact-zero, zero-run, per-second, and 1/32768 lattice residual stats in memory."""
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    n_total = int(arr.size)
    if n_total == 0:
        raise ValueError("Empty audio buffer.")

    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    peak = float(np.max(np.abs(arr)))
    per_second = _compute_per_second(arr, sr)

    # Exact-zero stats
    is_zero = (arr == 0.0)
    zero_count = int(np.sum(is_zero))
    zero_pct = 100.0 * float(zero_count) / float(n_total)

    # Zero-run duration stats
    if zero_count == 0:
        zero_runs = {
            "count": 0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }
    else:
        padded = np.concatenate(([False], is_zero, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        lengths_ms = (ends - starts).astype(np.float64) * (1000.0 / float(sr))
        zero_runs = {
            "count": int(lengths_ms.size),
            "median_ms": round(float(np.median(lengths_ms)), 4),
            "p95_ms": round(float(np.percentile(lengths_ms, 95)), 4),
            "max_ms": round(float(np.max(lengths_ms)), 4),
        }

    # Nonzero magnitude distribution & 1/32768 lattice residual check
    abs_nz = np.abs(arr[~is_zero]).astype(np.float64)
    if abs_nz.size == 0:
        return {
            "num_samples": n_total,
            "sample_rate": int(sr),
            "rms": float(rms),
            "peak": float(peak),
            "exact_zero_count": zero_count,
            "exact_zero_pct": round(zero_pct, 4),
            "zero_runs": zero_runs,
            "per_second": per_second,
            "min_nonzero_abs": None,
            "min_nonzero_over_int16_lsb": None,
            "nonzero_magnitude_quantiles": None,
            "int16_lattice": {
                "available": False,
                "reason": "All samples are exact zero.",
            },
        }

    min_nz = float(np.min(abs_nz))
    qs = [1, 5, 25, 50, 75, 95, 99]
    q_vals = {f"p{q:02d}": float(np.percentile(abs_nz, q)) for q in qs}

    # Scale by 32768 and separate sub-LSB samples (nearest_int < 1) from integer LSBs (>= 1)
    scaled = abs_nz * 32768.0
    nearest_int = np.round(scaled)
    sub_lsb_mask = nearest_int < 1.0
    sub_lsb_count = int(np.sum(sub_lsb_mask))
    sub_lsb_frac = float(sub_lsb_count) / float(abs_nz.size)
    frac_below_0_5_lsb = float(np.mean(scaled < 0.5))

    ge_one_mask = ~sub_lsb_mask
    if not np.any(ge_one_mask):
        int16_lattice: Dict[str, Any] = {
            "available": False,
            "sub_lsb_sample_count": sub_lsb_count,
            "sub_lsb_frac": float(sub_lsb_frac),
            "frac_below_0_5_lsb": float(frac_below_0_5_lsb),
            "interpretation_hint": (
                "SUB_LSB_ONLY_NOT_INT16_QUANTIZED (all nonzero samples are below 0.5 LSB)"
            ),
            "caveat": (
                "Silence alone CANNOT prove int16 quantization: OS resampling, gain scaling, "
                "or DSP can smear integer steps, and digital noise gating creates exact zeros independently."
            ),
        }
    else:
        residuals = np.abs(scaled[ge_one_mask] - nearest_int[ge_one_mask])
        frac_within_1e3 = float(np.mean(residuals <= 1e-3))
        frac_within_1e2 = float(np.mean(residuals <= 1e-2))

        if sub_lsb_frac > 0.01:
            hint = (
                "NOT_PURE_INT16_QUANTIZED (contains nonzero sub-LSB samples below 0.5 LSB; "
                "consistent with continuous float32, DSP gain, or resampling)"
            )
        elif frac_within_1e3 >= 0.99:
            hint = "STRONGLY_ALIGNED_WITH_INT16_LATTICE (consistent with int16 quantization without subsequent scaling)"
        elif frac_within_1e3 >= 0.10:
            hint = "PARTIALLY_ALIGNED_WITH_INT16_LATTICE (inconclusive; may involve scaling/resampling/DSP)"
        else:
            hint = "NOT_ALIGNED_WITH_INT16_LATTICE (consistent with continuous float32, DSP gain, or resampling)"

        int16_lattice = {
            "available": True,
            "evaluated_sample_count": int(np.sum(ge_one_mask)),
            "sub_lsb_sample_count": sub_lsb_count,
            "sub_lsb_frac": float(sub_lsb_frac),
            "frac_below_0_5_lsb": float(frac_below_0_5_lsb),
            "residual_mean_lsb": float(np.mean(residuals)),
            "residual_median_lsb": float(np.median(residuals)),
            "residual_p95_lsb": float(np.percentile(residuals, 95)),
            "residual_max_lsb": float(np.max(residuals)),
            "frac_within_0_001_lsb": float(frac_within_1e3),
            "frac_within_0_01_lsb": float(frac_within_1e2),
            "interpretation_hint": hint,
            "caveat": (
                "Silence alone CANNOT prove int16 quantization: OS resampling, gain scaling, "
                "or DSP can smear integer steps, and digital noise gating creates exact zeros independently."
            ),
        }

    return {
        "num_samples": n_total,
        "sample_rate": int(sr),
        "rms": float(rms),
        "peak": float(peak),
        "exact_zero_count": zero_count,
        "exact_zero_pct": round(zero_pct, 4),
        "zero_runs": zero_runs,
        "per_second": per_second,
        "min_nonzero_abs": float(min_nz),
        "min_nonzero_over_int16_lsb": float(min_nz / INT16_STEP),
        "nonzero_magnitude_quantiles": q_vals,
        "int16_lattice": int16_lattice,
    }


def _inspect_portaudio_metadata(sd: Any, device_idx: int) -> Dict[str, Any]:
    dev = sd.query_devices(device_idx)
    api = sd.query_hostapis(dev["hostapi"])
    return {
        "device_index": device_idx,
        "name": str(dev.get("name", "")),
        "host_api": str(api.get("name", "")),
        "max_input_channels": int(dev.get("max_input_channels", 0)),
        "default_samplerate": float(dev.get("default_samplerate", 0.0)),
        "default_low_input_latency_s": float(dev.get("default_low_input_latency", 0.0)),
        "default_high_input_latency_s": float(dev.get("default_high_input_latency", 0.0)),
        "native_sample_format_exposed_by_portaudio": False,
        "note": (
            "PortAudio/sounddevice device dicts do not expose the internal Windows "
            "driver bit depth (int16 vs float32) used before format conversion."
        ),
    }


def _capture_one(
    sd: Any,
    label: str,
    device_idx: int,
    mode: str,
    sr: int = 48000,
    duration_sec: float = 6.0,
) -> Dict[str, Any]:
    validate_input_device(device_idx, sample_rate=sr, channels=1, dtype="float32", sd_module=sd)
    meta = _inspect_portaudio_metadata(sd, device_idx)
    prompt_desc = "silent room" if mode == "silent" else "low-level external known tone (played manually)"
    print(f"\n=== {label} [device {device_idx}] ({meta['host_api']}, default_sr={meta['default_samplerate']:.0f} Hz) ===")
    input(f"Press ENTER to capture ONE {duration_sec:.0f}s {prompt_desc} window (NOT saved to disk)...")
    rec = sd.rec(int(round(duration_sec * sr)), samplerate=sr, channels=1, dtype="float32", device=device_idx)
    sd.wait()
    mono = rec[:, 0]
    stats = analyze_quantization_and_zeros(mono, sr=sr)
    return {
        "label": label,
        "mode": mode,
        "portaudio_metadata": meta,
        "stats": stats,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only MME vs WASAPI exact-zero & int16 quantization diagnostic (in-memory only)."
    )
    parser.add_argument(
        "--mode",
        choices=("silent", "tone"),
        default="silent",
        help="Capture mode: 'silent' room check or user-played external low-level 'tone' check.",
    )
    parser.add_argument("--mme-device", type=int, default=1, help="MME input device index (default: 1).")
    parser.add_argument("--wasapi-device", type=int, default=9, help="WASAPI input device index (default: 9).")
    parser.add_argument("--duration", type=float, default=6.0, help="Window duration in seconds (default: 6.0).")
    args = parser.parse_args(argv)

    import sounddevice as sd

    mme = _capture_one(sd, "MME", args.mme_device, args.mode, duration_sec=args.duration)
    wasapi = _capture_one(sd, "WASAPI", args.wasapi_device, args.mode, duration_sec=args.duration)

    print("\n=== DIAGNOSTIC RESULTS (JSON) ===")
    print(json.dumps({"mme": mme, "wasapi": wasapi}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
