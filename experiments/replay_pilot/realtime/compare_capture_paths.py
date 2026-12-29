"""User-started sequential capture path comparison: MME (device 1) vs WASAPI (device 9).

Runs strictly SEQUENTIALLY (never opens both streams simultaneously), keeps all
audio in memory only (never saves WAV files), and does NOT auto-run on import.

Usage (explicit user start only):
    .\venv\Scripts\python.exe -m experiments.replay_pilot.realtime.compare_capture_paths --windows 2
"""

import argparse
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = REALTIME_DIR.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from audit_live_mic_signal import compute_raw_stats  # noqa: E402
from microphone_stream import validate_input_device  # noqa: E402
from train_replay_pilot import extract_replay_features_from_array  # noqa: E402


def _zero_run_stats(mono: np.ndarray, sr: int) -> Dict[str, Any]:
    """Inspect whether exact-zero samples occur in contiguous blocks (in memory only)."""
    is_zero = (mono == 0.0)
    total_zeros = int(np.sum(is_zero))
    if total_zeros == 0:
        return {"zero_runs": 0, "max_zero_run_samples": 0, "max_zero_run_ms": 0.0, "mean_zero_run_samples": 0.0}
    # Find run boundaries using diff on padded bool array
    padded = np.concatenate(([False], is_zero, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = ends - starts
    max_len = int(np.max(lengths))
    return {
        "zero_runs": int(lengths.size),
        "max_zero_run_samples": max_len,
        "max_zero_run_ms": round(1000.0 * max_len / float(sr), 3),
        "mean_zero_run_samples": round(float(np.mean(lengths)), 2),
    }


def _capture_path(
    sd: Any,
    label: str,
    device_idx: int,
    n_windows: int,
    sr: int = 48000,
    win_sec: float = 6.0,
    rms_threshold: float = 0.015,
) -> Dict[str, Any]:
    validate_input_device(device_idx, sample_rate=sr, channels=1, dtype="float32", sd_module=sd)
    dev_info = sd.query_devices(device_idx)
    api_name = sd.query_hostapis(dev_info["hostapi"])["name"]
    default_sr = float(dev_info["default_samplerate"])
    resampling_expected = (int(round(default_sr)) != sr)
    print(
        f"\n--- {label}: [{device_idx}] {dev_info['name']} ({api_name}, "
        f"default_sr={default_sr:.0f} Hz, requested_sr={sr} Hz, "
        f"os_resampling_possible={resampling_expected}, "
        f"low_lat={dev_info['default_low_input_latency']:.4f}s, "
        f"high_lat={dev_info['default_high_input_latency']:.4f}s) ---"
    )
    print(f"Speak the SAME test phrase at the SAME distance for {n_windows} window(s) x {win_sec:.0f}s (NOT saved)...")

    stats_list: List[Dict[str, float]] = []
    zero_list: List[Dict[str, Any]] = []
    raw_windows: List[np.ndarray] = []
    feats_list: List[np.ndarray] = []
    win_samples = int(round(win_sec * sr))

    while len(feats_list) < n_windows:
        input(f"  Press ENTER to capture {label} window {len(feats_list)+1}/{n_windows} ({win_sec:.0f}s)...")
        rec = sd.rec(win_samples, samplerate=sr, channels=1, dtype="float32", device=device_idx)
        sd.wait()
        mono = rec[:, 0]
        st = compute_raw_stats(mono, sr)
        zr = _zero_run_stats(mono, sr)
        if st["rms"] < rms_threshold:
            print(
                f"    Skipped quiet window (RMS={st['rms']:.4f} < {rms_threshold}, "
                f"exact_zero={st['exact_zero_pct']:.2f}%, max_zero_run={zr['max_zero_run_ms']:.2f}ms). Please retry."
            )
            continue
        vec, _ = extract_replay_features_from_array(mono, sr=sr)
        stats_list.append(st)
        zero_list.append(zr)
        raw_windows.append(mono.copy())
        feats_list.append(vec)
        print(
            f"    #{len(feats_list):02d}: rms={st['rms']:.4f} peak={st['peak']:.4f} gain={st['gain']:.2f}x "
            f"dc={st['dc']:+.2e} clip={st['clip_pct']:.3f}% near_sil={st['near_sil_pct']:.2f}% "
            f"zero={st['exact_zero_pct']:.2f}% (runs={zr['zero_runs']}, max={zr['max_zero_run_ms']:.2f}ms) | "
            f"e_8_12k={st['e_8_12k']:.2e} e_12_16k={st['e_12_16k']:.2e} e_16_24k={st['e_16_24k']:.2e}"
        )
        time.sleep(0.1)

    # Aggregate method A: unweighted mean of per-window statistics
    mean_stats = {k: float(np.mean([s[k] for s in stats_list])) for k in stats_list[0]}
    # Aggregate method B: computed directly on concatenated samples
    concat_mono = np.concatenate(raw_windows)
    concat_stats = compute_raw_stats(concat_mono, sr)
    mean_feats = np.mean(np.vstack(feats_list), axis=0)
    return {
        "label": label,
        "device_index": device_idx,
        "api": api_name,
        "default_sr": default_sr,
        "resampling_possible": resampling_expected,
        "per_window_stats": stats_list,
        "per_window_zero_runs": zero_list,
        "mean_stats": mean_stats,
        "concat_stats": concat_stats,
        "mean_feats": mean_feats,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential MME vs WASAPI comparison (in-memory only).")
    parser.add_argument("--mme-device", type=int, default=1, help="MME input device index (default: 1).")
    parser.add_argument("--wasapi-device", type=int, default=9, help="WASAPI input device index (default: 9).")
    parser.add_argument("--windows", type=int, default=10, help="Number of 6.0 s windows per capture path (default: 10).")
    parser.add_argument("--rms-threshold", type=float, default=0.015, help="Minimum RMS threshold.")
    args = parser.parse_args(argv)

    import sounddevice as sd

    npz = np.load(str(PILOT_DIR / "pilot_features_48k.npz"), allow_pickle=False)
    X_all = npz["X"]
    y_all = npz["y"]
    fnames = [str(x) for x in npz["feature_names"]]
    mean_all = X_all.mean(axis=0)
    std_all = np.maximum(X_all.std(axis=0), 1e-8)
    mean_live = X_all[y_all == 0].mean(axis=0)
    mean_pb = X_all[y_all == 1].mean(axis=0)

    print("NOTE: Python applies identical preprocessing (1ch float32, no extra channel mix, single peak norm inside feature extractor) to both paths.")
    print("      Any resampling/buffering difference originates in the Windows host API / driver layer (MME vs WASAPI).")

    mme_res = _capture_path(sd, "MME", args.mme_device, args.windows, rms_threshold=args.rms_threshold)
    wasapi_res = _capture_path(sd, "WASAPI", args.wasapi_device, args.windows, rms_threshold=args.rms_threshold)

    print("\n=== AGGREGATE COMPARISON: MEAN OF PER-WINDOW STATS (MME vs WASAPI) ===")
    keys = ["rms", "peak", "gain", "dc", "clip_pct", "near_sil_pct", "exact_zero_pct", "e_8_12k", "e_12_16k", "e_16_24k"]
    for k in keys:
        mv = mme_res["mean_stats"][k]
        wv = wasapi_res["mean_stats"][k]
        print(f"  {k:16s}: MME={mv:+.4e} | WASAPI={wv:+.4e} | diff(WASAPI-MME)={wv - mv:+.4e}")

    print("\n=== AGGREGATE CHECK: CONCATENATED SAMPLES VS MEAN OF PER-WINDOW ===")
    for res in (mme_res, wasapi_res):
        lbl = res["label"]
        print(f"  {lbl}:")
        for k in ("rms", "near_sil_pct", "exact_zero_pct", "clip_pct", "e_12_16k"):
            print(f"    {k:16s}: mean_of_windows={res['mean_stats'][k]:.4e} | concatenated={res['concat_stats'][k]:.4e}")

    z_mme = (mme_res["mean_feats"] - mean_all) / std_all
    z_was = (wasapi_res["mean_feats"] - mean_all) / std_all
    max_z = np.maximum(np.abs(z_mme), np.abs(z_was))
    top_idx = np.argsort(max_z)[::-1][:12]

    print("\n=== TOP 12 SHIFTED FEATURES (MME vs WASAPI vs TRAINING) ===")
    for idx in top_idx:
        print(
            f"  {fnames[idx]:24s}: MME={mme_res['mean_feats'][idx]:+7.3f}(z={z_mme[idx]:+5.1f}) | "
            f"WASAPI={wasapi_res['mean_feats'][idx]:+7.3f}(z={z_was[idx]:+5.1f}) | "
            f"LIVE={mean_live[idx]:+7.3f} | PB={mean_pb[idx]:+7.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
