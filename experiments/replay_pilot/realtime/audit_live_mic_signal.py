"""User-started second-stage microphone raw-signal & repeatability audit.

Does NOT run automatically on import, does NOT save WAV files, and does NOT
modify any models, thresholds, or production modules.

Usage (explicit user start only):
    .\venv\Scripts\python.exe -m experiments.replay_pilot.realtime.audit_live_mic_signal --device 9 --windows 10
"""

import argparse
import pathlib
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = REALTIME_DIR.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from microphone_stream import validate_input_device  # noqa: E402
from train_replay_pilot import extract_replay_features_from_array  # noqa: E402


def compute_raw_stats(mono: np.ndarray, sr: int) -> Dict[str, float]:
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    spec = np.square(np.abs(np.fft.rfft(mono)), dtype=np.float64)
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    tot = float(np.sum(spec) + 1e-18)
    return {
        "min": float(mono.min()),
        "max": float(mono.max()),
        "rms": rms,
        "dc": float(np.mean(mono, dtype=np.float64)),
        "peak": peak,
        "gain": (1.0 / peak) if peak > 1e-8 else 0.0,
        "clip_pct": float(np.mean(np.abs(mono) >= 0.999) * 100.0),
        "near_sil_pct": float(np.mean(np.abs(mono) < 1e-4) * 100.0),
        "exact_zero_pct": float(np.mean(mono == 0.0) * 100.0),
        "e_8_12k": float(np.sum(spec[(freqs >= 8000) & (freqs < 12000)]) / tot),
        "e_12_16k": float(np.sum(spec[(freqs >= 12000) & (freqs < 16000)]) / tot),
        "e_16_24k": float(np.sum(spec[(freqs >= 16000) & (freqs <= 24000)]) / tot),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Raw signal & repeatability audit for live mic (in-memory only).")
    parser.add_argument("--device", type=int, default=9, help="Input device index (default: 9 WASAPI).")
    parser.add_argument("--windows", type=int, default=10, help="Number of 6.0 s active windows to capture.")
    parser.add_argument("--rms-threshold", type=float, default=0.015, help="Minimum RMS to accept window.")
    args = parser.parse_args(argv)

    import sounddevice as sd

    dev_idx = validate_input_device(args.device, sample_rate=48000, channels=1, dtype="float32", sd_module=sd)
    npz = np.load(str(PILOT_DIR / "pilot_features_48k.npz"), allow_pickle=False)
    X_all = npz["X"]
    y_all = npz["y"]
    fnames = [str(x) for x in npz["feature_names"]]
    mean_live = X_all[y_all == 0].mean(axis=0)
    mean_pb = X_all[y_all == 1].mean(axis=0)
    mean_all = X_all.mean(axis=0)
    std_all = np.maximum(X_all.std(axis=0), 1e-8)

    sr = 48000
    win_samples = 6 * sr
    stats_list: List[Dict[str, float]] = []
    feat_list: List[np.ndarray] = []

    print(f"Capturing {args.windows} active 6.0 s windows on device {dev_idx} (48 kHz mono float32; NOT saved)...")
    while len(feat_list) < args.windows:
        rec = sd.rec(win_samples, samplerate=sr, channels=1, dtype="float32", device=dev_idx)
        sd.wait()
        mono = rec[:, 0]
        st = compute_raw_stats(mono, sr)
        if st["rms"] < args.rms_threshold:
            print(f"  Skipped quiet window: RMS={st['rms']:.5f}, peak={st['peak']:.5f}, exact_zero={st['exact_zero_pct']:.2f}%")
            continue
        vec, _ = extract_replay_features_from_array(mono, sr=sr)
        stats_list.append(st)
        feat_list.append(vec)
        print(
            f"  #{len(feat_list):02d}: rms={st['rms']:.4f} peak={st['peak']:.4f} gain={st['gain']:.2f}x "
            f"dc={st['dc']:+.6f} clip={st['clip_pct']:.3f}% near_sil={st['near_sil_pct']:.1f}% "
            f"zero={st['exact_zero_pct']:.1f}% e_12_16k={st['e_12_16k']:.2e}"
        )
        time.sleep(0.1)

    print("\n=== RAW SIGNAL SUMMARY ACROSS CAPTURED WINDOWS ===")
    for k in stats_list[0]:
        vals = np.asarray([s[k] for s in stats_list], dtype=np.float64)
        print(f"  {k:16s}: mean={vals.mean():+.6g} | std={vals.std():.6g} | min={vals.min():+.6g} | max={vals.max():+.6g}")

    F = np.vstack(feat_list)
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    z = (f_mean - mean_all) / std_all
    top_idx = np.argsort(np.abs(z))[::-1][:15]
    print("\n=== TOP 15 SHIFTED FEATURES (MEAN ± STD ACROSS LIVE WINDOWS) ===")
    for idx in top_idx:
        stability = "STABLE_SHIFT" if f_std[idx] < max(0.5 * abs(f_mean[idx] - mean_all[idx]), 1e-6) else "HIGH_VARIANCE"
        print(
            f"  {fnames[idx]:26s}: live={f_mean[idx]:+8.4f}±{f_std[idx]:6.3f} | z={z[idx]:+6.2f} | "
            f"train_LIVE={mean_live[idx]:+8.4f} | train_PB={mean_pb[idx]:+8.4f} | {stability}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
