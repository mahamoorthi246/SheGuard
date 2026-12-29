"""User-started live microphone feature distribution audit (in-memory only).

Compares live microphone 6.0 s windows against `pilot_features_48k.npz`
(`LIVE` and `PLAYBACK` training distributions) WITHOUT saving raw audio to disk.

Usage (explicit user start only):
    .\venv\Scripts\python.exe -m experiments.replay_pilot.realtime.diagnose_live_features --device 9 --windows 3
"""

import argparse
import pathlib
import sys
import time
from typing import List, Optional, Sequence

import joblib
import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = REALTIME_DIR.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from microphone_stream import validate_input_device  # noqa: E402
from train_replay_pilot import extract_replay_features_from_array  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare live mic features vs pilot training distribution.")
    parser.add_argument("--device", type=int, default=9, help="Input device index (default: 9 WASAPI).")
    parser.add_argument("--windows", type=int, default=2, help="Number of 6.0 s active windows to inspect.")
    parser.add_argument("--rms-threshold", type=float, default=0.015, help="Minimum RMS to analyze a window.")
    args = parser.parse_args(argv)

    import sounddevice as sd

    dev_idx = validate_input_device(args.device, sample_rate=48000, channels=1, dtype="float32", sd_module=sd)
    npz = np.load(str(PILOT_DIR / "pilot_features_48k.npz"), allow_pickle=False)
    X_all = npz["X"]
    y_all = npz["y"]
    fnames = [str(x) for x in npz["feature_names"]]
    X_live = X_all[y_all == 0]
    X_pb = X_all[y_all == 1]

    mean_all = X_all.mean(axis=0)
    std_all = np.maximum(X_all.std(axis=0), 1e-8)
    mean_live = X_live.mean(axis=0)
    mean_pb = X_pb.mean(axis=0)

    models = {
        "lr": joblib.load(str(PILOT_DIR / "pilot_logistic_regression_full_refit.joblib"))["pipeline"],
        "rf": joblib.load(str(PILOT_DIR / "pilot_random_forest_full_refit.joblib"))["pipeline"],
        "svm": joblib.load(str(PILOT_DIR / "pilot_rbf_svm_full_refit.joblib"))["pipeline"],
    }

    print(f"Device {dev_idx} validated at 48 kHz mono. Speak normally for ~{args.windows * 6}s (NOT saved to disk)...")
    captured: List[np.ndarray] = []
    sr = 48000
    win_samples = 6 * sr

    while len(captured) < args.windows:
        rec = sd.rec(win_samples, samplerate=sr, channels=1, dtype="float32", device=dev_idx)
        sd.wait()
        mono = rec[:, 0]
        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
        if rms < args.rms_threshold:
            print(f"  Window skipped (RMS={rms:.4f} < {args.rms_threshold}). Speak louder/closer...")
            continue
        vec, _ = extract_replay_features_from_array(mono, sr=sr)
        captured.append(vec)
        X1 = vec.reshape(1, -1)
        preds = {k: float(m.predict_proba(X1)[0, 1]) for k, m in models.items()}
        print(f"  Captured #{len(captured)} (RMS={rms:.4f}) | P_PB: LR={preds['lr']:.4f}, RF={preds['rf']:.4f}, SVM={preds['svm']:.4f}")
        time.sleep(0.2)

    avg_vec = np.mean(np.vstack(captured), axis=0)
    z_all = (avg_vec - mean_all) / std_all
    top_ood = np.argsort(np.abs(z_all))[::-1][:15]
    print("\n=== TOP 15 OUT-OF-DISTRIBUTION FEATURES (vs. full pilot training set) ===")
    for idx in top_ood:
        closer = "PB" if abs(avg_vec[idx] - mean_pb[idx]) < abs(avg_vec[idx] - mean_live[idx]) else "LIVE"
        print(
            f"  {fnames[idx]:28s}: live_mic={avg_vec[idx]:+8.4f} | z={z_all[idx]:+6.2f} | "
            f"train_LIVE={mean_live[idx]:+8.4f} | train_PB={mean_pb[idx]:+8.4f} | closer={closer}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
