"""Offline rolling-window sensitivity experiment on the 90 pilot WAV files.

IMPORTANT:
- These 90 recordings were used to fit the frozen pilot models.
- This is strictly an IN-SAMPLE WINDOW-SENSITIVITY experiment — NOT independent
  accuracy validation and NOT real-world performance evidence.
- No models are retrained or modified. No audio files are modified.
"""

import csv
import json
import pathlib
import sys
import time
from typing import Any, Dict, List

import joblib
import numpy as np
import soundfile as sf

PILOT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = PILOT_DIR.parent.parent
OUT_DIR = PILOT_DIR / "window_experiment"
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from train_replay_pilot import extract_replay_features_from_array  # noqa: E402


CONFIGS = [
    ("4s_1s", 4.0, 1.0),
    ("6s_1.5s", 6.0, 1.5),
    ("8s_2s", 8.0, 2.0),
]

LOW_ENERGY_RMS_THRESHOLD = 0.015
SR = 48000


def load_frozen_models() -> Dict[str, Any]:
    return {
        "logistic_regression": joblib.load(str(PILOT_DIR / "pilot_logistic_regression_full_refit.joblib"))["pipeline"],
        "rbf_svm": joblib.load(str(PILOT_DIR / "pilot_rbf_svm_full_refit.joblib"))["pipeline"],
        "random_forest": joblib.load(str(PILOT_DIR / "pilot_random_forest_full_refit.joblib"))["pipeline"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (PROJECT_ROOT / "datasets" / "metadata.csv").open("r", encoding="utf-8", newline="") as f:
        meta_rows = list(csv.DictReader(f))

    models = load_frozen_models()
    model_names = list(models.keys())

    # Warm JIT once with a dummy 4s signal
    dummy = 0.1 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 4.0, 4 * SR, endpoint=False, dtype=np.float32))
    extract_replay_features_from_array(dummy, sr=SR)

    summary: Dict[str, Any] = {
        "experiment_type": "IN_SAMPLE_WINDOW_SENSITIVITY_ONLY",
        "not_independent_validation": True,
        "low_energy_rms_threshold": LOW_ENERGY_RMS_THRESHOLD,
        "configs": {},
    }

    for cfg_name, win_sec, hop_sec in CONFIGS:
        win_samples = int(round(win_sec * SR))
        hop_samples = int(round(hop_sec * SR))

        total_windows = 0
        insufficient_clips = 0
        low_energy_windows = 0
        peak_gains_all: List[float] = []
        peak_gains_low_e: List[float] = []
        feat_ms_list: List[float] = []
        inf_ms_by_model: Dict[str, List[float]] = {m: [] for m in model_names}

        # Stability & consistency tracking
        within_clip_std: Dict[str, List[float]] = {m: [] for m in model_names}
        within_clip_adj_diff: Dict[str, List[float]] = {m: [] for m in model_names}
        in_sample_match: Dict[str, int] = {m: 0 for m in model_names}
        flips_within_clip: Dict[str, int] = {m: 0 for m in model_names}

        for r in meta_rows:
            wav_path = PROJECT_ROOT / r["file_path"]
            true_is_pb = 1 if r["label"] == "PLAYBACK" else 0
            raw, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            mono = np.mean(raw, axis=1, dtype=np.float32)

            if mono.shape[0] < win_samples:
                insufficient_clips += 1
                continue

            starts = list(range(0, mono.shape[0] - win_samples + 1, hop_samples))
            clip_probs: Dict[str, List[float]] = {m: [] for m in model_names}
            clip_preds: Dict[str, List[int]] = {m: [] for m in model_names}

            for s in starts:
                chunk = mono[s : s + win_samples]
                total_windows += 1
                rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
                peak = float(np.max(np.abs(chunk)))
                gain = (1.0 / peak) if peak > 1e-8 else 0.0
                peak_gains_all.append(gain)
                if rms < LOW_ENERGY_RMS_THRESHOLD:
                    low_energy_windows += 1
                    peak_gains_low_e.append(gain)

                t0 = time.perf_counter()
                vec, _ = extract_replay_features_from_array(chunk, sr=SR)
                feat_ms_list.append((time.perf_counter() - t0) * 1000.0)
                X = vec.reshape(1, -1)

                for mname, pipe in models.items():
                    ti = time.perf_counter()
                    prob_pb = float(pipe.predict_proba(X)[0, 1])
                    inf_ms_by_model[mname].append((time.perf_counter() - ti) * 1000.0)
                    pred = 1 if prob_pb >= 0.5 else 0
                    clip_probs[mname].append(prob_pb)
                    clip_preds[mname].append(pred)
                    if pred == true_is_pb:
                        in_sample_match[mname] += 1

            for mname in model_names:
                ps = np.asarray(clip_probs[mname], dtype=np.float64)
                within_clip_std[mname].append(float(np.std(ps)))
                if len(ps) > 1:
                    within_clip_adj_diff[mname].extend(np.abs(np.diff(ps)).tolist())
                    preds = clip_preds[mname]
                    flips_within_clip[mname] += sum(1 for a, b in zip(preds[:-1], preds[1:]) if a != b)

        cfg_res: Dict[str, Any] = {
            "window_sec": win_sec,
            "hop_sec": hop_sec,
            "overlap_pct": 75.0,
            "clips_evaluated": len(meta_rows) - insufficient_clips,
            "clips_insufficient_length": insufficient_clips,
            "total_windows": total_windows,
            "low_energy_windows": low_energy_windows,
            "low_energy_fraction": round(low_energy_windows / max(total_windows, 1), 4),
            "peak_norm_gain": {
                "all_median": round(float(np.median(peak_gains_all)), 3),
                "all_max": round(float(np.max(peak_gains_all)), 3),
                "low_energy_median": round(float(np.median(peak_gains_low_e)), 3) if peak_gains_low_e else None,
            },
            "latency_ms": {
                "feat_median": round(float(np.median(feat_ms_list)), 3),
                "feat_p95": round(float(np.percentile(feat_ms_list, 95)), 3),
            },
            "models": {},
        }

        for mname in model_names:
            cfg_res["models"][mname] = {
                "in_sample_window_match_rate": round(in_sample_match[mname] / max(total_windows, 1), 4),
                "mean_within_clip_prob_std": round(float(np.mean(within_clip_std[mname])), 4),
                "mean_abs_adj_prob_diff": round(float(np.mean(within_clip_adj_diff[mname])), 4) if within_clip_adj_diff[mname] else 0.0,
                "label_flips_total": flips_within_clip[mname],
                "inf_median_ms": round(float(np.median(inf_ms_by_model[mname])), 3),
            }

        summary["configs"][cfg_name] = cfg_res
        print(f"\n=== CONFIG {cfg_name} ({total_windows} windows, {insufficient_clips} short clips skipped) ===")
        print(
            f"  Low-energy windows (RMS<{LOW_ENERGY_RMS_THRESHOLD}): {low_energy_windows} ({cfg_res['low_energy_fraction']:.2%}) | "
            f"peak_gain med={cfg_res['peak_norm_gain']['all_median']}, max={cfg_res['peak_norm_gain']['all_max']}"
        )
        print(
            f"  Feature latency: median={cfg_res['latency_ms']['feat_median']:.2f} ms, "
            f"p95={cfg_res['latency_ms']['feat_p95']:.2f} ms"
        )
        for mname, md in cfg_res["models"].items():
            print(
                f"  {mname:20s}: match={md['in_sample_window_match_rate']:.4f}, "
                f"std={md['mean_within_clip_prob_std']:.4f}, adj_diff={md['mean_abs_adj_prob_diff']:.4f}, "
                f"flips={md['label_flips_total']}, inf_med={md['inf_median_ms']:.2f}ms"
            )

    out_json = OUT_DIR / "window_experiment_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWROTE: {out_json}")


if __name__ == "__main__":
    main()
