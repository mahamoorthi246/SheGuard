"""Isolated 6-second window-matched ReplayOODGuard calibration experiment.

EXPERIMENTAL ONLY — does NOT replace `pilot_features_48k.npz`, does NOT modify
frozen phone models, thresholds, OOD guard code, or production audio modules.
"""

import csv
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

PILOT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = PILOT_DIR.parent.parent
REALTIME_DIR = PILOT_DIR / "realtime"

if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from microphone_stream import LiveMicrophoneProcessor  # noqa: E402
from ood_guard import ReplayOODGuard  # noqa: E402
from streaming_simulator import (  # noqa: E402
    StreamingConfig,
    StreamingReplaySimulator,
    load_frozen_pilot_models,
)
from train_replay_pilot import extract_replay_features_from_array  # noqa: E402

MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata.csv"
OUT_NPZ_PATH = PILOT_DIR / "pilot_features_48k_6s_ref.npz"
OUT_JSON_PATH = PILOT_DIR / "ood_6s_calibration_results.json"
AMD_OOD_PATH = PROJECT_ROOT / "datasets" / "amd_wasapi" / "playback" / "amd_pb_009.wav"

HELD_OUT_PAIR_IDS: Tuple[str, ...] = (
    "pair_001",
    "pair_007",
    "pair_014",
    "pair_020",
    "pair_023",
    "pair_029",
    "pair_035",
    "pair_040",
    "pair_045",
)


def load_phone_splits(
    manifest_path: pathlib.Path = MANIFEST_PATH,
    held_out_pairs: Tuple[str, ...] = HELD_OUT_PAIR_IDS,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Split phone metadata strictly by pair_id BEFORE any windowing."""
    held_set = set(held_out_pairs)
    with open(manifest_path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    train_rows = [r for r in rows if r["pair_id"] not in held_set]
    test_rows = [r for r in rows if r["pair_id"] in held_set]

    train_pairs = {r["pair_id"] for r in train_rows}
    test_pairs = {r["pair_id"] for r in test_rows}
    train_recs = {r["recording_id"] for r in train_rows}
    test_recs = {r["recording_id"] for r in test_rows}

    assert train_pairs.isdisjoint(test_pairs), "Pair leakage detected!"
    assert train_recs.isdisjoint(test_recs), "Recording leakage detected!"
    assert len(train_pairs) == 36 and len(train_rows) == 72
    assert len(test_pairs) == 9 and len(test_rows) == 18
    return train_rows, test_rows


def build_6s_reference(
    train_rows: List[Dict[str, str]],
    cfg: StreamingConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Extract 6s / 1.5s hop features from training pairs only (non-gated windows)."""
    win_n = cfg.window_samples
    hop_n = cfg.hop_samples
    vecs: List[np.ndarray] = []
    ys: List[int] = []
    pids: List[str] = []
    rids: List[str] = []
    starts: List[float] = []
    fnames: List[str] = []

    for r in train_rows:
        wav_path = PROJECT_ROOT / r["file_path"]
        raw, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        assert sr == cfg.sample_rate, f"Unexpected SR {sr} on {wav_path}"
        mono = np.mean(raw, axis=1, dtype=np.float32)
        y = 0 if r["label"] == "LIVE" else 1

        for start in range(0, mono.shape[0] - win_n + 1, hop_n):
            w = mono[start : start + win_n]
            rms = float(np.sqrt(np.mean(np.square(w, dtype=np.float64))))
            if rms < cfg.rms_threshold:
                continue
            vec, names = extract_replay_features_from_array(w, sr=sr)
            if not np.all(np.isfinite(vec)):
                continue
            if not fnames:
                fnames = list(names)
            vecs.append(np.asarray(vec, dtype=np.float64))
            ys.append(y)
            pids.append(r["pair_id"])
            rids.append(r["recording_id"])
            starts.append(float(start) / float(sr))

    return (
        np.vstack(vecs),
        np.asarray(ys, dtype=np.int64),
        np.asarray(pids),
        np.asarray(rids),
        np.asarray(starts, dtype=np.float64),
        fnames,
    )


def evaluate_via_guarded_processor(
    mono: np.ndarray,
    cfg: StreamingConfig,
    models: Dict[str, Any],
    guard: ReplayOODGuard,
) -> List[Dict[str, Any]]:
    """Run one waveform through the actual LiveMicrophoneProcessor guarded path."""
    sim = StreamingReplaySimulator(config=cfg, models=models)
    proc = LiveMicrophoneProcessor(config=cfg, simulator=sim, ood_guard=guard)
    events: List[Dict[str, Any]] = []
    for offset in range(0, mono.shape[0], cfg.chunk_samples):
        chunk = mono[offset : offset + cfg.chunk_samples].reshape(-1, 1)
        proc.audio_callback(chunk, chunk.shape[0], None, None)
        events.extend(proc.process_pending_once())
    return events


def main() -> int:
    cfg = StreamingConfig()  # Unchanged defaults: 48kHz, 6s, 1.5s, rms=0.015, smooth=4
    train_rows, test_rows = load_phone_splits()

    print("Extracting 6s/1.5s reference windows from 36 train pairs (72 recordings)...")
    X, y, pids, rids, starts, fnames = build_6s_reference(train_rows, cfg)
    print(f"Reference windows: X={X.shape}, LIVE={(y==0).sum()}, PB={(y==1).sum()}")

    np.savez(
        str(OUT_NPZ_PATH),
        X=X,
        y=y,
        pair_ids=pids,
        recording_ids=rids,
        window_starts_sec=starts,
        feature_names=np.asarray(fnames),
        held_out_pair_ids=np.asarray(HELD_OUT_PAIR_IDS),
        label=np.asarray("EXPERIMENTAL_6S_OOD_REF_ONLY"),
    )
    print(f"Saved experimental reference: {OUT_NPZ_PATH}")

    # Load unchanged guard thresholds against the new 6s reference
    guard = ReplayOODGuard.from_npz(str(OUT_NPZ_PATH))
    models = load_frozen_pilot_models()

    # Leakage double-check
    ref_rec_set = set(str(x) for x in rids)
    test_rec_set = {r["recording_id"] for r in test_rows}
    assert ref_rec_set.isdisjoint(test_rec_set), "LEAKAGE: test recording in reference!"

    counts = {
        "PHONE_LIVE": {"total": 0, "gated": 0, "ood": 0, "pred_live": 0, "pred_pb": 0, "pred_uncertain_id": 0},
        "PHONE_PLAYBACK": {"total": 0, "gated": 0, "ood": 0, "pred_live": 0, "pred_pb": 0, "pred_uncertain_id": 0},
        "AMD_OOD": {"total": 0, "gated": 0, "ood": 0, "pred_live": 0, "pred_pb": 0, "pred_uncertain_id": 0},
        "SILENCE": {"total": 0, "gated": 0, "ood": 0, "pred_live": 0, "pred_pb": 0, "pred_uncertain_id": 0},
    }
    bypass_violations = 0
    max_z_stats: Dict[str, List[float]] = {k: [] for k in counts}
    rms_z_stats: Dict[str, List[float]] = {k: [] for k in counts}
    per_file_results: List[Dict[str, Any]] = []

    def record_eval(group: str, label_name: str, mono: np.ndarray) -> None:
        nonlocal bypass_violations
        events = evaluate_via_guarded_processor(mono, cfg, models, guard)
        file_wins = []
        for ev in events:
            counts[group]["total"] += 1
            gated = bool(ev.get("gated_low_energy", False))
            ood_flag = bool(ev.get("ood_flagged", False))
            ood = ev.get("ood") or {}
            lr = ev.get("logistic_regression")
            rf = ev.get("random_forest")
            svm = ev.get("rbf_svm_diagnostic")
            bypassed = (lr is None and rf is None and svm is None)
            lbl = ev.get("smoothed_label")
            if ood.get("max_abs_z") is not None:
                max_z_stats[group].append(float(ood["max_abs_z"]))
                rms_z_stats[group].append(float(ood["rms_z"]))

            if gated:
                counts[group]["gated"] += 1
                if not bypassed or lbl != "UNCERTAIN":
                    bypass_violations += 1
            elif ood_flag:
                counts[group]["ood"] += 1
                if not bypassed or lbl != "UNCERTAIN":
                    bypass_violations += 1
            else:
                if lbl == "LIVE_LIKELY":
                    counts[group]["pred_live"] += 1
                elif lbl == "PLAYBACK_LIKELY":
                    counts[group]["pred_pb"] += 1
                else:
                    counts[group]["pred_uncertain_id"] += 1

            file_wins.append({
                "window_index": ev["window_index"],
                "start_sec": ev["start_sec"],
                "end_sec": ev["end_sec"],
                "rms": ev["rms"],
                "gated": gated,
                "ood": ood_flag,
                "max_abs_z": ood.get("max_abs_z"),
                "rms_z": ood.get("rms_z"),
                "raw_label": ev["primary_label"],
                "final_label": lbl,
                "bypassed": bypassed,
            })
        per_file_results.append({"group": group, "name": label_name, "windows": file_wins})

    for r in test_rows:
        wav_path = PROJECT_ROOT / r["file_path"]
        raw, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = np.mean(raw, axis=1, dtype=np.float32)
        grp = "PHONE_LIVE" if r["label"] == "LIVE" else "PHONE_PLAYBACK"
        record_eval(grp, f"{r['recording_id']} ({r['file_path']})", mono)

    # AMD Pair009 playback as OOD
    amd_raw, amd_sr = sf.read(str(AMD_OOD_PATH), dtype="float32", always_2d=True)
    record_eval("AMD_OOD", "amd_pb_009 (datasets/amd_wasapi/playback/amd_pb_009.wav)", np.mean(amd_raw, axis=1, dtype=np.float32))

    # Synthetic 8s silence as RMS-gated
    record_eval("SILENCE", "<synthetic 8s amplitude=1e-4>", np.full(cfg.sample_rate * 8, 1e-4, dtype=np.float32))

    def z_summary(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"count": 0}
        a = np.asarray(vals, dtype=np.float64)
        return {"count": int(a.size), "min": round(float(a.min()), 3), "median": round(float(np.median(a)), 3), "max": round(float(a.max()), 3)}

    report = {
        "experiment": "ISOLATED_6S_WINDOW_MATCHED_OOD_CALIBRATION",
        "experimental_only": True,
        "thresholds_unchanged": {
            "rms_threshold": cfg.rms_threshold,
            "max_abs_z_threshold": guard.max_abs_z_threshold,
            "rms_z_threshold": guard.rms_z_threshold,
            "smoothing_windows": cfg.smoothing_windows,
        },
        "train_pair_ids": sorted({r["pair_id"] for r in train_rows}),
        "train_recording_ids": sorted({r["recording_id"] for r in train_rows}),
        "test_pair_ids": list(HELD_OUT_PAIR_IDS),
        "test_recording_ids": sorted({r["recording_id"] for r in test_rows}),
        "leakage_free_verified": True,
        "reference_windows": int(X.shape[0]),
        "bypass_violations": int(bypass_violations),
        "counts": counts,
        "ood_score_summaries": {
            grp: {"max_abs_z": z_summary(max_z_stats[grp]), "rms_z": z_summary(rms_z_stats[grp])}
            for grp in counts
        },
        "per_file_results": per_file_results,
        "limitations": [
            "Frozen phone models were previously fit on ALL 45 phone pairs (full clips), so held-out phone predictions are NOT out-of-sample model accuracy — this experiment evaluates ReplayOODGuard calibration only.",
            "Phone dataset remains session-confounded (separate LIVE/PLAYBACK sessions, single laptop_speaker).",
            "Experimental reference artifact only; does NOT replace pilot_features_48k.npz.",
        ],
    }

    with open(OUT_JSON_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    print("\n=== SUMMARY COUNTS ===")
    for grp, c in counts.items():
        print(f"  {grp:15s}: {c} | max|z|={report['ood_score_summaries'][grp]['max_abs_z']} | rms_z={report['ood_score_summaries'][grp]['rms_z']}")
    print(f"\nBypass violations: {bypass_violations}")
    print(f"Leakage-free verified: {report['leakage_free_verified']}")
    print(f"Saved JSON report: {OUT_JSON_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
