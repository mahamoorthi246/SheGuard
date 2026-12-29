"""Isolated, leakage-free 6-second window classifier validation (Original Task 11).

Uses ONLY the 36 training pairs from `ood_6s_calibration_results.json` (331 6s windows
in `pilot_features_48k_6s_ref.npz`) to fit NEW experimental LR and RF models
(plus RBF-SVM diagnostic stub required by StreamingReplaySimulator's dict shape).

Evaluates on the 9 held-out phone pairs, AMD Pair009 playback (OOD), and synthetic
silence through the actual guarded `LiveMicrophoneProcessor` path.

Never modifies frozen pilot models, production code, thresholds, or datasets.
"""

import csv
import json
import pathlib
import sys
from typing import Any, Dict, List

import joblib
import numpy as np
import soundfile as sf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

OUT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = OUT_DIR.parent.parent
PILOT_DIR = PROJECT_ROOT / "experiments" / "replay_pilot"
REALTIME_DIR = PILOT_DIR / "realtime"

if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from microphone_stream import LiveMicrophoneProcessor  # noqa: E402
from ood_guard import ReplayOODGuard  # noqa: E402
from streaming_simulator import StreamingConfig, StreamingReplaySimulator  # noqa: E402

CAL_JSON_PATH = PILOT_DIR / "ood_6s_calibration_results.json"
REF_6S_NPZ_PATH = PILOT_DIR / "pilot_features_48k_6s_ref.npz"
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata.csv"
AMD_OOD_PATH = PROJECT_ROOT / "datasets" / "amd_wasapi" / "playback" / "amd_pb_009.wav"
RESULTS_JSON_PATH = OUT_DIR / "val_6s_results.json"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = json.loads(CAL_JSON_PATH.read_text(encoding="utf-8"))
    train_pairs = set(cal["train_pair_ids"])
    test_pairs = set(cal["test_pair_ids"])
    train_recs = set(cal["train_recording_ids"])
    test_recs = set(cal["test_recording_ids"])

    assert train_pairs.isdisjoint(test_pairs), "Pair leakage between train and test!"
    assert train_recs.isdisjoint(test_recs), "Recording leakage between train and test!"

    ref = np.load(str(REF_6S_NPZ_PATH), allow_pickle=False)
    X_tr = np.asarray(ref["X"], dtype=np.float64)
    y_tr = np.asarray(ref["y"], dtype=np.int64)
    pids_tr = [str(p) for p in ref["pair_ids"]]
    rids_tr = [str(r) for r in ref["recording_ids"]]

    assert set(pids_tr).isdisjoint(test_pairs), "LEAKAGE: test pair inside 6s training NPZ!"
    assert set(rids_tr).isdisjoint(test_recs), "LEAKAGE: test recording inside 6s training NPZ!"
    assert set(pids_tr) == train_pairs

    print(f"Training NEW experimental 6s models on X={X_tr.shape} (LIVE={(y_tr==0).sum()}, PB={(y_tr==1).sum()})...")
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
    ])
    lr_pipe.fit(X_tr, y_tr)
    rf_pipe.fit(X_tr, y_tr)
    svm_pipe.fit(X_tr, y_tr)

    joblib.dump({"pipeline": lr_pipe, "experimental_only": True}, str(OUT_DIR / "exp_6s_logistic_regression.joblib"))
    joblib.dump({"pipeline": rf_pipe, "experimental_only": True}, str(OUT_DIR / "exp_6s_random_forest.joblib"))
    joblib.dump({"pipeline": svm_pipe, "experimental_only": True}, str(OUT_DIR / "exp_6s_rbf_svm_diag.joblib"))

    models = {
        "logistic_regression": {"pipeline": lr_pipe},
        "random_forest": {"pipeline": rf_pipe},
        "rbf_svm": {"pipeline": svm_pipe},
    }

    cfg = StreamingConfig()  # Unchanged defaults
    guard = ReplayOODGuard.from_npz(str(REF_6S_NPZ_PATH))  # Unchanged thresholds: max|z|=6.0, rms_z=2.5

    def run_guarded(mono: np.ndarray) -> List[Dict[str, Any]]:
        sim = StreamingReplaySimulator(config=cfg, models=models)
        proc = LiveMicrophoneProcessor(config=cfg, simulator=sim, ood_guard=guard)
        events: List[Dict[str, Any]] = []
        for offset in range(0, mono.shape[0], cfg.chunk_samples):
            chunk = mono[offset : offset + cfg.chunk_samples].reshape(-1, 1)
            proc.audio_callback(chunk, chunk.shape[0], None, None)
            events.extend(proc.process_pending_once())
        return events

    with open(MANIFEST_PATH, "r", newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))
    held_rows = [r for r in all_rows if r["pair_id"] in test_pairs]
    assert len(held_rows) == 18

    # Evaluate held-out phone pairs
    y_true_bin: List[int] = []
    y_pred_bin: List[int] = []
    cm = {"tn_live": 0, "fp_live_as_pb": 0, "fn_pb_as_live": 0, "tp_pb": 0, "uncertain_live": 0, "uncertain_pb": 0}
    phone_max_z: List[float] = []
    phone_rms_z: List[float] = []
    bypass_violations = 0
    per_pair: Dict[str, Dict[str, Any]] = {}

    for r in held_rows:
        pid = r["pair_id"]
        role = r["label"]
        if pid not in per_pair:
            per_pair[pid] = {}
        raw, sr = sf.read(str(PROJECT_ROOT / r["file_path"]), dtype="float32", always_2d=True)
        mono = np.mean(raw, axis=1, dtype=np.float32)
        events = run_guarded(mono)

        role_stats = {"total": len(events), "live": 0, "pb": 0, "uncertain": 0, "ood": 0, "gated": 0, "lr_pb": 0, "rf_pb": 0}
        for ev in events:
            gated = bool(ev.get("gated_low_energy", False))
            ood_flag = bool(ev.get("ood_flagged", False))
            ood = ev.get("ood") or {}
            lr = ev.get("logistic_regression")
            rf = ev.get("random_forest")
            svm = ev.get("rbf_svm_diagnostic")
            bypassed = (lr is None and rf is None and svm is None)
            lbl = ev.get("smoothed_label")
            if ood.get("max_abs_z") is not None:
                phone_max_z.append(float(ood["max_abs_z"]))
                phone_rms_z.append(float(ood["rms_z"]))

            if lr and lr["pred"] == "PLAYBACK":
                role_stats["lr_pb"] += 1
            if rf and rf["pred"] == "PLAYBACK":
                role_stats["rf_pb"] += 1

            if gated or ood_flag:
                if not bypassed or lbl != "UNCERTAIN":
                    bypass_violations += 1
                role_stats["gated" if gated else "ood"] += 1
                role_stats["uncertain"] += 1
                if role == "LIVE":
                    cm["uncertain_live"] += 1
                else:
                    cm["uncertain_pb"] += 1
                continue

            if lbl == "LIVE_LIKELY":
                role_stats["live"] += 1
                y_true_bin.append(0 if role == "LIVE" else 1)
                y_pred_bin.append(0)
                if role == "LIVE":
                    cm["tn_live"] += 1
                else:
                    cm["fn_pb_as_live"] += 1
            elif lbl == "PLAYBACK_LIKELY":
                role_stats["pb"] += 1
                y_true_bin.append(0 if role == "LIVE" else 1)
                y_pred_bin.append(1)
                if role == "PLAYBACK":
                    cm["tp_pb"] += 1
                else:
                    cm["fp_live_as_pb"] += 1
            else:
                role_stats["uncertain"] += 1
                if role == "LIVE":
                    cm["uncertain_live"] += 1
                else:
                    cm["uncertain_pb"] += 1

        per_pair[pid][role] = role_stats

    prec = float(precision_score(y_true_bin, y_pred_bin, zero_division=0)) if y_true_bin else 0.0
    rec = float(recall_score(y_true_bin, y_pred_bin, zero_division=0)) if y_true_bin else 0.0
    f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0)) if y_true_bin else 0.0

    # AMD OOD test
    amd_raw, _ = sf.read(str(AMD_OOD_PATH), dtype="float32", always_2d=True)
    amd_events = run_guarded(np.mean(amd_raw, axis=1, dtype=np.float32))
    amd_ood = sum(1 for e in amd_events if e.get("ood_flagged"))
    amd_unc = sum(1 for e in amd_events if e.get("smoothed_label") == "UNCERTAIN")
    for e in amd_events:
        if e.get("ood_flagged") and (e.get("logistic_regression") is not None or e.get("random_forest") is not None or e.get("rbf_svm_diagnostic") is not None):
            bypass_violations += 1

    # Synthetic silence test
    sil_events = run_guarded(np.full(cfg.sample_rate * 8, 1e-4, dtype=np.float32))
    sil_gated = sum(1 for e in sil_events if e.get("gated_low_energy"))
    sil_unc = sum(1 for e in sil_events if e.get("smoothed_label") == "UNCERTAIN")

    report = {
        "experiment": "ISOLATED_36_9_LEAKAGE_FREE_6S_VALIDATION",
        "not_production_ready": True,
        "train_pairs": 36,
        "train_windows": int(X_tr.shape[0]),
        "held_out_pairs": sorted(test_pairs),
        "held_out_recordings": 18,
        "leakage_free_verified": True,
        "thresholds_unchanged": {
            "rms_threshold": cfg.rms_threshold,
            "max_abs_z_threshold": guard.max_abs_z_threshold,
            "rms_z_threshold": guard.rms_z_threshold,
            "smoothing_windows": cfg.smoothing_windows,
        },
        "held_out_phone_metrics": {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "classified_windows": len(y_true_bin),
            "confusion_matrix": cm,
        },
        "phone_ood_scores": {
            "max_abs_z_min": round(float(min(phone_max_z)), 3),
            "max_abs_z_max": round(float(max(phone_max_z)), 3),
            "rms_z_min": round(float(min(phone_rms_z)), 3),
            "rms_z_max": round(float(max(phone_rms_z)), 3),
        },
        "amd_ood_check": {
            "file": "datasets/amd_wasapi/playback/amd_pb_009.wav",
            "total": len(amd_events),
            "ood": amd_ood,
            "uncertain": amd_unc,
            "max_abs_z": [e["ood"]["max_abs_z"] for e in amd_events if e.get("ood")],
            "rms_z": [e["ood"]["rms_z"] for e in amd_events if e.get("ood")],
        },
        "silence_check": {
            "total": len(sil_events),
            "gated": sil_gated,
            "uncertain": sil_unc,
        },
        "bypass_violations": bypass_violations,
        "per_pair_results": {k: per_pair[k] for k in sorted(per_pair)},
        "limitations": [
            "Phone dataset remains session-confounded (separate LIVE/PLAYBACK sessions, single laptop_speaker).",
            "Single microphone domain (phone mic); AMD WASAPI remains out-of-domain and blocked by ReplayOODGuard.",
            "Not production ready — isolated offline validation only.",
        ],
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    print("\n=== HELD-OUT PHONE METRICS (9 pairs, 75 windows) ===")
    print(f"  Precision={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f} | CM={cm}")
    print(f"  Phone OOD scores: max|z|=[{min(phone_max_z):.3f}, {max(phone_max_z):.3f}], rms_z=[{min(phone_rms_z):.3f}, {max(phone_rms_z):.3f}]")
    print(f"\n=== AMD OOD CHECK === {report['amd_ood_check']}")
    print(f"=== SILENCE CHECK === {report['silence_check']}")
    print(f"=== BYPASS VIOLATIONS === {bypass_violations}")
    print("\n=== PER-PAIR RESULTS ===")
    for pid in sorted(per_pair):
        print(f"  {pid}: LIVE={per_pair[pid]['LIVE']} | PB={per_pair[pid]['PLAYBACK']}")
    print(f"\nSaved: {RESULTS_JSON_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
