"""Matched-encoder subset diagnostic experiment (pair_023 through pair_045).

Reuses the verified purely acoustic native-48kHz feature matrix from
`experiments/replay_pilot/pilot_features_48k.npz` and selects ONLY the 23 pairs
(`46` recordings) where LIVE and PLAYBACK share identical encoder (`Lavf62.12.104`),
sample rate (`48000 Hz`), bit depth (`PCM_16`), and channel count (`2`).

Saves all outputs separately under `experiments/replay_pilot_matched_subset/`.
Does NOT modify WAV files, metadata.csv, existing pilot artifacts, or production code.

IMPORTANT:
- Strictly an offline diagnostic experiment, NOT production validation.
- Separate capture-session windows and single playback device (`laptop_speaker`)
  confounding remain unresolved.
"""

import csv
import json
import pathlib
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
METADATA_PATH = PROJECT_ROOT / "datasets" / "metadata.csv"
PILOT_NPZ = PROJECT_ROOT / "experiments" / "replay_pilot" / "pilot_features_48k.npz"
PILOT_RESULTS = PROJECT_ROOT / "experiments" / "replay_pilot" / "pilot_results.json"
OUT_DIR = pathlib.Path(__file__).resolve().parent


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thresholds[idx])


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    eer, eer_thr = compute_eer(y_true, y_prob)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "eer": eer,
        "eer_threshold": eer_thr,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_playback_rate_on_live": float(fp / max(tn + fp, 1)),
        "false_live_rate_on_playback": float(fn / max(tp + fn, 1)),
        "confusion_matrix": {
            "tn_live": int(tn),
            "fp_live_as_pb": int(fp),
            "fn_pb_as_live": int(fn),
            "tp_pb": int(tp),
        },
        "threshold": float(threshold),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify target pairs against metadata.csv
    with METADATA_PATH.open("r", encoding="utf-8", newline="") as f:
        meta_rows = list(csv.DictReader(f))

    target_pairs = {f"pair_{i:03d}" for i in range(23, 46)}
    assert len(target_pairs) == 23

    selected_meta = [r for r in meta_rows if r["pair_id"] in target_pairs]
    assert len(selected_meta) == 46, f"Expected 46 rows, got {len(selected_meta)}"
    expected_ids = {r["recording_id"] for r in selected_meta}
    meta_by_id = {r["recording_id"]: r for r in selected_meta}

    # Verify technical uniformity in metadata
    for r in selected_meta:
        assert r["sample_rate"] == "48000"
        assert r["bit_depth"] == "PCM_16"
        assert r["channels"] == "2"

    # 2. Load existing pilot feature cache and verify exact mapping
    npz = np.load(str(PILOT_NPZ), allow_pickle=False)
    X_all = npz["X"]
    y_all = npz["y"]
    g_all = np.asarray([str(x) for x in npz["groups"]])
    rec_all = np.asarray([str(x) for x in npz["rec_ids"]])
    fnames = [str(x) for x in npz["feature_names"]]

    # Verify zero shortcut metadata feature names
    suspect_terms = ["time", "date", "mtime", "ctime", "enc", "isft", "lavf", "chan", "size", "dur", "path", "session"]
    bad_feats = [n for n in fnames if any(t in n.lower() for t in suspect_terms)]
    assert not bad_feats, f"Unexpected shortcut features found: {bad_feats}"

    mask = np.isin(g_all, list(target_pairs))
    X = X_all[mask]
    y = y_all[mask]
    g = g_all[mask]
    rec_ids = rec_all[mask]

    assert X.shape[0] == 46, f"Expected 46 rows, got {X.shape[0]}"
    assert set(rec_ids) == expected_ids, "Recording ID mismatch against metadata.csv!"
    assert int((y == 0).sum()) == 23 and int((y == 1).sum()) == 23
    assert len(set(g)) == 23

    # Cross-check label alignment with metadata.csv
    for rid, yv, gv in zip(rec_ids, y, g):
        mr = meta_by_id[rid]
        assert mr["pair_id"] == gv
        expected_y = 1 if mr["label"] == "PLAYBACK" else 0
        assert int(yv) == expected_y

    print(f"Verified subset: X={X.shape}, LIVE={(y==0).sum()}, PLAYBACK={(y==1).sum()}, pairs={len(set(g))}")

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
        ]),
        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=1.0, kernel="rbf", probability=True, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
        ]),
    }

    gkf = GroupKFold(n_splits=5)
    orig_results = json.loads(PILOT_RESULTS.read_text(encoding="utf-8"))

    results: Dict[str, object] = {
        "experiment_type": "MATCHED_ENCODER_SUBSET_DIAGNOSTIC_ONLY",
        "not_production_validated": True,
        "subset": {
            "pairs": "pair_023 through pair_045",
            "num_pairs": 23,
            "num_recordings": 46,
            "num_live": 23,
            "num_playback": 23,
            "encoder_isft": "Lavf62.12.104 (matched across all 46 files)",
            "sample_rate_hz": 48000,
            "bit_depth": "PCM_16",
            "raw_channels": 2,
            "num_features": int(X.shape[1]),
        },
        "limitations": [
            "Small sample size: only 23 pairs (46 recordings), ~4-5 pairs per validation fold — higher metric variance than the 45-pair pilot.",
            "Separate capture-session LastWriteTime windows (LIVE 14:09-14:30 vs PLAYBACK 18:26-18:42) remain unresolved.",
            "Single playback device (laptop_speaker) remains unresolved; cross-device generalization is untested.",
            "Diagnostic only: does not establish real-world live-vs-playback accuracy.",
        ],
        "cv_scheme": "GroupKFold(n_splits=5) grouped strictly by pair_id",
        "models": {},
    }

    oof_csv_rows: List[Dict[str, object]] = []

    for name, pipe in models.items():
        oof_prob = np.zeros(len(y), dtype=np.float64)
        oof_fold = np.zeros(len(y), dtype=int)
        fold_metrics: List[Dict[str, object]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=g), start=1):
            train_pairs = set(g[train_idx])
            val_pairs = set(g[val_idx])
            assert train_pairs.isdisjoint(val_pairs), "Pair leakage detected!"

            pipe.fit(X[train_idx], y[train_idx])
            probs = pipe.predict_proba(X[val_idx])[:, 1]
            oof_prob[val_idx] = probs
            oof_fold[val_idx] = fold_idx

            fm = evaluate_predictions(y[val_idx], probs, threshold=0.5)
            fm["fold"] = fold_idx
            fm["num_val_pairs"] = len(val_pairs)
            fm["val_pairs"] = sorted(val_pairs)
            fold_metrics.append(fm)

        for idx in range(len(y)):
            oof_csv_rows.append(
                {
                    "model": name,
                    "recording_id": str(rec_ids[idx]),
                    "pair_id": str(g[idx]),
                    "y_true": int(y[idx]),
                    "y_prob": f"{oof_prob[idx]:.6f}",
                    "fold": int(oof_fold[idx]),
                }
            )

        oof_metrics = evaluate_predictions(y, oof_prob, threshold=0.5)
        orig_oof = orig_results["models"][name]["out_of_fold"]
        results["models"][name] = {
            "out_of_fold": oof_metrics,
            "comparison_vs_45_pair_pilot": {
                "pilot_45_roc_auc": orig_oof["roc_auc"],
                "subset_23_roc_auc": oof_metrics["roc_auc"],
                "pilot_45_eer": orig_oof["eer"],
                "subset_23_eer": oof_metrics["eer"],
                "pilot_45_f1": orig_oof["f1"],
                "subset_23_f1": oof_metrics["f1"],
                "pilot_45_fpr": orig_oof["false_playback_rate_on_live"],
                "subset_23_fpr": oof_metrics["false_playback_rate_on_live"],
                "pilot_45_fnr": orig_oof["false_live_rate_on_playback"],
                "subset_23_fnr": oof_metrics["false_live_rate_on_playback"],
            },
            "folds": fold_metrics,
        }

        print(f"\n=== {name} (23 matched pairs, 5-fold GroupKFold OOF) ===")
        print(
            f"  ROC-AUC={oof_metrics['roc_auc']:.4f} | EER={oof_metrics['eer']:.4f} | "
            f"Prec={oof_metrics['precision']:.4f} | Rec={oof_metrics['recall']:.4f} | F1={oof_metrics['f1']:.4f}"
        )
        print(
            f"  FPR(live->pb)={oof_metrics['false_playback_rate_on_live']:.4f} | "
            f"FNR(pb->live)={oof_metrics['false_live_rate_on_playback']:.4f}"
        )
        print(f"  OOF CM: {oof_metrics['confusion_matrix']}")
        for fm in fold_metrics:
            print(
                f"    Fold {fm['fold']} ({fm['num_val_pairs']} pairs): "
                f"AUC={fm['roc_auc']:.4f}, EER={fm['eer']:.4f}, F1={fm['f1']:.4f}, CM={fm['confusion_matrix']}"
            )

    # Save JSON metrics and per-recording OOF CSV
    json_path = OUT_DIR / "matched_subset_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "matched_subset_oof_predictions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "recording_id", "pair_id", "y_true", "y_prob", "fold"])
        w.writeheader()
        w.writerows(oof_csv_rows)

    print(f"\nSaved diagnostic artifacts to: {OUT_DIR}")


if __name__ == "__main__":
    main()
