"""Isolated AMD WASAPI replay pipeline smoke test.

Strictly `PIPELINE_SMOKE_TEST_ONLY — NOT A VALIDATED CLASSIFIER`.
Uses ONLY accepted clean pairs `amd_pair_006`, `amd_pair_008`, `amd_pair_009`,
and `amd_pair_010` from `datasets/amd_wasapi/metadata.csv`.

Never trains a classifier, never reports accuracy/precision/recall/F1, and never
modifies phone pilot models, phone OOD reference, original datasets, thresholds,
or production audio modules.
"""

import csv
import json
import pathlib
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf
from sklearn.preprocessing import StandardScaler

SMOKE_TEST_LABEL = "PIPELINE_SMOKE_TEST_ONLY — NOT A VALIDATED CLASSIFIER"
ACCEPTED_PAIR_IDS: Tuple[str, ...] = (
    "amd_pair_006",
    "amd_pair_008",
    "amd_pair_009",
    "amd_pair_010",
)

OUT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = OUT_DIR.parent.parent
PILOT_DIR = PROJECT_ROOT / "experiments" / "replay_pilot"
REALTIME_DIR = PILOT_DIR / "realtime"

if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from ood_guard import ReplayOODGuard  # noqa: E402
from train_replay_pilot import extract_replay_features_from_array  # noqa: E402

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "datasets" / "amd_wasapi" / "metadata.csv"
DEFAULT_NPZ_PATH = OUT_DIR / "amd_features_48k_smoke_test.npz"
DEFAULT_SUMMARY_PATH = OUT_DIR / "smoke_test_summary.json"
EXPECTED_FEATURE_DIM = 120
EXPECTED_SAMPLE_RATE = 48000


def load_accepted_recordings(
    manifest_path: pathlib.Path = DEFAULT_MANIFEST_PATH,
    allowed_pair_ids: Sequence[str] = ACCEPTED_PAIR_IDS,
    project_root: pathlib.Path = PROJECT_ROOT,
) -> List[Dict[str, str]]:
    """Return strictly allow-listed COMPLETE/OFF/OFF AMD WASAPI recordings."""
    allowed = tuple(allowed_pair_ids)
    with open(manifest_path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    by_id = {r["pair_id"]: r for r in rows}
    missing = [pid for pid in allowed if pid not in by_id]
    if missing:
        raise ValueError(f"Missing required accepted pair(s) in manifest: {missing}")

    records: List[Dict[str, str]] = []
    for pid in allowed:
        row = by_id[pid]
        if row.get("pair_status") != "COMPLETE":
            raise ValueError(f"Pair {pid} is not COMPLETE: {row.get('pair_status')}")
        if row.get("audio_enhancements_live") != "OFF" or row.get("audio_enhancements_playback") != "OFF":
            raise ValueError(f"Pair {pid} does not have matching OFF/OFF enhancements.")
        for label, col in (("LIVE", "live_file"), ("PLAYBACK", "playback_file")):
            rel_path = row[col]
            abs_path = project_root / rel_path
            if not abs_path.is_file():
                raise FileNotFoundError(f"WAV file not found: {abs_path}")
            records.append(
                {
                    "recording_id": abs_path.stem,
                    "pair_id": pid,
                    "label": label,
                    "y": "0" if label == "LIVE" else "1",
                    "file_path": rel_path,
                    "abs_path": str(abs_path),
                }
            )
    return records


def extract_amd_feature_matrix(
    records: Sequence[Dict[str, str]],
    expected_sr: int = EXPECTED_SAMPLE_RATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Extract the unchanged 120-d replay features for each accepted recording."""
    vectors: List[np.ndarray] = []
    labels: List[int] = []
    pair_ids: List[str] = []
    rec_ids: List[str] = []
    feature_names: List[str] = []

    for rec in records:
        raw, sr = sf.read(rec["abs_path"], dtype="float32", always_2d=True)
        if sr != expected_sr:
            raise ValueError(f"Expected {expected_sr} Hz for {rec['abs_path']}, got {sr} Hz.")
        mono = np.mean(raw, axis=1, dtype=np.float32)
        vec, names = extract_replay_features_from_array(mono, sr=sr)
        if vec.shape != (EXPECTED_FEATURE_DIM,):
            raise ValueError(
                f"Expected feature vector shape ({EXPECTED_FEATURE_DIM},), got {vec.shape}."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Non-finite feature value detected for {rec['recording_id']}.")
        if not feature_names:
            feature_names = list(names)
        elif list(names) != feature_names:
            raise ValueError(f"Feature name ordering mismatch for {rec['recording_id']}.")

        vectors.append(np.asarray(vec, dtype=np.float64))
        labels.append(int(rec["y"]))
        pair_ids.append(rec["pair_id"])
        rec_ids.append(rec["recording_id"])

    return (
        np.vstack(vectors),
        np.asarray(labels, dtype=np.int64),
        np.asarray(pair_ids),
        np.asarray(rec_ids),
        feature_names,
    )


def build_leave_one_pair_out_splits(
    pair_ids: Sequence[str],
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Build deterministic Leave-One-Pair-Out (LOPO) train/test index splits."""
    groups = np.asarray(pair_ids)
    unique_pairs = sorted(set(str(p) for p in groups))
    splits: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for held_out in unique_pairs:
        test_mask = groups == held_out
        train_idx = np.flatnonzero(~test_mask)
        test_idx = np.flatnonzero(test_mask)
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError(f"Invalid LOPO split for pair {held_out}.")
        # Hard guard against pair leakage.
        overlap = set(groups[train_idx]).intersection(set(groups[test_idx]))
        if overlap:
            raise RuntimeError(f"Pair leakage detected: {overlap}")
        splits.append((held_out, train_idx, test_idx))
    return splits


def run_lopo_scaler_smoke_test(
    X: np.ndarray,
    pair_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    """Fit StandardScaler strictly inside each LOPO training fold (no classifier trained)."""
    fold_reports: List[Dict[str, Any]] = []
    splits = build_leave_one_pair_out_splits(pair_ids)
    groups = np.asarray(pair_ids)

    for fold_idx, (held_out, train_idx, test_idx) in enumerate(splits):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X[train_idx])
        X_test_scaled = scaler.transform(X[test_idx])

        if not np.all(np.isfinite(X_train_scaled)) or not np.all(np.isfinite(X_test_scaled)):
            raise ValueError(f"Non-finite scaled features in fold {fold_idx} ({held_out}).")

        fold_reports.append(
            {
                "fold": fold_idx,
                "held_out_pair_id": held_out,
                "train_pair_ids": sorted(set(str(p) for p in groups[train_idx])),
                "test_pair_ids": sorted(set(str(p) for p in groups[test_idx])),
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "scaler_mean_first3": [round(float(v), 6) for v in scaler.mean_[:3]],
                "scaler_scale_first3": [round(float(v), 6) for v in scaler.scale_[:3]],
                "train_scaled_max_abs_mean": float(np.max(np.abs(X_train_scaled.mean(axis=0)))),
                "test_scaled_finite": bool(np.all(np.isfinite(X_test_scaled))),
            }
        )
    return fold_reports


def save_smoke_test_artifacts(
    X: np.ndarray,
    y: np.ndarray,
    pair_ids: np.ndarray,
    rec_ids: np.ndarray,
    feature_names: Sequence[str],
    fold_reports: Sequence[Dict[str, Any]],
    npz_path: pathlib.Path = DEFAULT_NPZ_PATH,
    summary_path: pathlib.Path = DEFAULT_SUMMARY_PATH,
) -> Dict[str, Any]:
    """Serialize isolated AMD smoke-test reference NPZ and JSON summary."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(npz_path),
        X=np.asarray(X, dtype=np.float64),
        y=np.asarray(y, dtype=np.int64),
        pair_ids=np.asarray(pair_ids),
        recording_ids=np.asarray(rec_ids),
        feature_names=np.asarray(list(feature_names)),
        label=np.asarray(SMOKE_TEST_LABEL),
    )

    # Round-trip check with existing ReplayOODGuard (read-only usage).
    guard = ReplayOODGuard.from_npz(str(npz_path))
    sample_check = guard.assess(X[0])

    summary: Dict[str, Any] = {
        "status_label": SMOKE_TEST_LABEL,
        "classifier_trained": False,
        "accepted_pair_ids": list(ACCEPTED_PAIR_IDS),
        "num_recordings": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "sample_rate": EXPECTED_SAMPLE_RATE,
        "num_lopo_folds": int(len(fold_reports)),
        "artifact_npz": npz_path.as_posix(),
        "ood_round_trip_check": {
            "guard_feature_dim": int(guard.train_mean.shape[0]),
            "max_abs_z_threshold": float(guard.max_abs_z_threshold),
            "rms_z_threshold": float(guard.rms_z_threshold),
            "sample_0_is_ood": bool(sample_check["is_ood"]),
            "sample_0_max_abs_z": float(sample_check["max_abs_z"]),
            "sample_0_rms_z": float(sample_check["rms_z"]),
        },
        "lopo_folds": list(fold_reports),
        "limitations": (
            "Only 4 accepted pairs from a single playback device (phone_speaker), "
            "single distance (30cm), and single room (quiet_room). "
            "Pipeline smoke test only — no classifier trained and no generalization claims."
        ),
    }
    with open(summary_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    return summary


def main() -> int:
    records = load_accepted_recordings()
    X, y, pair_ids, rec_ids, feature_names = extract_amd_feature_matrix(records)
    fold_reports = run_lopo_scaler_smoke_test(X, pair_ids)
    summary = save_smoke_test_artifacts(
        X=X,
        y=y,
        pair_ids=pair_ids,
        rec_ids=rec_ids,
        feature_names=feature_names,
        fold_reports=fold_reports,
    )
    print(summary["status_label"])
    print(f"Recordings: {summary['num_recordings']} | Features: {summary['num_features']} | LOPO folds: {summary['num_lopo_folds']}")
    print(f"Saved NPZ: {DEFAULT_NPZ_PATH}")
    print(f"Saved JSON: {DEFAULT_SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
