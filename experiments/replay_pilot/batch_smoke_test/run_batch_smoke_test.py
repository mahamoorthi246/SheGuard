"""Full 90-file batch inference smoke test using frozen replay pilot models.

IMPORTANT:
This is strictly an INFERENCE SMOKE TEST (testing runtime stability, latency,
error handling, and filename edge cases such as spaces). Because these 90 files
are the pilot training set, this is NOT an accuracy evaluation. Do NOT tune
thresholds or select a production winner from these outputs.
"""

import csv
import json
import pathlib
import sys
import time
from collections import Counter
from typing import Any, Dict, List

import numpy as np

OUT_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = OUT_DIR.parent
PROJECT_ROOT = PILOT_DIR.parent.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import predict_replay_pilot as prp  # noqa: E402


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = PROJECT_ROOT / "datasets" / "metadata.csv"

    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        meta_rows = list(csv.DictReader(f))

    assert len(meta_rows) == 90, f"Expected 90 rows in metadata.csv, got {len(meta_rows)}"

    models = prp._load_frozen_models()

    per_file_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    success_count = 0
    total_times: List[float] = []
    feat_times: List[float] = []
    space_files_verified: List[Dict[str, Any]] = []
    pred_dist: Dict[str, Counter] = {m: Counter() for m in models}

    t_batch_start = time.perf_counter()

    for r in meta_rows:
        wav_path = PROJECT_ROOT / r["file_path"]
        rec_id = r["recording_id"]
        pair_id = r["pair_id"]
        true_label = r["label"]
        has_space = " " in wav_path.name

        try:
            res = prp.predict_file(wav_path, models=models)
            success_count += 1
            feat_ms = float(res["feature_extraction_time_ms"])
            tot_ms = float(res["total_inference_time_ms"])
            feat_times.append(feat_ms)
            total_times.append(tot_ms)

            file_entry: Dict[str, Any] = {
                "recording_id": rec_id,
                "pair_id": pair_id,
                "true_label": true_label,
                "file_path": r["file_path"],
                "has_space_in_name": has_space,
                "status": "OK",
                "duration_sec": res["audio"]["duration_sec"],
                "channels": res["audio"]["channels"],
                "feature_extraction_time_ms": feat_ms,
                "total_inference_time_ms": tot_ms,
                "error": "",
            }
            for mname, mres in res["models"].items():
                pred_label = mres["predicted_label"]
                pred_dist[mname][(true_label, pred_label)] += 1
                file_entry[f"{mname}_pred"] = pred_label
                file_entry[f"{mname}_prob_live"] = mres["prob_live"]
                file_entry[f"{mname}_prob_playback"] = mres["prob_playback"]
                file_entry[f"{mname}_inf_ms"] = mres["inference_time_ms"]

            per_file_rows.append(file_entry)
            if has_space:
                space_files_verified.append(file_entry)

        except Exception as exc:
            err = {
                "recording_id": rec_id,
                "pair_id": pair_id,
                "true_label": true_label,
                "file_path": r["file_path"],
                "has_space_in_name": has_space,
                "status": "ERROR",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            errors.append(err)
            per_file_rows.append(err)

    batch_elapsed_sec = time.perf_counter() - t_batch_start

    # Identify slowest files (top 5 by total_inference_time_ms)
    ok_rows = [row for row in per_file_rows if row.get("status") == "OK"]
    slowest = sorted(ok_rows, key=lambda x: x["total_inference_time_ms"], reverse=True)[:5]

    csv_fields = [
        "recording_id",
        "pair_id",
        "true_label",
        "file_path",
        "has_space_in_name",
        "status",
        "duration_sec",
        "channels",
        "feature_extraction_time_ms",
        "total_inference_time_ms",
        "logistic_regression_pred",
        "logistic_regression_prob_live",
        "logistic_regression_prob_playback",
        "logistic_regression_inf_ms",
        "rbf_svm_pred",
        "rbf_svm_prob_live",
        "rbf_svm_prob_playback",
        "rbf_svm_inf_ms",
        "random_forest_pred",
        "random_forest_prob_live",
        "random_forest_prob_playback",
        "random_forest_inf_ms",
        "error",
    ]
    csv_path = OUT_DIR / "batch_smoke_test_predictions.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_file_rows)

    summary = {
        "test_type": "INFERENCE_SMOKE_TEST_ONLY",
        "not_accuracy_evaluation": True,
        "disclaimer": (
            "These 90 recordings were used to fit the pilot models. Results verify "
            "runtime stability, latency, and file handling — NOT generalization accuracy."
        ),
        "total_files": len(meta_rows),
        "successful_files": success_count,
        "failed_files": len(errors),
        "batch_elapsed_sec": round(batch_elapsed_sec, 3),
        "timing_ms": {
            "total_min": round(float(np.min(total_times)), 3) if total_times else None,
            "total_median": round(float(np.median(total_times)), 3) if total_times else None,
            "total_mean": round(float(np.mean(total_times)), 3) if total_times else None,
            "total_max": round(float(np.max(total_times)), 3) if total_times else None,
            "warm_median_excl_first": round(float(np.median(total_times[1:])), 3) if len(total_times) > 1 else None,
            "feat_median": round(float(np.median(feat_times)), 3) if feat_times else None,
        },
        "space_filenames_verified": [
            {
                "file_path": s["file_path"],
                "status": s["status"],
                "total_ms": s["total_inference_time_ms"],
                "lr_pred": s["logistic_regression_pred"],
                "svm_pred": s["rbf_svm_pred"],
                "rf_pred": s["random_forest_pred"],
            }
            for s in space_files_verified
        ],
        "prediction_distributions": {
            mname: {f"{t}->{p}": c for (t, p), c in sorted(counter.items())}
            for mname, counter in pred_dist.items()
        },
        "slowest_5_files": [
            {
                "file_path": s["file_path"],
                "duration_sec": s["duration_sec"],
                "feature_extraction_time_ms": s["feature_extraction_time_ms"],
                "total_inference_time_ms": s["total_inference_time_ms"],
            }
            for s in slowest
        ],
        "errors": errors,
    }

    json_path = OUT_DIR / "batch_smoke_test_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nWROTE: {csv_path}")
    print(f"WROTE: {json_path}")


if __name__ == "__main__":
    main()
