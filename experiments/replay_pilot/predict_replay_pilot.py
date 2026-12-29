"""Standalone offline inference prototype for the frozen replay pilot models.

IMPORTANT WARNING:
Predictions produced by this script are strictly EXPERIMENTAL and NOT validated
for real-world deployment. The underlying pilot models were trained on 45 pairs
from separate capture sessions using a single playback device (`laptop_speaker`).
Do NOT integrate into DecisionEngine or treat outputs as reliable probabilities.
"""

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import soundfile as sf

# Ensure project root is importable when executed directly
PILOT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = PILOT_DIR.parent.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from train_replay_pilot import extract_replay_features  # noqa: E402


MODEL_FILES: Dict[str, pathlib.Path] = {
    "logistic_regression": PILOT_DIR / "pilot_logistic_regression_full_refit.joblib",
    "rbf_svm": PILOT_DIR / "pilot_rbf_svm_full_refit.joblib",
    "random_forest": PILOT_DIR / "pilot_random_forest_full_refit.joblib",
}

EXPERIMENTAL_WARNING = (
    "EXPERIMENTAL ONLY: Predictions are unvalidated for real-world deployment. "
    "Models were trained on a single-device, separate-session 45-pair pilot."
)


class ReplayInferenceError(ValueError):
    """Raised when an input audio file is invalid or incompatible with pilot models."""


def _validate_wav_file(file_path: pathlib.Path, expected_sr: int = 48000) -> Dict[str, Any]:
    """Safely validate WAV existence, readability, sample rate, finiteness, and energy."""
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    if not file_path.is_file():
        raise ReplayInferenceError(f"Path is not a regular file: {file_path}")
    if file_path.suffix.lower() != ".wav":
        raise ReplayInferenceError(f"Unsupported file extension '{file_path.suffix}'. Expected '.wav'.")

    try:
        info = sf.info(str(file_path))
        raw, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise ReplayInferenceError(f"Failed to read WAV file '{file_path}': {exc}") from exc

    if raw.size == 0 or raw.shape[0] < 2048:
        raise ReplayInferenceError(
            f"Audio file is empty or too short for STFT (samples={raw.shape[0]}, minimum=2048)."
        )
    if sr != expected_sr:
        raise ReplayInferenceError(
            f"Expected native {expected_sr} Hz audio for pilot models, got {sr} Hz."
        )
    if not np.all(np.isfinite(raw)):
        raise ReplayInferenceError("Audio waveform contains NaN or infinite values.")

    mono = np.mean(raw, axis=1, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if rms < 1e-5:
        raise ReplayInferenceError("Audio file is silent or near-silent (RMS < 1e-5).")

    return {
        "file_path": str(file_path),
        "sample_rate": int(sr),
        "channels": int(info.channels),
        "bit_depth": str(info.subtype),
        "duration_sec": float(info.duration),
        "rms": rms,
    }


def _load_frozen_models() -> Dict[str, Dict[str, Any]]:
    """Load all three frozen pilot artifacts without retraining or modifying them."""
    loaded: Dict[str, Dict[str, Any]] = {}
    for name, path in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Frozen pilot model artifact not found: {path}")
        bundle = joblib.load(str(path))
        for key in ("pipeline", "feature_names", "sample_rate", "label_map"):
            if key not in bundle:
                raise ReplayInferenceError(f"Model bundle '{path.name}' missing required key '{key}'.")
        loaded[name] = bundle
    return loaded


def predict_file(
    file_path: pathlib.Path,
    models: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run all three frozen pilot models on a single WAV file."""
    t_total_start = time.perf_counter()

    audio_meta = _validate_wav_file(file_path, expected_sr=48000)

    t_feat_start = time.perf_counter()
    feat_vec, feat_names = extract_replay_features(file_path, target_sr=48000)
    t_feat_ms = (time.perf_counter() - t_feat_start) * 1000.0

    X = feat_vec.reshape(1, -1)
    bundles = models if models is not None else _load_frozen_models()

    predictions: Dict[str, Dict[str, Any]] = {}
    for model_name, bundle in bundles.items():
        expected_names = list(bundle["feature_names"])
        if feat_names != expected_names:
            raise ReplayInferenceError(
                f"Feature mismatch for model '{model_name}': "
                f"extracted {len(feat_names)} features vs expected {len(expected_names)}."
            )

        pipe = bundle["pipeline"]
        label_map = {int(k): str(v) for k, v in bundle["label_map"].items()}
        classes = list(pipe.named_steps["clf"].classes_) if hasattr(pipe, "named_steps") else list(pipe.classes_)
        if 0 not in classes or 1 not in classes:
            raise ReplayInferenceError(f"Unexpected class labels for '{model_name}': {classes}")

        idx_live = classes.index(0)
        idx_pb = classes.index(1)

        t_inf_start = time.perf_counter()
        probs = pipe.predict_proba(X)[0]
        pred_cls = int(classes[int(np.argmax(probs))])
        t_inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

        p_live = float(probs[idx_live])
        p_pb = float(probs[idx_pb])
        predictions[model_name] = {
            "predicted_label": label_map.get(pred_cls, str(pred_cls)),
            "prob_live": round(p_live, 6),
            "prob_playback": round(p_pb, 6),
            "inference_time_ms": round(t_inf_ms, 3),
        }

    t_total_ms = (time.perf_counter() - t_total_start) * 1000.0

    return {
        "warning": EXPERIMENTAL_WARNING,
        "smoke_test_notice": (
            "If run on existing dataset files, treat output solely as an inference "
            "smoke test — NOT as an accuracy evaluation."
        ),
        "audio": audio_meta,
        "num_features": int(X.shape[1]),
        "feature_extraction_time_ms": round(t_feat_ms, 3),
        "total_inference_time_ms": round(t_total_ms, 3),
        "models": predictions,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run standalone experimental inference using the 3 frozen replay pilot models."
    )
    parser.add_argument("audio_file", help="Path to a 48 kHz WAV file.")
    parser.add_argument("--json", action="store_true", dest="output_json", help="Print JSON output.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    wav_path = pathlib.Path(args.audio_file)

    try:
        result = predict_file(wav_path)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.output_json:
        print(json.dumps(result, indent=2))
    else:
        print(f"WARNING: {result['warning']}")
        a = result["audio"]
        print(
            f"File: {a['file_path']} | {a['sample_rate']} Hz, {a['channels']} ch, "
            f"{a['bit_depth']}, {a['duration_sec']:.2f}s | features={result['num_features']}"
        )
        print(
            f"Timing: feature_extraction={result['feature_extraction_time_ms']:.2f} ms | "
            f"total={result['total_inference_time_ms']:.2f} ms"
        )
        print("Model Predictions (frozen pilot artifacts):")
        for mname, mres in result["models"].items():
            print(
                f"  - {mname:20s}: {mres['predicted_label']:8s} "
                f"(P_LIVE={mres['prob_live']:.4f}, P_PLAYBACK={mres['prob_playback']:.4f}, "
                f"inf={mres['inference_time_ms']:.2f} ms)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
