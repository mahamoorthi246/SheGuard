"""Controlled offline pilot experiment: Paired Live vs. Playback Replay Classifier.

IMPORTANT:
This script is strictly an OFFLINE PILOT EXPERIMENT — NOT production validation.
- All 45 LIVE recordings were captured in one session (2026-12-26 14:09-14:30).
- All 45 PLAYBACK recordings were captured in a separate session (18:26-18:42)
  using a SINGLE playback device (`laptop_speaker`).
- High pilot metrics may reflect session-specific background noise or a single
  laptop speaker's EQ rather than general live-vs-playback discrimination.

Does NOT modify WAV files, metadata.csv, YAMNet, PlaybackAnalyzer, or DecisionEngine.
"""

import csv
import json
import pathlib
from typing import Dict, List, Tuple

import joblib
import librosa
import numpy as np
import soundfile as sf
from scipy.fftpack import dct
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
OUT_DIR = pathlib.Path(__file__).resolve().parent


def _hz_to_linear_filterbank(
    sr: int,
    n_fft: int,
    n_filters: int = 20,
    fmin: float = 50.0,
    fmax: float = 20000.0,
) -> np.ndarray:
    """Build triangular linear-frequency filterbank covering [fmin, fmax]."""
    fmax = min(fmax, sr / 2.0)
    edges = np.linspace(fmin, fmax, n_filters + 2)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_filters, freqs.size), dtype=np.float64)
    for m in range(1, n_filters + 1):
        left, center, right = edges[m - 1], edges[m], edges[m + 1]
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))
    return fb


def extract_replay_features_from_array(
    waveform: np.ndarray,
    sr: int = 48000,
    target_sr: int = 48000,
) -> Tuple[np.ndarray, List[str]]:
    """Extract native-48kHz replay features from an in-memory 1D or 2D waveform.

    Preserves the exact 120-feature calculation used by ``extract_replay_features``.
    Shortcut metadata (channel count, file size, duration, timestamps) are never used.
    """
    if sr != target_sr:
        raise ValueError(f"Expected native {target_sr} Hz, got {sr} Hz.")
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("Waveform has zero channels.")
        wav = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim == 1:
        wav = arr
    else:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}.")

    if wav.size < 2048:
        raise ValueError(f"Waveform too short for STFT (samples={wav.size}, minimum=2048).")
    if not np.all(np.isfinite(wav)):
        raise ValueError("Waveform contains NaN or infinite values.")

    # Peak-normalize to prevent trivial loudness shortcuts
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-8:
        wav = wav / peak

    n_fft = 2048
    hop_length = 512
    stft_mag = np.abs(librosa.stft(wav, n_fft=n_fft, hop_length=hop_length))
    power = np.square(stft_mag, dtype=np.float64) + 1e-12
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    features: List[float] = []
    names: List[str] = []

    # 1. LFCC (static + delta + delta-delta) — mean & std
    fb = _hz_to_linear_filterbank(sr=sr, n_fft=n_fft, n_filters=24, fmin=50.0, fmax=20000.0)
    log_e = np.log(np.maximum(fb @ power, 1e-12))
    lfcc = dct(log_e, type=2, axis=0, norm="ortho")[:13]
    lfcc_d1 = librosa.feature.delta(lfcc)
    lfcc_d2 = librosa.feature.delta(lfcc, order=2)

    for prefix, mat in (("lfcc", lfcc), ("lfcc_d1", lfcc_d1), ("lfcc_d2", lfcc_d2)):
        means = np.mean(mat, axis=1)
        stds = np.std(mat, axis=1)
        for i in range(mat.shape[0]):
            features.append(float(means[i]))
            names.append(f"{prefix}_{i:02d}_mean")
            features.append(float(stds[i]))
            names.append(f"{prefix}_{i:02d}_std")

    # 2. Sub-band log-energy ratios relative to total power (native 48 kHz bands)
    bands = [
        ("b_0_100", 0.0, 100.0),
        ("b_100_200", 100.0, 200.0),
        ("b_200_500", 200.0, 500.0),
        ("b_500_1k", 500.0, 1000.0),
        ("b_1k_2k", 1000.0, 2000.0),
        ("b_2k_4k", 2000.0, 4000.0),
        ("b_4k_6k", 4000.0, 6000.0),
        ("b_6k_8k", 6000.0, 8000.0),
        ("b_8k_12k", 8000.0, 12000.0),
        ("b_12k_16k", 12000.0, 16000.0),
        ("b_16k_24k", 16000.0, 24000.0),
    ]
    total_power = float(np.sum(power))
    band_logs: Dict[str, float] = {}
    for bname, f_lo, f_hi in bands:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        ratio = float(np.sum(power[mask, :]) / total_power) if np.any(mask) else 1e-12
        log_r = float(np.log10(max(ratio, 1e-12)))
        band_logs[bname] = log_r
        features.append(log_r)
        names.append(f"log_ratio_{bname}")

    # Spectral tilt differences (relative to mid speech band 500-2k Hz)
    features.append(band_logs["b_4k_6k"] - band_logs["b_1k_2k"])
    names.append("tilt_4k6k_minus_1k2k")
    features.append(band_logs["b_8k_12k"] - band_logs["b_1k_2k"])
    names.append("tilt_8k12k_minus_1k2k")
    features.append(band_logs["b_12k_16k"] - band_logs["b_4k_6k"])
    names.append("tilt_12k16k_minus_4k6k")
    features.append(band_logs["b_100_200"] - band_logs["b_500_1k"])
    names.append("tilt_100200_minus_5001k")

    # 3. Sub-band spectral flatness (mean per band)
    for bname, f_lo, f_hi in bands[1:10]:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if np.any(mask):
            sub_mag = stft_mag[mask, :] + 1e-12
            geo = np.exp(np.mean(np.log(sub_mag), axis=0))
            arith = np.mean(sub_mag, axis=0)
            sfm = float(np.mean(geo / np.maximum(arith, 1e-12)))
        else:
            sfm = 0.0
        features.append(sfm)
        names.append(f"flatness_{bname}")

    # 4. Spectral contrast (mean & std across bands)
    contrast = librosa.feature.spectral_contrast(S=stft_mag, sr=sr, n_bands=6, fmin=200.0)
    for i in range(contrast.shape[0]):
        features.append(float(np.mean(contrast[i])))
        names.append(f"contrast_{i}_mean")
        features.append(float(np.std(contrast[i])))
        names.append(f"contrast_{i}_std")

    # 5. Envelope modulation summary (rates 1-30 Hz via FFT of RMS envelope)
    rms_env = librosa.feature.rms(S=stft_mag, frame_length=n_fft, hop_length=hop_length)[0]
    rms_env = rms_env - np.mean(rms_env)
    env_sr = float(sr) / float(hop_length)
    env_spec = np.abs(np.fft.rfft(rms_env))
    env_freqs = np.fft.rfftfreq(rms_env.size, d=1.0 / env_sr)
    env_total = float(np.sum(np.square(env_spec)) + 1e-12)
    for mname, m_lo, m_hi in (("mod_1_4hz", 1.0, 4.0), ("mod_4_8hz", 4.0, 8.0), ("mod_8_16hz", 8.0, 16.0), ("mod_16_30hz", 16.0, 30.0)):
        mmask = (env_freqs >= m_lo) & (env_freqs < m_hi)
        mratio = float(np.sum(np.square(env_spec[mmask])) / env_total) if np.any(mmask) else 0.0
        features.append(mratio)
        names.append(mname)

    out_arr = np.asarray(features, dtype=np.float64)
    if not np.all(np.isfinite(out_arr)):
        raise ValueError("Non-finite features extracted from waveform.")
    return out_arr, names


def extract_replay_features(file_path: pathlib.Path, target_sr: int = 48000) -> Tuple[np.ndarray, List[str]]:
    """Load WAV, downmix to mono in memory, and extract native-48kHz replay features.

    Strictly avoids shortcut metadata (channel count, file size, duration, timestamps).
    """
    raw, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    if sr != target_sr:
        raise ValueError(f"Expected native {target_sr} Hz, got {sr} Hz for {file_path}")
    return extract_replay_features_from_array(raw, sr=sr, target_sr=target_sr)


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) and threshold."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return eer, float(thresholds[idx])


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, object]:
    """Compute binary metrics with PLAYBACK=1 as positive class."""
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
        "confusion_matrix": {"tn_live": int(tn), "fp_live_as_pb": int(fp), "fn_pb_as_live": int(fn), "tp_pb": int(tp)},
        "threshold": float(threshold),
    }


def main() -> None:
    with METADATA_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 90, f"Expected 90 rows, got {len(rows)}"

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    groups: List[str] = []
    rec_ids: List[str] = []
    feature_names: List[str] = []

    print(f"Extracting native 48 kHz mono replay features for {len(rows)} recordings...")
    for r in rows:
        fpath = PROJECT_ROOT / r["file_path"]
        vec, names = extract_replay_features(fpath, target_sr=48000)
        if not feature_names:
            feature_names = names
        X_list.append(vec)
        y_list.append(1 if r["label"] == "PLAYBACK" else 0)
        groups.append(r["pair_id"])
        rec_ids.append(r["recording_id"])

    X = np.vstack(X_list)
    y = np.asarray(y_list, dtype=int)
    g = np.asarray(groups)

    print(f"Feature matrix shape: {X.shape} (LIVE={(y==0).sum()}, PLAYBACK={(y==1).sum()}, unique_pairs={len(set(g))})")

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
    results: Dict[str, object] = {
        "experiment_type": "OFFLINE_CONTROLLED_PILOT_ONLY",
        "not_production_validated": True,
        "limitations": [
            "All 45 LIVE recordings came from a single afternoon session (2026-12-26 14:09-14:30).",
            "All 45 PLAYBACK recordings came from a separate evening session (2026-12-26 18:26-18:42).",
            "Only a single playback device (laptop_speaker) was used.",
            "Session background noise and single-speaker EQ may inflate pilot metrics.",
            "Channel asymmetry in raw files (aud1-22 mono vs aud23-45 & playback stereo) was removed by mono downmix.",
        ],
        "dataset": {
            "num_recordings": int(len(rows)),
            "num_live": int((y == 0).sum()),
            "num_playback": int((y == 1).sum()),
            "num_pairs": int(len(set(g))),
            "sample_rate_hz": 48000,
            "num_features": int(X.shape[1]),
        },
        "cv_scheme": "GroupKFold(n_splits=5) grouped strictly by pair_id",
        "models": {},
    }

    for name, pipe in models.items():
        oof_prob = np.zeros(len(y), dtype=np.float64)
        fold_metrics: List[Dict[str, object]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=g), start=1):
            # Assert zero pair leakage
            train_pairs = set(g[train_idx])
            val_pairs = set(g[val_idx])
            assert train_pairs.isdisjoint(val_pairs), "Pair leakage detected!"

            pipe.fit(X[train_idx], y[train_idx])
            probs = pipe.predict_proba(X[val_idx])[:, 1]
            oof_prob[val_idx] = probs

            fm = evaluate_predictions(y[val_idx], probs, threshold=0.5)
            fm["fold"] = fold_idx
            fm["num_val_pairs"] = len(val_pairs)
            fold_metrics.append(fm)

        oof_metrics = evaluate_predictions(y, oof_prob, threshold=0.5)
        results["models"][name] = {
            "out_of_fold": oof_metrics,
            "folds": fold_metrics,
        }

        print(f"\n=== {name} (5-fold GroupKFold OOF) ===")
        print(
            f"  ROC-AUC={oof_metrics['roc_auc']:.4f} | EER={oof_metrics['eer']:.4f} | "
            f"Prec={oof_metrics['precision']:.4f} | Rec={oof_metrics['recall']:.4f} | F1={oof_metrics['f1']:.4f}"
        )
        print(
            f"  False-Playback Rate (on LIVE)={oof_metrics['false_playback_rate_on_live']:.4f} | "
            f"False-Live Rate (on PLAYBACK)={oof_metrics['false_live_rate_on_playback']:.4f}"
        )
        print(f"  Confusion Matrix: {oof_metrics['confusion_matrix']}")
        for fm in fold_metrics:
            print(
                f"    Fold {fm['fold']}: AUC={fm['roc_auc']:.4f}, EER={fm['eer']:.4f}, "
                f"F1={fm['f1']:.4f}, FPR={fm['false_playback_rate_on_live']:.3f}, FNR={fm['false_live_rate_on_playback']:.3f}"
            )

        # Save separate pilot artifact (never in models/ production directory)
        artifact_path = OUT_DIR / f"pilot_{name}_full_refit.joblib"
        pipe.fit(X, y)
        joblib.dump(
            {
                "pipeline": pipe,
                "feature_names": feature_names,
                "sample_rate": 48000,
                "label_map": {0: "LIVE", 1: "PLAYBACK"},
                "pilot_only": True,
                "oof_metrics": oof_metrics,
            },
            artifact_path,
        )

    # Save extracted features cache & JSON metrics report
    np.savez_compressed(
        OUT_DIR / "pilot_features_48k.npz",
        X=X,
        y=y,
        groups=g,
        rec_ids=np.asarray(rec_ids),
        feature_names=np.asarray(feature_names),
    )
    results_path = OUT_DIR / "pilot_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved pilot artifacts to: {OUT_DIR}")


if __name__ == "__main__":
    main()
