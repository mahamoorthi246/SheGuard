"""Experimental WAV-based streaming replay simulator (Phase 2).

Simulates a 48 kHz mono microphone callback pushing chunks into a bounded queue
and a rolling 6.0 s ring buffer, scheduling inference every 1.5 s (75% overlap).

IMPORTANT WARNING:
Strictly EXPERIMENTAL — NOT real-world accuracy validation and NOT connected
to YAMNet, PlaybackAnalyzer, PlaybackAssessment, or DecisionEngine.
"""

from collections import deque
from dataclasses import dataclass, field
import pathlib
import queue
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import joblib
import numpy as np
import soundfile as sf

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = REALTIME_DIR.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from train_replay_pilot import extract_replay_features_from_array  # noqa: E402
from ood_guard import ReplayOODGuard  # noqa: E402

DEFAULT_OOD_REF_PATH = PILOT_DIR / "pilot_features_48k.npz"


EXPERIMENTAL_WARNING = (
    "EXPERIMENTAL ONLY: WAV-based streaming simulation using frozen single-device "
    "pilot models. Results do NOT establish real-world live-vs-playback accuracy."
)


class StreamingSimulationError(ValueError):
    """Raised when streaming input audio is invalid or incompatible."""


@dataclass(frozen=True)
class StreamingConfig:
    sample_rate: int = 48000
    window_sec: float = 6.0
    hop_sec: float = 1.5
    chunk_samples: int = 2048
    queue_maxsize: int = 256
    rms_threshold: float = 0.015
    smoothing_windows: int = 4
    decision_threshold: float = 0.5

    @property
    def window_samples(self) -> int:
        return int(round(self.window_sec * self.sample_rate))

    @property
    def hop_samples(self) -> int:
        return int(round(self.hop_sec * self.sample_rate))


class BoundedAudioQueue:
    """Bounded FIFO queue mimicking a non-blocking audio callback buffer."""

    def __init__(self, maxsize: int) -> None:
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=max(1, maxsize))
        self.dropped_chunks: int = 0
        self.enqueued_chunks: int = 0

    def push_nowait(self, chunk: np.ndarray) -> bool:
        try:
            self._queue.put_nowait(chunk)
            self.enqueued_chunks += 1
            return True
        except queue.Full:
            self.dropped_chunks += 1
            return False

    def pop_nowait(self) -> Optional[np.ndarray]:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def empty(self) -> bool:
        return self._queue.empty()


class RollingRingBuffer:
    """Fixed-capacity float32 rolling ring buffer for mono streaming audio."""

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_pos: int = 0
        self.total_written: int = 0

    @property
    def is_filled(self) -> bool:
        return self.total_written >= self.capacity

    def write(self, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = arr.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self._buf[:] = arr[-self.capacity :]
            self._write_pos = 0
        else:
            end_pos = self._write_pos + n
            if end_pos <= self.capacity:
                self._buf[self._write_pos : end_pos] = arr
            else:
                first = self.capacity - self._write_pos
                self._buf[self._write_pos :] = arr[:first]
                self._buf[: n - first] = arr[first:]
            self._write_pos = end_pos % self.capacity
        self.total_written += n

    def read_latest(self) -> np.ndarray:
        """Return contiguous oldest-to-newest snapshot of the current buffer."""
        if self._write_pos == 0:
            return self._buf.copy()
        return np.concatenate([self._buf[self._write_pos :], self._buf[: self._write_pos]]).copy()


class TemporalSmoother:
    """Smooths active window consensus scores over the last N active windows."""

    def __init__(self, max_windows: int = 4) -> None:
        self.max_windows = max(1, min(5, max_windows))
        self._history: Deque[str] = deque(maxlen=self.max_windows)
        self._pb_scores: Deque[float] = deque(maxlen=self.max_windows)

    def reset(self) -> None:
        self._history.clear()
        self._pb_scores.clear()

    def update(self, window_label: str, consensus_pb_prob: Optional[float]) -> Dict[str, Any]:
        if window_label in ("LIVE_LIKELY", "PLAYBACK_LIKELY") and consensus_pb_prob is not None:
            self._history.append(window_label)
            self._pb_scores.append(float(consensus_pb_prob))

        if not self._history:
            return {"smoothed_label": "UNCERTAIN", "active_history_len": 0, "smoothed_pb_prob": None}

        n_live = sum(1 for lbl in self._history if lbl == "LIVE_LIKELY")
        n_pb = sum(1 for lbl in self._history if lbl == "PLAYBACK_LIKELY")
        mean_pb = float(np.mean(list(self._pb_scores)))

        if n_pb > n_live:
            label = "PLAYBACK_LIKELY"
        elif n_live > n_pb:
            label = "LIVE_LIKELY"
        else:
            label = "UNCERTAIN"

        return {
            "smoothed_label": label,
            "active_history_len": len(self._history),
            "smoothed_pb_prob": round(mean_pb, 6),
        }


def load_frozen_pilot_models() -> Dict[str, Dict[str, Any]]:
    """Load frozen LR, RF (primary) and RBF-SVM (diagnostic only) without retraining."""
    paths = {
        "logistic_regression": PILOT_DIR / "pilot_logistic_regression_full_refit.joblib",
        "random_forest": PILOT_DIR / "pilot_random_forest_full_refit.joblib",
        "rbf_svm": PILOT_DIR / "pilot_rbf_svm_full_refit.joblib",
    }
    models: Dict[str, Dict[str, Any]] = {}
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen pilot model: {path}")
        models[name] = joblib.load(str(path))
    return models


def combine_primary_lr_rf(lr_pred: str, rf_pred: str) -> str:
    """Primary decision uses LR + RF agreement only; disagreement -> UNCERTAIN."""
    if lr_pred == "LIVE" and rf_pred == "LIVE":
        return "LIVE_LIKELY"
    if lr_pred == "PLAYBACK" and rf_pred == "PLAYBACK":
        return "PLAYBACK_LIKELY"
    return "UNCERTAIN"


class StreamingReplaySimulator:
    """Simulates sequential chunked streaming playback from a 48 kHz WAV file."""

    def __init__(
        self,
        config: StreamingConfig = StreamingConfig(),
        models: Optional[Dict[str, Dict[str, Any]]] = None,
        ood_guard: Optional[ReplayOODGuard] = None,
        ood_ref_path: Optional[pathlib.Path] = None,
    ) -> None:
        self.config = config
        using_default_models = models is None
        self.models = models if models is not None else load_frozen_pilot_models()
        if ood_guard is not None:
            if not isinstance(ood_guard, ReplayOODGuard):
                raise TypeError(
                    f"ood_guard must be a ReplayOODGuard instance, got {type(ood_guard).__name__}."
                )
            self.ood_guard: ReplayOODGuard = ood_guard
        elif using_default_models or ood_ref_path is not None:
            ref = pathlib.Path(ood_ref_path) if ood_ref_path is not None else DEFAULT_OOD_REF_PATH
            if not ref.is_file():
                raise StreamingSimulationError(f"OOD reference NPZ not found: {ref}")
            self.ood_guard = ReplayOODGuard.from_npz(str(ref))
        else:
            raise ValueError(
                "StreamingReplaySimulator requires an explicit ReplayOODGuard when custom "
                "models are provided (fail-closed OOD protection)."
            )

    def simulate_file(
        self,
        file_path: pathlib.Path,
        max_chunks: Optional[int] = None,
        queue_drain_each_chunk: bool = True,
    ) -> Dict[str, Any]:
        """Stream a WAV file sequentially in fixed chunks and emit window predictions."""
        t_total_start = time.perf_counter()
        path = pathlib.Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if not path.is_file() or path.suffix.lower() != ".wav":
            raise StreamingSimulationError(f"Expected an existing .wav file: {path}")

        try:
            raw, sr = sf.read(str(path), dtype="float32", always_2d=True)
        except Exception as exc:
            raise StreamingSimulationError(f"Failed to read WAV '{path}': {exc}") from exc

        if raw.size == 0:
            raise StreamingSimulationError(f"WAV file is empty: {path}")
        if sr != self.config.sample_rate:
            raise StreamingSimulationError(
                f"Expected native {self.config.sample_rate} Hz audio, got {sr} Hz."
            )
        if not np.all(np.isfinite(raw)):
            raise StreamingSimulationError("WAV waveform contains NaN or infinite values.")

        mono = np.mean(raw, axis=1, dtype=np.float32)
        duration_sec = float(mono.shape[0]) / float(sr)

        audio_queue = BoundedAudioQueue(maxsize=self.config.queue_maxsize)
        ring = RollingRingBuffer(capacity=self.config.window_samples)
        smoother = TemporalSmoother(max_windows=self.config.smoothing_windows)

        cfg = self.config
        next_trigger_sample = cfg.window_samples
        windows: List[Dict[str, Any]] = []
        interrupted = False
        chunks_read = 0
        capture_sim_ms = 0.0
        feat_ms_total = 0.0
        inf_ms_total = 0.0

        def _drain_and_process() -> None:
            nonlocal next_trigger_sample, feat_ms_total, inf_ms_total
            while not audio_queue.empty():
                item = audio_queue.pop_nowait()
                if item is None:
                    break
                ring.write(item)
                while ring.is_filled and ring.total_written >= next_trigger_sample:
                    # Capture exact boundary alignment for this scheduled hop
                    win_end_sample = next_trigger_sample
                    win_start_sample = win_end_sample - cfg.window_samples
                    # When chunks overshoot next_trigger_sample slightly, slice back accurately
                    overshoot = ring.total_written - win_end_sample
                    snapshot = ring.read_latest()
                    if overshoot > 0 and overshoot < cfg.window_samples:
                        # Fallback to exact source slice only when queue didn't drop chunks
                        if audio_queue.dropped_chunks == 0:
                            window_audio = mono[win_start_sample:win_end_sample]
                        else:
                            window_audio = snapshot
                    else:
                        window_audio = snapshot

                    w_res, f_ms, i_ms = self._evaluate_window(
                        window_idx=len(windows),
                        window_audio=window_audio,
                        start_sec=float(win_start_sample) / float(sr),
                        end_sec=float(win_end_sample) / float(sr),
                        smoother=smoother,
                    )
                    feat_ms_total += f_ms
                    inf_ms_total += i_ms
                    windows.append(w_res)
                    next_trigger_sample += cfg.hop_samples

        for offset in range(0, mono.shape[0], cfg.chunk_samples):
            if max_chunks is not None and chunks_read >= max_chunks:
                interrupted = True
                break
            tc0 = time.perf_counter()
            chunk = mono[offset : offset + cfg.chunk_samples]
            audio_queue.push_nowait(chunk)
            capture_sim_ms += (time.perf_counter() - tc0) * 1000.0
            chunks_read += 1

            if queue_drain_each_chunk:
                _drain_and_process()

        # Final drain if queue wasn't drained every chunk (e.g., overflow simulation test)
        _drain_and_process()

        total_elapsed_ms = (time.perf_counter() - t_total_start) * 1000.0
        insufficient_audio = len(windows) == 0 and mono.shape[0] < cfg.window_samples

        final_smoothed = windows[-1]["smoothed_label"] if windows else "UNCERTAIN"

        return {
            "warning": EXPERIMENTAL_WARNING,
            "file_path": str(path),
            "sample_rate": sr,
            "duration_sec": round(duration_sec, 4),
            "config": {
                "window_sec": cfg.window_sec,
                "hop_sec": cfg.hop_sec,
                "overlap_pct": 100.0 * (1.0 - cfg.hop_sec / cfg.window_sec),
                "chunk_samples": cfg.chunk_samples,
                "queue_maxsize": cfg.queue_maxsize,
                "rms_threshold": cfg.rms_threshold,
                "smoothing_windows": cfg.smoothing_windows,
            },
            "status": {
                "interrupted": interrupted,
                "insufficient_audio": insufficient_audio,
                "chunks_read": chunks_read,
                "enqueued_chunks": audio_queue.enqueued_chunks,
                "dropped_chunks": audio_queue.dropped_chunks,
                "num_windows": len(windows),
            },
            "timing_ms": {
                "capture_sim_time_ms": round(capture_sim_ms, 3),
                "feature_extraction_time_ms": round(feat_ms_total, 3),
                "inference_time_ms": round(inf_ms_total, 3),
                "total_elapsed_ms": round(total_elapsed_ms, 3),
            },
            "final_smoothed_label": final_smoothed,
            "windows": windows,
        }

    @staticmethod
    def _uncertain_window_result(
        window_idx: int,
        start_sec: float,
        end_sec: float,
        rms: float,
        *,
        gated_low_energy: bool = False,
        ood_flagged: bool = False,
        ood: Optional[Dict[str, Any]] = None,
        invalid_features: bool = False,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "window_index": window_idx,
            "start_sec": round(start_sec, 4),
            "end_sec": round(end_sec, 4),
            "rms": round(rms, 6),
            "gated_low_energy": gated_low_energy,
            "ood_flagged": ood_flagged,
            "ood": ood,
            "primary_label": "UNCERTAIN",
            "smoothed_label": "UNCERTAIN",
            "smoothed_pb_prob": None,
            "logistic_regression": None,
            "random_forest": None,
            "rbf_svm_diagnostic": None,
        }
        if invalid_features:
            result["invalid_features"] = True
        if error is not None:
            result["error"] = error
        return result

    def _evaluate_window(
        self,
        window_idx: int,
        window_audio: np.ndarray,
        start_sec: float,
        end_sec: float,
        smoother: TemporalSmoother,
        precomputed_features: Optional[np.ndarray] = None,
        ood_result: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], float, float]:
        """Evaluate one 6.0 s mono window with RMS gating, OOD guard, and fail-safe resets."""
        rms = float(np.sqrt(np.mean(np.square(window_audio, dtype=np.float64))))
        if not np.isfinite(rms) or rms < self.config.rms_threshold:
            smoother.reset()
            return (
                self._uncertain_window_result(
                    window_idx,
                    start_sec,
                    end_sec,
                    rms if np.isfinite(rms) else 0.0,
                    gated_low_energy=True,
                ),
                0.0,
                0.0,
            )

        feat_ms = 0.0
        try:
            if precomputed_features is not None:
                feat_vec = np.asarray(precomputed_features, dtype=np.float64).reshape(-1)
            else:
                t0 = time.perf_counter()
                raw_vec, _ = extract_replay_features_from_array(
                    window_audio, sr=self.config.sample_rate
                )
                feat_ms = (time.perf_counter() - t0) * 1000.0
                feat_vec = np.asarray(raw_vec, dtype=np.float64).reshape(-1)
        except Exception as exc:
            smoother.reset()
            return (
                self._uncertain_window_result(
                    window_idx,
                    start_sec,
                    end_sec,
                    rms,
                    invalid_features=True,
                    error=f"Feature extraction failed: {exc}",
                ),
                0.0,
                0.0,
            )

        if feat_vec.shape != self.ood_guard.train_mean.shape or not np.all(np.isfinite(feat_vec)):
            smoother.reset()
            return (
                self._uncertain_window_result(
                    window_idx,
                    start_sec,
                    end_sec,
                    rms,
                    invalid_features=True,
                    error="Invalid or non-finite feature vector.",
                ),
                feat_ms,
                0.0,
            )

        try:
            ood_res = ood_result if ood_result is not None else self.ood_guard.assess(feat_vec)
            if not isinstance(ood_res, dict) or not isinstance(ood_res.get("is_ood"), bool):
                raise ValueError(f"Malformed OOD assessment result: {ood_res!r}")
            is_ood = ood_res["is_ood"]
        except Exception as exc:
            smoother.reset()
            return (
                self._uncertain_window_result(
                    window_idx,
                    start_sec,
                    end_sec,
                    rms,
                    ood_flagged=True,
                    error=f"OOD assessment failed: {exc}",
                ),
                feat_ms,
                0.0,
            )

        if is_ood:
            smoother.reset()
            return (
                self._uncertain_window_result(
                    window_idx,
                    start_sec,
                    end_sec,
                    rms,
                    ood_flagged=True,
                    ood=ood_res,
                ),
                feat_ms,
                0.0,
            )

        X = feat_vec.reshape(1, -1)
        try:
            t_inf0 = time.perf_counter()
            lr_pipe = self.models["logistic_regression"]["pipeline"]
            rf_pipe = self.models["random_forest"]["pipeline"]
            svm_pipe = self.models["rbf_svm"]["pipeline"]

            lr_pb = float(lr_pipe.predict_proba(X)[0, 1])
            rf_pb = float(rf_pipe.predict_proba(X)[0, 1])
            svm_pb = float(svm_pipe.predict_proba(X)[0, 1])
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
            if not (np.isfinite(lr_pb) and np.isfinite(rf_pb) and np.isfinite(svm_pb)):
                raise ValueError("Non-finite classifier probability output.")
        except Exception as exc:
            smoother.reset()
            return (
                self._uncertain_window_result(
                    window_idx,
                    start_sec,
                    end_sec,
                    rms,
                    ood_flagged=False,
                    ood=ood_res,
                    error=f"Classifier inference failed: {exc}",
                ),
                feat_ms,
                0.0,
            )

        thr = self.config.decision_threshold
        lr_lbl = "PLAYBACK" if lr_pb >= thr else "LIVE"
        rf_lbl = "PLAYBACK" if rf_pb >= thr else "LIVE"
        svm_lbl = "PLAYBACK" if svm_pb >= thr else "LIVE"

        primary_lbl = combine_primary_lr_rf(lr_lbl, rf_lbl)
        consensus_pb = 0.5 * (lr_pb + rf_pb) if primary_lbl != "UNCERTAIN" else None
        sm = smoother.update(primary_lbl, consensus_pb)

        return (
            {
                "window_index": window_idx,
                "start_sec": round(start_sec, 4),
                "end_sec": round(end_sec, 4),
                "rms": round(rms, 6),
                "gated_low_energy": False,
                "ood_flagged": False,
                "ood": ood_res,
                "primary_label": primary_lbl,
                "smoothed_label": sm["smoothed_label"],
                "smoothed_pb_prob": sm["smoothed_pb_prob"],
                "logistic_regression": {"pred": lr_lbl, "prob_playback": round(lr_pb, 6)},
                "random_forest": {"pred": rf_lbl, "prob_playback": round(rf_pb, 6)},
                "rbf_svm_diagnostic": {"pred": svm_lbl, "prob_playback": round(svm_pb, 6)},
            },
            feat_ms,
            inf_ms,
        )
