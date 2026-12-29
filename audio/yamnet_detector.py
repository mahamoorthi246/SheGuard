"""Pretrained YAMNet sound-event detection module for SheGuard AI.

Loads Google's pretrained YAMNet model via TensorFlow Hub (cached locally in
`models/yamnet_cache/` by default) and reads the official AudioSet class map
CSV bundled inside the SavedModel. Does NOT assume hard-coded class indices
and does NOT download the full AudioSet dataset.
"""

import csv
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from audio.config import YAMNetConfig


logger = logging.getLogger(__name__)


class YAMNetError(RuntimeError):
    """Raised when YAMNet cannot be loaded or inference fails."""


@dataclass(frozen=True)
class YAMNetPrediction:
    """Structured sound-event detection result for a single waveform or window."""

    top_predictions: List[Tuple[str, float]]
    distress_scores: Dict[str, float]
    context_scores: Dict[str, float]
    max_distress_score: float
    mean_distress_score: float
    combined_distress_evidence: float
    top_distress_label: Optional[str]
    num_frames: int
    clip_scores: np.ndarray
    frame_scores: np.ndarray
    available_distress_labels: List[str]

    def to_dict(self, include_arrays: bool = False) -> Dict[str, Any]:
        """Serialize prediction to a JSON-friendly dictionary."""
        data: Dict[str, Any] = {
            "top_predictions": [
                {"label": label, "score": float(score)}
                for label, score in self.top_predictions
            ],
            "distress_scores": {k: float(v) for k, v in self.distress_scores.items()},
            "context_scores": {k: float(v) for k, v in self.context_scores.items()},
            "max_distress_score": float(self.max_distress_score),
            "mean_distress_score": float(self.mean_distress_score),
            "combined_distress_evidence": float(self.combined_distress_evidence),
            "top_distress_label": self.top_distress_label,
            "num_frames": int(self.num_frames),
            "available_distress_labels": list(self.available_distress_labels),
        }
        if include_arrays:
            data["clip_scores"] = self.clip_scores.tolist()
            data["frame_scores"] = self.frame_scores.tolist()
        return data


class YAMNetDetector:
    """Wrapper around TensorFlow Hub's pretrained YAMNet model."""

    def __init__(self, config: YAMNetConfig = YAMNetConfig()) -> None:
        self.config = config
        self._model: Any = None
        self._class_names: List[str] = []
        self._class_to_index: Dict[str, int] = {}

    @property
    def is_loaded(self) -> bool:
        """Return True if the YAMNet model and class map are loaded."""
        return self._model is not None and len(self._class_names) > 0

    @property
    def class_names(self) -> List[str]:
        """Return the loaded YAMNet class names ordered by model index."""
        return list(self._class_names)

    def load_model(self) -> None:
        """Load the pretrained YAMNet SavedModel and official bundled class map."""
        if self.is_loaded:
            return

        cache_dir = Path(self.config.cache_dir)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Could not create YAMNet cache directory '%s': %s", cache_dir, exc)

        # Configure TF Hub cache directory unless explicitly overridden externally
        if not os.environ.get("TFHUB_CACHE_DIR"):
            os.environ["TFHUB_CACHE_DIR"] = str(cache_dir)

        try:
            import tensorflow_hub as hub
        except Exception as exc:
            raise YAMNetError(
                f"Failed to import tensorflow_hub. Ensure TensorFlow and tensorflow-hub "
                f"are installed properly: {exc}"
            ) from exc

        logger.info(
            "Loading YAMNet from '%s' (TFHUB_CACHE_DIR=%s)",
            self.config.model_url,
            os.environ.get("TFHUB_CACHE_DIR"),
        )
        try:
            model = hub.load(self.config.model_url)
        except Exception as exc:
            raise YAMNetError(
                f"Failed to load pretrained YAMNet from '{self.config.model_url}'. "
                f"First load requires internet access to download into "
                f"'{os.environ.get('TFHUB_CACHE_DIR')}'. Error: {exc}"
            ) from exc

        try:
            class_map_path = model.class_map_path().numpy().decode("utf-8")
            class_names = self._load_class_map(class_map_path)
        except Exception as exc:
            raise YAMNetError(
                f"Failed to load official YAMNet class map from SavedModel: {exc}"
            ) from exc

        if not class_names:
            raise YAMNetError("Loaded YAMNet class map is empty.")

        self._model = model
        self._class_names = class_names
        self._class_to_index = {name: idx for idx, name in enumerate(class_names)}
        logger.info("Loaded YAMNet with %d classes.", len(self._class_names))

    def predict(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        top_k: Optional[int] = None,
    ) -> YAMNetPrediction:
        """Run YAMNet inference on a 1D float32 mono waveform at 16 kHz."""
        if sample_rate != self.config.sample_rate:
            raise YAMNetError(
                f"YAMNet expects {self.config.sample_rate} Hz audio, got {sample_rate} Hz."
            )
        if waveform is None or not isinstance(waveform, np.ndarray):
            raise YAMNetError("Waveform must be a numpy ndarray.")
        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim != 1 or wav.size == 0:
            raise YAMNetError(f"Expected non-empty 1D mono waveform, got shape {wav.shape}.")
        if not np.all(np.isfinite(wav)):
            raise YAMNetError("Waveform contains NaN or infinite values.")

        if not self.is_loaded:
            self.load_model()

        try:
            scores_tensor, _embeddings, _spectrogram = self._model(wav)
            frame_scores = np.asarray(scores_tensor.numpy(), dtype=np.float32)
        except Exception as exc:
            raise YAMNetError(f"YAMNet inference failed: {exc}") from exc

        if frame_scores.ndim != 2 or frame_scores.shape[1] != len(self._class_names):
            raise YAMNetError(
                f"Unexpected YAMNet output shape {frame_scores.shape}; "
                f"expected (num_frames, {len(self._class_names)})."
            )

        clip_scores = np.mean(frame_scores, axis=0)
        k = top_k if top_k is not None else self.config.top_k
        k = max(1, min(k, len(self._class_names)))
        top_indices = np.argsort(clip_scores)[::-1][:k]
        top_predictions: List[Tuple[str, float]] = [
            (self._class_names[int(idx)], float(clip_scores[int(idx)]))
            for idx in top_indices
        ]

        distress_scores: Dict[str, float] = {}
        available_distress_labels: List[str] = []
        for label in self.config.distress_labels:
            idx = self._class_to_index.get(label)
            if idx is not None:
                available_distress_labels.append(label)
                distress_scores[label] = float(clip_scores[idx])

        context_scores: Dict[str, float] = {}
        for label in self.config.context_labels:
            idx = self._class_to_index.get(label)
            if idx is not None:
                context_scores[label] = float(clip_scores[idx])

        if distress_scores:
            top_distress_label = max(distress_scores, key=lambda name: distress_scores[name])
            max_distress_score = float(distress_scores[top_distress_label])
            mean_distress_score = float(np.mean(list(distress_scores.values())))
            # Frame-level peak captures brief screams inside a longer window
            frame_max_distress = max(
                float(np.max(frame_scores[:, self._class_to_index[label]]))
                for label in available_distress_labels
            )
            combined_evidence = float(np.clip(0.6 * max_distress_score + 0.4 * frame_max_distress, 0.0, 1.0))
        else:
            top_distress_label = None
            max_distress_score = 0.0
            mean_distress_score = 0.0
            combined_evidence = 0.0

        return YAMNetPrediction(
            top_predictions=top_predictions,
            distress_scores=distress_scores,
            context_scores=context_scores,
            max_distress_score=max_distress_score,
            mean_distress_score=mean_distress_score,
            combined_distress_evidence=combined_evidence,
            top_distress_label=top_distress_label,
            num_frames=int(frame_scores.shape[0]),
            clip_scores=clip_scores,
            frame_scores=frame_scores,
            available_distress_labels=available_distress_labels,
        )

    @staticmethod
    def _load_class_map(class_map_csv_path: str) -> List[str]:
        """Parse YAMNet's official class_map CSV and return display names in index order."""
        entries: List[Tuple[int, str]] = []
        with open(class_map_csv_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                idx = int(row["index"])
                display_name = row["display_name"].strip()
                entries.append((idx, display_name))
        entries.sort(key=lambda item: item[0])
        return [name for _, name in entries]
