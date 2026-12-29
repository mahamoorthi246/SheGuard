"""Out-of-distribution (OOD) abstention guard for replay pilot models.

Prevents unfamiliar microphones or environments (e.g., AMD laptop mic with z=-17
shift relative to phone-recorded pilot training features) from producing false
PLAYBACK=1.0 (Logistic Regression) or spurious LIVE=0.696 (RBF-SVM intercept).
"""

from typing import Any, Dict, Tuple

import numpy as np


class ReplayOODGuard:
    """Computes simple z-score distance against the training feature distribution."""

    def __init__(
        self,
        train_mean: np.ndarray,
        train_std: np.ndarray,
        max_abs_z_threshold: float = 6.0,
        rms_z_threshold: float = 2.5,
    ) -> None:
        self.train_mean = np.asarray(train_mean, dtype=np.float64)
        self.train_std = np.maximum(np.asarray(train_std, dtype=np.float64), 1e-8)
        self.max_abs_z_threshold = float(max_abs_z_threshold)
        self.rms_z_threshold = float(rms_z_threshold)

    @classmethod
    def from_npz(
        cls,
        npz_path: str,
        max_abs_z_threshold: float = 6.0,
        rms_z_threshold: float = 2.5,
    ) -> "ReplayOODGuard":
        data = np.load(npz_path, allow_pickle=False)
        X = np.asarray(data["X"], dtype=np.float64)
        return cls(
            train_mean=X.mean(axis=0),
            train_std=X.std(axis=0),
            max_abs_z_threshold=max_abs_z_threshold,
            rms_z_threshold=rms_z_threshold,
        )

    def assess(self, feature_vec: np.ndarray) -> Dict[str, Any]:
        """Return whether a 120-d feature vector is in-distribution or OOD."""
        vec = np.asarray(feature_vec, dtype=np.float64).reshape(-1)
        if vec.shape != self.train_mean.shape:
            raise ValueError(
                f"Expected feature vector shape {self.train_mean.shape}, got {vec.shape}"
            )
        if not np.all(np.isfinite(vec)):
            return {
                "is_ood": True,
                "max_abs_z": float("inf"),
                "rms_z": float("inf"),
                "reason": "Non-finite feature value(s) detected.",
            }

        z = (vec - self.train_mean) / self.train_std
        max_abs_z = float(np.max(np.abs(z)))
        rms_z = float(np.sqrt(np.mean(np.square(z))))
        is_ood = (max_abs_z > self.max_abs_z_threshold) or (rms_z > self.rms_z_threshold)
        reason = (
            f"OOD microphone/environment shift (max|z|={max_abs_z:.2f}, rms_z={rms_z:.2f})"
            if is_ood
            else "Within pilot training distribution bounds."
        )
        return {
            "is_ood": bool(is_ood),
            "max_abs_z": round(max_abs_z, 3),
            "rms_z": round(rms_z, 3),
            "reason": reason,
        }
