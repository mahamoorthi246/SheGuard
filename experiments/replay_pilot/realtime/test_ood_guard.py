"""Unit tests for ReplayOODGuard (Track A isolated experiment)."""

import pathlib
import sys

import numpy as np

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = REALTIME_DIR.parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from ood_guard import ReplayOODGuard  # noqa: E402


def test_in_distribution_passes() -> None:
    guard = ReplayOODGuard.from_npz(str(PILOT_DIR / "pilot_features_48k.npz"))
    npz = np.load(str(PILOT_DIR / "pilot_features_48k.npz"), allow_pickle=False)
    sample = npz["X"][0]
    res = guard.assess(sample)
    assert res["is_ood"] is False
    assert res["max_abs_z"] <= 6.0


def test_extreme_shift_like_amd_mic_flagged_ood() -> None:
    guard = ReplayOODGuard.from_npz(str(PILOT_DIR / "pilot_features_48k.npz"))
    shifted = guard.train_mean.copy()
    # Simulate AMD mic lfcc_00_mean z = -17.01 shift
    shifted[0] = guard.train_mean[0] - 17.01 * guard.train_std[0]
    res = guard.assess(shifted)
    assert res["is_ood"] is True
    assert res["max_abs_z"] > 16.0
    assert "OOD" in res["reason"]


def test_non_finite_feature_vector_flagged_ood() -> None:
    guard = ReplayOODGuard(
        train_mean=np.zeros(4, dtype=np.float64),
        train_std=np.ones(4, dtype=np.float64),
    )
    for bad_val in (np.nan, np.inf, -np.inf):
        vec = np.array([0.0, bad_val, 0.0, 0.0], dtype=np.float64)
        res = guard.assess(vec)
        assert res["is_ood"] is True
        assert "Non-finite" in res["reason"]
