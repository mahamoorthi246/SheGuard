"""Offline tests for experiments/replay_amd_wasapi/pipeline_smoke_test.py."""

import json
import pathlib

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from experiments.replay_amd_wasapi import pipeline_smoke_test as pst
from ood_guard import ReplayOODGuard


def test_only_accepted_pairs_loaded() -> None:
    records = pst.load_accepted_recordings()
    pair_ids = sorted(set(r["pair_id"] for r in records))
    assert pair_ids == [
        "amd_pair_006",
        "amd_pair_008",
        "amd_pair_009",
        "amd_pair_010",
    ]
    assert len(records) == 8
    for excluded in ("amd_pair_001", "amd_pair_002", "amd_pair_003", "amd_pair_007"):
        assert excluded not in pair_ids


def test_feature_dimensions_and_finiteness() -> None:
    records = pst.load_accepted_recordings()
    X, y, pair_ids, rec_ids, feature_names = pst.extract_amd_feature_matrix(records)
    assert X.shape == (8, 120)
    assert y.shape == (8,)
    assert int((y == 0).sum()) == 4
    assert int((y == 1).sum()) == 4
    assert len(feature_names) == 120
    assert np.all(np.isfinite(X))
    assert len(pair_ids) == 8
    assert len(rec_ids) == 8


def test_lopo_prevents_pair_leakage() -> None:
    records = pst.load_accepted_recordings()
    _, _, pair_ids, _, _ = pst.extract_amd_feature_matrix(records)
    splits = pst.build_leave_one_pair_out_splits(pair_ids)

    assert len(splits) == 4
    held_out_seen = []
    for held_out, train_idx, test_idx in splits:
        held_out_seen.append(held_out)
        assert len(train_idx) == 6
        assert len(test_idx) == 2
        train_pairs = set(pair_ids[train_idx])
        test_pairs = set(pair_ids[test_idx])
        assert test_pairs == {held_out}
        assert train_pairs.isdisjoint(test_pairs)
        assert set(train_idx).isdisjoint(set(test_idx))

    assert sorted(held_out_seen) == [
        "amd_pair_006",
        "amd_pair_008",
        "amd_pair_009",
        "amd_pair_010",
    ]


def test_scaler_fitted_strictly_on_training_fold() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(loc=0.0, scale=1.0, size=(8, 120))
    # Inject a large shift on pair_010 so leakage into training scaler would be obvious.
    pair_ids = np.array(
        [
            "amd_pair_006", "amd_pair_006",
            "amd_pair_008", "amd_pair_008",
            "amd_pair_009", "amd_pair_009",
            "amd_pair_010", "amd_pair_010",
        ]
    )
    X[pair_ids == "amd_pair_010", 0] = 1000.0

    reports = pst.run_lopo_scaler_smoke_test(X, pair_ids)
    assert len(reports) == 4

    full_scaler = StandardScaler().fit(X)
    fold_010 = [r for r in reports if r["held_out_pair_id"] == "amd_pair_010"][0]
    train_only_mean_0 = float(X[pair_ids != "amd_pair_010", 0].mean())

    assert fold_010["scaler_mean_first3"][0] == pytest.approx(train_only_mean_0, abs=1e-5)
    assert abs(fold_010["scaler_mean_first3"][0] - float(full_scaler.mean_[0])) > 100.0
    assert fold_010["train_scaled_max_abs_mean"] < 1e-10
    assert fold_010["test_scaled_finite"] is True


def test_artifact_round_trip_and_smoke_test_label(tmp_path: pathlib.Path) -> None:
    records = pst.load_accepted_recordings()
    X, y, pair_ids, rec_ids, feature_names = pst.extract_amd_feature_matrix(records)
    fold_reports = pst.run_lopo_scaler_smoke_test(X, pair_ids)

    npz_path = tmp_path / "amd_features_48k_smoke_test.npz"
    summary_path = tmp_path / "smoke_test_summary.json"
    pst.save_smoke_test_artifacts(
        X=X,
        y=y,
        pair_ids=pair_ids,
        rec_ids=rec_ids,
        feature_names=feature_names,
        fold_reports=fold_reports,
        npz_path=npz_path,
        summary_path=summary_path,
    )

    loaded = np.load(str(npz_path), allow_pickle=False)
    np.testing.assert_allclose(loaded["X"], X, rtol=0.0, atol=0.0)
    assert str(loaded["label"]) == pst.SMOKE_TEST_LABEL

    guard = ReplayOODGuard.from_npz(str(npz_path))
    assert guard.train_mean.shape == (120,)
    assert np.all(np.isfinite(guard.train_mean))

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status_label"] == pst.SMOKE_TEST_LABEL
    assert summary["classifier_trained"] is False
    for forbidden_key in ("accuracy", "precision", "recall", "f1", "roc_auc", "eer"):
        assert forbidden_key not in summary
