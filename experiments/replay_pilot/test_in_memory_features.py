"""Tests confirming array-based and file-based replay features are identical."""

import pathlib
import sys

import numpy as np
import pytest
import soundfile as sf

PILOT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = PILOT_DIR.parent.parent
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from train_replay_pilot import (  # noqa: E402
    extract_replay_features,
    extract_replay_features_from_array,
)


def test_array_and_file_features_match_pilot_cache() -> None:
    npz = np.load(str(PILOT_DIR / "pilot_features_48k.npz"), allow_pickle=False)
    cached_X = npz["X"]
    cached_ids = [str(x) for x in npz["rec_ids"]]
    cached_names = [str(x) for x in npz["feature_names"]]

    samples = [
        ("live_001", PROJECT_ROOT / "datasets/live/aud1.wav"),
        ("live_023", PROJECT_ROOT / "datasets/live/aud23.wav"),
        ("pb_014", PROJECT_ROOT / "datasets/playback/playback 14.wav"),
    ]
    for rec_id, wav_path in samples:
        vec_file, names_file = extract_replay_features(wav_path, target_sr=48000)
        raw, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        vec_arr_2d, names_arr_2d = extract_replay_features_from_array(raw, sr=sr)
        mono = np.mean(raw, axis=1, dtype=np.float32)
        vec_arr_1d, names_arr_1d = extract_replay_features_from_array(mono, sr=sr)

        assert names_file == cached_names
        assert names_arr_2d == cached_names
        assert names_arr_1d == cached_names
        np.testing.assert_allclose(vec_file, vec_arr_2d, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(vec_file, vec_arr_1d, rtol=0.0, atol=1e-12)

        idx = cached_ids.index(rec_id)
        np.testing.assert_allclose(vec_file, cached_X[idx], rtol=1e-12, atol=1e-12)


def test_array_validation_errors() -> None:
    with pytest.raises(ValueError):
        extract_replay_features_from_array(np.zeros(48000, dtype=np.float32), sr=16000)
    with pytest.raises(ValueError):
        extract_replay_features_from_array(np.zeros(512, dtype=np.float32), sr=48000)
    bad = np.ones(4096, dtype=np.float32)
    bad[10] = np.nan
    with pytest.raises(ValueError):
        extract_replay_features_from_array(bad, sr=48000)
