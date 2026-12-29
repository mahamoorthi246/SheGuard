"""Tests for the isolated WAV-based streaming replay simulator."""

import pathlib
import sys

import numpy as np
import pytest
import soundfile as sf

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
PILOT_DIR = REALTIME_DIR.parent
PROJECT_ROOT = PILOT_DIR.parent.parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

from ood_guard import ReplayOODGuard  # noqa: E402
from streaming_simulator import (  # noqa: E402
    StreamingConfig,
    StreamingReplaySimulator,
    StreamingSimulationError,
    TemporalSmoother,
    combine_primary_lr_rf,
    load_frozen_pilot_models,
)
from train_replay_pilot import extract_replay_features_from_array  # noqa: E402


class _CountingPipeline:
    def __init__(self, prob_pb: float = 0.1, fail: bool = False) -> None:
        self.prob_pb = prob_pb
        self.fail = fail
        self.calls = 0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.fail:
            raise RuntimeError("mocked classifier failure")
        return np.array([[1.0 - self.prob_pb, self.prob_pb]], dtype=np.float64)


def _make_mock_models(prob_pb: float = 0.1, fail: bool = False):
    return {
        "logistic_regression": {"pipeline": _CountingPipeline(prob_pb, fail=fail)},
        "random_forest": {"pipeline": _CountingPipeline(prob_pb, fail=fail)},
        "rbf_svm": {"pipeline": _CountingPipeline(prob_pb, fail=fail)},
    }


def _make_guard(dim: int = 120) -> ReplayOODGuard:
    return ReplayOODGuard(
        train_mean=np.zeros(dim, dtype=np.float64),
        train_std=np.ones(dim, dtype=np.float64),
        max_abs_z_threshold=6.0,
        rms_z_threshold=2.5,
    )


@pytest.fixture(scope="module")
def simulator() -> StreamingReplaySimulator:
    return StreamingReplaySimulator(
        models=load_frozen_pilot_models(),
        ood_guard=ReplayOODGuard.from_npz(str(PILOT_DIR / "pilot_features_48k_6s_ref.npz")),
    )


def test_stream_live_and_window_boundaries(simulator: StreamingReplaySimulator) -> None:
    wav = PROJECT_ROOT / "datasets" / "live" / "aud1.wav"
    res = simulator.simulate_file(wav)

    assert res["status"]["interrupted"] is False
    assert res["status"]["insufficient_audio"] is False
    assert res["status"]["dropped_chunks"] == 0
    assert res["status"]["num_windows"] >= 2

    # Check exact 6.0s window / 1.5s hop boundaries
    for i, w in enumerate(res["windows"]):
        assert w["start_sec"] == pytest.approx(i * 1.5, abs=1e-4)
        assert w["end_sec"] == pytest.approx(i * 1.5 + 6.0, abs=1e-4)
        assert w["primary_label"] in ("LIVE_LIKELY", "PLAYBACK_LIKELY", "UNCERTAIN")
        assert w["rbf_svm_diagnostic"] is not None
    assert "EXPERIMENTAL" in res["warning"]


def test_stream_playback_filename_with_space(simulator: StreamingReplaySimulator) -> None:
    wav = PROJECT_ROOT / "datasets" / "playback" / "playback 14.wav"
    res = simulator.simulate_file(wav)

    assert res["status"]["num_windows"] >= 4
    assert res["final_smoothed_label"] in ("LIVE_LIKELY", "PLAYBACK_LIKELY", "UNCERTAIN")


def test_array_features_match_window_slice(simulator: StreamingReplaySimulator) -> None:
    wav = PROJECT_ROOT / "datasets" / "live" / "aud23.wav"
    raw, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    mono = np.mean(raw, axis=1, dtype=np.float32)
    win = mono[: 6 * sr]

    vec_a, _ = extract_replay_features_from_array(win, sr=sr)
    vec_b, _ = extract_replay_features_from_array(raw[: 6 * sr], sr=sr)
    np.testing.assert_allclose(vec_a, vec_b, rtol=0.0, atol=1e-12)


def test_short_clip_returns_uncertain_zero_windows(simulator: StreamingReplaySimulator, tmp_path: pathlib.Path) -> None:
    p = tmp_path / "short.wav"
    t = np.linspace(0.0, 2.0, 48000 * 2, endpoint=False, dtype=np.float32)
    sf.write(str(p), 0.3 * np.sin(2.0 * np.pi * 440.0 * t), 48000)

    res = simulator.simulate_file(p)
    assert res["status"]["insufficient_audio"] is True
    assert res["status"]["num_windows"] == 0
    assert res["final_smoothed_label"] == "UNCERTAIN"


def test_silent_clip_gated_before_peak_norm(simulator: StreamingReplaySimulator, tmp_path: pathlib.Path) -> None:
    p = tmp_path / "silent.wav"
    sf.write(str(p), np.full(48000 * 8, 1e-4, dtype=np.float32), 48000)

    res = simulator.simulate_file(p)
    assert res["status"]["num_windows"] >= 1
    assert all(w["gated_low_energy"] is True for w in res["windows"])
    assert all(w["primary_label"] == "UNCERTAIN" for w in res["windows"])
    assert res["final_smoothed_label"] == "UNCERTAIN"


def test_invalid_files_rejected(simulator: StreamingReplaySimulator, tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        simulator.simulate_file(tmp_path / "missing.wav")

    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFFbad")
    with pytest.raises(StreamingSimulationError):
        simulator.simulate_file(bad)

    sr16 = tmp_path / "sr16.wav"
    sf.write(str(sr16), np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(StreamingSimulationError):
        simulator.simulate_file(sr16)


def test_buffer_overflow_and_interrupted_stream(simulator: StreamingReplaySimulator) -> None:
    wav = PROJECT_ROOT / "datasets" / "live" / "aud1.wav"

    # Overflow: tiny queue without draining per chunk
    ov_sim = StreamingReplaySimulator(
        config=StreamingConfig(queue_maxsize=2),
        models=simulator.models,
        ood_guard=simulator.ood_guard,
    )
    ov_res = ov_sim.simulate_file(wav, queue_drain_each_chunk=False)
    assert ov_res["status"]["dropped_chunks"] > 0

    # Interruption: stop early after 10 chunks
    int_res = simulator.simulate_file(wav, max_chunks=10)
    assert int_res["status"]["interrupted"] is True
    assert int_res["status"]["chunks_read"] == 10


def test_lr_rf_disagreement_returns_uncertain() -> None:
    assert combine_primary_lr_rf("LIVE", "PLAYBACK") == "UNCERTAIN"
    assert combine_primary_lr_rf("PLAYBACK", "LIVE") == "UNCERTAIN"
    assert combine_primary_lr_rf("LIVE", "LIVE") == "LIVE_LIKELY"
    assert combine_primary_lr_rf("PLAYBACK", "PLAYBACK") == "PLAYBACK_LIKELY"


def test_missing_ood_guard_with_custom_models_fails_closed() -> None:
    with pytest.raises(ValueError, match="requires an explicit ReplayOODGuard"):
        StreamingReplaySimulator(models=_make_mock_models())


def test_simulate_file_blocks_ood_and_skips_classifiers(tmp_path: pathlib.Path) -> None:
    models = _make_mock_models(prob_pb=0.95)
    amd_wav = PROJECT_ROOT / "datasets" / "amd_wasapi" / "playback" / "amd_pb_009.wav"
    sim = StreamingReplaySimulator(
        models=models,
        ood_guard=ReplayOODGuard.from_npz(str(PILOT_DIR / "pilot_features_48k.npz")),
    )
    res = sim.simulate_file(amd_wav)

    assert res["status"]["num_windows"] == 3
    assert res["final_smoothed_label"] == "UNCERTAIN"
    for w in res["windows"]:
        assert w["ood_flagged"] is True
        assert w["primary_label"] == "UNCERTAIN"
        assert w["smoothed_label"] == "UNCERTAIN"
        assert w["logistic_regression"] is None
        assert w["random_forest"] is None
        assert w["rbf_svm_diagnostic"] is None
    assert models["logistic_regression"]["pipeline"].calls == 0
    assert models["random_forest"]["pipeline"].calls == 0
    assert models["rbf_svm"]["pipeline"].calls == 0


def test_ood_resets_existing_smoother_votes() -> None:
    models = _make_mock_models(prob_pb=0.90)
    guard = _make_guard(dim=4)
    sim = StreamingReplaySimulator(models=models, ood_guard=guard)
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    # Seed valid in-domain PLAYBACK vote
    w_ok, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w_ok["smoothed_label"] == "PLAYBACK_LIKELY"
    calls_before = models["logistic_regression"]["pipeline"].calls

    # Subsequent OOD window must reset smoother and bypass classifiers
    ood_vec = np.array([15.0, 0.0, 0.0, 0.0])
    w_ood, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=ood_vec)
    assert w_ood["ood_flagged"] is True
    assert w_ood["smoothed_label"] == "UNCERTAIN"
    assert w_ood["smoothed_pb_prob"] is None
    assert models["logistic_regression"]["pipeline"].calls == calls_before
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0


def test_silence_resets_existing_smoother_votes() -> None:
    models = _make_mock_models(prob_pb=0.90)
    sim = StreamingReplaySimulator(models=models, ood_guard=_make_guard(dim=4))
    smoother = TemporalSmoother(max_windows=4)
    loud = np.full(48000 * 6, 0.1, dtype=np.float32)
    quiet = np.full(48000 * 6, 1e-4, dtype=np.float32)

    w1, _, _ = sim._evaluate_window(0, loud, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w1["smoothed_label"] == "PLAYBACK_LIKELY"

    w2, _, _ = sim._evaluate_window(1, quiet, 1.5, 7.5, smoother, precomputed_features=np.zeros(4))
    assert w2["gated_low_energy"] is True
    assert w2["smoothed_label"] == "UNCERTAIN"
    assert w2["smoothed_pb_prob"] is None
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0


def test_invalid_features_fail_safely_and_reset_smoother() -> None:
    models = _make_mock_models(prob_pb=0.90)
    sim = StreamingReplaySimulator(models=models, ood_guard=_make_guard(dim=4))
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    w1, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w1["smoothed_label"] == "PLAYBACK_LIKELY"
    calls_before = models["logistic_regression"]["pipeline"].calls

    bad_vec = np.array([0.0, np.nan, 0.0, 0.0])
    w2, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=bad_vec)
    assert w2["invalid_features"] is True
    assert w2["smoothed_label"] == "UNCERTAIN"
    assert w2["logistic_regression"] is None
    assert models["logistic_regression"]["pipeline"].calls == calls_before
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0


def test_inference_exception_resets_smoother_and_returns_uncertain() -> None:
    ok_models = _make_mock_models(prob_pb=0.90)
    sim = StreamingReplaySimulator(models=ok_models, ood_guard=_make_guard(dim=4))
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    w1, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w1["smoothed_label"] == "PLAYBACK_LIKELY"

    sim.models = _make_mock_models(prob_pb=0.90, fail=True)
    w2, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=np.zeros(4))
    assert w2["smoothed_label"] == "UNCERTAIN"
    assert w2["logistic_regression"] is None
    assert "error" in w2
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0


def test_valid_in_domain_windows_preserve_smoothing() -> None:
    models = _make_mock_models(prob_pb=0.10)
    sim = StreamingReplaySimulator(models=models, ood_guard=_make_guard(dim=4))
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    w1, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    w2, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=np.zeros(4))
    assert w1["smoothed_label"] == "LIVE_LIKELY"
    assert w2["smoothed_label"] == "LIVE_LIKELY"
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 2


def test_ood_guard_exception_and_malformed_output_reset_smoother(monkeypatch: pytest.MonkeyPatch) -> None:
    models = _make_mock_models(prob_pb=0.90)
    guard = _make_guard(dim=4)
    sim = StreamingReplaySimulator(models=models, ood_guard=guard)
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    # Seed valid vote
    w_ok, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w_ok["smoothed_label"] == "PLAYBACK_LIKELY"
    calls_before = models["logistic_regression"]["pipeline"].calls

    # 1. Guard raises exception
    def boom(_vec):
        raise RuntimeError("mocked guard crash")

    monkeypatch.setattr(guard, "assess", boom)
    w_exc, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=np.zeros(4))
    assert w_exc["ood_flagged"] is True
    assert w_exc["smoothed_label"] == "UNCERTAIN"
    assert w_exc["logistic_regression"] is None
    assert models["logistic_regression"]["pipeline"].calls == calls_before
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0

    # 2. Re-seed and return malformed {"is_ood": None} (previously coerced bool(None)==False!)
    monkeypatch.setattr(guard, "assess", lambda _v: {"is_ood": False})
    w_ok2, _, _ = sim._evaluate_window(2, audio, 3.0, 9.0, smoother, precomputed_features=np.zeros(4))
    assert w_ok2["smoothed_label"] == "PLAYBACK_LIKELY"
    calls_before = models["logistic_regression"]["pipeline"].calls

    monkeypatch.setattr(guard, "assess", lambda _v: {"is_ood": None})
    w_bad, _, _ = sim._evaluate_window(3, audio, 4.5, 10.5, smoother, precomputed_features=np.zeros(4))
    assert w_bad["ood_flagged"] is True
    assert w_bad["smoothed_label"] == "UNCERTAIN"
    assert w_bad["logistic_regression"] is None
    assert models["logistic_regression"]["pipeline"].calls == calls_before
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0


def test_feature_extraction_exception_and_wrong_dim_reset_smoother(monkeypatch: pytest.MonkeyPatch) -> None:
    import streaming_simulator as ss

    models = _make_mock_models(prob_pb=0.90)
    sim = StreamingReplaySimulator(models=models, ood_guard=_make_guard(dim=4))
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    w_ok, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w_ok["smoothed_label"] == "PLAYBACK_LIKELY"
    calls_before = models["logistic_regression"]["pipeline"].calls

    # Wrong dimensionality
    w_dim, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=np.zeros(3))
    assert w_dim["invalid_features"] is True
    assert w_dim["smoothed_label"] == "UNCERTAIN"
    assert models["logistic_regression"]["pipeline"].calls == calls_before
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0

    # Re-seed and raise inside feature extractor
    w_ok2, _, _ = sim._evaluate_window(2, audio, 3.0, 9.0, smoother, precomputed_features=np.zeros(4))
    assert w_ok2["smoothed_label"] == "PLAYBACK_LIKELY"
    monkeypatch.setattr(ss, "extract_replay_features_from_array", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    w_exc, _, _ = sim._evaluate_window(3, audio, 4.5, 10.5, smoother)
    assert w_exc["invalid_features"] is True
    assert w_exc["smoothed_label"] == "UNCERTAIN"
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0


@pytest.mark.parametrize("bad_role", ["logistic_regression", "random_forest"])
def test_partial_classifier_failure_fails_closed_and_resets_smoother(bad_role: str) -> None:
    models = _make_mock_models(prob_pb=0.90)
    sim = StreamingReplaySimulator(models=models, ood_guard=_make_guard(dim=4))
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    w_ok, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w_ok["smoothed_label"] == "PLAYBACK_LIKELY"

    models[bad_role] = {"pipeline": _CountingPipeline(0.90, fail=True)}
    w_fail, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=np.zeros(4))
    assert w_fail["smoothed_label"] == "UNCERTAIN"
    assert w_fail["logistic_regression"] is None
    assert w_fail["random_forest"] is None
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0


def test_classifier_non_finite_and_bad_shape_fail_closed() -> None:
    sim = StreamingReplaySimulator(models=_make_mock_models(prob_pb=0.90), ood_guard=_make_guard(dim=4))
    smoother = TemporalSmoother(max_windows=4)
    audio = np.full(48000 * 6, 0.1, dtype=np.float32)

    w_ok, _, _ = sim._evaluate_window(0, audio, 0.0, 6.0, smoother, precomputed_features=np.zeros(4))
    assert w_ok["smoothed_label"] == "PLAYBACK_LIKELY"

    sim.models = _make_mock_models(prob_pb=float("nan"))
    w_nan, _, _ = sim._evaluate_window(1, audio, 1.5, 7.5, smoother, precomputed_features=np.zeros(4))
    assert w_nan["smoothed_label"] == "UNCERTAIN"
    assert w_nan["logistic_regression"] is None
    assert smoother.update("UNCERTAIN", None)["active_history_len"] == 0

    class _BadShapePipe:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.array([[0.9]], dtype=np.float64)  # Missing column index 1

    sim.models = {
        "logistic_regression": {"pipeline": _BadShapePipe()},
        "random_forest": {"pipeline": _CountingPipeline(0.9)},
        "rbf_svm": {"pipeline": _CountingPipeline(0.9)},
    }
    w_shape, _, _ = sim._evaluate_window(2, audio, 3.0, 9.0, smoother, precomputed_features=np.zeros(4))
    assert w_shape["smoothed_label"] == "UNCERTAIN"
    assert w_shape["logistic_regression"] is None
