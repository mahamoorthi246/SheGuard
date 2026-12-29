"""Unit tests for microphone_stream.py WITHOUT accessing the physical microphone."""

import pathlib
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from microphone_stream import (  # noqa: E402
    DEFAULT_OOD_REF_PATH,
    EXPERIMENTAL_6S_OOD_REF_PATH,
    LiveMicrophoneProcessor,
    MicrophoneError,
    build_parser,
    format_console_event,
    list_input_devices,
    load_validated_ood_guard,
    validate_input_device,
)
from ood_guard import ReplayOODGuard  # noqa: E402
from streaming_simulator import StreamingConfig, StreamingReplaySimulator  # noqa: E402


def _make_pass_guard() -> ReplayOODGuard:
    """Create a minimal in-distribution ReplayOODGuard for mocked unit tests."""
    return ReplayOODGuard(
        train_mean=np.zeros(4, dtype=np.float64),
        train_std=np.ones(4, dtype=np.float64),
        max_abs_z_threshold=6.0,
        rms_z_threshold=2.5,
    )


def _zero_feat_extractor(wav: np.ndarray, sr: int = 48000):
    return np.zeros(4, dtype=np.float64), ["f0", "f1", "f2", "f3"]


class _FakeSimulator:
    """Lightweight simulator stub honoring configurable RMS threshold."""

    def __init__(
        self,
        primary: str = "LIVE_LIKELY",
        pb_prob: float = 0.1,
        rms_threshold: float = 0.015,
    ) -> None:
        self.primary = primary
        self.pb_prob = pb_prob
        self.rms_threshold = rms_threshold
        self.calls: List[tuple] = []

    def _evaluate_window(
        self,
        window_idx,
        window_audio,
        start_sec,
        end_sec,
        smoother,
        precomputed_features=None,
        ood_result=None,
    ):
        rms = float(np.sqrt(np.mean(np.square(window_audio, dtype=np.float64))))
        self.calls.append((window_idx, start_sec, end_sec, rms, precomputed_features))
        if rms < self.rms_threshold:
            sm = smoother.update("UNCERTAIN", None)
            return (
                {
                    "window_index": window_idx,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "rms": rms,
                    "gated_low_energy": True,
                    "primary_label": "UNCERTAIN",
                    "smoothed_label": sm["smoothed_label"],
                    "smoothed_pb_prob": sm["smoothed_pb_prob"],
                    "logistic_regression": None,
                    "random_forest": None,
                    "rbf_svm_diagnostic": None,
                },
                0.0,
                0.0,
            )
        pred_word = "PLAYBACK" if self.primary == "PLAYBACK_LIKELY" else "LIVE"
        sm = smoother.update(self.primary, self.pb_prob)
        return (
            {
                "window_index": window_idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "rms": rms,
                "gated_low_energy": False,
                "primary_label": self.primary,
                "smoothed_label": sm["smoothed_label"],
                "smoothed_pb_prob": sm["smoothed_pb_prob"],
                "logistic_regression": {"pred": pred_word, "prob_playback": self.pb_prob},
                "random_forest": {"pred": pred_word, "prob_playback": self.pb_prob},
                "rbf_svm_diagnostic": {"pred": "PLAYBACK", "prob_playback": 0.7},
            },
            1.2,
            0.5,
        )


class _FakeSoundDevice:
    def __init__(self, devices: List[Dict[str, Any]], default_in: int = 1, reject_48k: bool = False) -> None:
        self._devices = devices
        self.default = SimpleNamespace(device=[default_in, 0])
        self._reject_48k = reject_48k
        self.stream_started = False
        self.stream_stopped = False
        self.stream_closed = False

    def query_devices(self, index=None):
        if index is None:
            return self._devices
        return self._devices[index]

    def check_input_settings(self, device, samplerate, channels, dtype):
        if self._reject_48k:
            raise ValueError("Sample rate not supported")

    def InputStream(self, **kwargs):
        parent = self

        class _FakeStream:
            active = True

            def start(self):
                parent.stream_started = True
                raise KeyboardInterrupt()

            def stop(self):
                parent.stream_stopped = True

            def close(self):
                parent.stream_closed = True

        return _FakeStream()


def test_callback_queue_and_6s_1_5s_scheduling() -> None:
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=24000, queue_maxsize=64)
    fake_sim = _FakeSimulator()
    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )

    # Push 9 seconds of active chunks (18 chunks x 0.5 s)
    t = np.linspace(0.0, 0.5, 24000, endpoint=False, dtype=np.float32)
    chunk = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).reshape(-1, 1)

    for _ in range(18):
        proc.audio_callback(chunk, 24000, None, None)

    events = proc.process_pending_once()
    # At 9.0 s with 6.0 s window and 1.5 s hop -> triggers at 6.0, 7.5, 9.0 (3 windows)
    assert len(events) == 3
    assert events[0]["start_sec"] == pytest.approx(0.0)
    assert events[0]["end_sec"] == pytest.approx(6.0)
    assert events[1]["start_sec"] == pytest.approx(1.5)
    assert events[1]["end_sec"] == pytest.approx(7.5)
    assert events[2]["start_sec"] == pytest.approx(3.0)
    assert events[2]["end_sec"] == pytest.approx(9.0)
    assert "PRED=LIVE_LIKELY" in format_console_event(events[0])


def test_discontinuity_resets_buffer_and_smoother() -> None:
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=24000, queue_maxsize=2)
    fake_sim = _FakeSimulator()
    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )

    chunk = np.full((24000, 1), 0.2, dtype=np.float32)
    # Overflow queue (> 2 chunks)
    proc.audio_callback(chunk, 24000, None, None)
    proc.audio_callback(chunk, 24000, None, None)
    proc.audio_callback(chunk, 24000, None, None)

    assert proc.audio_queue.dropped_chunks == 1
    events = proc.process_pending_once()
    assert len(events) == 1
    assert events[0]["event"] == "DISCONTINUITY_RESET"
    assert events[0]["primary_label"] == "UNCERTAIN"
    assert events[0]["smoothed_label"] == "UNCERTAIN"
    assert proc.ring.total_written == 0

    # Callback input_overflow flag also triggers reset
    status = SimpleNamespace(input_overflow=True)
    proc.audio_callback(chunk, 24000, None, status)
    assert proc.callback_overflows == 1
    events2 = proc.process_pending_once()
    assert events2[0]["event"] == "DISCONTINUITY_RESET"


def test_silence_gating() -> None:
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=32)
    fake_sim = _FakeSimulator()
    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )

    quiet = np.full((48000, 1), 1e-4, dtype=np.float32)
    for _ in range(6):
        proc.audio_callback(quiet, 48000, None, None)

    events = proc.process_pending_once()
    assert len(events) == 1
    assert events[0]["gated_low_energy"] is True
    assert events[0]["primary_label"] == "UNCERTAIN"
    assert events[0]["smoothed_label"] == "UNCERTAIN"


def test_device_validation_and_listing() -> None:
    fake_sd = _FakeSoundDevice(
        devices=[
            {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000.0},
            {"name": "AMD Mic", "max_input_channels": 2, "default_samplerate": 48000.0},
        ],
        default_in=1,
    )
    devs = list_input_devices(sd_module=fake_sd)
    assert len(devs) == 1
    assert devs[0]["index"] == 1
    assert devs[0]["is_default"] is True
    assert validate_input_device(device=None, sd_module=fake_sd) == 1

    # Output-only device rejected
    with pytest.raises(MicrophoneError):
        validate_input_device(device=0, sd_module=fake_sd)
    # Out-of-range index rejected
    with pytest.raises(MicrophoneError):
        validate_input_device(device=99, sd_module=fake_sd)
    # Unsupported 48 kHz rejected
    bad_sd = _FakeSoundDevice(
        devices=[{"name": "Old Mic", "max_input_channels": 1, "default_samplerate": 16000.0}],
        default_in=0,
        reject_48k=True,
    )
    with pytest.raises(MicrophoneError):
        validate_input_device(device=0, sd_module=bad_sd)


def test_ctrl_c_clean_shutdown() -> None:
    fake_sd = _FakeSoundDevice(
        devices=[{"name": "AMD Mic", "max_input_channels": 1, "default_samplerate": 48000.0}],
        default_in=0,
    )
    proc = LiveMicrophoneProcessor(
        simulator=_FakeSimulator(),  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )
    proc.run_stream(device=0, sd_module=fake_sd)

    assert fake_sd.stream_started is True
    assert fake_sd.stream_stopped is True
    assert fake_sd.stream_closed is True


def _push_seconds(proc: LiveMicrophoneProcessor, seconds: float, amplitude: float) -> None:
    sr = proc.config.sample_rate
    total = int(round(seconds * sr))
    step = proc.config.chunk_samples
    pos = 0
    while pos < total:
        n = min(step, total - pos)
        t = np.arange(n, dtype=np.float32) / float(sr)
        chunk = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).reshape(-1, 1)
        proc.audio_callback(chunk, n, None, None)
        pos += n


def test_playback_then_silence_clears_stale_prediction() -> None:
    """Sequence 3 & 4: Playback -> PLAYBACK_LIKELY -> Silence -> UNCERTAIN (no stale score)."""
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=64)
    fake_sim = _FakeSimulator(primary="PLAYBACK_LIKELY", pb_prob=0.82)
    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )

    # 6s of playback-like audio
    _push_seconds(proc, 6.0, amplitude=0.10)
    ev_pb = proc.process_pending_once()
    assert len(ev_pb) == 1
    assert ev_pb[0]["smoothed_label"] == "PLAYBACK_LIKELY"
    assert ev_pb[0]["prob_playback"] == pytest.approx(0.82)

    # 6s of silence (shifts out playback completely; RMS drops below gate)
    _push_seconds(proc, 6.0, amplitude=0.0005)
    ev_sil = proc.process_pending_once()
    assert ev_sil[-1]["gated_low_energy"] is True
    assert ev_sil[-1]["smoothed_label"] == "UNCERTAIN"
    assert ev_sil[-1]["prob_live"] is None
    assert ev_sil[-1]["prob_playback"] is None
    line = format_console_event(ev_sil[-1])
    assert "PRED=UNCERTAIN" in line
    assert "P_LIVE=N/A" in line
    assert "P_PB=N/A" in line


def test_playback_silence_then_live_gets_fresh_inference() -> None:
    """Sequence 5: Playback -> Silence -> Live speech -> fresh LIVE_LIKELY without stale history."""
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=64)
    fake_sim = _FakeSimulator(primary="PLAYBACK_LIKELY", pb_prob=0.85)
    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )

    # Phase 1: Playback
    _push_seconds(proc, 6.0, amplitude=0.10)
    ev1 = proc.process_pending_once()
    assert ev1[-1]["smoothed_label"] == "PLAYBACK_LIKELY"

    # Phase 2: Silence clears stale history
    _push_seconds(proc, 6.0, amplitude=0.0002)
    ev2 = proc.process_pending_once()
    assert ev2[-1]["smoothed_label"] == "UNCERTAIN"

    # Phase 3: Fresh live speech -> must immediately reflect LIVE_LIKELY (not diluted by old 0.85)
    fake_sim.primary = "LIVE_LIKELY"
    fake_sim.pb_prob = 0.08
    _push_seconds(proc, 6.0, amplitude=0.10)
    ev3 = proc.process_pending_once()
    assert ev3[-1]["smoothed_label"] == "LIVE_LIKELY"
    assert ev3[-1]["prob_playback"] == pytest.approx(0.08)
    assert ev3[-1]["prob_live"] == pytest.approx(0.92)


def test_low_volume_speech_diagnostics_and_configurable_gate() -> None:
    """Sequence 6: Low-volume speech shows diagnostics and responds to configured RMS threshold."""
    # Amplitude 0.01 -> RMS ~0.00707 (below default 0.015, above custom 0.005)
    cfg_strict = StreamingConfig(
        sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=32, rms_threshold=0.015
    )
    sim_strict = _FakeSimulator(primary="LIVE_LIKELY", pb_prob=0.1, rms_threshold=0.015)
    proc_strict = LiveMicrophoneProcessor(
        config=cfg_strict,
        simulator=sim_strict,  # type: ignore[arg-type]
        diagnostics=True,
        device_index=1,
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )
    _push_seconds(proc_strict, 6.0, amplitude=0.01)
    ev_strict = proc_strict.process_pending_once()
    assert ev_strict[0]["diagnostics"]["gate_decision"] == "GATED"
    assert ev_strict[0]["diagnostics"]["device_index"] == 1
    assert ev_strict[0]["diagnostics"]["sample_rate"] == 48000
    assert "DIAG[" in format_console_event(ev_strict[0])

    # Custom threshold 0.005 lets the same 0.00707 RMS speech pass
    cfg_custom = StreamingConfig(
        sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=32, rms_threshold=0.005
    )
    sim_custom = _FakeSimulator(primary="LIVE_LIKELY", pb_prob=0.1, rms_threshold=0.005)
    proc_custom = LiveMicrophoneProcessor(
        config=cfg_custom,
        simulator=sim_custom,  # type: ignore[arg-type]
        diagnostics=True,
        device_index=1,
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )
    _push_seconds(proc_custom, 6.0, amplitude=0.01)
    ev_custom = proc_custom.process_pending_once()
    assert ev_custom[0]["diagnostics"]["gate_decision"] == "PASS"
    assert ev_custom[0]["smoothed_label"] == "LIVE_LIKELY"


def test_ood_guard_in_distribution_proceeds_to_lr_rf() -> None:
    from ood_guard import ReplayOODGuard

    mean = np.zeros(4, dtype=np.float64)
    std = np.ones(4, dtype=np.float64)
    guard = ReplayOODGuard(train_mean=mean, train_std=std, max_abs_z_threshold=6.0, rms_z_threshold=2.5)
    fake_sim = _FakeSimulator(primary="LIVE_LIKELY", pb_prob=0.12)
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=32)

    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=guard,
        feature_extractor=lambda wav, sr=48000: (np.zeros(4, dtype=np.float64), ["f0", "f1", "f2", "f3"]),
    )
    _push_seconds(proc, 6.0, amplitude=0.10)
    events = proc.process_pending_once()

    assert len(events) == 1
    assert len(fake_sim.calls) == 1  # LR/RF simulator invoked
    assert events[0]["ood_flagged"] is False
    assert events[0]["smoothed_label"] == "LIVE_LIKELY"


def test_ood_guard_blocks_lr_rf_and_returns_uncertain() -> None:
    from ood_guard import ReplayOODGuard

    mean = np.zeros(4, dtype=np.float64)
    std = np.ones(4, dtype=np.float64)
    guard = ReplayOODGuard(train_mean=mean, train_std=std, max_abs_z_threshold=6.0, rms_z_threshold=2.5)
    fake_sim = _FakeSimulator(primary="PLAYBACK_LIKELY", pb_prob=0.99)
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=32)

    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=guard,
        feature_extractor=lambda wav, sr=48000: (np.array([-17.0, 0.0, 0.0, 0.0]), ["f0", "f1", "f2", "f3"]),
    )
    _push_seconds(proc, 6.0, amplitude=0.10)
    events = proc.process_pending_once()

    assert len(events) == 1
    assert len(fake_sim.calls) == 0  # LR/RF MUST NOT be called on OOD window
    assert events[0]["ood_flagged"] is True
    assert events[0]["primary_label"] == "UNCERTAIN"
    assert events[0]["smoothed_label"] == "UNCERTAIN"
    assert events[0]["prob_live"] is None
    assert events[0]["prob_playback"] is None
    assert "OOD" in events[0]["ood"]["reason"]
    assert "OOD[" in format_console_event(events[0])


def test_custom_simulator_without_ood_guard_fails_closed() -> None:
    with pytest.raises(ValueError, match="requires an explicit ReplayOODGuard"):
        LiveMicrophoneProcessor(simulator=_FakeSimulator())  # type: ignore[arg-type]


def test_custom_simulator_with_invalid_ood_guard_type_fails_closed() -> None:
    with pytest.raises(TypeError, match="ReplayOODGuard"):
        LiveMicrophoneProcessor(
            simulator=_FakeSimulator(),  # type: ignore[arg-type]
            ood_guard=object(),  # type: ignore[arg-type]
        )


def test_custom_simulator_with_explicit_ood_guard_initializes() -> None:
    guard = _make_pass_guard()
    proc = LiveMicrophoneProcessor(
        simulator=_FakeSimulator(),  # type: ignore[arg-type]
        ood_guard=guard,
    )
    assert proc.ood_guard is guard


def test_default_initialization_remains_guarded() -> None:
    proc = LiveMicrophoneProcessor()
    assert isinstance(proc.ood_guard, ReplayOODGuard)
    assert proc.ood_guard.train_mean.shape == (120,)


def test_feature_extraction_runs_once_per_eligible_window() -> None:
    extract_calls = []

    def counting_extractor(wav: np.ndarray, sr: int = 48000):
        extract_calls.append((wav.shape, sr))
        return np.zeros(4, dtype=np.float64), ["f0", "f1", "f2", "f3"]

    fake_sim = _FakeSimulator(primary="LIVE_LIKELY", pb_prob=0.15)
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=32)
    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=counting_extractor,
    )
    _push_seconds(proc, 7.5, amplitude=0.10)  # 2 eligible windows: [0-6s], [1.5-7.5s]
    events = proc.process_pending_once()

    assert len(events) == 2
    assert len(extract_calls) == 2  # Exactly once per window
    assert len(fake_sim.calls) == 2
    for call in fake_sim.calls:
        precomputed = call[4]
        assert precomputed is not None
        np.testing.assert_array_equal(precomputed, np.zeros(4, dtype=np.float64))


def test_ood_ref_default_is_full_clip_and_thresholds_unchanged() -> None:
    guard, path, mode = load_validated_ood_guard(None)
    assert path.resolve() == DEFAULT_OOD_REF_PATH.resolve()
    assert mode == "full_clip_default"
    assert guard.train_mean.shape == (120,)
    assert guard.max_abs_z_threshold == 6.0
    assert guard.rms_z_threshold == 2.5


def test_ood_ref_explicit_6s_selection_and_cli_parse() -> None:
    guard, path, mode = load_validated_ood_guard(EXPERIMENTAL_6S_OOD_REF_PATH)
    assert path.resolve() == EXPERIMENTAL_6S_OOD_REF_PATH.resolve()
    assert mode == "window_6s_experimental"
    assert guard.train_mean.shape == (120,)
    assert guard.max_abs_z_threshold == 6.0
    assert guard.rms_z_threshold == 2.5

    args = build_parser().parse_args(["--ood-ref", str(EXPERIMENTAL_6S_OOD_REF_PATH)])
    assert args.ood_ref == EXPERIMENTAL_6S_OOD_REF_PATH

    proc = LiveMicrophoneProcessor(ood_ref_path=EXPERIMENTAL_6S_OOD_REF_PATH)
    assert proc.ood_ref_mode == "window_6s_experimental"
    assert proc.ood_guard.max_abs_z_threshold == 6.0
    assert proc.ood_guard.rms_z_threshold == 2.5


def test_ood_ref_invalid_paths_and_incompatible_dims_rejected(tmp_path: pathlib.Path) -> None:
    with pytest.raises(MicrophoneError, match="not found"):
        load_validated_ood_guard(tmp_path / "does_not_exist.npz")

    wrong_dim = tmp_path / "wrong_dim.npz"
    np.savez(str(wrong_dim), X=np.zeros((10, 8), dtype=np.float64))
    with pytest.raises(MicrophoneError, match="dimension mismatch"):
        load_validated_ood_guard(wrong_dim)

    non_finite = tmp_path / "non_finite.npz"
    arr = np.zeros((10, 120), dtype=np.float64)
    arr[0, 3] = np.nan
    np.savez(str(non_finite), X=arr)
    with pytest.raises(MicrophoneError, match="non-finite"):
        load_validated_ood_guard(non_finite)

    missing_x = tmp_path / "missing_x.npz"
    np.savez(str(missing_x), Y=np.zeros((10, 120), dtype=np.float64))
    with pytest.raises(MicrophoneError, match="missing required 'X'"):
        load_validated_ood_guard(missing_x)


def test_microphone_empty_and_non_finite_audio_blocks_safe() -> None:
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=32)
    fake_sim = _FakeSimulator(primary="PLAYBACK_LIKELY", pb_prob=0.9)
    extract_calls = []

    def counting_extractor(wav: np.ndarray, sr: int = 48000):
        extract_calls.append(1)
        return np.zeros(4, dtype=np.float64), ["f0", "f1", "f2", "f3"]

    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=counting_extractor,
    )

    # Empty block must be ignored safely
    proc.audio_callback(np.empty((0, 1), dtype=np.float32), 0, None, None)
    assert proc.process_pending_once() == []

    # Seed valid window
    _push_seconds(proc, 6.0, amplitude=0.10)
    ev1 = proc.process_pending_once()
    assert ev1[-1]["smoothed_label"] == "PLAYBACK_LIKELY"
    calls_before = len(extract_calls)

    # Non-finite window must immediately gate and reset smoother without calling feature_extractor
    bad_chunk = np.full((48000, 1), np.nan, dtype=np.float32)
    for _ in range(6):
        proc.audio_callback(bad_chunk, 48000, None, None)
    ev2 = proc.process_pending_once()
    assert ev2[-1]["gated_low_energy"] is True
    assert ev2[-1]["smoothed_label"] == "UNCERTAIN"
    assert len(extract_calls) == calls_before


def test_discontinuity_then_fresh_valid_window_and_idempotent_stop() -> None:
    cfg = StreamingConfig(sample_rate=48000, window_sec=6.0, hop_sec=1.5, chunk_samples=48000, queue_maxsize=16)
    fake_sim = _FakeSimulator(primary="PLAYBACK_LIKELY", pb_prob=0.9)
    proc = LiveMicrophoneProcessor(
        config=cfg,
        simulator=fake_sim,  # type: ignore[arg-type]
        ood_guard=_make_pass_guard(),
        feature_extractor=_zero_feat_extractor,
    )

    # Discontinuity event
    proc.audio_callback(np.full((48000, 1), 0.1, dtype=np.float32), 48000, None, SimpleNamespace(input_overflow=True))
    ev_disc = proc.process_pending_once()
    assert ev_disc[0]["event"] == "DISCONTINUITY_RESET"
    assert ev_disc[0]["smoothed_label"] == "UNCERTAIN"

    # Fresh valid window recovers cleanly
    fake_sim.primary = "LIVE_LIKELY"
    fake_sim.pb_prob = 0.1
    _push_seconds(proc, 6.0, amplitude=0.10)
    ev_fresh = proc.process_pending_once()
    assert ev_fresh[-1]["smoothed_label"] == "LIVE_LIKELY"

    # Worker shutdown is safe and repeatable
    proc.start_worker()
    proc.stop_worker(timeout=1.0)
    proc.stop_worker(timeout=1.0)
