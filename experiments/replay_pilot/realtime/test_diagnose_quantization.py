"""Unit tests for diagnose_quantization.py using synthetic float32 signals (no mic access)."""

import pathlib
import sys

import numpy as np
import pytest

REALTIME_DIR = pathlib.Path(__file__).resolve().parent
if str(REALTIME_DIR) not in sys.path:
    sys.path.insert(0, str(REALTIME_DIR))

from diagnose_quantization import INT16_STEP, analyze_quantization_and_zeros  # noqa: E402


def test_pure_int16_lattice_signal_detected() -> None:
    rng = np.random.default_rng(0)
    ints = rng.integers(-500, 500, size=48000, dtype=np.int16)
    wav = (ints.astype(np.float32) / 32768.0)

    res = analyze_quantization_and_zeros(wav, sr=48000)
    assert res["int16_lattice"]["available"] is True
    assert res["int16_lattice"]["frac_within_0_001_lsb"] == pytest.approx(1.0)
    assert res["int16_lattice"]["residual_max_lsb"] < 1e-3
    assert res["min_nonzero_abs"] >= INT16_STEP - 1e-9


def test_continuous_float32_not_aligned_to_int16_lattice() -> None:
    rng = np.random.default_rng(1)
    wav = rng.uniform(-1e-3, 1e-3, size=48000).astype(np.float32)

    res = analyze_quantization_and_zeros(wav, sr=48000)
    assert res["int16_lattice"]["available"] is True
    assert res["int16_lattice"]["frac_within_0_001_lsb"] < 0.05
    assert res["min_nonzero_abs"] < INT16_STEP


def test_contiguous_zero_runs_measured_accurately() -> None:
    wav = np.full(48000, 0.01, dtype=np.float32)
    # 10 ms zero block (480 samples) and 20 ms zero block (960 samples)
    wav[1000:1480] = 0.0
    wav[5000:5960] = 0.0

    res = analyze_quantization_and_zeros(wav, sr=48000)
    assert res["exact_zero_count"] == 1440
    assert res["exact_zero_pct"] == pytest.approx(3.0, abs=1e-4)
    assert res["zero_runs"]["count"] == 2
    assert res["zero_runs"]["median_ms"] == pytest.approx(15.0, abs=1e-3)
    assert res["zero_runs"]["max_ms"] == pytest.approx(20.0, abs=1e-3)


def test_all_zero_buffer_handled_safely() -> None:
    wav = np.zeros(4800, dtype=np.float32)
    res = analyze_quantization_and_zeros(wav, sr=48000)
    assert res["exact_zero_pct"] == 100.0
    assert res["int16_lattice"]["available"] is False
    assert res["min_nonzero_abs"] is None


def test_tiny_nonzero_float32_preserves_precision_and_rejects_int16() -> None:
    rng = np.random.default_rng(7)
    # Tiny nonzero floats in [1e-12, 1e-8] — strictly below 0.5 LSB (~1.53e-5)
    mags = 10.0 ** rng.uniform(-12.0, -8.0, size=48000)
    signs = rng.choice([-1.0, 1.0], size=48000)
    wav = (mags * signs).astype(np.float32)

    res = analyze_quantization_and_zeros(wav, sr=48000)
    assert res["rms"] > 0.0
    assert res["peak"] > 0.0
    assert res["min_nonzero_abs"] > 0.0
    assert res["nonzero_magnitude_quantiles"]["p01"] > 0.0
    assert res["int16_lattice"]["available"] is False
    assert res["int16_lattice"]["sub_lsb_sample_count"] == 48000
    assert res["int16_lattice"]["sub_lsb_frac"] == pytest.approx(1.0)
    assert res["int16_lattice"]["frac_below_0_5_lsb"] == pytest.approx(1.0)
    assert (
        res["int16_lattice"]["interpretation_hint"]
        == "SUB_LSB_ONLY_NOT_INT16_QUANTIZED (all nonzero samples are below 0.5 LSB)"
    )


def test_genuine_int16_has_zero_sub_lsb_and_unit_alignment() -> None:
    rng = np.random.default_rng(42)
    ints = rng.integers(-200, 200, size=48000, dtype=np.int16)
    wav = ints.astype(np.float32) / 32768.0

    res = analyze_quantization_and_zeros(wav, sr=48000)
    assert res["int16_lattice"]["available"] is True
    assert res["int16_lattice"]["sub_lsb_sample_count"] == 0
    assert res["int16_lattice"]["sub_lsb_frac"] == 0.0
    assert res["int16_lattice"]["frac_below_0_5_lsb"] == 0.0
    assert res["int16_lattice"]["frac_within_0_001_lsb"] == pytest.approx(1.0)


def test_per_second_continuous_1khz_sine() -> None:
    sr = 48000
    t = np.linspace(0.0, 6.0, 6 * sr, endpoint=False, dtype=np.float32)
    wav = (0.25 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)

    res = analyze_quantization_and_zeros(wav, sr=sr)
    per_sec = res["per_second"]
    assert len(per_sec) == 6
    for idx, seg in enumerate(per_sec):
        assert seg["sec"] == f"{idx}-{idx + 1}"
        assert seg["crest_factor"] == pytest.approx(np.sqrt(2.0), abs=1e-2)
        assert seg["rms"] == pytest.approx(0.25 / np.sqrt(2.0), abs=1e-4)
        assert seg["peak"] == pytest.approx(0.25, abs=1e-4)


def test_per_second_silence_and_brief_spike() -> None:
    sr = 48000
    wav = np.zeros(6 * sr, dtype=np.float32)
    # Place a brief loud spike inside second 3 (3-4 s)
    wav[3 * sr + 1000] = 0.8

    res = analyze_quantization_and_zeros(wav, sr=sr)
    per_sec = res["per_second"]
    assert len(per_sec) == 6
    for idx in (0, 1, 2, 4, 5):
        assert per_sec[idx]["rms"] == 0.0
        assert per_sec[idx]["peak"] == 0.0
        assert per_sec[idx]["crest_factor"] is None
        assert per_sec[idx]["exact_zero_pct"] == 100.0
    assert per_sec[3]["peak"] == pytest.approx(0.8, abs=1e-6)
    assert per_sec[3]["rms"] > 0.0
    assert per_sec[3]["crest_factor"] > 100.0
    assert per_sec[3]["exact_zero_pct"] < 100.0
