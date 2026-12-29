"""Deterministic synthetic-data unit tests for motion.feature_extractor.

NOTE: Synthetic test results verify mathematical correctness and edge-case
handling only. They do NOT establish real-world activity recognition accuracy.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import pytest

from motion.config import MotionConfig
from motion.feature_extractor import (
    MotionFeatureExtractionError,
    MotionFeatureExtractor,
)
from motion.preprocessor import IMUPreprocessor
from motion.schema import (
    IMUSample,
    MotionStatus,
    MotionWindow,
    SensorAvailability,
)


def _cfg(sr: float = 50.0, win_sec: float = 2.0, hop_sec: float = 1.0, max_gap: float = 0.1) -> MotionConfig:
    return MotionConfig(
        sample_rate_hz=sr,
        window_duration_sec=win_sec,
        hop_duration_sec=hop_sec,
        max_timestamp_gap_sec=max_gap,
        min_samples_per_window=10,
        min_data_completeness=0.80,
    )


def _make_sine_window(
    freq_hz: float = 2.5,
    amp: float = 3.0,
    sr: float = 50.0,
    duration_sec: float = 2.0,
    gyro: Optional[Tuple[float, float, float]] = (0.1, -0.1, 0.0),
    linear: Optional[Tuple[float, float, float]] = (0.0, 0.0, 0.0),
    rotation_matrix: Optional[np.ndarray] = None,
    window_id: str = "w_sine",
) -> MotionWindow:
    n = int(round(sr * duration_sec))
    dt = 1.0 / sr
    samples: List[IMUSample] = []
    for i in range(n):
        ts = i * dt
        val = 9.81 + amp * math.sin(2.0 * math.pi * freq_hz * ts)
        vec = np.array([0.0, 0.0, val], dtype=np.float64)
        if rotation_matrix is not None:
            vec = rotation_matrix @ vec
        samples.append(
            IMUSample(
                timestamp_sec=ts,
                accel_xyz=(float(vec[0]), float(vec[1]), float(vec[2])),
                gyro_xyz=gyro,
                linear_accel_xyz=linear,
                source_id="synthetic",
            )
        )
    return MotionWindow.from_samples(samples, window_id=window_id, config=_cfg(sr=sr, win_sec=duration_sec))


def test_constant_stationary_signal() -> None:
    cfg = _cfg(sr=50.0, win_sec=2.0)
    samples = [IMUSample(timestamp_sec=i * 0.02, accel_xyz=(0.0, 0.0, 9.81)) for i in range(100)]
    win = MotionWindow.from_samples(samples, window_id="w_stat", config=cfg)

    res = MotionFeatureExtractor().extract(win)
    assert res.extraction_status == MotionStatus.VALID
    assert res.orientation_invariant_time is not None
    assert res.orientation_invariant_time.mean == pytest.approx(9.81)
    assert res.orientation_invariant_time.std == pytest.approx(0.0)
    assert res.orientation_invariant_time.variance == pytest.approx(0.0)
    assert res.orientation_invariant_time.peak_to_peak == pytest.approx(0.0)
    assert res.orientation_invariant_time.mad == pytest.approx(0.0)
    assert res.orientation_invariant_time.zero_crossing_rate is None
    assert res.orientation_invariant_freq.available is False
    assert res.orientation_invariant_freq.unavailable_reason == "ZERO_AC_ENERGY"


def test_known_frequency_sinusoidal_dominant_frequency() -> None:
    win = _make_sine_window(freq_hz=3.0, amp=4.0, sr=50.0, duration_sec=4.0)
    res = MotionFeatureExtractor().extract(win)

    assert res.extraction_status == MotionStatus.VALID
    assert res.orientation_invariant_freq.available is True
    assert res.orientation_invariant_freq.resampled is False
    assert res.orientation_invariant_freq.dominant_frequency_hz == pytest.approx(3.0, abs=0.30)
    assert res.orientation_invariant_freq.spectral_energy is not None and res.orientation_invariant_freq.spectral_energy > 0.0
    assert res.orientation_invariant_freq.mid_band_energy > res.orientation_invariant_freq.low_band_energy  # type: ignore[operator]
    assert res.orientation_invariant_freq.mid_band_energy > res.orientation_invariant_freq.high_band_energy  # type: ignore[operator]
    assert res.orientation_invariant_freq.spectral_entropy is not None
    assert 0.0 <= res.orientation_invariant_freq.spectral_entropy <= 1.0


def test_periodic_signal_time_domain_features() -> None:
    win = _make_sine_window(freq_hz=2.0, amp=2.0, sr=50.0, duration_sec=2.0)
    res = MotionFeatureExtractor().extract(win)
    tf = res.orientation_invariant_time
    assert tf is not None
    assert tf.mean == pytest.approx(9.81, abs=0.05)
    assert tf.peak_to_peak == pytest.approx(4.0, abs=0.05)
    assert tf.rms > tf.mean
    assert tf.energy == pytest.approx(sum((9.81 + 2.0 * math.sin(2.0 * math.pi * 2.0 * i * 0.02)) ** 2 for i in range(100)), rel=1e-6)
    assert tf.zero_crossing_rate is not None and tf.zero_crossing_rate > 0.0


def test_frequency_rejected_for_insufficient_samples() -> None:
    cfg = _cfg(sr=20.0, win_sec=0.5, hop_sec=0.25)
    samples = [
        IMUSample(timestamp_sec=i * 0.05, accel_xyz=(0.0, 0.0, 9.81 + math.sin(i)))
        for i in range(10)
    ]
    win = MotionWindow.from_samples(samples, window_id="w_short_fft", config=cfg)
    assert win.status == MotionStatus.VALID
    res = MotionFeatureExtractor(min_samples_for_fft=16).extract(win)
    assert res.orientation_invariant_freq.available is False
    assert res.orientation_invariant_freq.unavailable_reason == "INSUFFICIENT_SAMPLES_FOR_FFT"
    assert res.sensor_availability.frequency == SensorAvailability.UNKNOWN


def test_irregular_timestamps_resampled_and_severe_irregularity_rejected() -> None:
    cfg = _cfg(sr=50.0, win_sec=2.0, max_gap=0.1)
    # Moderate jitter (~10-15% CV) -> resampled=True
    rng = np.random.default_rng(7)
    dts = 0.02 * (1.0 + rng.uniform(-0.18, 0.18, size=99))
    ts = np.concatenate(([0.0], np.cumsum(dts)))
    samples = [
        IMUSample(timestamp_sec=float(t), accel_xyz=(0.0, 0.0, 9.81 + 2.0 * math.sin(2.0 * math.pi * 2.0 * float(t))))
        for t in ts
    ]
    win_mod = MotionWindow.from_samples(samples, window_id="w_mod_jit", config=cfg)
    res_mod = MotionFeatureExtractor(max_dt_cv_for_direct_fft=0.05, max_dt_cv_for_resample=0.25).extract(win_mod)
    assert res_mod.orientation_invariant_freq.available is True
    assert res_mod.orientation_invariant_freq.resampled is True

    # Severe irregularity -> refused
    dts_bad = [0.005 if i % 2 == 0 else 0.045 for i in range(99)]
    ts_bad = np.concatenate(([0.0], np.cumsum(dts_bad)))
    samples_bad = [
        IMUSample(timestamp_sec=float(t), accel_xyz=(0.0, 0.0, 9.81 + 2.0 * math.sin(2.0 * math.pi * 2.0 * float(t))))
        for t in ts_bad
    ]
    win_bad = MotionWindow.from_samples(samples_bad, window_id="w_bad_jit", config=cfg)
    res_bad = MotionFeatureExtractor(max_dt_cv_for_direct_fft=0.05, max_dt_cv_for_resample=0.25).extract(win_bad)
    assert res_bad.orientation_invariant_freq.available is False
    assert res_bad.orientation_invariant_freq.unavailable_reason == "IRREGULAR_TIMESTAMPS"


def test_timestamp_gap_and_unknown_and_sensor_fault_preserved() -> None:
    cfg = _cfg(sr=50.0, win_sec=2.0, max_gap=0.05)
    gapped_samples = [
        IMUSample(timestamp_sec=i * 0.02 + (0.2 if i >= 50 else 0.0), accel_xyz=(0.0, 0.0, 9.81))
        for i in range(100)
    ]
    win_gap = MotionWindow.from_samples(gapped_samples, window_id="w_gap", config=cfg)
    assert win_gap.status == MotionStatus.UNKNOWN
    res_gap = MotionFeatureExtractor().extract(win_gap)
    assert res_gap.extraction_status == MotionStatus.UNKNOWN
    assert res_gap.orientation_invariant_time is None
    assert res_gap.orientation_invariant_freq.available is False

    win_fault = MotionWindow.from_samples(
        _make_sine_window().samples,
        window_id="w_fault",
        config=_cfg(),
        forced_status=MotionStatus.SENSOR_FAULT,
    )
    res_fault = MotionFeatureExtractor().extract(win_fault)
    assert res_fault.extraction_status == MotionStatus.SENSOR_FAULT
    assert res_fault.orientation_invariant_time is None
    assert res_fault.orientation_invariant_freq.available is False


def test_missing_gyro_and_linear_accel_reported_unknown() -> None:
    win = _make_sine_window(gyro=None, linear=None)
    res = MotionFeatureExtractor().extract(win)
    assert res.gyro_magnitude_time is None
    assert res.gyro_axis_time is None
    assert res.linear_accel_magnitude_time is None
    assert res.sensor_availability.gyroscope == SensorAvailability.UNKNOWN
    assert res.sensor_availability.linear_acceleration == SensorAvailability.UNKNOWN
    assert "GYROSCOPE_UNAVAILABLE" in res.unavailable_reasons
    assert "LINEAR_ACCEL_UNAVAILABLE" in res.unavailable_reasons


def test_orientation_invariance_and_axis_dependent_distinction() -> None:
    # 90-degree rotation around X-axis moves Z gravity/signal to Y axis
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    w_orig = _make_sine_window(freq_hz=2.0, amp=3.0)
    w_rot = _make_sine_window(freq_hz=2.0, amp=3.0, rotation_matrix=rot)

    r_orig = MotionFeatureExtractor().extract(w_orig)
    r_rot = MotionFeatureExtractor().extract(w_rot)

    assert r_orig.orientation_invariant_time is not None and r_rot.orientation_invariant_time is not None
    assert r_orig.orientation_invariant_time.mean == pytest.approx(r_rot.orientation_invariant_time.mean, rel=1e-9)
    assert r_orig.orientation_invariant_time.std == pytest.approx(r_rot.orientation_invariant_time.std, rel=1e-9)
    assert r_orig.orientation_invariant_freq.dominant_frequency_hz == pytest.approx(
        r_rot.orientation_invariant_freq.dominant_frequency_hz, rel=1e-9  # type: ignore[arg-type]
    )

    # Individual axes clearly differ after rotation
    assert r_orig.accel_axis_time is not None and r_rot.accel_axis_time is not None
    assert abs(r_orig.accel_axis_time["z"].mean - r_rot.accel_axis_time["z"].mean) > 5.0
    assert "axis-dependent" in r_orig.orientation_invariance_note


def test_zero_valued_valid_signal_and_empty_and_bad_types() -> None:
    cfg = _cfg(sr=50.0, win_sec=2.0)
    zero_samples = [IMUSample(timestamp_sec=i * 0.02, accel_xyz=(0.0, 0.0, 0.0)) for i in range(100)]
    win_zero = MotionWindow.from_samples(zero_samples, window_id="w_zero", config=cfg)
    res_zero = MotionFeatureExtractor().extract(win_zero)
    assert res_zero.extraction_status == MotionStatus.VALID
    assert res_zero.orientation_invariant_time is not None
    assert res_zero.orientation_invariant_time.energy == 0.0
    assert res_zero.orientation_invariant_freq.available is False

    empty_win = MotionWindow.from_samples([], window_id="w_empty", config=cfg)
    res_empty = MotionFeatureExtractor().extract(empty_win)
    assert res_empty.extraction_status == MotionStatus.UNKNOWN
    assert res_empty.sample_count == 0
    assert "EMPTY_WINDOW" in res_empty.unavailable_reasons

    with pytest.raises(MotionFeatureExtractionError):
        MotionFeatureExtractor().extract("not_a_window")  # type: ignore[arg-type]

    with pytest.raises(MotionFeatureExtractionError):
        MotionFeatureExtractor(min_samples_for_fft=2)


def test_nan_and_infinity_rejected_in_extractor() -> None:
    win = _make_sine_window()
    # Bypass frozen validation strictly for negative test of extractor guard
    object.__setattr__(win.samples[0], "accel_xyz", (float("nan"), 0.0, 0.0))
    with pytest.raises(MotionFeatureExtractionError, match="NaN or infinite"):
        MotionFeatureExtractor().extract(win)

    win_inf = _make_sine_window()
    object.__setattr__(win_inf.samples[0], "accel_xyz", (0.0, float("inf"), 0.0))
    with pytest.raises(MotionFeatureExtractionError, match="NaN or infinite"):
        MotionFeatureExtractor().extract(win_inf)


def test_deterministic_reproducibility_and_preprocessed_warning_passthrough() -> None:
    win = _make_sine_window()
    prep = IMUPreprocessor(config=win.config).process_window(win)
    ext = MotionFeatureExtractor()
    a = ext.extract(win, preprocessed=prep).to_dict()
    b = ext.extract(win, preprocessed=prep).to_dict()
    assert a == b
