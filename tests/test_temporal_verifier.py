"""Unit tests for audio.temporal_verifier."""

import pytest

from audio.config import TemporalConfig
from audio.temporal_verifier import TemporalState, TemporalVerifier


def test_single_window_spike_does_not_trigger_confirmed_distress() -> None:
    cfg = TemporalConfig(consecutive_required=2, min_windows_for_confirmation=2)
    verifier = TemporalVerifier(cfg)

    r1 = verifier.update(window_index=0, start_sec=0.0, end_sec=0.96, distress_evidence=0.05)
    r2 = verifier.update(window_index=1, start_sec=0.48, end_sec=1.44, distress_evidence=0.80)
    r3 = verifier.update(window_index=2, start_sec=0.96, end_sec=1.92, distress_evidence=0.05)

    assert r1.state == TemporalState.NORMAL
    assert r2.state != TemporalState.CONFIRMED_DISTRESS
    assert r3.state != TemporalState.CONFIRMED_DISTRESS
    assert len(r3.history) == 3


def test_consecutive_distress_windows_confirm() -> None:
    cfg = TemporalConfig(
        history_size=5,
        consecutive_required=2,
        min_windows_for_confirmation=2,
        window_distress_threshold=0.35,
        aggregated_distress_threshold=0.30,
    )
    verifier = TemporalVerifier(cfg)

    verifier.update(0, 0.0, 0.96, 0.10)
    verifier.update(1, 0.48, 1.44, 0.65)
    r3 = verifier.update(2, 0.96, 1.92, 0.72)

    assert r3.state == TemporalState.CONFIRMED_DISTRESS
    assert r3.consecutive_distress_windows >= 2
    assert r3.aggregated_evidence > 0.35


def test_hysteresis_holds_state_briefly() -> None:
    cfg = TemporalConfig(
        consecutive_required=2,
        min_windows_for_confirmation=2,
        window_distress_threshold=0.35,
        aggregated_distress_threshold=0.30,
        hysteresis_release_threshold=0.20,
    )
    verifier = TemporalVerifier(cfg)
    verifier.update(0, 0.0, 0.96, 0.70)
    r_confirmed = verifier.update(1, 0.48, 1.44, 0.70)
    assert r_confirmed.state == TemporalState.CONFIRMED_DISTRESS

    # Slight dip above hysteresis_release_threshold keeps confirmed state active
    r_dip = verifier.update(2, 0.96, 1.92, 0.25)
    assert r_dip.aggregated_evidence >= cfg.hysteresis_release_threshold
    assert r_dip.state == TemporalState.CONFIRMED_DISTRESS


def test_reset_clears_history() -> None:
    verifier = TemporalVerifier()
    verifier.update(0, 0.0, 0.96, 0.60)
    verifier.reset()
    assert verifier.history == []


def test_invalid_evidence_range_raises() -> None:
    verifier = TemporalVerifier()
    with pytest.raises(ValueError):
        verifier.update(0, 0.0, 0.96, 1.5)
    with pytest.raises(ValueError):
        verifier.update(0, 0.0, 0.96, -0.1)
