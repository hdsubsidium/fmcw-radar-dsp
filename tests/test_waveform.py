"""Tests for the beat-signal simulator."""

from __future__ import annotations

import numpy as np
import pytest

from fmcw_radar.config import RadarConfig
from fmcw_radar.waveform import Target, simulate_beat_signal


def test_single_target_matches_analytic_model():
    cfg = RadarConfig()
    target = Target(range_m=20.0, velocity_mps=-3.0, amplitude=0.7, phase_rad=0.2)
    beat = simulate_beat_signal(cfg, [target])

    assert beat.shape == (cfg.num_chirps, cfg.samples_used)
    assert np.iscomplexobj(beat)

    expected = 0.7 * np.exp(
        1j
        * (
            2
            * np.pi
            * (target.beat_frequency_hz(cfg) * cfg.fast_time_s[None, :]
               + target.doppler_frequency_hz(cfg) * cfg.slow_time_s[:, None])
            + 0.2
        )
    )
    np.testing.assert_allclose(beat, expected, atol=1e-12)


def test_superposition_of_targets():
    cfg = RadarConfig()
    a = Target(range_m=10.0, velocity_mps=2.0, amplitude=0.5)
    b = Target(range_m=30.0, velocity_mps=-4.0, amplitude=0.25)
    combined = simulate_beat_signal(cfg, [a, b])
    np.testing.assert_allclose(
        combined,
        simulate_beat_signal(cfg, [a]) + simulate_beat_signal(cfg, [b]),
        atol=1e-12,
    )


def test_noise_is_seeded_and_has_expected_power():
    cfg = RadarConfig()
    target = Target(range_m=12.0, velocity_mps=1.0, amplitude=1.0)

    first = simulate_beat_signal(cfg, [target], noise_std=0.1, seed=42)
    second = simulate_beat_signal(cfg, [target], noise_std=0.1, seed=42)
    other = simulate_beat_signal(cfg, [target], noise_std=0.1, seed=43)
    np.testing.assert_array_equal(first, second)
    assert not np.allclose(first, other)

    noise = first - simulate_beat_signal(cfg, [target])
    measured_power = np.mean(np.abs(noise) ** 2)
    assert measured_power == pytest.approx(0.1**2, rel=0.1)


def test_num_samples_truncates_synthesised_beat_signal():
    """``num_samples`` must truncate the beat signal, not only the time axis."""
    cfg = RadarConfig(num_samples=200)
    beat = simulate_beat_signal(cfg, [Target(range_m=10.0, velocity_mps=1.0)])

    assert beat.shape == (cfg.num_chirps, cfg.samples_used) == (cfg.num_chirps, 200)


def test_noise_std_is_the_complex_rms_not_a_per_component_sigma():
    """``noise_std`` scales the complex noise magnitude, not each I/Q part."""
    cfg = RadarConfig()
    noise = simulate_beat_signal(cfg, [], noise_std=0.1, seed=5)

    assert np.std(noise.real) == pytest.approx(0.1 / np.sqrt(2.0), rel=0.02)
    assert np.std(noise.imag) == pytest.approx(0.1 / np.sqrt(2.0), rel=0.02)
    assert np.sqrt(np.mean(np.abs(noise) ** 2)) == pytest.approx(0.1, rel=0.02)


def test_fast_time_frequency_equals_beat_frequency():
    """The range-FFT peak sits at 2 R K / c."""
    cfg = RadarConfig()
    target = Target(range_m=24.0, velocity_mps=0.0)
    beat = simulate_beat_signal(cfg, [target])
    spectrum = np.fft.fft(beat[0], n=cfg.num_range_bins)
    peak_bin = int(np.argmax(np.abs(spectrum)))
    expected_bin = target.beat_frequency_hz(cfg) * cfg.num_range_bins / cfg.sample_rate_hz
    assert abs(peak_bin - expected_bin) <= 1.0


def test_invalid_targets_are_rejected():
    with pytest.raises(ValueError):
        Target(range_m=-1.0, velocity_mps=0.0)
    with pytest.raises(ValueError):
        Target(range_m=1.0, velocity_mps=0.0, amplitude=-0.5)


def test_empty_scene_is_silent():
    beat = simulate_beat_signal(RadarConfig(), [], noise_std=0.0)
    assert np.all(beat == 0)


def test_nonfinite_target_and_invalid_noise_are_rejected():
    with pytest.raises(ValueError, match="range_m"):
        Target(range_m=float("nan"), velocity_mps=0.0)
    with pytest.raises(ValueError, match="velocity_mps"):
        Target(range_m=10.0, velocity_mps=float("inf"))
    with pytest.raises(ValueError, match="noise_std"):
        simulate_beat_signal(RadarConfig(), [], noise_std=-0.1)
    with pytest.raises(ValueError, match="noise_std"):
        simulate_beat_signal(RadarConfig(), [], noise_std=float("nan"))
