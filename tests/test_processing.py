"""Tests for range/Doppler FFT processing."""

from __future__ import annotations

import numpy as np
import pytest

from fmcw_radar.config import RadarConfig
from fmcw_radar.processing import (
    compute_range_doppler,
    doppler_fft,
    make_window,
    range_fft,
)
from fmcw_radar.waveform import Target, simulate_beat_signal


def test_windows_are_periodic_and_normalised():
    rect = make_window("rect", 64)
    np.testing.assert_array_equal(rect, np.ones(64))
    hann = make_window("hann", 64)
    assert hann.shape == (64,)
    assert hann.sum() == pytest.approx(64 / 2, rel=0.01)
    with pytest.raises(ValueError):
        make_window("not-a-window", 64)


def test_range_fft_shape_and_bin_centred_peak():
    cfg = RadarConfig()
    bin_index = 200
    range_m = bin_index * cfg.range_bin_spacing_m
    beat = simulate_beat_signal(cfg, [Target(range_m=range_m, velocity_mps=0.0)])
    cube = range_fft(beat, cfg)

    assert cube.shape == (cfg.num_chirps, cfg.num_range_bins)
    peak_bin = int(np.argmax(np.abs(cube[0])))
    assert abs(peak_bin - bin_index) <= 1


def test_truncated_sampling_processes_end_to_end():
    """A ``num_samples`` shorter than the chirp must work through the chain."""
    cfg = RadarConfig(num_samples=200)
    beat = simulate_beat_signal(cfg, [Target(range_m=10.0, velocity_mps=0.0)])
    rd = compute_range_doppler(beat, cfg)

    assert beat.shape == (cfg.num_chirps, cfg.samples_used)
    assert rd.shape == (cfg.num_range_bins, cfg.num_doppler_bins)
    peak_range, _ = rd.peak()
    assert rd.range_axis_m[peak_range] == pytest.approx(10.0, abs=cfg.range_resolution_m)


def test_range_fft_rejects_wrong_shape():
    cfg = RadarConfig()
    with pytest.raises(ValueError):
        range_fft(np.zeros((cfg.num_chirps, cfg.samples_used - 10), dtype=complex), cfg)


def test_doppler_fft_places_moving_target_in_expected_bin():
    cfg = RadarConfig()
    doppler_bin = 10
    velocity = doppler_bin * cfg.doppler_bin_spacing_mps
    beat = simulate_beat_signal(
        cfg, [Target(range_m=18.0, velocity_mps=velocity, amplitude=1.0)]
    )
    rd = compute_range_doppler(beat, cfg)

    peak_range, peak_doppler = rd.peak()
    assert peak_doppler == cfg.num_doppler_bins // 2 + doppler_bin
    assert abs(peak_range * cfg.range_bin_spacing_m - 18.0) < cfg.range_resolution_m


def test_negative_velocity_maps_below_zero():
    cfg = RadarConfig()
    beat = simulate_beat_signal(cfg, [Target(range_m=30.0, velocity_mps=-8.0)])
    rd = compute_range_doppler(beat, cfg)
    _, peak_doppler = rd.peak()
    assert rd.velocity_axis_mps[peak_doppler] == pytest.approx(-8.0, abs=0.5)


def test_map_is_normalised_with_zero_db_peak():
    cfg = RadarConfig()
    beat = simulate_beat_signal(cfg, [Target(range_m=10.0, velocity_mps=1.0)])
    rd = compute_range_doppler(beat, cfg)
    assert rd.power.shape == (cfg.num_range_bins, cfg.num_doppler_bins)
    assert rd.power.max() == pytest.approx(1.0)
    assert rd.power_db.max() == pytest.approx(0.0, abs=1e-9)
    assert rd.range_profile_db().shape == (cfg.num_range_bins,)


def test_doppler_fft_rejects_wrong_shape():
    cfg = RadarConfig()
    with pytest.raises(ValueError):
        doppler_fft(np.zeros((cfg.num_chirps - 1, cfg.num_range_bins), dtype=complex), cfg)
