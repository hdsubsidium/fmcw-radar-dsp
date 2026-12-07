"""Tests for radar parameter validation and derived quantities."""

from __future__ import annotations

import numpy as np
import pytest

from fmcw_radar.config import SPEED_OF_LIGHT, RadarConfig


def test_default_derived_quantities_match_formulas():
    cfg = RadarConfig()
    assert cfg.wavelength_m == pytest.approx(SPEED_OF_LIGHT / 77e9)
    assert cfg.slope_hz_per_s == pytest.approx(1e9 / 40e-6)
    assert cfg.range_resolution_m == pytest.approx(SPEED_OF_LIGHT / (2 * 1e9), rel=1e-12)
    assert cfg.max_range_m == pytest.approx(
        SPEED_OF_LIGHT * 10e6 / (2 * cfg.slope_hz_per_s), rel=1e-12
    )
    assert cfg.velocity_resolution_mps == pytest.approx(
        cfg.wavelength_m / (2 * 128 * 40e-6), rel=1e-12
    )
    assert cfg.max_velocity_mps == pytest.approx(
        cfg.wavelength_m / (4 * 40e-6), rel=1e-12
    )
    assert cfg.samples_per_chirp == 400


def test_resolution_trade_offs():
    """More bandwidth sharpens range; a longer frame sharpens velocity."""
    wide = RadarConfig(bandwidth_hz=2e9)
    assert wide.range_resolution_m == pytest.approx(RadarConfig().range_resolution_m / 2)

    long_frame = RadarConfig(num_chirps=256, num_doppler_bins=256)
    assert long_frame.velocity_resolution_mps == pytest.approx(
        RadarConfig().velocity_resolution_mps / 2
    )
    assert long_frame.max_velocity_mps == pytest.approx(RadarConfig().max_velocity_mps)


def test_axes_have_expected_geometry():
    cfg = RadarConfig()
    assert cfg.range_axis_m.shape == (cfg.num_range_bins,)
    assert cfg.range_axis_m[1] - cfg.range_axis_m[0] == pytest.approx(
        cfg.range_bin_spacing_m
    )
    assert cfg.range_axis_m[-1] < cfg.max_range_m

    velocity = cfg.velocity_axis_mps
    assert velocity.shape == (cfg.num_doppler_bins,)
    assert velocity[cfg.num_doppler_bins // 2] == 0.0
    assert velocity[0] == pytest.approx(-cfg.max_velocity_mps, abs=1e-9)
    assert velocity[-1] == pytest.approx(
        cfg.max_velocity_mps - cfg.doppler_bin_spacing_mps, rel=1e-9
    )
    assert np.all(np.diff(velocity) > 0)


def test_num_samples_truncates_fast_time():
    cfg = RadarConfig(num_samples=256)
    assert cfg.samples_used == 256
    assert cfg.fast_time_s.shape == (256,)
    assert cfg.fast_time_s[-1] == pytest.approx(255 / cfg.sample_rate_hz)


def test_full_chirp_observed_resolution_equals_nominal():
    cfg = RadarConfig()
    assert cfg.samples_used == cfg.samples_per_chirp
    assert cfg.observed_bandwidth_hz == pytest.approx(cfg.bandwidth_hz)
    assert cfg.nominal_range_resolution_m == pytest.approx(
        SPEED_OF_LIGHT / (2.0 * cfg.bandwidth_hz)
    )
    assert cfg.range_resolution_m == pytest.approx(cfg.nominal_range_resolution_m)


def test_truncated_sampling_widens_the_observed_range_resolution():
    """Stopping the ADC early processes a smaller swept band.

    The coarser effective resolution must come from the bandwidth actually
    observed, ``K * samples_used / fs``, not the full-chirp nominal ``c/2B``.
    """
    full = RadarConfig()
    half = RadarConfig(num_samples=200)

    expected_bandwidth = half.slope_hz_per_s * half.samples_used / half.sample_rate_hz
    assert half.observed_bandwidth_hz == pytest.approx(expected_bandwidth)
    assert half.observed_bandwidth_hz < half.bandwidth_hz

    expected_resolution = SPEED_OF_LIGHT / (2.0 * expected_bandwidth)
    assert half.range_resolution_m == pytest.approx(expected_resolution)
    assert half.range_resolution_m == pytest.approx(
        full.range_resolution_m * full.samples_per_chirp / half.samples_used
    )
    assert half.range_resolution_m > half.nominal_range_resolution_m
    # The nominal figure keeps describing the full swept bandwidth.
    assert half.nominal_range_resolution_m == pytest.approx(full.nominal_range_resolution_m)


def test_zero_padding_refines_bins_but_not_observed_resolution():
    base = RadarConfig()
    dense = RadarConfig(num_range_bins=1024)

    assert dense.range_bin_spacing_m == pytest.approx(base.range_bin_spacing_m / 2.0)
    assert dense.range_resolution_m == pytest.approx(base.range_resolution_m)
    assert base.range_bin_spacing_m < base.range_resolution_m


@pytest.mark.parametrize(
    "overrides",
    [
        {"carrier_hz": 0},
        {"bandwidth_hz": -1e9},
        {"bandwidth_hz": 80e9},
        {"chirp_time_s": 0},
        {"num_chirps": 1},
        {"sample_rate_hz": 0},
        {"num_samples": 10_000},
        {"num_samples": 1},
        {"num_range_bins": 128},
        {"num_doppler_bins": 16},
    ],
)
def test_invalid_configurations_are_rejected(overrides):
    with pytest.raises(ValueError):
        RadarConfig(**overrides)


def test_summary_contains_all_derived_keys():
    summary = RadarConfig().summary()
    for key in (
        "wavelength_m",
        "slope_hz_per_s",
        "range_resolution_m",
        "max_range_m",
        "velocity_resolution_mps",
        "max_velocity_mps",
    ):
        assert key in summary
