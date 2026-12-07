"""Tests for the 2D cell-averaging CFAR."""

from __future__ import annotations

import numpy as np
import pytest

from fmcw_radar.cfar import CfarParams, ca_cfar_2d


def test_training_cell_count_and_alpha_formula():
    params = CfarParams(guard_range=2, guard_doppler=1, train_range=3, train_doppler=2)
    outer = (2 * 5 + 1) * (2 * 3 + 1)
    inner = (2 * 2 + 1) * (2 * 1 + 1)
    assert params.n_training_cells == outer - inner

    n = params.n_training_cells
    expected = n * (params.pfa ** (-1.0 / n) - 1.0)
    assert params.alpha == pytest.approx(expected)


def test_lower_pfa_needs_higher_threshold():
    loose = CfarParams(pfa=1e-3)
    strict = CfarParams(pfa=1e-8)
    assert strict.alpha > loose.alpha


def test_constant_map_produces_no_detections():
    params = CfarParams()
    power = np.ones((120, 120))
    result = ca_cfar_2d(power, params)
    assert result.mask.sum() == 0
    assert result.threshold[60, 60] == pytest.approx(params.alpha)


def test_border_cells_are_never_evaluated():
    result = ca_cfar_2d(np.ones((120, 120)), CfarParams())
    pad_r = 8 + 8
    pad_d = 3 + 5
    assert not result.mask[:pad_r, :].any()
    assert not result.mask[:, :pad_d].any()
    assert not result.mask[-pad_r:, :].any()
    assert np.isnan(result.threshold[0, 0])


def test_noise_only_map_has_few_false_alarms():
    rng = np.random.default_rng(1234)
    power = rng.exponential(scale=1.0, size=(240, 240))
    params = CfarParams(pfa=1e-6)
    result = ca_cfar_2d(power, params)
    # 208 x 208 evaluated cells at Pfa = 1e-6 -> ~0.04 expected false alarms.
    assert result.mask.sum() <= 3


def test_injected_target_is_detected():
    rng = np.random.default_rng(7)
    power = rng.exponential(scale=1.0, size=(240, 240))
    power[120, 120] = 100.0
    result = ca_cfar_2d(power, CfarParams(pfa=1e-6))
    assert result.mask[120, 120]
    assert result.num_detections == 1


def test_range_exclusions_blank_detections():
    rng = np.random.default_rng(3)
    power = rng.exponential(scale=1.0, size=(240, 240))
    power[18, 60] = 500.0
    power[200, 60] = 500.0

    near = ca_cfar_2d(power, CfarParams(), min_range_bin=2)
    assert near.mask[18, 60]

    blanked = ca_cfar_2d(power, CfarParams(), min_range_bin=20)
    assert not blanked.mask[18, 60]

    clipped = ca_cfar_2d(power, CfarParams(), min_range_bin=2, max_range_bin=150)
    assert not clipped.mask[200, 60]
    assert clipped.mask[18, 60]


def test_small_map_is_rejected():
    with pytest.raises(ValueError):
        ca_cfar_2d(np.ones((20, 20)), CfarParams())


def test_negative_power_is_rejected():
    power = np.ones((100, 100))
    power[50, 50] = -1.0
    with pytest.raises(ValueError):
        ca_cfar_2d(power, CfarParams())


def test_nonfinite_power_is_rejected():
    power = np.ones((100, 100))
    power[50, 50] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ca_cfar_2d(power, CfarParams())
