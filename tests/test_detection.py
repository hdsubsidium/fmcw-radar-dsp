"""Tests for CFAR mask clustering and truth association."""

from __future__ import annotations

import numpy as np
import pytest

from fmcw_radar.cfar import CfarResult
from fmcw_radar.config import RadarConfig
from fmcw_radar.detection import (
    Detection,
    associate_detections,
    extract_detections,
)
from fmcw_radar.processing import RangeDopplerMap
from fmcw_radar.waveform import Target


def _map(power: np.ndarray) -> RangeDopplerMap:
    cfg = RadarConfig()
    return RangeDopplerMap(
        power=power,
        power_db=10.0 * np.log10(power + 1e-12),
        range_axis_m=cfg.range_axis_m,
        velocity_axis_mps=cfg.velocity_axis_mps,
    )


def _mask(shape, cells) -> CfarResult:
    mask = np.zeros(shape, dtype=bool)
    for cell in cells:
        mask[cell] = True
    return CfarResult(mask=mask, threshold=np.zeros(shape), alpha=10.0, n_training_cells=100)


def test_connected_cluster_becomes_one_detection():
    cfg = RadarConfig()
    power = np.full((cfg.num_range_bins, cfg.num_doppler_bins), 1e-6)
    power[100:103, 70:73] = 0.6
    power[101, 71] = 1.0
    mask = _mask(power.shape, [(r, c) for r in range(100, 103) for c in range(70, 73)])

    detections = extract_detections(mask, _map(power), cfg)
    assert len(detections) == 1
    det = detections[0]
    assert det.cluster_size == 9
    assert det.range_m == pytest.approx(101 * cfg.range_bin_spacing_m)
    assert det.velocity_mps == pytest.approx(
        (71 - cfg.num_doppler_bins // 2) * cfg.doppler_bin_spacing_mps
    )
    assert det.power_db == pytest.approx(0.0, abs=1e-6)


def test_small_cluster_is_filtered():
    cfg = RadarConfig()
    power = np.full((cfg.num_range_bins, cfg.num_doppler_bins), 1e-6)
    power[100, 70] = 1.0
    mask = _mask(power.shape, [(100, 70)])

    assert extract_detections(mask, _map(power), cfg, min_cluster_size=1) != []
    assert extract_detections(mask, _map(power), cfg, min_cluster_size=2) == []


def test_low_snr_cluster_is_filtered():
    cfg = RadarConfig()
    power = np.full((cfg.num_range_bins, cfg.num_doppler_bins), 1e-3)
    power[100:102, 70] = 2e-3  # only 3 dB above the median
    mask = _mask(power.shape, [(100, 70), (101, 70)])

    assert extract_detections(mask, _map(power), cfg, min_snr_db=6.0) == []


def test_two_clusters_are_sorted_by_range():
    cfg = RadarConfig()
    power = np.full((cfg.num_range_bins, cfg.num_doppler_bins), 1e-6)
    power[300:302, 30:32] = 1.0
    power[100:102, 90:92] = 0.5
    mask = _mask(
        power.shape,
        [(300, 30), (301, 30), (300, 31), (301, 31),
         (100, 90), (101, 90), (100, 91), (101, 91)],
    )

    detections = extract_detections(mask, _map(power), cfg)
    assert [round(d.range_m, 2) for d in detections] == sorted(
        round(d.range_m, 2) for d in detections
    )
    assert len(detections) == 2


def test_parabolic_refinement_moves_peak_towards_stronger_neighbour():
    cfg = RadarConfig()
    power = np.full((cfg.num_range_bins, cfg.num_doppler_bins), 1e-9)
    power[99, 71] = 0.5    # stronger range neighbour below the peak
    power[100, 71] = 1.0   # peak
    power[101, 71] = 0.2   # weaker range neighbour
    power[100, 70] = 0.5   # stronger Doppler neighbour
    mask = _mask(power.shape, [(99, 71), (100, 71), (101, 71), (100, 70)])

    det = extract_detections(mask, _map(power), cfg)[0]
    assert det.range_bin == 100
    assert det.range_m < 100 * cfg.range_bin_spacing_m
    assert det.range_m > 99.5 * cfg.range_bin_spacing_m
    assert det.velocity_mps < (
        71 - cfg.num_doppler_bins // 2
    ) * cfg.doppler_bin_spacing_mps


def test_association_matches_and_reports_errors():
    targets = [
        Target(range_m=20.0, velocity_mps=5.0),
        Target(range_m=40.0, velocity_mps=-3.0),
    ]
    detections = [
        Detection(range_m=20.1, velocity_mps=5.1, power_db=0.0,
                  range_bin=171, doppler_bin=77, cluster_size=20),
        Detection(range_m=55.0, velocity_mps=0.0, power_db=-3.0,
                  range_bin=470, doppler_bin=64, cluster_size=8),
    ]

    result = associate_detections(detections, targets)
    assert len(result.matches) == 1
    match = result.matches[0]
    assert match.target.range_m == 20.0
    assert match.range_error_m == pytest.approx(0.1)
    assert match.velocity_error_mps == pytest.approx(0.1)
    assert len(result.unmatched_targets) == 1
    assert result.unmatched_targets[0].range_m == 40.0
    assert len(result.unmatched_detections) == 1
    assert result.unmatched_detections[0].range_m == 55.0


def test_association_gate_rejects_far_pairs():
    targets = [Target(range_m=20.0, velocity_mps=5.0)]
    detections = [Detection(range_m=25.0, velocity_mps=5.0, power_db=0.0,
                            range_bin=213, doppler_bin=64, cluster_size=5)]
    result = associate_detections(detections, targets, range_gate_m=0.5)
    assert result.matches == ()
    assert len(result.unmatched_targets) == 1
    assert len(result.unmatched_detections) == 1


def test_association_is_one_to_one():
    targets = [
        Target(range_m=20.0, velocity_mps=5.0),
        Target(range_m=20.2, velocity_mps=5.0),
    ]
    detections = [
        Detection(range_m=20.1, velocity_mps=5.0, power_db=0.0,
                  range_bin=171, doppler_bin=77, cluster_size=20),
    ]
    result = associate_detections(detections, targets, range_gate_m=1.0)
    assert len(result.matches) == 1
    assert len(result.unmatched_targets) == 1
    assert len(result.unmatched_detections) == 0


def test_parabolic_offset_returns_zero_for_non_peak_triple():
    from fmcw_radar.detection import _parabolic_offset

    assert _parabolic_offset(1.0, 0.5, 2.0) == 0.0
    assert _parabolic_offset(1.0, 1.0, 1.0) == 0.0


def test_association_rejects_non_positive_gates():
    with pytest.raises(ValueError, match="range_gate_m"):
        associate_detections([], [], range_gate_m=0.0)
    with pytest.raises(ValueError, match="velocity_gate_mps"):
        associate_detections([], [], velocity_gate_mps=-1.0)
