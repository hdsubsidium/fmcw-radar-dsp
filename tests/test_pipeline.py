"""End-to-end pipeline, CLI and figure tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from fmcw_radar.cli import main
from fmcw_radar.config import RadarConfig
from fmcw_radar.pipeline import DEFAULT_TARGETS, run_pipeline


@pytest.fixture(scope="module")
def result():
    return run_pipeline()


def test_all_targets_are_detected(result):
    assert len(result.targets) == 4
    assert len(result.detections) == 4
    assert len(result.association.matches) == 4
    assert result.association.unmatched_targets == ()
    assert result.association.unmatched_detections == ()


def test_detection_accuracy(result):
    for match in result.association.matches:
        assert abs(match.range_error_m) < 0.2
        assert abs(match.velocity_error_mps) < 0.2


def test_range_doppler_map_geometry(result):
    assert result.rd_map.shape == (
        result.cfg.num_range_bins,
        result.cfg.num_doppler_bins,
    )
    assert result.rd_map.power_db.max() == pytest.approx(0.0, abs=1e-9)
    assert result.beat.shape == (result.cfg.num_chirps, result.cfg.samples_used)


def test_pipeline_is_deterministic_with_same_seed(result):
    again = run_pipeline()
    assert [d.__dict__ for d in again.detections] == [
        d.__dict__ for d in result.detections
    ]


def test_pipeline_robust_to_a_different_noise_seed():
    other = run_pipeline(seed=11)
    assert len(other.association.matches) == 4
    assert other.association.unmatched_detections == ()
    assert other.association.max_range_error_m < 0.2


def test_pipeline_respects_custom_configuration():
    cfg = RadarConfig(bandwidth_hz=2e9, num_chirps=64, num_doppler_bins=128)
    custom = run_pipeline(
        cfg=cfg,
        targets=(DEFAULT_TARGETS[0],),
        noise_std=0.03,
        seed=3,
    )
    assert custom.cfg.bandwidth_hz == 2e9
    assert len(custom.association.matches) == 1
    assert abs(custom.association.matches[0].range_error_m) < 0.1


def test_readme_example_target_is_inside_unambiguous_range():
    """The programmatic README example must run with its documented target."""
    from fmcw_radar.waveform import Target

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
        encoding="utf-8"
    )
    documented = re.search(
        r"cfg=RadarConfig\(bandwidth_hz=([0-9.eE+]+)\),\s*"
        r"targets=\(Target\(range_m=([0-9.]+)",
        readme,
    )
    assert documented is not None, "README programmatic example changed shape"
    bandwidth = float(documented.group(1))
    documented_range = float(documented.group(2))

    cfg = RadarConfig(bandwidth_hz=bandwidth)
    assert documented_range < cfg.max_range_m

    target = Target(range_m=documented_range, velocity_mps=-4.0)
    example = run_pipeline(cfg=cfg, targets=(target,), noise_std=0.05, seed=1)

    assert example.matched_targets == 1
    assert abs(example.association.matches[0].range_error_m) < 0.1


def test_cli_prints_summary_and_succeeds(capsys):
    exit_code = main(["--no-plot", "--seed", "7"])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "FMCW radar DSP demo" in output
    assert "maximum range" in output
    assert "4/4 targets detected" in output
    assert "0 false alarm" in output


def test_cli_json_mode(capsys):
    exit_code = main(["--no-plot", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["missed_targets"] == 0
    assert payload["false_alarms"] == 0
    assert len(payload["targets"]) == 4
    assert len(payload["detections"]) == 4
    assert payload["derived"]["max_range_m"] == pytest.approx(59.958, abs=0.01)


def test_cli_rejects_negative_noise():
    with pytest.raises(SystemExit):
        main(["--no-plot", "--noise", "-1"])


@pytest.mark.parametrize(
    "argv",
    [
        ["--no-plot", "--noise", "nan"],
        ["--no-plot", "--pfa", "0"],
        ["--no-plot", "--pfa", "1.0"],
    ],
)
def test_cli_rejects_invalid_pfa_and_nonfinite_noise(argv):
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2


def test_figures_are_written(result, tmp_path):
    from fmcw_radar.plotting import plot_beat_signal, plot_range_doppler

    map_path = plot_range_doppler(result, tmp_path / "range_doppler.png")
    beat_path = plot_beat_signal(result, tmp_path / "beat_signal.png")

    for path in (map_path, beat_path):
        assert path.exists()
        assert path.stat().st_size > 10_000
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_detections_are_ordered_by_range(result):
    ranges = [det.range_m for det in result.detections]
    assert ranges == sorted(ranges)
    assert np.all(np.isfinite(ranges))
