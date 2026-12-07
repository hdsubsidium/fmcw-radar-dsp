"""Command-line demo for the FMCW radar processing chain."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .cfar import CfarParams
from .config import RadarConfig
from .pipeline import DEFAULT_TARGETS, PipelineResult, run_pipeline


def _print_settings(result: PipelineResult) -> None:
    cfg = result.cfg
    derived = cfg.summary()

    def row(label: str, value: str) -> None:
        print(f"  {label:<26}{value:>14}")

    print("Radar settings")
    row("carrier frequency", f"{cfg.carrier_hz / 1e9:.2f} GHz")
    row("swept bandwidth", f"{cfg.bandwidth_hz / 1e9:.2f} GHz")
    row("chirp time", f"{cfg.chirp_time_s * 1e6:.2f} us")
    row("chirps per frame", f"{cfg.num_chirps:d}")
    row("ADC sample rate", f"{cfg.sample_rate_hz / 1e6:.2f} MHz")
    row("samples per chirp", f"{cfg.samples_used:d}")
    print()
    print("Derived performance")
    row("chirp slope", f"{derived['slope_hz_per_s'] / 1e12:.2f} MHz/us")
    row("range resolution", f"{derived['range_resolution_m']:.3f} m")
    row("maximum range", f"{derived['max_range_m']:.2f} m")
    row("velocity resolution", f"{derived['velocity_resolution_mps']:.3f} m/s")
    row("maximum velocity", f"{derived['max_velocity_mps']:.2f} m/s")
    row("range-Doppler map", f"{cfg.num_range_bins} x {cfg.num_doppler_bins} bins")
    print()


def _print_targets(result: PipelineResult) -> None:
    print(f"Ground truth ({len(result.targets)} point targets)")
    print(f"  {'#':<3}{'range (m)':>10}{'velocity (m/s)':>16}{'amplitude':>12}")
    for i, target in enumerate(result.targets, start=1):
        print(
            f"  {i:<3d}{target.range_m:>10.2f}{target.velocity_mps:>16.2f}"
            f"{target.amplitude:>12.2f}"
        )
    print()


def _print_detections(result: PipelineResult) -> None:
    print(f"CFAR detections ({len(result.detections)})")
    if not result.detections:
        print("  none")
        print()
        return
    print(f"  {'#':<3}{'range (m)':>10}{'velocity (m/s)':>16}{'peak power':>12}{'cells':>8}")
    for i, det in enumerate(result.detections, start=1):
        print(
            f"  {i:<3d}{det.range_m:>10.2f}{det.velocity_mps:>16.2f}"
            f"{det.power_db:>9.1f} dB{det.cluster_size:>8d}"
        )
    print()


def _print_association(result: PipelineResult) -> None:
    assoc = result.association
    print(f"Truth association ({len(assoc.matches)}/{len(result.targets)} targets matched)")
    print(
        f"  {'truth R':>8}{'det R':>8}{'dR (m)':>9}"
        f"{'truth v':>10}{'det v':>8}{'dv (m/s)':>10}"
    )
    for match in assoc.matches:
        print(
            f"  {match.target.range_m:>8.2f}{match.detection.range_m:>8.2f}"
            f"{match.range_error_m:>+9.2f}{match.target.velocity_mps:>10.2f}"
            f"{match.detection.velocity_mps:>8.2f}{match.velocity_error_mps:>+10.2f}"
        )
    for target in assoc.unmatched_targets:
        print(f"  MISSED target at {target.range_m:.2f} m, {target.velocity_mps:+.2f} m/s")
    for det in assoc.unmatched_detections:
        print(f"  FALSE ALARM at {det.range_m:.2f} m, {det.velocity_mps:+.2f} m/s")
    print()
    print(
        f"Summary: {len(assoc.matches)}/{len(result.targets)} targets detected, "
        f"{len(assoc.unmatched_detections)} false alarm(s), "
        f"max range error {assoc.max_range_error_m:.3f} m, "
        f"max velocity error {assoc.max_velocity_error_mps:.3f} m/s"
    )


def _result_payload(result: PipelineResult) -> dict:
    assoc = result.association
    return {
        "config": {
            "carrier_hz": result.cfg.carrier_hz,
            "bandwidth_hz": result.cfg.bandwidth_hz,
            "chirp_time_s": result.cfg.chirp_time_s,
            "num_chirps": result.cfg.num_chirps,
            "sample_rate_hz": result.cfg.sample_rate_hz,
            "num_range_bins": result.cfg.num_range_bins,
            "num_doppler_bins": result.cfg.num_doppler_bins,
            "noise_std": result.noise_std,
            "seed": result.seed,
        },
        "derived": result.cfg.summary(),
        "targets": [target.__dict__ for target in result.targets],
        "detections": [det.__dict__ for det in result.detections],
        "matches": [
            {
                "target_range_m": m.target.range_m,
                "target_velocity_mps": m.target.velocity_mps,
                "detected_range_m": m.detection.range_m,
                "detected_velocity_mps": m.detection.velocity_mps,
                "range_error_m": m.range_error_m,
                "velocity_error_mps": m.velocity_error_mps,
            }
            for m in assoc.matches
        ],
        "missed_targets": len(assoc.unmatched_targets),
        "false_alarms": len(assoc.unmatched_detections),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fmcw-radar-demo",
        description=(
            "Simulate an FMCW beat signal, build a range-Doppler map, run 2D "
            "CA-CFAR and compare the detections with the ground truth."
        ),
    )
    parser.add_argument("--seed", type=int, default=7, help="noise seed (default: 7)")
    parser.add_argument(
        "--noise",
        type=float,
        default=0.05,
        help="complex noise RMS per sample (default: 0.05)",
    )
    parser.add_argument(
        "--pfa", type=float, default=1e-6, help="CFAR design false-alarm rate"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs"),
        help="directory for the PNG figures (default: docs)",
    )
    parser.add_argument("--no-plot", action="store_true", help="skip figure creation")
    parser.add_argument("--json", action="store_true", help="print JSON instead of tables")
    args = parser.parse_args(argv)

    if not math.isfinite(args.noise) or args.noise < 0:
        parser.error("--noise must be finite and non-negative")
    if not (0.0 < args.pfa < 1.0):
        parser.error("--pfa must be strictly between 0 and 1")

    result = run_pipeline(
        cfg=RadarConfig(),
        targets=DEFAULT_TARGETS,
        noise_std=args.noise,
        seed=args.seed,
        cfar_params=CfarParams(pfa=args.pfa),
    )

    if args.json:
        print(json.dumps(_result_payload(result), indent=2, allow_nan=False))
    else:
        print("FMCW radar DSP demo")
        print("===================")
        print()
        _print_settings(result)
        _print_targets(result)
        _print_detections(result)
        _print_association(result)

        if not args.no_plot:
            from .plotting import plot_beat_signal, plot_range_doppler

            map_path = plot_range_doppler(result, args.out_dir / "range_doppler.png")
            beat_path = plot_beat_signal(result, args.out_dir / "beat_signal.png")
            print()
            print(f"Figures written to {map_path} and {beat_path}")

    assoc = result.association
    success = not assoc.unmatched_targets and not assoc.unmatched_detections
    return 0 if success else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
