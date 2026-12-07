"""Matplotlib figures for the demo (headless Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .pipeline import PipelineResult  # noqa: E402


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.facecolor": "#f7f7f7",
        }
    )


def plot_range_doppler(
    result: PipelineResult,
    path: str | Path,
    dynamic_range_db: float = 55.0,
) -> Path:
    """Save a two-panel figure: range-Doppler map and range profile."""
    _style()
    rd = result.rd_map
    cfg = result.cfg
    range_max = cfg.max_range_m * 0.98
    doppler_max = cfg.max_velocity_mps

    fig, (ax_map, ax_profile) = plt.subplots(
        1,
        2,
        figsize=(12.0, 5.2),
        gridspec_kw={"width_ratios": [2.1, 1.0]},
    )

    image = ax_map.imshow(
        rd.power_db,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=-dynamic_range_db,
        vmax=0.0,
        extent=(
            rd.velocity_axis_mps[0],
            rd.velocity_axis_mps[-1],
            0.0,
            rd.range_axis_m[-1],
        ),
    )
    ax_map.set_xlim(-doppler_max, doppler_max)
    ax_map.set_ylim(1.0, range_max)
    ax_map.set_xlabel("radial velocity (m/s)  [positive = approaching]")
    ax_map.set_ylabel("range (m)")
    ax_map.set_title("Range-Doppler map with CFAR detections")
    colorbar = fig.colorbar(image, ax=ax_map, pad=0.02)
    colorbar.set_label("normalized power (dB)")

    for det in result.detections:
        ax_map.plot(
            det.velocity_mps,
            det.range_m,
            marker="o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor="white",
            markeredgewidth=1.6,
            linestyle="none",
        )
        ax_map.annotate(
            f"{det.range_m:.1f} m",
            (det.velocity_mps, det.range_m),
            textcoords="offset points",
            xytext=(8, 5),
            color="white",
            fontsize=8,
        )

    for target in result.targets:
        ax_map.plot(
            target.velocity_mps,
            target.range_m,
            marker="+",
            markersize=9,
            color="#ff5d5d",
            markeredgewidth=1.4,
            linestyle="none",
        )

    handles = [
        plt.Line2D([], [], marker="o", color="white", markerfacecolor="none",
                   markersize=9, linestyle="none", label="CFAR detection"),
        plt.Line2D([], [], marker="+", color="#ff5d5d", markersize=9,
                   linestyle="none", label="ground truth"),
    ]
    ax_map.legend(handles=handles, loc="upper left", framealpha=0.85)

    profile_db = rd.range_profile_db()
    ax_profile.plot(profile_db, rd.range_axis_m, color="#1f4e79", linewidth=1.0)
    for det in result.detections:
        ax_profile.plot(
            det.power_db,
            det.range_m,
            marker="o",
            markersize=7,
            markerfacecolor="none",
            markeredgecolor="#d1495b",
        )
    for target in result.targets:
        ax_profile.axhline(target.range_m, color="#ff5d5d", linestyle=":", linewidth=0.9)
    ax_profile.set_ylim(1.0, range_max)
    ax_profile.set_xlim(-dynamic_range_db, 2.0)
    ax_profile.set_xlabel("max-hold power (dB)")
    ax_profile.set_ylabel("range (m)")
    ax_profile.set_title("Range profile")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_beat_signal(result: PipelineResult, path: str | Path) -> Path:
    """Save a small diagnostic figure of the raw beat signal and range FFT."""
    _style()
    cfg = result.cfg
    beat = np.asarray(result.beat)

    fig, (ax_time, ax_fft) = plt.subplots(1, 2, figsize=(11.0, 3.6))

    n_show = min(cfg.samples_used, 80)
    t_us = cfg.fast_time_s[:n_show] * 1e6
    ax_time.plot(t_us, beat[0, :n_show].real, linewidth=0.9, label="real part")
    ax_time.plot(t_us, beat[0, :n_show].imag, linewidth=0.9, alpha=0.7, label="imag part")
    ax_time.set_xlabel("fast time (us, first chirp)")
    ax_time.set_ylabel("beat amplitude (normalized)")
    ax_time.set_title("Simulated beat signal")
    ax_time.legend(loc="upper right", fontsize=7)

    range_fft = np.fft.fft(beat, n=cfg.num_range_bins, axis=1)
    magnitude_db = 20.0 * np.log10(np.abs(range_fft[0]) + 1e-12)
    magnitude_db -= magnitude_db.max()
    ax_fft.plot(cfg.range_axis_m, magnitude_db, color="#2a6f97", linewidth=0.8)
    ax_fft.set_xlim(0.0, cfg.max_range_m)
    ax_fft.set_ylim(-90.0, 3.0)
    ax_fft.set_xlabel("range (m)")
    ax_fft.set_ylabel("magnitude (dB re. strongest peak)")
    ax_fft.set_title("Range FFT of one chirp")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
