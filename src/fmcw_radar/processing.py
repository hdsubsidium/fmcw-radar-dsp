"""Range and Doppler FFT processing into a range-Doppler map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import windows

from .config import RadarConfig


def make_window(name: str, size: int) -> np.ndarray:
    """Periodic FFT window by name (``rect`` maps to a rectangular window)."""
    if name in {"rect", "rectangular", "boxcar", "none"}:
        return np.ones(size)
    try:
        return windows.get_window(name, size, fftbins=True)
    except ValueError as exc:  # pragma: no cover - message depends on scipy
        raise ValueError(f"unsupported window {name!r}") from exc


def range_fft(beat: np.ndarray, cfg: RadarConfig) -> np.ndarray:
    """Range-compress the beat signal.

    A window is applied along fast time (to control range sidelobes) and the
    result is zero-padded to ``num_range_bins`` before the FFT.  The output is
    complex with shape ``(num_chirps, num_range_bins)``; because the beat
    signal is analytic, bin ``k`` maps directly to range
    ``k * max_range / num_range_bins``.
    """
    expected = (cfg.num_chirps, cfg.samples_used)
    if beat.shape != expected:
        raise ValueError(f"beat signal must have shape {expected}, got {beat.shape}")

    window = make_window(cfg.range_window, cfg.samples_used)
    return np.fft.fft(beat * window[np.newaxis, :], n=cfg.num_range_bins, axis=1)


def doppler_fft(range_cube: np.ndarray, cfg: RadarConfig) -> np.ndarray:
    """Doppler-process the range cube into a range-Doppler spectrum.

    A window is applied along slow time and the FFT is shifted so that zero
    velocity sits in the middle of the axis.  The result has shape
    ``(num_range_bins, num_doppler_bins)``.
    """
    expected = (cfg.num_chirps, cfg.num_range_bins)
    if range_cube.shape != expected:
        raise ValueError(
            f"range cube must have shape {expected}, got {range_cube.shape}"
        )

    window = make_window(cfg.doppler_window, cfg.num_chirps)
    spectrum = np.fft.fftshift(
        np.fft.fft(range_cube * window[:, np.newaxis], n=cfg.num_doppler_bins, axis=0),
        axes=0,
    )
    return spectrum.T


@dataclass(frozen=True)
class RangeDopplerMap:
    """Power map with its physical axes.

    ``power`` is normalised so that the strongest cell is 1.0, which keeps the
    CFAR threshold independent of the FFT's absolute scaling.
    """

    power: np.ndarray
    power_db: np.ndarray
    range_axis_m: np.ndarray
    velocity_axis_mps: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.power.shape

    def peak(self) -> tuple[int, int]:
        """Indices of the strongest cell as ``(range_bin, doppler_bin)``."""
        idx = np.unravel_index(np.argmax(self.power), self.power.shape)
        return int(idx[0]), int(idx[1])

    def range_profile_db(self) -> np.ndarray:
        """Max-hold across Doppler, in dB, for a compact range plot."""
        return 10.0 * np.log10(np.max(self.power, axis=1) + 1e-12)


def compute_range_doppler(beat: np.ndarray, cfg: RadarConfig) -> RangeDopplerMap:
    """Run the full range-FFT / Doppler-FFT chain and normalise the power."""
    rd_complex = doppler_fft(range_fft(beat, cfg), cfg)
    power = np.abs(rd_complex) ** 2
    peak = float(power.max())
    if peak > 0.0:
        power = power / peak
    power_db = 10.0 * np.log10(power + 1e-12)
    return RangeDopplerMap(
        power=power,
        power_db=power_db,
        range_axis_m=cfg.range_axis_m,
        velocity_axis_mps=cfg.velocity_axis_mps,
    )
