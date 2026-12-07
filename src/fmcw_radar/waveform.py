"""Synthesis of the complex beat signal of multiple point targets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from .config import SPEED_OF_LIGHT, RadarConfig


@dataclass(frozen=True)
class Target:
    """A point target in the radar's field of view.

    ``amplitude`` is the beat-signal amplitude relative to the ADC full scale
    and ``phase_rad`` is a constant phase offset (e.g. from a previous
    measurement).  No antenna pattern or path loss is modelled.
    """

    range_m: float
    velocity_mps: float
    amplitude: float = 1.0
    phase_rad: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.range_m) or self.range_m < 0:
            raise ValueError("range_m must be finite and non-negative")
        if not math.isfinite(self.velocity_mps):
            raise ValueError("velocity_mps must be finite")
        if not math.isfinite(self.amplitude) or self.amplitude < 0:
            raise ValueError("amplitude must be finite and non-negative")
        if not math.isfinite(self.phase_rad):
            raise ValueError("phase_rad must be finite")

    def beat_frequency_hz(self, cfg: RadarConfig) -> float:
        """f_b = 2 R K / c, the fast-time frequency caused by the range."""
        return 2.0 * self.range_m * cfg.slope_hz_per_s / SPEED_OF_LIGHT

    def doppler_frequency_hz(self, cfg: RadarConfig) -> float:
        """f_d = 2 v / lambda, the slow-time frequency caused by the velocity."""
        return 2.0 * self.velocity_mps / cfg.wavelength_m


def simulate_beat_signal(
    cfg: RadarConfig,
    targets: Sequence[Target],
    noise_std: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """Return the complex beat signal of shape ``(num_chirps, samples_used)``.

    For a target at range ``R`` moving with radial velocity ``v`` the
    de-chirped signal of chirp ``n`` at fast time ``t`` is

        s(t, n) = A exp(j[2*pi*(f_b*t + f_d*n*T) + phi])

    with ``f_b = 2 R K / c`` and ``f_d = 2 v / lambda``.  The model assumes the
    target stays inside one range bin during a chirp (no range migration) and
    ignores the small coupling between Doppler and beat frequency.

    ``noise_std`` is the RMS magnitude of the added circular complex Gaussian
    noise: each I/Q component has standard deviation ``noise_std / sqrt(2)``,
    so ``mean(|n|^2) == noise_std**2``.
    """
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be finite and non-negative")

    beat = np.zeros((cfg.num_chirps, cfg.samples_used), dtype=np.complex128)
    fast = cfg.fast_time_s
    slow = cfg.slow_time_s

    for target in targets:
        phase = 2.0 * np.pi * (
            target.beat_frequency_hz(cfg) * fast[np.newaxis, :]
            + target.doppler_frequency_hz(cfg) * slow[:, np.newaxis]
        ) + target.phase_rad
        beat += target.amplitude * np.exp(1j * phase)

    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(beat.shape) + 1j * rng.standard_normal(beat.shape)
        beat += noise_std / np.sqrt(2.0) * noise

    return beat
