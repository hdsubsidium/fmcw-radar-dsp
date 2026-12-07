"""Configuration and derived quantities for a sawtooth FMCW radar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0


@dataclass(frozen=True)
class RadarConfig:
    """Parameters of one coherent FMCW measurement.

    A measurement is a burst of ``num_chirps`` identical sawtooth chirps.  The
    fast-time axis runs inside a chirp and the slow-time axis runs across
    chirps.  Positive target velocity means the target is approaching, i.e. the
    range is decreasing.
    """

    carrier_hz: float = 77.0e9
    bandwidth_hz: float = 1.0e9
    chirp_time_s: float = 40.0e-6
    num_chirps: int = 128
    sample_rate_hz: float = 10.0e6
    num_samples: int | None = None
    num_range_bins: int = 512
    num_doppler_bins: int = 128
    range_window: str = "blackman"
    doppler_window: str = "hann"

    def __post_init__(self) -> None:
        if self.carrier_hz <= 0:
            raise ValueError("carrier_hz must be positive")
        if self.bandwidth_hz <= 0:
            raise ValueError("bandwidth_hz must be positive")
        if self.bandwidth_hz >= self.carrier_hz:
            raise ValueError("bandwidth_hz must be smaller than carrier_hz")
        if self.chirp_time_s <= 0:
            raise ValueError("chirp_time_s must be positive")
        if self.num_chirps < 2:
            raise ValueError("num_chirps must be at least 2")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if self.num_samples is None:
            if self.samples_per_chirp < 2:
                raise ValueError("chirp_time_s * sample_rate_hz must give >= 2 samples")
        elif self.num_samples > self.samples_per_chirp:
            raise ValueError(
                "num_samples cannot exceed chirp_time_s * sample_rate_hz"
            )
        elif self.num_samples < 2:
            raise ValueError("num_samples must be at least 2")
        if self.num_range_bins < self.samples_used:
            raise ValueError("num_range_bins must be >= samples used per chirp")
        if self.num_doppler_bins < self.num_chirps:
            raise ValueError("num_doppler_bins must be >= num_chirps")

    # ---------------------------------------------------------------- geometry
    @property
    def wavelength_m(self) -> float:
        """Free-space wavelength at the carrier frequency."""
        return SPEED_OF_LIGHT / self.carrier_hz

    @property
    def slope_hz_per_s(self) -> float:
        """Chirp slope K = B / T."""
        return self.bandwidth_hz / self.chirp_time_s

    # ------------------------------------------------------------ sampling grid
    @property
    def samples_per_chirp(self) -> int:
        """Number of ADC samples available per chirp (independent of truncation)."""
        return int(round(self.sample_rate_hz * self.chirp_time_s))

    @property
    def samples_used(self) -> int:
        """Number of samples actually processed (``num_samples`` or the maximum)."""
        return self.num_samples if self.num_samples is not None else self.samples_per_chirp

    @property
    def fast_time_s(self) -> np.ndarray:
        """Fast-time sample instants inside one chirp."""
        return np.arange(self.samples_used) / self.sample_rate_hz

    @property
    def slow_time_s(self) -> np.ndarray:
        """Slow-time instants (start of each chirp)."""
        return np.arange(self.num_chirps) * self.chirp_time_s

    # ------------------------------------------------------------- resolution
    @property
    def nominal_range_resolution_m(self) -> float:
        """Nominal range resolution ``c / (2B)`` of the full chirp.

        This assumes the ADC observes the whole swept bandwidth ``B`` over the
        full chirp.  It is a property of the waveform alone and does not depend
        on ``num_samples``.
        """
        return SPEED_OF_LIGHT / (2.0 * self.bandwidth_hz)

    @property
    def observed_bandwidth_hz(self) -> float:
        """Bandwidth actually swept while the processed samples are taken.

        The ADC stops after ``samples_used`` fast-time samples, observing only
        ``T_obs = samples_used / sample_rate_hz`` of the chirp, i.e.
        ``K * T_obs`` of the sweep.  It equals ``bandwidth_hz`` for an
        untruncated chirp and shrinks when ``num_samples`` truncates it.
        """
        return self.slope_hz_per_s * self.samples_used / self.sample_rate_hz

    @property
    def range_resolution_m(self) -> float:
        """Effective range resolution of the data actually processed.

        ``c / (2 * observed_bandwidth_hz)``.  For an untruncated chirp this is
        the nominal ``c / (2B)``; truncating to ``num_samples`` scales it by
        ``samples_per_chirp / samples_used`` (coarser).  It is the physical
        limit: the finer ``range_bin_spacing_m`` of a zero-padded FFT only
        interpolates the spectrum between bins and cannot beat it.
        """
        return SPEED_OF_LIGHT / (2.0 * self.observed_bandwidth_hz)

    @property
    def max_range_m(self) -> float:
        """Unambiguous range for complex sampling: c * fs / (2K)."""
        return SPEED_OF_LIGHT * self.sample_rate_hz / (2.0 * self.slope_hz_per_s)

    @property
    def velocity_resolution_mps(self) -> float:
        """Doppler resolution lambda / (2 * N * T)."""
        return self.wavelength_m / (2.0 * self.num_chirps * self.chirp_time_s)

    @property
    def max_velocity_mps(self) -> float:
        """Unambiguous velocity lambda / (4T) for one transmitter."""
        return self.wavelength_m / (4.0 * self.chirp_time_s)

    # --------------------------------------------------------------- FFT axes
    @property
    def range_bin_spacing_m(self) -> float:
        """Spacing of the (possibly zero-padded) FFT grid, ``R_max / N_r``.

        This is the grid step, not the resolution: zero-padding to more bins
        shrinks it without sharpening the observed range resolution.
        """
        return self.max_range_m / self.num_range_bins

    @property
    def doppler_bin_spacing_mps(self) -> float:
        """Velocity step of the (possibly zero-padded) Doppler FFT grid."""
        return self.wavelength_m / (2.0 * self.chirp_time_s * self.num_doppler_bins)

    @property
    def range_axis_m(self) -> np.ndarray:
        """Range coordinate for every range-FFT bin."""
        return np.arange(self.num_range_bins, dtype=float) * self.range_bin_spacing_m

    @property
    def velocity_axis_mps(self) -> np.ndarray:
        """Velocity coordinate after ``fftshift`` of the Doppler FFT."""
        bins = np.arange(self.num_doppler_bins, dtype=float) - self.num_doppler_bins // 2
        return bins * self.doppler_bin_spacing_mps

    def summary(self) -> dict[str, float]:
        """Derived quantities that are useful to print next to the raw settings."""
        return {
            "wavelength_m": self.wavelength_m,
            "slope_hz_per_s": self.slope_hz_per_s,
            "samples_per_chirp": self.samples_per_chirp,
            "samples_used": self.samples_used,
            "observed_bandwidth_hz": self.observed_bandwidth_hz,
            "nominal_range_resolution_m": self.nominal_range_resolution_m,
            "range_resolution_m": self.range_resolution_m,
            "range_bin_spacing_m": self.range_bin_spacing_m,
            "max_range_m": self.max_range_m,
            "velocity_resolution_mps": self.velocity_resolution_mps,
            "max_velocity_mps": self.max_velocity_mps,
        }
