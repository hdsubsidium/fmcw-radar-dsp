"""Two-dimensional cell-averaging CFAR detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CfarParams:
    """Geometry and false-alarm rate of a 2D CA-CFAR.

    ``guard_*`` cells around the cell under test are excluded from the noise
    estimate so that target energy does not leak into it.  ``train_*`` is the
    thickness of the training ring outside the guard band, in cells.  The
    default range guard band is wide enough for the Blackman mainlobe of the
    zero-padded range FFT.
    """

    guard_range: int = 8
    guard_doppler: int = 3
    train_range: int = 8
    train_doppler: int = 5
    pfa: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("guard_range", "guard_doppler", "train_range", "train_doppler"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.train_range == 0 and self.train_doppler == 0:
            raise ValueError("at least one training dimension must be non-zero")
        if not 0.0 < self.pfa < 1.0:
            raise ValueError("pfa must be in (0, 1)")

    @property
    def n_training_cells(self) -> int:
        outer = (2 * (self.guard_range + self.train_range) + 1) * (
            2 * (self.guard_doppler + self.train_doppler) + 1
        )
        inner = (2 * self.guard_range + 1) * (2 * self.guard_doppler + 1)
        return outer - inner

    @property
    def alpha(self) -> float:
        """Cell-averaging threshold multiplier for the requested Pfa.

        With N independent exponential noise powers the mean estimate is
        Gamma-distributed and Pfa = (1 + alpha / N)^(-N), hence
        alpha = N * (Pfa^(-1/N) - 1).
        """
        n = self.n_training_cells
        return n * (self.pfa ** (-1.0 / n) - 1.0)


@dataclass(frozen=True)
class CfarResult:
    """Boolean detection mask plus the threshold that produced it."""

    mask: np.ndarray
    threshold: np.ndarray
    alpha: float
    n_training_cells: int

    @property
    def num_detections(self) -> int:
        return int(self.mask.sum())


def ca_cfar_2d(
    power: np.ndarray,
    params: CfarParams | None = None,
    min_range_bin: int = 2,
    max_range_bin: int | None = None,
) -> CfarResult:
    """Run 2D CA-CFAR on a non-negative power map.

    Only cells with a complete training window are evaluated; the outer
    ``guard + train`` border of the map is left undetected.  The box sums are
    computed with an integral image, so the cost is independent of the window
    size.  ``min_range_bin`` blanks the first bins, where DC leakage and
    transmit leakage dominate, and ``max_range_bin`` can clip the far edge.
    """
    power = np.asarray(power, dtype=float)
    if power.ndim != 2:
        raise ValueError("power map must be 2D")
    if not np.all(np.isfinite(power)):
        raise ValueError("power must be finite")
    if np.any(power < 0):
        raise ValueError("power must be non-negative")

    params = params or CfarParams()
    n_range, n_doppler = power.shape
    pad_r = params.guard_range + params.train_range
    pad_d = params.guard_doppler + params.train_doppler
    if n_range <= 2 * pad_r or n_doppler <= 2 * pad_d:
        raise ValueError("power map is too small for the requested CFAR window")

    n_training = params.n_training_cells
    alpha = params.alpha

    integral = np.zeros((n_range + 1, n_doppler + 1), dtype=float)
    integral[1:, 1:] = np.cumsum(np.cumsum(power, axis=0), axis=1)

    def box_sum(
        r0: np.ndarray, r1: np.ndarray, c0: np.ndarray, c1: np.ndarray
    ) -> np.ndarray:
        return (
            integral[np.ix_(r1, c1)]
            - integral[np.ix_(r0, c1)]
            - integral[np.ix_(r1, c0)]
            + integral[np.ix_(r0, c0)]
        )

    rows = np.arange(pad_r, n_range - pad_r)
    cols = np.arange(pad_d, n_doppler - pad_d)

    outer = box_sum(
        rows - pad_r, rows + pad_r + 1, cols - pad_d, cols + pad_d + 1
    )
    guard = box_sum(
        rows - params.guard_range,
        rows + params.guard_range + 1,
        cols - params.guard_doppler,
        cols + params.guard_doppler + 1,
    )
    noise_mean = np.maximum(outer - guard, 0.0) / n_training
    threshold_values = alpha * noise_mean

    tested = power[np.ix_(rows, cols)]
    mask = np.zeros_like(power, dtype=bool)
    mask[np.ix_(rows, cols)] = tested > threshold_values

    threshold = np.full_like(power, np.nan, dtype=float)
    threshold[np.ix_(rows, cols)] = threshold_values

    if min_range_bin > 0:
        mask[: min(min_range_bin, n_range), :] = False
    if max_range_bin is not None:
        mask[max(max_range_bin, 0) :, :] = False

    return CfarResult(
        mask=mask,
        threshold=threshold,
        alpha=alpha,
        n_training_cells=n_training,
    )
