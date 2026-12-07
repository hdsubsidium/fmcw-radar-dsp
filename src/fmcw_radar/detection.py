"""Peak clustering and target association on top of the CFAR mask."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage

from .cfar import CfarResult
from .config import RadarConfig
from .processing import RangeDopplerMap
from .waveform import Target


@dataclass(frozen=True)
class Detection:
    """A clustered CFAR detection expressed in physical units."""

    range_m: float
    velocity_mps: float
    power_db: float
    range_bin: int
    doppler_bin: int
    cluster_size: int

    def __str__(self) -> str:
        return (
            f"R={self.range_m:6.2f} m  v={self.velocity_mps:+6.2f} m/s  "
            f"P={self.power_db:6.1f} dB  cells={self.cluster_size}"
        )


def _parabolic_offset(left: float, center: float, right: float) -> float:
    """Vertex offset in [-0.5, 0.5] of a parabola through three log-power bins."""
    denominator = left - 2.0 * center + right
    if denominator >= -1e-12:
        return 0.0
    offset = 0.5 * (left - right) / denominator
    return float(np.clip(offset, -0.5, 0.5))


def extract_detections(
    cfar: CfarResult | np.ndarray,
    rd: RangeDopplerMap,
    cfg: RadarConfig,
    min_cluster_size: int = 2,
    min_snr_db: float = 8.0,
) -> list[Detection]:
    """Group adjacent CFAR cells into one detection each.

    Clusters are 8-connected components of the mask.  A cluster is dropped if
    it is smaller than ``min_cluster_size`` cells or if its peak is less than
    ``min_snr_db`` above the median of the map; both rules suppress isolated
    noise cells that slip through the CFAR threshold.  The peak position is
    refined by fitting a parabola to the three log-power bins around it, which
    recovers a fraction of a bin.
    """
    if min_cluster_size < 1:
        raise ValueError("min_cluster_size must be at least 1")
    mask = cfar.mask if isinstance(cfar, CfarResult) else np.asarray(cfar, dtype=bool)
    if mask.shape != rd.power.shape:
        raise ValueError("CFAR mask and power map must have the same shape")

    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return []

    noise_floor_db = float(np.median(rd.power_db))
    range_step = cfg.range_bin_spacing_m
    doppler_step = cfg.doppler_bin_spacing_mps
    n_doppler = rd.power.shape[1]

    detections: list[Detection] = []
    for label_id in range(1, count + 1):
        cells = np.argwhere(labels == label_id)
        size = len(cells)
        if size < min_cluster_size:
            continue

        cell_power = rd.power[cells[:, 0], cells[:, 1]]
        peak_index = int(np.argmax(cell_power))
        i, j = (int(v) for v in cells[peak_index])
        peak_db = float(rd.power_db[i, j])
        if peak_db < noise_floor_db + min_snr_db:
            continue

        offset_r = 0.0
        if 0 < i < rd.power.shape[0] - 1:
            offset_r = _parabolic_offset(
                rd.power_db[i - 1, j], rd.power_db[i, j], rd.power_db[i + 1, j]
            )
        offset_d = 0.0
        if 0 < j < n_doppler - 1:
            offset_d = _parabolic_offset(
                rd.power_db[i, j - 1], rd.power_db[i, j], rd.power_db[i, j + 1]
            )

        detections.append(
            Detection(
                range_m=(i + offset_r) * range_step,
                velocity_mps=(j - n_doppler // 2 + offset_d) * doppler_step,
                power_db=peak_db,
                range_bin=i,
                doppler_bin=j,
                cluster_size=size,
            )
        )

    detections.sort(key=lambda d: d.range_m)
    return detections


@dataclass(frozen=True)
class Association:
    """A truth target paired with the closest detection inside the gates."""

    target: Target
    detection: Detection
    range_error_m: float
    velocity_error_mps: float


@dataclass(frozen=True)
class AssociationResult:
    matches: tuple[Association, ...]
    unmatched_targets: tuple[Target, ...]
    unmatched_detections: tuple[Detection, ...]

    @property
    def max_range_error_m(self) -> float:
        return max((abs(m.range_error_m) for m in self.matches), default=float("nan"))

    @property
    def max_velocity_error_mps(self) -> float:
        return max(
            (abs(m.velocity_error_mps) for m in self.matches), default=float("nan")
        )


def associate_detections(
    detections: list[Detection],
    targets: list[Target] | tuple[Target, ...],
    range_gate_m: float = 1.0,
    velocity_gate_mps: float = 1.5,
) -> AssociationResult:
    """Greedy nearest-neighbour association of detections to ground truth.

    Every target/detection pair inside both gates gets a normalised cost; pairs
    are accepted from lowest to highest cost as long as neither side is already
    used.  For a handful of well-separated targets this is equivalent to the
    optimal assignment and much easier to read.
    """
    if not math.isfinite(range_gate_m) or range_gate_m <= 0.0:
        raise ValueError("range_gate_m must be positive")
    if not math.isfinite(velocity_gate_mps) or velocity_gate_mps <= 0.0:
        raise ValueError("velocity_gate_mps must be positive")

    candidates: list[tuple[float, int, int, float, float]] = []
    for ti, target in enumerate(targets):
        for di, det in enumerate(detections):
            dr = det.range_m - target.range_m
            dv = det.velocity_mps - target.velocity_mps
            if abs(dr) <= range_gate_m and abs(dv) <= velocity_gate_mps:
                cost = (dr / range_gate_m) ** 2 + (dv / velocity_gate_mps) ** 2
                candidates.append((cost, ti, di, dr, dv))
    candidates.sort(key=lambda item: item[0])

    used_targets: set[int] = set()
    used_detections: set[int] = set()
    matches: list[Association] = []
    for _, ti, di, dr, dv in candidates:
        if ti in used_targets or di in used_detections:
            continue
        used_targets.add(ti)
        used_detections.add(di)
        matches.append(
            Association(
                target=targets[ti],
                detection=detections[di],
                range_error_m=dr,
                velocity_error_mps=dv,
            )
        )

    matches.sort(key=lambda m: m.target.range_m)
    return AssociationResult(
        matches=tuple(matches),
        unmatched_targets=tuple(t for i, t in enumerate(targets) if i not in used_targets),
        unmatched_detections=tuple(
            d for i, d in enumerate(detections) if i not in used_detections
        ),
    )
