"""End-to-end simulation and processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cfar import CfarParams, CfarResult, ca_cfar_2d
from .config import RadarConfig
from .detection import (
    AssociationResult,
    Detection,
    associate_detections,
    extract_detections,
)
from .processing import RangeDopplerMap, compute_range_doppler
from .waveform import Target, simulate_beat_signal

#: A small highway scene used by the demo and the end-to-end tests.
DEFAULT_TARGETS: tuple[Target, ...] = (
    Target(range_m=18.0, velocity_mps=7.5, amplitude=1.00),
    Target(range_m=25.0, velocity_mps=-12.0, amplitude=0.65),
    Target(range_m=40.0, velocity_mps=2.0, amplitude=0.45),
    Target(range_m=52.0, velocity_mps=-5.0, amplitude=0.30),
)


@dataclass(frozen=True)
class PipelineResult:
    """Everything produced by one simulated measurement."""

    cfg: RadarConfig
    targets: tuple[Target, ...]
    beat: np.ndarray
    rd_map: RangeDopplerMap
    cfar: CfarResult
    detections: tuple[Detection, ...]
    association: AssociationResult
    noise_std: float
    seed: int | None

    @property
    def matched_targets(self) -> int:
        return len(self.association.matches)


def run_pipeline(
    cfg: RadarConfig | None = None,
    targets: tuple[Target, ...] = DEFAULT_TARGETS,
    noise_std: float = 0.05,
    seed: int | None = 7,
    cfar_params: CfarParams | None = None,
    min_cluster_size: int = 2,
    min_snr_db: float = 8.0,
) -> PipelineResult:
    """Simulate a beat signal, build the range-Doppler map and detect targets."""
    cfg = cfg or RadarConfig()
    beat = simulate_beat_signal(cfg, targets, noise_std=noise_std, seed=seed)
    rd_map = compute_range_doppler(beat, cfg)
    cfar = ca_cfar_2d(rd_map.power, cfar_params or CfarParams())
    detections = extract_detections(
        cfar,
        rd_map,
        cfg,
        min_cluster_size=min_cluster_size,
        min_snr_db=min_snr_db,
    )
    association = associate_detections(detections, targets)
    return PipelineResult(
        cfg=cfg,
        targets=targets,
        beat=beat,
        rd_map=rd_map,
        cfar=cfar,
        detections=tuple(detections),
        association=association,
        noise_std=noise_std,
        seed=seed,
    )
