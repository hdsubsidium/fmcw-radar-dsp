"""Educational FMCW radar signal processing: simulation, range-Doppler, CFAR."""

from .cfar import CfarParams, CfarResult, ca_cfar_2d
from .config import RadarConfig
from .detection import Detection, associate_detections, extract_detections
from .pipeline import PipelineResult, run_pipeline
from .processing import RangeDopplerMap, compute_range_doppler
from .waveform import Target, simulate_beat_signal

__version__ = "0.1.0"

__all__ = [
    "CfarParams",
    "CfarResult",
    "Detection",
    "PipelineResult",
    "RadarConfig",
    "RangeDopplerMap",
    "Target",
    "associate_detections",
    "ca_cfar_2d",
    "compute_range_doppler",
    "extract_detections",
    "run_pipeline",
    "simulate_beat_signal",
]
