"""Identity-Deadline Scheduling (IDS) for UAV multi-object tracking."""

from .scheduler import (
    IDSScheduler,
    DEFAULT_WEIGHTS,
    peek_predict_tlwh,
    crop_resize,
    eligible_tracks,
    EMO_MIN_BOX_AREA,
    EMO_VERTICAL,
    CROP_SIZE,
)

__version__ = "1.0.0"
__all__ = [
    "IDSScheduler", "DEFAULT_WEIGHTS", "peek_predict_tlwh",
    "crop_resize", "eligible_tracks",
    "EMO_MIN_BOX_AREA", "EMO_VERTICAL", "CROP_SIZE",
]
