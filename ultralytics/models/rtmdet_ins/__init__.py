# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Independent RTMDet-Ins subproject inside yolohub.

Import as ``from ultralytics import RTMDetIns`` or ``from ultralytics.models.rtmdet_ins import RTMDetIns``.
Does not modify YOLO Segment26 heads or losses.
"""

from .detector import RTMDetInsDetector, RTMDetInsModel, build_rtmdet_ins_m
from .model import RTMDetIns
from .predict import RTMDetInsPredictor
from .train import RTMDetInsTrainer
from .val import RTMDetInsValidator

__all__ = (
    "RTMDetIns",
    "RTMDetInsDetector",
    "RTMDetInsModel",
    "RTMDetInsPredictor",
    "RTMDetInsTrainer",
    "RTMDetInsValidator",
    "build_rtmdet_ins_m",
)
