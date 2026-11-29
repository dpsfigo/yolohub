# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""YOLO Model interface for official RTMDet-Ins, analogous to ultralytics.models.rtdetr.RTDETR.

Kept as its own model family so YOLO Segment26 heads / losses are untouched.
"""
from __future__ import annotations

from pathlib import Path

from ultralytics.engine.model import Model
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import LOGGER

from .detector import RTMDetInsDetector, RTMDetInsModel, build_rtmdet_ins_m
from .predict import RTMDetInsPredictor
from .train import RTMDetInsTrainer
from .val import RTMDetInsValidator


class RTMDetIns(Model):
    """Ultralytics entry point for the ported official RTMDet-Ins-M detector.

    Examples:
        >>> from ultralytics import RTMDetIns
        >>> model = RTMDetIns("rtmdet-ins-m.yaml")
        >>> model.train(data="balloon-seg.yaml", epochs=2, device="mps", workers=0)
        >>> model.val(data="balloon-seg.yaml")
    """

    def __init__(self, model: str | Path | Model = "rtmdet-ins-m.yaml", task: str | None = None, verbose: bool = False):
        if isinstance(model, (str, Path)):
            path = Path(model)
            if path.suffix.lower() in {".pth", ".pt"} and path.is_file() and not self._is_ultralytics_pt(path):
                # Official / experiment-31 raw state: build a 1-class balloon model and load tensors.
                super().__init__(model="rtmdet-ins-m.yaml", task=task or "segment", verbose=verbose)
                self.load_official(path)
                return
        super().__init__(model=model, task=task or "segment", verbose=verbose)

    @staticmethod
    def _is_ultralytics_pt(path: Path) -> bool:
        """True for BaseTrainer checkpoints (live ema/model module), including stripped best.pt."""
        try:
            import torch
            from torch import nn

            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict):
                return False
            if isinstance(ckpt.get("ema"), nn.Module) or isinstance(ckpt.get("model"), nn.Module):
                return True
            return "train_args" in ckpt and ckpt.get("version") is not None
        except Exception:
            return False

    def load_official(self, weights, num_classes: int | None = None):
        """Load an official MMDetection or experiment-31 ``state_dict`` / ``best_state.pth``."""
        nc = int(num_classes or getattr(self.model, "nc", 1) or 1)
        if not isinstance(self.model, RTMDetInsDetector) or int(getattr(self.model, "nc", -1)) != nc:
            self.model = build_rtmdet_ins_m(num_classes=nc)
            self.model.task = "segment"
        report = self.model.load(weights)
        LOGGER.info(f"RTMDet-Ins official weights: {report}")
        return self

    @property
    def task_map(self) -> dict:
        return {
            "segment": {
                "predictor": RTMDetInsPredictor,
                "validator": RTMDetInsValidator,
                "trainer": RTMDetInsTrainer,
                "model": RTMDetInsModel,
            }
        }
