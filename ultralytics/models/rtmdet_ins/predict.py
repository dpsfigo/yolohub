# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Predictor for RTMDet-Ins using official keep-ratio Resize + Pad (not YOLO letterbox)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import DEFAULT_CFG, LOGGER, ops
from ultralytics.utils.torch_utils import unwrap_model

from .data import preprocess_image


class RTMDetInsPredictor(BasePredictor):
    """Run official-preprocess inference and wrap outputs as Ultralytics Results."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        overrides.setdefault("task", "segment")
        overrides.setdefault("imgsz", 1024)
        super().__init__(cfg, overrides, _callbacks)
        self._metas = []

    def preprocess(self, im):
        """im: list of numpy images (BGR) or a tensor batch already padded."""
        if isinstance(im, torch.Tensor):
            imgs = im.to(self.device, dtype=torch.float32)
            # Caller already padded; synthesize dummy metas.
            self._metas = [
                {
                    "ori_shape": (int(imgs.shape[-2]), int(imgs.shape[-1])),
                    "img_shape": (int(imgs.shape[-2]), int(imgs.shape[-1])),
                    "pad_shape": (int(imgs.shape[-2]), int(imgs.shape[-1])),
                    "scale_factor": (1.0, 1.0),
                }
                for _ in range(imgs.shape[0])
            ]
            return imgs
        imgsz = int(self.args.imgsz) if not isinstance(self.args.imgsz, (list, tuple)) else int(max(self.args.imgsz))
        tensors, metas = [], []
        for img in im:
            if isinstance(img, (str, Path)):
                img = cv2.imread(str(img), cv2.IMREAD_COLOR)
            elif img.ndim == 3 and img.shape[0] in {1, 3} and img.shape[-1] not in {1, 3}:
                img = np.transpose(img, (1, 2, 0))
            padded, meta = preprocess_image(img, scale=(imgsz, imgsz), pad_size=(imgsz, imgsz))
            tensors.append(torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).float())
            metas.append(meta)
        self._metas = metas
        return torch.stack(tensors, 0).to(self.device)

    def inference(self, im, *args, **kwargs):
        model = unwrap_model(self.model)
        if not hasattr(model, "predict"):
            raise TypeError("RTMDetInsPredictor requires an RTMDetInsDetector")
        with torch.no_grad():
            return model.predict(im, self._metas, rescale=True)

    def postprocess(self, preds, img, orig_imgs):
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs) if isinstance(orig_imgs, torch.Tensor) else [orig_imgs]
        results = []
        names = getattr(unwrap_model(self.model), "names", self.model.names)
        for i, pred in enumerate(preds):
            orig = orig_imgs[i]
            if isinstance(orig, torch.Tensor):
                orig = orig.cpu().numpy()
                if orig.ndim == 3 and orig.shape[0] in {1, 3}:
                    orig = np.transpose(orig, (1, 2, 0))
            path = self.batch[0][i] if isinstance(self.batch[0], (list, tuple)) else self.batch[0]
            boxes = pred.bboxes
            if boxes is not None and boxes.numel():
                xyxy = boxes
                conf = pred.scores
                cls = pred.labels
                # Results expects (N, 6) xyxy, conf, cls
                det = torch.cat([xyxy, conf[:, None], cls[:, None].float()], dim=1)
            else:
                det = torch.zeros((0, 6), device=self.device)
            masks = pred.masks if getattr(pred, "masks", None) is not None and pred.masks.numel() else None
            results.append(Results(orig_img=orig, path=str(path), names=names, boxes=det, masks=masks))
        return results
