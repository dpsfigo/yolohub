# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Batch visualizations for the RTMDet-Ins YOLO subproject (train_batch / val_batch)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


def _to_bgr_uint8(img: torch.Tensor | np.ndarray) -> np.ndarray:
    """NCHW or CHW BGR 0-255 float/uint8 -> HWC uint8 BGR."""
    if torch.is_tensor(img):
        img = img.detach().float().cpu().numpy()
    if img.ndim == 3 and img.shape[0] in {1, 3}:
        img = np.transpose(img, (1, 2, 0))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img)


def _draw_instances(canvas: np.ndarray, boxes, masks, labels, scores=None, names=None, color=(0, 255, 0)) -> np.ndarray:
    out = canvas.copy()
    h, w = out.shape[:2]
    n = 0
    if boxes is not None and len(boxes):
        n = len(boxes)
    if masks is not None and len(masks):
        n = max(n, len(masks))
    for i in range(n):
        c = tuple(int(x) for x in color)
        if masks is not None and i < len(masks):
            m = masks[i]
            if torch.is_tensor(m):
                m = m.detach().cpu().numpy()
            if m.shape[:2] != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                m = m.astype(np.uint8)
            overlay = out.copy()
            overlay[m > 0] = (0.4 * np.array(c) + 0.6 * overlay[m > 0]).astype(np.uint8)
            out = overlay
        if boxes is not None and i < len(boxes):
            b = boxes[i]
            if torch.is_tensor(b):
                b = b.detach().cpu().numpy()
            x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
            cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
            tag = ""
            if labels is not None and i < len(labels):
                lab = int(labels[i])
                tag = names.get(lab, str(lab)) if isinstance(names, dict) else str(lab)
            if scores is not None and i < len(scores):
                tag = f"{tag} {float(scores[i]):.2f}".strip()
            if tag:
                cv2.putText(out, tag, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return out


def mosaic(images: list[np.ndarray], max_side: int = 1920) -> np.ndarray:
    if not images:
        return np.zeros((64, 64, 3), np.uint8)
    n = len(images)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    hs = [im.shape[0] for im in images]
    ws = [im.shape[1] for im in images]
    cell_h, cell_w = max(hs), max(ws)
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 114, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        canvas[r * cell_h : r * cell_h + im.shape[0], c * cell_w : c * cell_w + im.shape[1]] = im
    h, w = canvas.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return canvas


def plot_train_batch(batch: dict, fname, names=None, max_images: int = 4) -> Path:
    imgs = batch["img"]
    gts = batch["gt_instances"]
    n = min(len(gts), max_images, int(imgs.shape[0]))
    panels = []
    for i in range(n):
        canvas = _to_bgr_uint8(imgs[i])
        gt = gts[i]
        panels.append(_draw_instances(canvas, gt.bboxes, gt.masks, gt.labels, names=names, color=(0, 255, 0)))
    path = Path(fname)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mosaic(panels))
    return path


def plot_val_labels(batch: dict, fname, names=None, max_images: int = 4) -> Path:
    return plot_train_batch(batch, fname, names=names, max_images=max_images)


def plot_val_preds(batch: dict, results: list, fname, names=None, max_images: int = 4, score_thr: float = 0.3) -> Path:
    """Overlay predictions in padded/resized coordinates (rescale=False)."""
    imgs = batch["img"]
    n = min(len(results), max_images, int(imgs.shape[0]))
    panels = []
    for i in range(n):
        canvas = _to_bgr_uint8(imgs[i])
        r = results[i]
        boxes = getattr(r, "bboxes", None)
        scores = getattr(r, "scores", None)
        labels = getattr(r, "labels", None)
        masks = getattr(r, "masks", None)
        if scores is not None and len(scores):
            keep = scores >= score_thr
            if keep.any():
                boxes = boxes[keep] if boxes is not None else None
                labels = labels[keep] if labels is not None else None
                masks = masks[keep] if masks is not None else None
                scores = scores[keep]
            else:
                boxes = boxes[:0] if boxes is not None else None
                labels = labels[:0] if labels is not None else None
                masks = masks[:0] if masks is not None else None
                scores = scores[:0]
        panels.append(_draw_instances(canvas, boxes, masks, labels, scores=scores, names=names, color=(0, 0, 255)))
    path = Path(fname)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mosaic(panels))
    return path
