#!/usr/bin/env python3
"""Train default YOLO26n-seg RoI 14/28 with a Mask Scoring R-CNN style MaskIoU branch.

Architecture: P3/P4/P5, roi_size=14, mask_size=28, default two 3x3 mask convs. The only
addition is a small MaskIoU quality head. Training regresses predicted mask vs GT IoU
with L2 (gain 1.0). Inference replaces the one-to-one class score with
`score * pred_mask_iou` and re-sorts, so the branch is used for ranking / scoring.

No Copy-Paste recipe, no P2, no heavier mask head, no Dice+BCE, no better-box or
data-aug weights.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable
/Users/figo/cv/yolohub install.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = str(ROOT / "runs" / "segment")
YAML = "yolo26n-seg-roi-maskiou.yaml"
RUN_NAME = "balloon-roi-maskiou"
IMGSZ = 640


def describe(model, tag: str) -> None:
    head = model.model.model[-1]
    n_conv = sum(1 for m in head.mask_head if m.__class__.__name__ == "Conv")
    has_iou = hasattr(head, "mask_iou_head")
    print(
        f"{tag}: head={type(head).__name__} roi_size={head.roi_size} mask_size={head.mask_size} "
        f"n_mask_conv={n_conv} nl={head.nl} n_roi_proj={len(head.roi_proj)} "
        f"roi_p2={getattr(head, 'roi_p2', None)} mask_iou_head={has_iou} "
        f"stride={head.stride.tolist() if head.stride is not None and head.stride.numel() else head.stride}",
        flush=True,
    )


def main():
    print("YOLO26n-seg RoI MaskIoU: 100 epochs from yolo26n.pt, no freeze, 14/28, P3/P4/P5", flush=True)
    print(f"worktree {ROOT}", flush=True)
    print("score fusion at infer: score_cls * pred_mask_iou, then re-sort", flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)

    model = YOLO(YAML)
    describe(model, "before_load")
    head = model.model.model[-1]
    if type(head).__name__ != "Segment26RoIMaskIoU":
        raise SystemExit(f"expected Segment26RoIMaskIoU, got {type(head).__name__}")
    if head.roi_size != 14 or head.mask_size != 28:
        raise SystemExit("roi/mask size must stay 14/28")
    if head.nl != 3 or len(head.roi_proj) != 3 or getattr(head, "roi_p2", False):
        raise SystemExit("this experiment must stay on P3/P4/P5 only (no P2)")
    n_conv = sum(1 for m in head.mask_head if m.__class__.__name__ == "Conv")
    if n_conv != 2:
        raise SystemExit(f"mask head must stay at two 3x3 convs, got {n_conv}")
    if not hasattr(head, "mask_iou_head"):
        raise SystemExit("missing mask_iou_head")

    model.load(WEIGHTS)
    describe(model, "after_load")
    head = model.model.model[-1]
    if type(head).__name__ != "Segment26RoIMaskIoU":
        raise SystemExit("MaskIoU head was lost after load")

    # Dummy infer check: scores are calibrated and finite.
    model.model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, IMGSZ, IMGSZ)
        out = model.model(x)
    boxes = out[0][0] if isinstance(out, tuple) else out
    # inference returns ((boxes, mask_logits), raw)
    if isinstance(out, tuple) and isinstance(out[0], tuple):
        boxes, masks = out[0]
        print(f"dummy infer: boxes={tuple(boxes.shape)} masks={tuple(masks.shape)} "
              f"score min/max={float(boxes[..., 4].min()):.4f}/{float(boxes[..., 4].max()):.4f}",
              flush=True)
        # scores should be non-increasing after re-sort
        scores = boxes[0, :, 4]
        if not torch.all(scores[:-1] >= scores[1:] - 1e-6):
            raise SystemExit("calibrated scores were not sorted descending")
    model.model.train()

    model.train(
        data=DATA,
        epochs=100,
        imgsz=IMGSZ,
        device="mps",
        project=PROJECT,
        name=RUN_NAME,
        exist_ok=True,
        workers=0,
        batch=8,
        freeze=None,
        optimizer="auto",
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
