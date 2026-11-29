#!/usr/bin/env python3
"""Train YOLO26n-seg RoI with Dice+BCE mask loss. Architecture stays default 14/28, P3/P4/P5, light head.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable /Users/figo/cv/yolohub install.

Mask loss: L = 1.0 * L_BCE + 1.0 * L_Dice, enabled by SegmentLoss26RoI.MASK_LOSS = "dice_bce"
before the trainer builds the criterion. Default class attribute remains "bce" for rollback.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO
from ultralytics.utils.loss import SegmentLoss26RoI

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = str(ROOT / "runs" / "segment")
YAML = "yolo26n-seg-roi.yaml"


def main():
    # Enable Dice+BCE only for this run. Do not change the class default in loss.py.
    SegmentLoss26RoI.MASK_LOSS = "dice_bce"
    SegmentLoss26RoI.BCE_WEIGHT = 1.0
    SegmentLoss26RoI.DICE_WEIGHT = 1.0

    print(
        "YOLO26n-seg RoI Dice+BCE: 100 epochs from yolo26n.pt, no freeze, "
        "mask 14/28, no P2, default light mask head",
        flush=True,
    )
    print("worktree", ROOT, flush=True)
    import ultralytics
    from ultralytics.utils import loss as loss_mod

    print("ultralytics", ultralytics.__file__, flush=True)
    print("loss module", loss_mod.__file__, flush=True)
    print(
        f"MASK_LOSS={SegmentLoss26RoI.MASK_LOSS} "
        f"BCE_WEIGHT={SegmentLoss26RoI.BCE_WEIGHT} "
        f"DICE_WEIGHT={SegmentLoss26RoI.DICE_WEIGHT}",
        flush=True,
    )
    model = YOLO(YAML)
    head = model.model.model[-1]
    n_conv = sum(1 for m in head.mask_head if m.__class__.__name__ == "Conv")
    print(
        f"head={type(head).__name__} mask_num_convs={getattr(head, 'mask_num_convs', None)} "
        f"n_conv={n_conv} roi_size={head.roi_size} mask_size={head.mask_size} nl={head.nl} "
        f"stride={head.stride.tolist()} n_roi_proj={len(head.roi_proj)} "
        f"head_index={len(model.model.model) - 1}",
        flush=True,
    )
    if type(head).__name__ != "Segment26RoI":
        raise SystemExit(f"expected Segment26RoI, got {type(head).__name__}")
    # The original 68d97f407 head has no mask_num_convs attribute; it is a fixed two-conv stack.
    if n_conv != 2:
        raise SystemExit(f"this experiment must keep the default lightweight mask head (two 3x3 convs), got n_conv={n_conv}")
    if hasattr(head, "mask_num_convs") and int(head.mask_num_convs) != 2:
        raise SystemExit("mask_num_convs must stay at the default 2")
    if head.roi_size != 14 or head.mask_size != 28:
        raise SystemExit("roi/mask size must stay 14/28")
    if head.nl != 3 or len(head.roi_proj) != 3:
        raise SystemExit("this experiment must stay on P3/P4/P5 only (no P2)")
    model.load(WEIGHTS)
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        device="mps",
        project=PROJECT,
        name="balloon-roi-dice-bce",
        exist_ok=True,
        workers=0,
        batch=8,
        freeze=None,
        optimizer="auto",
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
