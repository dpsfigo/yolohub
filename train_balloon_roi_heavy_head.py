#!/usr/bin/env python3
"""Train YOLO26n-seg RoI with a heavier Mask R-CNN style mask head. Size stays 14/28, no P2.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable /Users/figo/cv/yolohub install.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = str(ROOT / "runs" / "segment")
YAML = "yolo26n-seg-roi-heavy-head.yaml"


def main():
    print("YOLO26n-seg RoI heavy mask head: 100 epochs from yolo26n.pt, no freeze, mask 14/28, no P2", flush=True)
    print("worktree", ROOT, flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)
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
    if int(getattr(head, "mask_num_convs", 0)) != 4 or n_conv != 4:
        raise SystemExit("expected mask_num_convs=4 (four 3x3 convs) for this experiment")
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
        name="balloon-roi-heavy-head",
        exist_ok=True,
        workers=0,
        batch=8,
        freeze=None,
        optimizer="auto",
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
