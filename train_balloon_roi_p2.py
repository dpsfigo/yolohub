#!/usr/bin/env python3
"""Train YOLO26n-seg RoI with P2 (stride 4) as an extra RoIAlign source. Mask head stays 14/28.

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
YAML = "yolo26n-seg-roi-p2.yaml"


def main():
    print("YOLO26n-seg RoI P2: 100 epochs from yolo26n.pt, no freeze, mask 14/28", flush=True)
    print("worktree", ROOT, flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)
    model = YOLO(YAML)
    head = model.model.model[-1]
    print(
        f"head={type(head).__name__} roi_p2={getattr(head, 'roi_p2', None)} "
        f"roi_size={head.roi_size} mask_size={head.mask_size} nl={head.nl} "
        f"stride={head.stride.tolist()} head_index={len(model.model.model) - 1}",
        flush=True,
    )
    model.load(WEIGHTS)
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        device="mps",
        project=PROJECT,
        name="balloon-roi-p2",
        exist_ok=True,
        workers=0,
        batch=8,
        freeze=None,
        optimizer="auto",
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
