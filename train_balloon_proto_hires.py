#!/usr/bin/env python3
"""Train official YOLO26n-seg proto at higher prototype resolution.

Default `yolo26-seg.yaml` is not modified. This script loads the sibling config
`yolo26n-seg-proto-hires.yaml`, whose only architectural change is
`Segment26HiRes`: Proto26's P3 upsample goes from 2x (~160x160 at imgsz=640)
to 4x (~320x320). `mask_ratio` is set to 2 so training GT masks stay 320x320
and the mask loss does not bilinear-downsample proto back to 160.

No RoI, no P2, no heavier head, no loss change, and no better-box weights.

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
YAML = str(ROOT / "yolo26n-seg-proto-hires.yaml")
RUN_NAME = "balloon-proto-hires"
IMGSZ = 640


def describe_proto(model, tag: str) -> None:
    head = model.model.model[-1]
    up = head.proto.upsample
    print(
        f"{tag}: head={type(head).__name__} proto={type(head.proto).__name__} "
        f"upsample={type(up).__name__}(k={up.kernel_size}, s={up.stride}, p={up.padding}) "
        f"in_ch={up.in_channels}",
        flush=True,
    )
    model.model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, IMGSZ, IMGSZ)
        out = model.model(x)
    # Segment26 inference returns ((outputs, proto), preds) or similar
    proto = None
    if isinstance(out, tuple):
        for item in out:
            if isinstance(item, tuple) and len(item) >= 2 and torch.is_tensor(item[1]) and item[1].ndim == 4:
                proto = item[1]
                break
            if torch.is_tensor(item) and item.ndim == 4 and item.shape[1] in {32, 16, 8}:
                proto = item
                break
    if proto is None:
        # training-style dict
        if isinstance(out, dict):
            p = out.get("proto") or (out.get("one2one") or {}).get("proto")
            proto = p[0] if isinstance(p, tuple) else p
    if proto is None:
        print(f"{tag}: could not parse proto from output type={type(out)}", flush=True)
        return
    print(f"{tag}: proto shape={tuple(proto.shape)} (expect N,32,320,320 at imgsz={IMGSZ})", flush=True)
    model.model.train()


def main():
    batch = int(os.environ.get("PROTO_HIRES_BATCH", "8"))
    print("Official YOLO26n-seg proto hires: 100 epochs from yolo26n.pt, no freeze", flush=True)
    print(f"worktree {ROOT}", flush=True)
    print(f"yaml {YAML}  mask_ratio=2  batch={batch}", flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)

    model = YOLO(YAML)
    describe_proto(model, "before_load")
    model.load(WEIGHTS)
    describe_proto(model, "after_load")
    # Confirm the 4x upsample stays after load (pretrained 2x weights cannot map)
    up = model.model.model[-1].proto.upsample
    assert up.kernel_size == (4, 4) and up.stride == (4, 4), up

    model.train(
        data=DATA,
        epochs=100,
        imgsz=IMGSZ,
        device="mps",
        project=PROJECT,
        name=RUN_NAME,
        exist_ok=True,
        workers=0,
        batch=batch,
        freeze=None,
        optimizer="auto",
        mask_ratio=2,
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
