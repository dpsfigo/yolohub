#!/usr/bin/env python3
"""Retrain official YOLO26n-seg 4x proto at imgsz=640 with the mid-train eval fix.

This is the experiment-13 setup (Segment26HiRes, 4x ConvTranspose on P3, proto
~320x320 at imgsz=640, mask_ratio=2 so GT masks stay 320) but on a fresh
worktree that also carries the experiment-13 eval-path fix: val.py /
process_mask_native use the actual P3 upsample factor instead of hardcoding
imgsz/4. Training-time Mask mAP and fitness should therefore be valid, unlike
the first 4x run. imgsz stays 640; this is not stacked with a larger input.

No RoI, no P2, no heavier head, no loss change, no Copy-Paste, no 1024/1280.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree.

Do not launch this script until the parent resumes CV-26. Use --dry-run first.
"""

from __future__ import annotations

import argparse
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
RUN_NAME = "balloon-proto-4x-evalfix"
IMGSZ = 640


def _find_proto(out):
    proto = None
    if isinstance(out, tuple):
        for item in out:
            if isinstance(item, tuple) and len(item) >= 2 and torch.is_tensor(item[1]) and item[1].ndim == 4:
                proto = item[1]
                break
            if torch.is_tensor(item) and item.ndim == 4 and item.shape[1] in {32, 16, 8}:
                proto = item
                break
    if proto is None and isinstance(out, dict):
        p = out.get("proto") or (out.get("one2one") or {}).get("proto")
        proto = p[0] if isinstance(p, tuple) else p
    return proto


def describe_proto(model, tag: str) -> tuple:
    head = model.model.model[-1]
    up = head.proto.upsample
    print(
        f"{tag}: head={type(head).__name__} proto={type(head.proto).__name__} "
        f"upsample={type(up).__name__}(k={up.kernel_size}, s={up.stride}, p={up.padding}) "
        f"in_ch={up.in_channels} proto_downsample={getattr(head, 'proto_downsample', None)}",
        flush=True,
    )
    was_training = model.model.training
    model.model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, IMGSZ, IMGSZ)
        out = model.model(x)
    proto = _find_proto(out)
    shape = tuple(proto.shape) if proto is not None else None
    print(f"{tag}: proto shape={shape} (expect N,32,320,320 at imgsz={IMGSZ})", flush=True)
    if was_training:
        model.model.train()
    return shape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="load, check proto ~320, exit")
    args = parser.parse_args()

    batch = int(os.environ.get("PROTO_4X_BATCH", "8"))
    print("YOLO26n-seg 4x proto at imgsz=640 with eval-path fix: 100 epochs from yolo26n.pt", flush=True)
    print(f"worktree {ROOT}", flush=True)
    print(f"yaml {YAML}  imgsz={IMGSZ}  batch={batch}  mask_ratio=2", flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)
    # The hardcoded imgsz/4 bug lived in val.py / process_mask_native. Confirm this tree has the fix.
    from ultralytics.utils import ops
    from ultralytics.models.yolo.segment import val as seg_val

    src = Path(ops.__file__).read_text()
    val_src = Path(seg_val.__file__).read_text()
    assert "def process_mask_native" in src and "imgsz=None" in src, "ops.py missing imgsz-aware process_mask_native"
    assert "_infer_proto_downsample" in val_src and "proto_downsample" in val_src, "val.py missing eval-path fix"
    print(f"eval-path files: ops={ops.__file__} val={seg_val.__file__}", flush=True)

    model = YOLO(YAML)
    shape0 = describe_proto(model, "before_load")
    model.load(WEIGHTS)
    shape1 = describe_proto(model, "after_load")
    up = model.model.model[-1].proto.upsample
    assert type(model.model.model[-1]).__name__ == "Segment26HiRes", type(model.model.model[-1])
    assert up.kernel_size in {(4, 4), 4} and up.stride in {(4, 4), 4}, up
    for tag, shape in (("before_load", shape0), ("after_load", shape1)):
        assert shape is not None, tag
        assert shape[1] == 32 and shape[2] == 320 and shape[3] == 320, (tag, shape)
    print("DRY-RUN proto size check passed: 320x320 at imgsz=640 (4x P3)", flush=True)

    if args.dry_run:
        print("DRY-RUN complete, not training", flush=True)
        return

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
