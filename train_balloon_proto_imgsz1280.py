#!/usr/bin/env python3
"""Train official YOLO26n-seg proto with imgsz=1280 (train and val).

Architecture is unchanged: default `yolo26n-seg.yaml` / Segment26 (2x upsample
on P3), initialized from yolo26n.pt. The only change versus the official proto
100-epoch balloon run (balloon-proto-seg, imgsz=640, proto ~160) and versus
experiment 17 (imgsz=1024, proto ~256) is the input size: train and inference
both use imgsz=1280, so the default 2x proto is about 320 (P3=160, then 2x).
mask_ratio is left at the official default (4), which then aligns GT masks to
1280/4=320.

No RoI, no 4x proto, no P2, no heavier head, no Dice+BCE, no MaskIoU,
no Cascade, no better-box, no Copy-Paste / large scale, no PointRend.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable
/Users/figo/cv/yolohub install.

This worktree also carries the experiment-13 eval-path fix: val.py /
process_mask_native use the actual P3 upsample factor instead of hardcoding
imgsz/4. For default 2x that ratio happens to be 4 (proto=320 at imgsz=1280),
but it is still taken from the head, not written as a literal imgsz/4.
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
YAML = "yolo26n-seg.yaml"
RUN_NAME = "balloon-proto-imgsz-1280"
IMGSZ = 1280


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
        f"in_ch={up.in_channels}",
        flush=True,
    )
    was_training = model.model.training
    model.model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, IMGSZ, IMGSZ)
        out = model.model(x)
    proto = _find_proto(out)
    if proto is None:
        print(f"{tag}: could not parse proto from output type={type(out)}", flush=True)
        shape = None
    else:
        shape = tuple(proto.shape)
        print(
            f"{tag}: proto shape={shape} (expect N,32,320,320 at imgsz={IMGSZ}, "
            f"from actual 2x upsample on P3, not a hardcoded imgsz/4)",
            flush=True,
        )
    if was_training:
        model.model.train()
    return shape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="load, check proto size ~320, exit")
    args = parser.parse_args()

    batch = int(os.environ.get("PROTO_IMGSZ1280_BATCH", "8"))
    print("Official YOLO26n-seg proto at imgsz=1280: 100 epochs from yolo26n.pt, no freeze", flush=True)
    print(f"worktree {ROOT}", flush=True)
    print(f"yaml {YAML}  imgsz={IMGSZ}  batch={batch}  mask_ratio=default (do not override)", flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)

    model = YOLO(YAML)
    shape0 = describe_proto(model, "before_load")
    model.load(WEIGHTS)
    shape1 = describe_proto(model, "after_load")
    up = model.model.model[-1].proto.upsample
    assert up.kernel_size in {(2, 2), 2} and up.stride in {(2, 2), 2}, up
    assert type(model.model.model[-1]).__name__ == "Segment26", type(model.model.model[-1])
    for tag, shape in (("before_load", shape0), ("after_load", shape1)):
        assert shape is not None, tag
        assert shape[1] == 32 and shape[2] == 320 and shape[3] == 320, (tag, shape)
    print("DRY-RUN proto size check passed: 320x320 at imgsz=1280 (2x P3)", flush=True)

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
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
