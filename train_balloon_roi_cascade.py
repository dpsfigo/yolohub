#!/usr/bin/env python3
"""Train default YOLO26n-seg RoI 14/28 with a Cascade-style second-stage box refine.

Architecture: P3/P4/P5, roi_size=14, mask_size=28, default two 3x3 mask convs, BCE.
The only addition is a small box-refine head: stage-1 NMS-free boxes are RoIAligned,
a lightweight head predicts Fast R-CNN offsets, and both the reported boxes and the
mask crop / paste use the refined boxes. Top-k stays on stage-1 class scores.

No MaskIoU, no Copy-Paste recipe, no P2, no heavier mask head, no Dice+BCE, no
proto-detect / better-box init, no 28/56.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable
/Users/figo/cv/yolohub install.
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
YAML = "yolo26n-seg-roi-cascade.yaml"
RUN_NAME = "balloon-roi-cascade"
IMGSZ = 640


def describe(model, tag: str) -> None:
    head = model.model.model[-1]
    n_conv = sum(1 for m in head.mask_head if m.__class__.__name__ == "Conv")
    print(
        f"{tag}: head={type(head).__name__} roi_size={head.roi_size} mask_size={head.mask_size} "
        f"n_mask_conv={n_conv} nl={head.nl} n_roi_proj={len(head.roi_proj)} "
        f"roi_p2={getattr(head, 'roi_p2', None)} "
        f"has_refine_head={hasattr(head, 'refine_head')} has_refine_delta={hasattr(head, 'refine_delta')} "
        f"has_det_features={hasattr(head, '_det_features')} has_p2_fuse={hasattr(head, 'p2_fuse')} "
        f"stride={head.stride.tolist() if head.stride is not None and head.stride.numel() else head.stride}",
        flush=True,
    )


def check_head(head, where: str) -> None:
    if type(head).__name__ != "Segment26RoICascade":
        raise SystemExit(f"{where}: expected Segment26RoICascade, got {type(head).__name__}")
    if head.roi_size != 14 or head.mask_size != 28:
        raise SystemExit(f"{where}: roi/mask size must stay 14/28")
    if head.nl != 3 or len(head.roi_proj) != 3 or getattr(head, "roi_p2", False):
        raise SystemExit(f"{where}: this experiment must stay on P3/P4/P5 only (no P2)")
    n_conv = sum(1 for m in head.mask_head if m.__class__.__name__ == "Conv")
    if n_conv != 2:
        raise SystemExit(f"{where}: mask head must stay at two 3x3 convs, got {n_conv}")
    if not hasattr(head, "refine_head") or not hasattr(head, "refine_delta"):
        raise SystemExit(f"{where}: missing refine_head / refine_delta")
    if hasattr(head, "_det_features") or hasattr(head, "p2_fuse"):
        raise SystemExit(f"{where}: must not use P2-only APIs (_det_features / p2_fuse)")


def dry_run(model, device: str) -> None:
    """Dummy infer on the cascade head; must pass before the 100-epoch train."""
    head = model.model.model[-1]
    check_head(head, "dry_run")
    # Zero-init refine_delta: applying deltas must leave boxes unchanged.
    with torch.no_grad():
        dummy = torch.tensor([[10.0, 20.0, 50.0, 80.0]])
        zeros = torch.zeros(1, 4)
        same = head.apply_box_deltas(dummy, zeros)
        if not torch.allclose(same, dummy, atol=1e-5):
            raise SystemExit(f"zero deltas must be identity, got {same}")

    dev = torch.device(device)
    model.model.to(dev)
    model.model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, IMGSZ, IMGSZ, device=dev)
        out = model.model(x)
    if not (isinstance(out, tuple) and isinstance(out[0], tuple) and len(out[0]) == 2):
        raise SystemExit(f"unexpected infer layout: {type(out)}")
    boxes, masks = out[0]
    print(
        f"dummy infer: boxes={tuple(boxes.shape)} masks={tuple(masks.shape)} "
        f"score min/max={float(boxes[..., 4].min()):.4f}/{float(boxes[..., 4].max()):.4f} "
        f"finite_boxes={bool(torch.isfinite(boxes).all())} finite_masks={bool(torch.isfinite(masks).all())}",
        flush=True,
    )
    if boxes.ndim != 3 or boxes.shape[-1] != 6:
        raise SystemExit(f"boxes should be (B, max_det, 6), got {tuple(boxes.shape)}")
    if masks.shape[-2:] != (28, 28) or masks.shape[1] != boxes.shape[1]:
        raise SystemExit(f"masks should be (B, max_det, 28, 28), got {tuple(masks.shape)}")
    if not torch.isfinite(boxes).all() or not torch.isfinite(masks).all():
        raise SystemExit("non-finite boxes or masks in dummy infer")

    # Train-mode forward should attach roi_feats on the one-to-one branch and not crash.
    model.model.train()
    x = torch.zeros(1, 3, IMGSZ, IMGSZ, device=dev)
    raw = model.model(x)
    if not isinstance(raw, dict) or "one2one" not in raw:
        raise SystemExit(f"train forward should return a dict with one2one, got {type(raw)}")
    if raw["one2one"].get("roi_feats") is None:
        raise SystemExit("train forward did not attach roi_feats on one2one")
    print(
        f"dummy train forward: keys={sorted(raw)} one2one_keys={sorted(raw['one2one'])} "
        f"n_roi_feats={len(raw['one2one']['roi_feats'])}",
        flush=True,
    )
    model.model.eval()
    print("DRY RUN PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Build, load, dummy infer, then exit")
    args = parser.parse_args()

    print("YOLO26n-seg RoI Cascade: refine boxes then masks, 14/28, P3/P4/P5, from yolo26n.pt", flush=True)
    print(f"worktree {ROOT}", flush=True)
    print("NMS-free: top-k by stage-1 class scores, then refine boxes, then predict masks", flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)
    if not str(ultralytics.__file__).startswith(str(ROOT)):
        raise SystemExit(f"ultralytics imported from {ultralytics.__file__}, expected {ROOT}")

    model = YOLO(YAML)
    describe(model, "before_load")
    check_head(model.model.model[-1], "before_load")

    model.load(WEIGHTS)
    describe(model, "after_load")
    check_head(model.model.model[-1], "after_load")

    dry_run(model, "mps" if torch.backends.mps.is_available() else "cpu")
    if args.dry_run:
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
        batch=8,
        freeze=None,
        optimizer="auto",
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
