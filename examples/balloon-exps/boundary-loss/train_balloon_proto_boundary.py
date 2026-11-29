#!/usr/bin/env python3
"""Train official YOLO26n-seg proto at imgsz=1024 with Kervadec boundary loss.

Architecture is unchanged: default `yolo26n-seg.yaml` / Segment26 (2x upsample
on P3), initialized from yolo26n.pt. The only change versus experiment 17
(official proto, imgsz=1024, 100 epoch) is the mask loss:

    L_mask = L_BCE + BOUNDARY_WEIGHT * L_BD

L_BCE is the official box-cropped, area-normalized BCE-with-logits on proto
masks. L_BD is the Kervadec et al. (MIDL 2019) boundary loss: the ground-truth
signed distance function φ (negative inside, positive outside, divided by
max(H, W)) times (sigmoid(pred) - gt), reduced over the same cropped box as
BCE. BOUNDARY_WEIGHT defaults to 1.0. This is not Dice+BCE, and it is applied
to the official proto path rather than only a 28-cell RoI grid.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
Always import ultralytics from this worktree, not the editable
/Users/figo/cv/yolohub install.

This worktree also carries the experiment-13 eval-path fix: val.py /
process_mask_native use the actual P3 upsample factor instead of hardcoding
imgsz/4.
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
from ultralytics.utils.loss import SegmentLoss26, signed_distance_normalized
from ultralytics.utils.ops import crop_mask

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
PROJECT = str(ROOT / "runs" / "segment")
YAML = "yolo26n-seg.yaml"
RUN_NAME = "balloon-proto-boundary-1024"
IMGSZ = 1024
BOUNDARY_WEIGHT = 1.0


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
            f"{tag}: proto shape={shape} (expect N,32,256,256 at imgsz={IMGSZ}, "
            f"from actual 2x upsample on P3, not a hardcoded imgsz/4)",
            flush=True,
        )
    if was_training:
        model.model.train()
    return shape


def _enable_boundary_loss():
    SegmentLoss26.USE_BOUNDARY_LOSS = True
    SegmentLoss26.BOUNDARY_WEIGHT = BOUNDARY_WEIGHT
    print(
        f"Enabled Kervadec boundary loss on SegmentLoss26: "
        f"USE_BOUNDARY_LOSS={SegmentLoss26.USE_BOUNDARY_LOSS} "
        f"BOUNDARY_WEIGHT={SegmentLoss26.BOUNDARY_WEIGHT}",
        flush=True,
    )


def _loss_smoke(device: str = "cpu") -> None:
    """Forward/backward a synthetic proto mask through BCE + boundary loss."""
    _enable_boundary_loss()
    n, c, h, w = 2, 32, 64, 64
    proto = torch.randn(c, h, w, device=device, requires_grad=True)
    pred = torch.randn(n, c, device=device, requires_grad=True)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    gt = torch.zeros(n, h, w, device=device)
    gt[0] = ((yy - 32) ** 2 + (xx - 32) ** 2 <= 18**2).float()
    gt[1] = ((yy - 24) ** 2 + (xx - 40) ** 2 <= 12**2).float()
    xyxy = torch.tensor([[10, 10, 54, 54], [8, 8, 56, 56]], device=device, dtype=torch.float32)
    area = torch.tensor([0.2, 0.15], device=device)
    pred_mask = torch.einsum("in,nhw->ihw", pred, proto)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(pred_mask, gt, reduction="none")
    bce = (crop_mask(bce, xyxy).mean(dim=(1, 2)) / area).sum()
    phi = signed_distance_normalized(gt)
    bd = (crop_mask(phi * (pred_mask.sigmoid() - gt), xyxy).mean(dim=(1, 2)) / area).sum()
    loss = bce + BOUNDARY_WEIGHT * bd
    assert torch.isfinite(loss), loss
    assert float(bd) >= -1e-6, bd  # non-negative up to numeric noise
    loss.backward()
    assert proto.grad is not None and torch.isfinite(proto.grad).all()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    print(
        f"LOSS-SMOKE device={device}: bce={float(bce):.6f} boundary={float(bd):.6f} "
        f"total={float(loss):.6f} backward=ok",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="load, check proto size ~256, smoke the loss, exit")
    args = parser.parse_args()

    batch = int(os.environ.get("PROTO_BOUNDARY_BATCH", "8"))
    print(
        "Official YOLO26n-seg proto at imgsz=1024 + Kervadec boundary loss: "
        "100 epochs from yolo26n.pt, no freeze",
        flush=True,
    )
    print(f"worktree {ROOT}", flush=True)
    print(
        f"yaml {YAML}  imgsz={IMGSZ}  batch={batch}  mask_ratio=default  "
        f"L = L_BCE + {BOUNDARY_WEIGHT} * L_BD (Kervadec MIDL 2019)",
        flush=True,
    )
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)

    _enable_boundary_loss()
    _loss_smoke(device="cpu")
    if torch.backends.mps.is_available():
        _loss_smoke(device="mps")

    model = YOLO(YAML)
    shape0 = describe_proto(model, "before_load")
    model.load(WEIGHTS)
    shape1 = describe_proto(model, "after_load")
    up = model.model.model[-1].proto.upsample
    assert up.kernel_size in {(2, 2), 2} and up.stride in {(2, 2), 2}, up
    assert type(model.model.model[-1]).__name__ == "Segment26", type(model.model.model[-1])
    for tag, shape in (("before_load", shape0), ("after_load", shape1)):
        assert shape is not None, tag
        assert shape[1] == 32 and shape[2] == 256 and shape[3] == 256, (tag, shape)
    print("DRY-RUN proto size check passed: 256x256 at imgsz=1024 (2x P3)", flush=True)

    if args.dry_run:
        print("DRY-RUN complete, not training", flush=True)
        return

    # Re-assert before trainer builds the criterion.
    _enable_boundary_loss()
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
