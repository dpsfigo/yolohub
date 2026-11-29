#!/usr/bin/env python3
"""Train official YOLO26n-seg proto at imgsz=1024 with Mask R-CNN mask distillation.

This is stage 2 of CV-24. Architecture is the official Segment26 2x proto, from
yolo26n.pt, 100 epochs, imgsz=1024, same protocol as experiment 17. The only
added term is BCE between the student proto mask and a frozen Mask R-CNN
teacher's mask on the current augmented image (so mosaic stays consistent).

Requires a finished teacher checkpoint from
``yolo26-roi-balloon-exps/mask-distill/train_maskrcnn_teacher.py``.

Do not launch until the parent resumes CV-24, and only when no other MPS job
is running. Use --dry-run first.

Writes to this worktree's runs/segment/, not /Users/figo/cv/yolohub/runs/.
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
from ultralytics.utils.loss import SegmentLoss26

# Teacher builder lives next to the teacher training script; import by path.
EXP_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/mask-distill")
sys.path.append(str(EXP_DIR))
from train_maskrcnn_teacher import build_teacher  # noqa: E402

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
WEIGHTS = "/Users/figo/cv/ultralytics/yolo26n.pt"
TEACHER_DEFAULT = EXP_DIR / "teacher" / "best.pt"
PROJECT = str(ROOT / "runs" / "segment")
YAML = "yolo26n-seg.yaml"
RUN_NAME = "balloon-proto-mask-distill-1024"
IMGSZ = 1024
DISTILL_WEIGHT = 1.0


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
        f"upsample={type(up).__name__}(k={up.kernel_size}, s={up.stride}, p={up.padding})",
        flush=True,
    )
    was_training = model.model.training
    model.model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, IMGSZ, IMGSZ)
        out = model.model(x)
    proto = _find_proto(out)
    shape = tuple(proto.shape) if proto is not None else None
    print(f"{tag}: proto shape={shape} (expect N,32,256,256 at imgsz={IMGSZ})", flush=True)
    if was_training:
        model.model.train()
    return shape


def load_teacher(ckpt: Path, device: str):
    if not ckpt.is_file():
        raise SystemExit(f"missing teacher checkpoint: {ckpt}  (train it with train_maskrcnn_teacher.py first)")
    model = build_teacher()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    # Default: teacher on CPU so it does not compete with the student for MPS memory.
    # Override with --teacher-device mps if a dry run shows MPS has headroom.
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"loaded teacher {ckpt} on {device}  val_mask_iou={payload.get('val_mask_iou') if isinstance(payload, dict) else None}", flush=True)
    return model


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _find_criterion(trainer):
    candidates = [getattr(trainer, "criterion", None)]
    model = getattr(trainer, "model", None)
    if model is not None:
        candidates.append(getattr(model, "criterion", None))
        candidates.append(getattr(_unwrap_model(model), "criterion", None))
    for crit in candidates:
        if crit is not None:
            return crit
    return None


def _iter_segment_criteria(crit):
    """YOLO26 often wraps SegmentLoss26 in E2ELoss (one2many + one2one)."""
    if crit is None:
        return
    inners = [getattr(crit, "one2many", None), getattr(crit, "one2one", None)]
    if any(inners):
        for inner in inners:
            if inner is not None:
                yield inner
        return
    yield crit


def attach_teacher(trainer, teacher):
    crit = _find_criterion(trainer)
    if crit is None:
        model = getattr(trainer, "model", None)
        model = _unwrap_model(model) if model is not None else None
        if model is not None and hasattr(model, "init_criterion"):
            try:
                model.criterion = model.init_criterion()
                crit = model.criterion
            except Exception as exc:
                print(f"attach_teacher: criterion not ready yet ({exc})", flush=True)
                return
        else:
            print("attach_teacher: criterion not ready yet", flush=True)
            return

    attached = 0
    for inner in _iter_segment_criteria(crit):
        already = getattr(inner, "teacher", None) is teacher and bool(getattr(inner, "use_distill", False))
        if not already:
            inner.use_distill = True
            inner.distill_weight = DISTILL_WEIGHT
            inner.teacher = teacher
            print(
                f"attached teacher to {type(inner).__name__}: use_distill={inner.use_distill} "
                f"weight={inner.distill_weight} teacher_device={next(teacher.parameters()).device}",
                flush=True,
            )
        attached += 1
    if attached == 0:
        print(f"attach_teacher: unexpected criterion type {type(crit).__name__}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--teacher", type=Path, default=TEACHER_DEFAULT)
    parser.add_argument("--teacher-device", default="cpu", help="cpu (default, safer with student on MPS) or mps")
    args = parser.parse_args()

    batch = int(os.environ.get("PROTO_DISTILL_BATCH", "8"))
    print("Official YOLO26n-seg proto at imgsz=1024 + Mask R-CNN mask distill: 100 epochs from yolo26n.pt", flush=True)
    print(f"worktree {ROOT}", flush=True)
    print(f"yaml {YAML}  imgsz={IMGSZ}  batch={batch}  distill_weight={DISTILL_WEIGHT}  teacher={args.teacher}", flush=True)
    import ultralytics

    print("ultralytics", ultralytics.__file__, flush=True)

    SegmentLoss26.USE_DISTILL = True
    SegmentLoss26.DISTILL_WEIGHT = DISTILL_WEIGHT

    teacher = None
    if args.teacher.is_file():
        teacher = load_teacher(args.teacher, args.teacher_device)
    elif args.dry_run:
        print("DRY-RUN: teacher checkpoint not present yet, building a COCO-pretrained head only to test import", flush=True)
        teacher = build_teacher().to(args.teacher_device).eval()
    else:
        raise SystemExit(f"missing teacher checkpoint: {args.teacher}")

    model = YOLO(YAML)
    shape0 = describe_proto(model, "before_load")
    model.load(WEIGHTS)
    shape1 = describe_proto(model, "after_load")
    up = model.model.model[-1].proto.upsample
    assert up.kernel_size in {(2, 2), 2} and up.stride in {(2, 2), 2}, up
    assert type(model.model.model[-1]).__name__ == "Segment26"
    for tag, shape in (("before_load", shape0), ("after_load", shape1)):
        assert shape is not None and shape[1] == 32 and shape[2] == 256 and shape[3] == 256, (tag, shape)
    print("DRY-RUN proto size check passed: 256x256 at imgsz=1024 (2x P3)", flush=True)

    if args.dry_run:
        print("DRY-RUN complete, not training", flush=True)
        return

    SegmentLoss26.USE_DISTILL = True
    SegmentLoss26.DISTILL_WEIGHT = DISTILL_WEIGHT
    # trainer.criterion is never set in this ultralytics version; the real
    # criterion is created lazily on model.criterion (often as E2ELoss). Hook
    # late enough that it exists, and also try to init it at train start.
    for event in (
        "on_pretrain_routine_end",
        "on_train_start",
        "on_train_epoch_start",
        "on_train_batch_start",
        "on_train_batch_end",
    ):
        model.add_callback(event, lambda trainer, ev=event: attach_teacher(trainer, teacher))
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
