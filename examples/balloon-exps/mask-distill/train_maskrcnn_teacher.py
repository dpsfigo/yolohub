#!/usr/bin/env python3
"""Fine-tune a COCO-pretrained torchvision Mask R-CNN teacher on balloon-seg.

This is stage 1 of CV-24 (mask distillation). The teacher is
``maskrcnn_resnet50_fpn_v2`` (2 classes: background + balloon), trained on
the same Matterport balloon train split that the YOLO student will use.
It is not launched in the same session as experiment 22; run it only after
resume, and only when no other MPS job is running.

Outputs (under this directory unless overridden):
  teacher/best.pt, teacher/last.pt, teacher/train.log, teacher/metrics.json

Usage:
  /opt/miniconda3/envs/yolo/bin/python train_maskrcnn_teacher.py --dry-run
  /opt/miniconda3/envs/yolo/bin/python train_maskrcnn_teacher.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path("/Users/figo/cv/datasets/balloon-seg")
OUT_DIR = ROOT / "teacher"
NUM_CLASSES = 2  # background + balloon
MAX_SIDE = 1024  # long-side resize in the dataset; documented in the experiment record


def yolo_label_path(image_path: Path) -> Path:
    # images/{split}/name.jpg -> labels/{split}/name.txt
    parts = list(image_path.parts)
    idx = parts.index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_polygons(label_path: Path, h: int, w: int):
    boxes, labels, masks = [], [], []
    if not label_path.is_file():
        return boxes, labels, masks
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        vals = list(map(float, line.split()))
        pts = np.array(vals[1:], dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts_i = np.round(pts).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        if len(pts_i) >= 3:
            cv2.fillPoly(mask, [pts_i], 1)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            continue
        boxes.append([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])
        labels.append(1)
        masks.append(mask)
    return boxes, labels, masks



def resize_to_max_side(image: torch.Tensor, target: dict, max_side: int):
    """Scale a CHW float image and its boxes/masks so max(H, W) <= max_side."""
    _, h, w = image.shape
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale >= 1.0:
        return image, target
    nh, nw = int(round(h * scale)), int(round(w * scale))
    image = TF.resize(image, [nh, nw], antialias=True)
    if target["masks"].numel():
        target["masks"] = TF.resize(
            target["masks"], [nh, nw], interpolation=TF.InterpolationMode.NEAREST
        )
    if target["boxes"].numel():
        boxes = target["boxes"] * scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, nw)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, nh)
        # drop degenerate boxes after rounding
        keep = (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)
        target["boxes"] = boxes[keep]
        if target["masks"].numel():
            target["masks"] = target["masks"][keep]
        target["labels"] = target["labels"][keep]
    return image, target


class BalloonMaskDataset(Dataset):
    def __init__(self, split: str):
        self.paths = sorted((DATA_ROOT / "images" / split).glob("*"))
        self.paths = [p for p in self.paths if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not self.paths:
            raise SystemExit(f"no images in {DATA_ROOT / 'images' / split}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        im = Image.open(path).convert("RGB")
        w, h = im.size
        boxes, labels, masks = load_polygons(yolo_label_path(path), h, w)
        image = TF.to_tensor(im)  # float 0-1 RGB CHW
        if not boxes:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, h, w), dtype=torch.uint8),
            }
        else:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "masks": torch.as_tensor(np.stack(masks), dtype=torch.uint8),
            }
        target["image_id"] = torch.tensor([idx])
        target["path"] = str(path)
        # Resize long side to MAX_SIDE before the image hits MPS. torchvision
        # Mask R-CNN would also resize inside its transform, but sending native
        # 2k masks/images to the device can spike memory. Boxes and masks are
        # scaled together so the teacher still sees consistent targets.
        image, target = resize_to_max_side(image, target, MAX_SIDE)
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_teacher():
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, NUM_CLASSES)
    return model


def mask_iou_mean(pred_masks, gt_masks, thresh=0.5):
    """Greedy one-to-one mean Mask IoU over GT (unmatched = 0)."""
    if len(gt_masks) == 0:
        return 1.0
    if len(pred_masks) == 0:
        return 0.0
    gt = np.stack([(m > 0.5).astype(np.uint8) for m in gt_masks])
    pr = np.stack([(m > thresh).astype(np.uint8) for m in pred_masks])
    used = set()
    ious = []
    for g in gt:
        best, best_j = 0.0, -1
        for j, p in enumerate(pr):
            if j in used:
                continue
            inter = np.logical_and(g, p).sum()
            union = np.logical_or(g, p).sum()
            iou = float(inter / union) if union else 0.0
            if iou > best:
                best, best_j = iou, j
        if best_j >= 0 and best >= 0.5:
            used.add(best_j)
            ious.append(best)
        else:
            ious.append(0.0)
    return float(np.mean(ious))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scores = []
    for images, targets in loader:
        images = [im.to(device) for im in images]
        outputs = model(images)
        for out, tgt in zip(outputs, targets):
            pred = out["masks"].detach().cpu().numpy()[:, 0] if out["masks"].numel() else []
            if len(pred):
                keep = (out["scores"].detach().cpu().numpy() >= 0.5)
                pred = pred[keep]
            gt = tgt["masks"].numpy()
            scores.append(mask_iou_mean(pred, gt))
    return float(np.mean(scores)) if scores else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005, help="SGD default 0.005 (Mask R-CNN style); AdamW on MPS can hang in addcdiv_")
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    train_ds = BalloonMaskDataset("train")
    val_ds = BalloonMaskDataset("val")
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    model = build_teacher().to(device)
    print(f"teacher Mask R-CNN ResNet50-FPN-V2  classes={NUM_CLASSES}  device={device}", flush=True)
    print(f"train images={len(train_ds)} val images={len(val_ds)} batch={args.batch} epochs={args.epochs}", flush=True)
    # one dry forward
    im, tgt = train_ds[0]
    model.eval()
    with torch.no_grad():
        out = model([im.to(device)])
    print(f"dry forward: keys={list(out[0].keys())} boxes={tuple(out[0]['boxes'].shape)} masks={tuple(out[0]['masks'].shape)}", flush=True)
    if args.dry_run:
        print("DRY-RUN complete, not training", flush=True)
        return

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "sgd":
        # Standard Mask R-CNN / Detectron2-style optimizer. AdamW was tried first
        # on MPS and hung inside addcdiv_ (metal gpu stream, process stuck UN).
        optim = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    else:
        if args.device == "mps":
            print("WARNING: AdamW on MPS previously hung this machine in addcdiv_; prefer SGD", flush=True)
        optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    print(f"optimizer={args.optimizer} lr={args.lr} device={args.device}", flush=True)
    best = -1.0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses_epoch = []
        for images, targets in train_loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                print("non-finite loss, skip batch", {k: float(v.detach()) for k, v in loss_dict.items()}, flush=True)
                continue
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses_epoch.append(float(loss.detach()))
            if len(losses_epoch) == 1 or len(losses_epoch) % 5 == 0:
                parts = {k: float(v.detach()) for k, v in loss_dict.items()}
                print(f"  epoch {epoch} batch {len(losses_epoch)} loss={float(loss.detach()):.4f} {parts}", flush=True)
        val_iou = evaluate(model, val_loader, device)
        mean_loss = float(np.mean(losses_epoch)) if losses_epoch else None
        row = {"epoch": epoch, "train_loss": mean_loss, "val_mask_iou": val_iou, "optimizer": args.optimizer, "lr": args.lr}
        history.append(row)
        print(f"epoch {epoch}/{args.epochs}  loss={mean_loss:.4f}  val_mask_iou={val_iou:.4f}", flush=True)
        last = args.out_dir / "last.pt"
        torch.save({"model": model.state_dict(), "epoch": epoch, "val_mask_iou": val_iou}, last)
        if val_iou >= best:
            best = val_iou
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mask_iou": val_iou}, args.out_dir / "best.pt")
            print(f"  saved best.pt  val_mask_iou={best:.4f}", flush=True)
    elapsed = time.time() - t0
    metrics = {"best_val_mask_iou": best, "epochs": args.epochs, "elapsed_sec": elapsed, "history": history}
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"TEACHER TRAINING COMPLETE  best_val_mask_iou={best:.4f}  elapsed={elapsed/3600:.3f}h", flush=True)


if __name__ == "__main__":
    main()
