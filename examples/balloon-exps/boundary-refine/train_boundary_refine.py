#!/usr/bin/env python3
"""CV-25 two-stage refine: YOLO boxes/masks, then a small U-Net on a boundary crop.

Stages (run only after resume; do not start while experiment 22 is on MPS):

  --stage extract  dump 128x128 RGB+coarse+GT crops from a frozen YOLO checkpoint
  --stage train    train the small U-Net on those crops
  --stage eval     YOLO val predict, refine each instance's boundary crop, paste back,
                   write experiment-8-style BIoU / close-ups into this directory
  --stage all      extract, train, eval in that order (one MPS job at a time)
  --stage dry-run  CPU shape check of the U-Net only

Default frozen YOLO is experiment 17's official proto imgsz=1024 best.pt
(worktree /Users/figo/cv/yolohub-imgsz-1024). Override with --weights / --worktree
if a later proto (e.g. experiment 22) should be the first stage instead.

The U-Net input is 4 channels: RGB crop + coarse YOLO mask crop, taken from a
padded bounding box of the coarse-mask boundary band (dilate xor erode). The
target is the GT mask in the same crop. This does not edit any yolohub worktree.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
DATA_ROOT = Path("/Users/figo/cv/datasets/balloon-seg")
DEFAULT_WEIGHTS = Path("/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt")
DEFAULT_WORKTREE = Path("/Users/figo/cv/yolohub-imgsz-1024")
CROP_SIZE = 128
BAND = 16
PAD = 8

from unet import SmallUNet, bce_dice_loss  # noqa: E402


def _prepare_yolo(worktree: Path):
    doomed = [k for k in sys.modules if k == "ultralytics" or k.startswith("ultralytics.")]
    for k in doomed:
        del sys.modules[k]
    code = str(worktree)
    while code in sys.path:
        sys.path.remove(code)
    sys.path.insert(0, code)
    import ultralytics
    from ultralytics import YOLO

    print("ultralytics", ultralytics.__file__, flush=True)
    return YOLO


def _yolo_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    idx = parts.index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def _load_gt_masks(image_path: Path, h: int, w: int) -> list[np.ndarray]:
    label_path = _yolo_label_path(image_path)
    masks = []
    if not label_path.is_file():
        return masks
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
        if int(mask.sum()) > 0:
            masks.append(mask)
    return masks


def _boundary_band(mask: np.ndarray, band: int = BAND) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    m = (mask > 0.5).astype(np.uint8)
    dil = cv2.dilate(m, k)
    ero = cv2.erode(m, k)
    return (dil != ero).astype(np.uint8)


def _band_box(mask: np.ndarray, h: int, w: int, band: int = BAND, pad: int = PAD):
    band_m = _boundary_band(mask, band)
    ys, xs = np.where(band_m > 0)
    if len(xs) == 0:
        ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return None
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def _resize(arr, size=CROP_SIZE, is_mask=False):
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interp)


def _match_iou(gt_masks, pred_masks, thresh=0.5):
    matches = []
    used = set()
    for gi, g in enumerate(gt_masks):
        best, best_j = 0.0, -1
        for pj, p in enumerate(pred_masks):
            if pj in used:
                continue
            inter = np.logical_and(g > 0, p > 0).sum()
            union = np.logical_or(g > 0, p > 0).sum()
            iou = float(inter / union) if union else 0.0
            if iou > best:
                best, best_j = iou, pj
        if best_j >= 0 and best >= thresh:
            used.add(best_j)
            matches.append((gi, best_j, best))
    return matches


def extract(args):
    """Dump training crops from a frozen YOLO first stage."""
    out = Path(args.out_dir) / "crops"
    out.mkdir(parents=True, exist_ok=True)
    YOLO = _prepare_yolo(args.worktree)
    model = YOLO(str(args.weights))
    img_dir = DATA_ROOT / "images" / "train"
    paths = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n_saved = 0
    for path in paths:
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        gt_masks = _load_gt_masks(path, h, w)
        results = model.predict(
            source=str(path),
            imgsz=args.imgsz,
            device="mps",
            workers=0,
            conf=0.25,
            iou=0.7,
            max_det=300,
            retina_masks=True,
            verbose=False,
            save=False,
        )
        r = results[0]
        pred_masks = []
        if r.masks is not None and len(r.masks):
            mdata = r.masks.data.detach().cpu().numpy()
            for i in range(mdata.shape[0]):
                m = mdata[i]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                pred_masks.append((m > 0.5).astype(np.uint8))
        matches = _match_iou(gt_masks, pred_masks, 0.5)
        used_gt = {g for g, _, _ in matches}
        items = [(gt_masks[g], pred_masks[p], f"{path.stem}_yolo_{g}_{p}") for g, p, _ in matches]
        # Synthetic coarse mask (downsample-upsample of GT) so unmatched GTs still train the refiner.
        for gi, g in enumerate(gt_masks):
            if gi in used_gt:
                continue
            small = cv2.resize(g, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
            coarse = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            items.append((g, (coarse > 0.5).astype(np.uint8), f"{path.stem}_syn_{gi}"))
        for gt, coarse, name in items:
            box = _band_box(coarse, h, w)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            rgb = _resize(im[y1:y2, x1:x2], CROP_SIZE, is_mask=False)
            c = _resize(coarse[y1:y2, x1:x2].astype(np.float32), CROP_SIZE, is_mask=True)
            t = _resize(gt[y1:y2, x1:x2].astype(np.float32), CROP_SIZE, is_mask=True)
            np.savez_compressed(
                out / f"{name}.npz",
                rgb=rgb.astype(np.uint8),
                coarse=(c > 0.5).astype(np.uint8),
                gt=(t > 0.5).astype(np.uint8),
                box=np.array([x1, y1, x2, y2], dtype=np.int32),
                image=np.array(path.name),
            )
            n_saved += 1
        print(
            f"{path.name}: gt={len(gt_masks)} pred={len(pred_masks)} matched={len(matches)} saved_running={n_saved}",
            flush=True,
        )
    (out / "manifest.json").write_text(
        json.dumps({"n_crops": n_saved, "crop_size": CROP_SIZE, "weights": str(args.weights)}, indent=2) + "\n"
    )
    print(f"EXTRACT COMPLETE  n_crops={n_saved}  dir={out}", flush=True)


class CropDataset(Dataset):
    def __init__(self, crop_dir: Path):
        self.paths = sorted(p for p in crop_dir.glob("*.npz"))
        if not self.paths:
            raise SystemExit(f"no crops in {crop_dir}; run --stage extract first")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data = np.load(self.paths[idx])
        rgb = data["rgb"].astype(np.float32) / 255.0
        coarse = data["coarse"].astype(np.float32)
        gt = data["gt"].astype(np.float32)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, -1)
        x = np.concatenate([rgb.transpose(2, 0, 1), coarse[None]], 0)
        y = gt[None]
        return torch.from_numpy(x), torch.from_numpy(y)


def train_unet(args):
    crop_dir = Path(args.out_dir) / "crops"
    ds = CropDataset(crop_dir)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    model = SmallUNet().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    out_w = Path(args.out_dir) / "weights"
    out_w.mkdir(parents=True, exist_ok=True)
    print(f"train U-Net on {len(ds)} crops  batch={args.batch}  epochs={args.epochs}  device={device}", flush=True)
    t0 = time.time()
    best = 1e9
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = bce_dice_loss(logits, y)
            if not torch.isfinite(loss):
                print("non-finite loss, skip batch", flush=True)
                continue
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss))
        mean = float(np.mean(losses)) if losses else float("nan")
        print(f"epoch {epoch}/{args.epochs}  loss={mean:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch, "loss": mean}, out_w / "last.pt")
        if mean < best:
            best = mean
            torch.save({"model": model.state_dict(), "epoch": epoch, "loss": mean}, out_w / "best.pt")
    print(f"UNET TRAINING COMPLETE  best_loss={best:.4f}  elapsed={(time.time()-t0)/3600:.3f}h", flush=True)


def _load_refiner(weights: Path, device):
    model = SmallUNet()
    payload = torch.load(weights, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _refine_full_mask(rgb, coarse, refiner, device):
    h, w = coarse.shape
    box = _band_box(coarse, h, w)
    if box is None:
        return coarse
    x1, y1, x2, y2 = box
    crop_rgb = _resize(rgb[y1:y2, x1:x2], CROP_SIZE, is_mask=False).astype(np.float32) / 255.0
    crop_c = _resize(coarse[y1:y2, x1:x2].astype(np.float32), CROP_SIZE, is_mask=True)
    x = np.concatenate([crop_rgb.transpose(2, 0, 1), crop_c[None]], 0)[None]
    with torch.no_grad():
        logit = refiner(torch.from_numpy(x).to(device)).squeeze().cpu().numpy()
    pred = (1 / (1 + np.exp(-logit)) > 0.5).astype(np.uint8)
    pred_full = cv2.resize(pred, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    pred_full = (pred_full > 0.5).astype(np.uint8)
    out = coarse.copy()
    out[y1:y2, x1:x2] = pred_full
    return out


def eval_refine(args):
    """Run YOLO on val, refine each pred mask, write BIoU into this experiment dir."""
    sys.path.insert(0, str(EVAL_DIR))
    from boundary_iou import boundary_iou
    from eval_experiment import compose_aligned, crop_biou, load_existing_preds, save_preds, scale_report, _assert_not_official
    from run_eval_protocol import IMG_DIR, MATCH_IOU, METHODS, greedy_match, image_d, load_crops, load_gt_masks

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _assert_not_official(out_dir)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    refiner = _load_refiner(Path(args.out_dir) / "weights" / "best.pt", device)
    YOLO = _prepare_yolo(args.worktree)
    yolo = YOLO(str(args.weights))
    results = yolo.predict(
        source=str(IMG_DIR),
        imgsz=args.imgsz,
        device="mps",
        workers=0,
        conf=0.001,
        iou=0.7,
        max_det=300,
        retina_masks=True,
        verbose=True,
        save=False,
    )
    pred_index = {}
    all_gt_biou = []
    n_gt = n_matched = 0
    for r in results:
        path = Path(r.path)
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        d = image_d(h, w)
        gt_masks, gt_areas, _ = load_gt_masks(path.stem, w, h)
        refined, conf, boxes = [], [], []
        if r.masks is not None and r.boxes is not None and len(r.masks):
            mdata = r.masks.data.detach().cpu().numpy()
            conf = [float(x) for x in r.boxes.conf.detach().cpu().numpy()]
            boxes = r.boxes.xyxy.detach().cpu().numpy().tolist()
            for i in range(mdata.shape[0]):
                m = mdata[i]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                coarse = (m > 0.5).astype(np.uint8)
                refined.append(_refine_full_mask(im, coarse, refiner, device))
        matches, _, _ = greedy_match(gt_masks, refined, MATCH_IOU)
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
        for gi, pi, _ in matches:
            biou_for_gt[gi] = boundary_iou(gt_masks[gi], refined[pi], d=d)
        all_gt_biou.extend(biou_for_gt)
        pred_index[path.stem] = {
            "pred_masks": np.stack(refined) if refined else np.zeros((0, h, w), dtype=np.uint8),
            "pred_conf": np.array(conf, dtype=np.float32),
            "pred_boxes": np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32),
            "gt_masks": np.stack(gt_masks) if gt_masks else np.zeros((0, h, w), dtype=np.uint8),
            "d": int(d),
            "width": w,
            "height": h,
        }
        print(
            f"{path.name}: gt={len(gt_masks)} refined={len(refined)} matched={len(matches)} "
            f"BIoU={float(np.mean(biou_for_gt)) if biou_for_gt else None}",
            flush=True,
        )

    metrics = {
        "n_gt_instances": n_gt,
        "n_matched": n_matched,
        "mean_boundary_iou_all_gt": float(np.mean(all_gt_biou)) if all_gt_biou else None,
        "first_stage_weights": str(args.weights),
        "refiner_weights": str(Path(args.out_dir) / "weights" / "best.pt"),
    }
    (out_dir / "metrics-refine.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_preds(pred_index, out_dir / "preds")
    crops = load_crops()["crops"]
    baselines = {
        "proto": (METHODS["proto"]["title"], load_existing_preds("proto")),
        "imgsz1024": (METHODS["imgsz1024"]["title"], load_existing_preds("imgsz1024")),
    }
    scale_report(
        "refine",
        "YOLO + 边界 ROI U-Net",
        pred_index,
        crops,
        out_dir / "scale-metrics.json",
        out_dir / "scale-metrics.md",
        baselines,
    )
    compose_aligned(
        out_dir,
        "refine",
        "YOLO + 边界 ROI U-Net",
        pred_index,
        ["proto", "imgsz1024"],
        ["官方 proto", "官方 proto 1024", "YOLO + 边界 ROI U-Net"],
        crops,
    )
    for crop in crops:
        print(f"  close-up {crop['id']}: {crop_biou(pred_index, crop):.4f}", flush=True)
    print("EVAL COMPLETE", json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract", "train", "eval", "all", "dry-run"], default="dry-run")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--worktree", type=Path, default=DEFAULT_WORKTREE)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    print("CV-25 YOLO + boundary-ROI U-Net refine", flush=True)
    print(f"stage={args.stage}  yolo={args.weights}  worktree={args.worktree}  imgsz={args.imgsz}", flush=True)
    if args.stage == "dry-run":
        m = SmallUNet()
        x = torch.zeros(2, 4, CROP_SIZE, CROP_SIZE)
        y = m(x)
        assert y.shape == (2, 1, CROP_SIZE, CROP_SIZE), y.shape
        print(
            f"U-Net dry-run ok: in={tuple(x.shape)} out={tuple(y.shape)} "
            f"params={sum(p.numel() for p in m.parameters())}",
            flush=True,
        )
        print("DRY-RUN complete, not extracting/training", flush=True)
        return
    if args.stage in {"extract", "all"}:
        extract(args)
    if args.stage in {"train", "all"}:
        train_unet(args)
    if args.stage in {"eval", "all"}:
        eval_refine(args)


if __name__ == "__main__":
    main()
