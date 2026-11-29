#!/usr/bin/env python3
"""Experiment 27 (CV-28): YOLO boxes expanded 12.5%, cropped from the original
image, resized to 256x256, then the same SmallUNet as experiment 24.

The only intended change vs experiment 24 is the crop: experiment 24 took a
128x128 window around the coarse-mask boundary band; this run expands the
YOLO box by 12.5% on each side (midpoint of the requested 10%–15%, fixed in
advance, not searched on val), crops that window from the *original* image
(not the imgsz=1024 letterboxed tensor), and resizes to 256x256. Same
SmallUNet, same 4-channel input (RGB + coarse mask), same BCE+Dice / AdamW
recipe (100 epoch, lr=1e-3, weight_decay=1e-4, batch=8).

Val boxes come from the existing eval-protocol/preds/imgsz1024 (591 boxes,
predict imgsz=1024, retina_masks=True, conf=0.001, iou=0.7). This script
does not call YOLO predict on val. Train extract still runs YOLO on the
train split (same as experiment 24, conf=0.25) because there is no stored
train-pred set.

Does not edit any yolohub worktree or rewrite experiment 8 / 24 / 26 files.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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
CROP_SIZE = 256
# Each side of the YOLO (or GT) box is padded by this fraction of the box
# width / height, then clamped to the original image. 12.5% is the midpoint
# of the requested 10%–15% range and is not tuned on val.
BOX_EXPAND = 0.125
METHOD = "refine256"
TITLE = "YOLO 框外扩 + U-Net 256"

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


def _box_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0]


def expand_box(box, h: int, w: int, expand: float = BOX_EXPAND, min_size: int = 4):
    """Pad each side of xyxy by `expand` * box width/height, clamp to the image."""
    if box is None or len(box) != 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 1.0 or bh < 1.0:
        return None
    x1 = int(np.floor(x1 - expand * bw))
    y1 = int(np.floor(y1 - expand * bh))
    x2 = int(np.ceil(x2 + expand * bw))
    y2 = int(np.ceil(y2 + expand * bh))
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(int(w), x2)
    y2 = min(int(h), y2)
    if x2 - x1 < min_size or y2 - y1 < min_size:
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


def _crop_pack(im, coarse, gt, box, name, out: Path, image_name: str):
    h, w = im.shape[:2]
    exp = expand_box(box, h, w)
    if exp is None:
        return False
    x1, y1, x2, y2 = exp
    rgb = _resize(im[y1:y2, x1:x2], CROP_SIZE, is_mask=False)
    c = _resize(coarse[y1:y2, x1:x2].astype(np.float32), CROP_SIZE, is_mask=True)
    t = _resize(gt[y1:y2, x1:x2].astype(np.float32), CROP_SIZE, is_mask=True)
    np.savez_compressed(
        out / f"{name}.npz",
        rgb=rgb.astype(np.uint8),
        coarse=(c > 0.5).astype(np.uint8),
        gt=(t > 0.5).astype(np.uint8),
        box=np.array([x1, y1, x2, y2], dtype=np.int32),
        src_box=np.array(box, dtype=np.float32),
        image=np.array(image_name),
        crop_size=np.array(CROP_SIZE),
        box_expand=np.array(BOX_EXPAND),
    )
    return True


def extract(args):
    """Dump training crops from a frozen YOLO first stage, cropped on the original image."""
    out = Path(args.out_dir) / "crops"
    out.mkdir(parents=True, exist_ok=True)
    YOLO = _prepare_yolo(args.worktree)
    model = YOLO(str(args.weights))
    img_dir = DATA_ROOT / "images" / "train"
    paths = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n_saved = 0
    n_skipped = 0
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
        pred_masks, pred_boxes = [], []
        if r.masks is not None and r.boxes is not None and len(r.masks):
            mdata = r.masks.data.detach().cpu().numpy()
            pred_boxes = r.boxes.xyxy.detach().cpu().numpy().tolist()
            for i in range(mdata.shape[0]):
                m = mdata[i]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                pred_masks.append((m > 0.5).astype(np.uint8))
        matches = _match_iou(gt_masks, pred_masks, 0.5)
        used_gt = {g for g, _, _ in matches}
        items = []
        for g, p, _iou in matches:
            items.append((gt_masks[g], pred_masks[p], pred_boxes[p], f"{path.stem}_yolo_{g}_{p}"))
        for gi, g in enumerate(gt_masks):
            if gi in used_gt:
                continue
            small = cv2.resize(g, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
            coarse = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            box = _box_from_mask(g)
            items.append((g, (coarse > 0.5).astype(np.uint8), box, f"{path.stem}_syn_{gi}"))
        for gt, coarse, box, name in items:
            if _crop_pack(im, coarse, gt, box, name, out, path.name):
                n_saved += 1
            else:
                n_skipped += 1
        print(
            f"{path.name}: gt={len(gt_masks)} pred={len(pred_masks)} matched={len(matches)} "
            f"saved_running={n_saved} skipped={n_skipped} orig={w}x{h}",
            flush=True,
        )
    manifest = {
        "n_crops": n_saved,
        "n_skipped": n_skipped,
        "crop_size": CROP_SIZE,
        "box_expand": BOX_EXPAND,
        "box_expand_note": "each side padded by 12.5% of box width/height, then clamped to the original image",
        "crop_source": "original image pixels, not the imgsz=1024 network input",
        "weights": str(args.weights),
        "extract_predict": {"imgsz": args.imgsz, "conf": 0.25, "iou": 0.7, "retina_masks": True, "split": "train"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"EXTRACT COMPLETE  n_crops={n_saved}  skipped={n_skipped}  dir={out}", flush=True)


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
        if rgb.shape[0] != CROP_SIZE or rgb.shape[1] != CROP_SIZE:
            raise SystemExit(f"expected {CROP_SIZE}x{CROP_SIZE} crop, got {rgb.shape} in {self.paths[idx]}")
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
    print(
        f"train U-Net on {len(ds)} crops  crop={CROP_SIZE}  expand={BOX_EXPAND}  "
        f"batch={args.batch}  epochs={args.epochs}  device={device}",
        flush=True,
    )
    t0 = time.time()
    best = 1e9
    history = []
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
        history.append({"epoch": epoch, "loss": mean})
        print(f"epoch {epoch}/{args.epochs}  loss={mean:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch, "loss": mean}, out_w / "last.pt")
        if mean < best:
            best = mean
            torch.save({"model": model.state_dict(), "epoch": epoch, "loss": mean}, out_w / "best.pt")
            print(f"  saved best.pt  loss={best:.4f}", flush=True)
    rec = {
        "best_loss": best,
        "epochs": args.epochs,
        "elapsed_sec": time.time() - t0,
        "n_crops": len(ds),
        "crop_size": CROP_SIZE,
        "box_expand": BOX_EXPAND,
        "batch": args.batch,
        "lr": args.lr,
        "device": str(device),
        "history": history,
    }
    (Path(args.out_dir) / "train-metrics.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"UNET TRAINING COMPLETE  best_loss={best:.4f}  elapsed={rec['elapsed_sec']/3600:.3f}h", flush=True)


def _load_refiner(weights: Path, device):
    model = SmallUNet()
    payload = torch.load(weights, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _refine_full_mask(rgb, coarse, box, refiner, device):
    h, w = coarse.shape
    exp = expand_box(box, h, w)
    if exp is None:
        return coarse, False
    x1, y1, x2, y2 = exp
    crop_rgb = _resize(rgb[y1:y2, x1:x2], CROP_SIZE, is_mask=False).astype(np.float32) / 255.0
    crop_c = _resize(coarse[y1:y2, x1:x2].astype(np.float32), CROP_SIZE, is_mask=True)
    x = np.concatenate([crop_rgb.transpose(2, 0, 1), crop_c[None]], 0)[None]
    with torch.no_grad():
        logit = refiner(torch.from_numpy(x).to(device)).squeeze().cpu().numpy()
    pred = (1 / (1 + np.exp(-logit)) > 0.5).astype(np.uint8)
    pred_full = cv2.resize(pred.astype(np.float32), (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    pred_full = (pred_full > 0.5).astype(np.uint8)
    out = coarse.copy()
    out[y1:y2, x1:x2] = pred_full
    return out, True


def eval_refine(args):
    """Refine existing experiment-17 val preds; do not call YOLO predict on val."""
    sys.path.insert(0, str(EVAL_DIR))
    from boundary_iou import boundary_iou
    from eval_experiment import (
        _assert_not_official,
        compose_aligned,
        crop_biou,
        load_existing_preds,
        save_preds,
        scale_report,
    )
    from run_eval_protocol import IMG_DIR, MATCH_IOU, greedy_match, image_d, load_crops, load_gt_masks

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _assert_not_official(out_dir)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    refiner = _load_refiner(Path(args.out_dir) / "weights" / "best.pt", device)
    yolo_preds = load_existing_preds("imgsz1024")
    paths = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) != 13:
        raise SystemExit(f"expected 13 val images, found {len(paths)}")
    if set(p.stem for p in paths) != set(yolo_preds):
        raise SystemExit("imgsz1024 pred stems do not match val images")

    pred_index = {}
    all_gt_biou = []
    n_gt = n_matched = 0
    n_refined = n_passthrough = 0
    boxes_unchanged = True
    conf_unchanged = True
    n_yolo_boxes = 0

    for path in paths:
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        d = image_d(h, w)
        gt_masks, _, _ = load_gt_masks(path.stem, w, h)
        yolo = yolo_preds[path.stem]
        yolo_masks = list(yolo["pred_masks"]) if len(yolo["pred_masks"]) else []
        yolo_boxes = np.asarray(yolo["pred_boxes"], dtype=np.float32)
        yolo_conf = np.asarray(yolo["pred_conf"], dtype=np.float32)
        n_yolo_boxes += int(len(yolo_boxes))
        refined = []
        for i, coarse in enumerate(yolo_masks):
            if coarse.shape != (h, w):
                coarse = cv2.resize(coarse.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                coarse = (coarse > 0.5).astype(np.uint8)
            else:
                coarse = (coarse > 0.5).astype(np.uint8)
            box = yolo_boxes[i] if i < len(yolo_boxes) else _box_from_mask(coarse)
            out, used = _refine_full_mask(im, coarse, box, refiner, device)
            refined.append(out)
            if used:
                n_refined += 1
            else:
                n_passthrough += 1
        out_boxes = yolo_boxes.copy() if len(yolo_boxes) else np.zeros((0, 4), dtype=np.float32)
        out_conf = yolo_conf.copy() if len(yolo_conf) else np.zeros((0,), dtype=np.float32)
        if not np.array_equal(out_boxes, np.asarray(yolo["pred_boxes"], dtype=np.float32) if len(yolo["pred_boxes"]) else np.zeros((0, 4), dtype=np.float32)):
            boxes_unchanged = False
        if not np.array_equal(out_conf, np.asarray(yolo["pred_conf"], dtype=np.float32) if len(yolo["pred_conf"]) else np.zeros((0,), dtype=np.float32)):
            conf_unchanged = False
        matches, _, _ = greedy_match(gt_masks, refined, MATCH_IOU)
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
        for gi, pi, _ in matches:
            biou_for_gt[gi] = boundary_iou(gt_masks[gi], refined[pi], d=d)
        all_gt_biou.extend(biou_for_gt)
        pred_index[path.stem] = {
            "pred_masks": np.stack(refined) if refined else np.zeros((0, h, w), dtype=np.uint8),
            "pred_conf": out_conf,
            "pred_boxes": out_boxes,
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
        "first_stage_preds": str(EVAL_DIR / "preds" / "imgsz1024"),
        "refiner_weights": str(Path(args.out_dir) / "weights" / "best.pt"),
        "crop_size": CROP_SIZE,
        "box_expand": BOX_EXPAND,
        "yolo_predict_rerun_on_val": False,
        "yolo_boxes_unchanged": bool(boxes_unchanged),
        "yolo_conf_unchanged": bool(conf_unchanged),
        "n_yolo_boxes": n_yolo_boxes,
        "n_refined": n_refined,
        "n_passthrough_coarse": n_passthrough,
        "device": str(device),
    }
    (out_dir / "metrics-refine.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_preds(pred_index, out_dir / "preds")
    proto_pred = EVAL_DIR / "preds" / METHOD
    _assert_not_official(proto_pred)
    if proto_pred.exists():
        # only allowed if this is our own new method dir; never official names
        if METHOD in {"proto", "imgsz1024", "refine", "maskrcnn-teacher", "yolo-box-maskrcnn"}:
            raise SystemExit(f"refusing to overwrite existing comparison preds: {proto_pred}")
    save_preds(pred_index, proto_pred)
    crops = load_crops()["crops"]
    baselines = {
        "imgsz1024": ("官方 proto 1024", load_existing_preds("imgsz1024")),
        "refine": ("YOLO + 边界 ROI U-Net 128", load_existing_preds("refine")),
        "maskrcnn-teacher": ("Mask R-CNN 教师", load_existing_preds("maskrcnn-teacher")),
        "yolo-box-maskrcnn": ("YOLO 框 + 教师 mask", load_existing_preds("yolo-box-maskrcnn")),
    }
    scale_report(
        METHOD,
        TITLE,
        pred_index,
        crops,
        out_dir / "scale-metrics.json",
        out_dir / "scale-metrics.md",
        baselines,
    )
    compose_aligned(
        out_dir,
        METHOD,
        TITLE,
        pred_index,
        ["imgsz1024", "refine", "maskrcnn-teacher", "yolo-box-maskrcnn"],
        ["官方 proto 1024", "YOLO + U-Net 128", "Mask R-CNN 教师", "YOLO 框 + 教师 mask", TITLE],
        crops,
    )
    print("CLOSE-UPS", flush=True)
    for crop in crops:
        print(
            f"  {crop['id']}: imgsz1024={crop_biou(baselines['imgsz1024'][1], crop):.4f} "
            f"refine128={crop_biou(baselines['refine'][1], crop):.4f} "
            f"teacher={crop_biou(baselines['maskrcnn-teacher'][1], crop):.4f} "
            f"yolo+teacher={crop_biou(baselines['yolo-box-maskrcnn'][1], crop):.4f} "
            f"refine256={crop_biou(pred_index, crop):.4f}",
            flush=True,
        )
    print("EVAL COMPLETE", json.dumps(metrics, indent=2), flush=True)


def score_ap(args):
    sys.path.insert(0, str(ROOT))
    from score_coco_ap import main as ap_main

    ap_main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract", "train", "eval", "ap", "all", "dry-run"], default="dry-run")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--worktree", type=Path, default=DEFAULT_WORKTREE)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("EXPERIMENT 27  CV-28  YOLO-box expand + U-Net 256", flush=True)
    print(
        f"stage={args.stage}  yolo={args.weights}  worktree={args.worktree}  "
        f"imgsz={args.imgsz}  crop={CROP_SIZE}  expand={BOX_EXPAND}",
        flush=True,
    )
    if args.stage == "dry-run":
        m = SmallUNet()
        x = torch.zeros(2, 4, CROP_SIZE, CROP_SIZE)
        y = m(x)
        assert y.shape == (2, 1, CROP_SIZE, CROP_SIZE), y.shape
        print(
            f"U-Net dry-run ok: in={tuple(x.shape)} out={tuple(y.shape)} "
            f"params={sum(p.numel() for p in m.parameters())}  fully conv, no 128 hardcode",
            flush=True,
        )
        # also check expand_box on a dummy
        box = expand_box([100, 50, 300, 250], 1000, 1000, 0.125)
        assert box == (75, 25, 325, 275), box
        print(f"expand_box dry-run ok: [100,50,300,250] -> {box}", flush=True)
        print("DRY-RUN complete, not extracting/training", flush=True)
        return
    if args.stage in {"extract", "all"}:
        extract(args)
    if args.stage in {"train", "all"}:
        train_unet(args)
    if args.stage in {"eval", "all"}:
        eval_refine(args)
    if args.stage in {"ap", "all"}:
        score_ap(args)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
