#!/usr/bin/env python3
"""Run balloon-val baselines and compute original-resolution Boundary IoU.

Does not retrain, does not edit yolohub / yolohub-smooth-paste, does not write
into /Users/figo/cv/yolohub/runs/. Outputs stay under eval-protocol/.

Usage (from any cwd):
  PYTORCH_ENABLE_MPS_FALLBACK=1 /opt/miniconda3/envs/yolo/bin/python run_eval_protocol.py --method proto
  ... --method roi14 | roi28 | pointrend | smooth | p2 | heavy | dicebce | betterbox | protohires | dataaug | maskiou | cascade | imgsz1024 | imgsz1280
  ... --compose   # after all five baseline methods have metrics json (does not overwrite with p2/heavy/dicebce/betterbox/protohires)
  ... --compose-p2  # aligned crops vs proto and roi14, written under ../p2-roi/
  ... --compose-heavy  # aligned crops vs proto and roi14, written under ../heavy-head/
  ... --compose-dicebce  # aligned crops vs proto and roi14, written under ../dice-bce/
  ... --compose-betterbox  # aligned crops vs proto and roi14, written under ../better-box/
  ... --compose-protohires  # aligned crops vs proto and roi14, written under ../proto-hires/
  ... --compose-dataaug  # aligned crops vs proto and roi14, written under ../data-aug/
  ... --compose-maskiou  # aligned crops vs proto and roi14, written under ../maskiou/
  ... --compose-cascade  # aligned crops vs proto and roi14, written under ../cascade/
  ... --compose-imgsz1024  # aligned crops vs proto and roi14, written under ../imgsz-1024/
  ... --compose-imgsz1280  # aligned crops vs proto 640 and proto 1024, written under ../imgsz-1280/
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
DATA_YAML = Path("/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml")
IMG_DIR = Path("/Users/figo/cv/datasets/balloon-seg/images/val")
LBL_DIR = Path("/Users/figo/cv/datasets/balloon-seg/labels/val")

SMOOTH_CODE = Path("/Users/figo/cv/yolohub-smooth-paste")
POINTREND_CODE = Path("/Users/figo/cv/yolohub")
P2_CODE = Path("/Users/figo/cv/yolohub-roi-p2")
P2_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/p2-roi")
HEAVY_CODE = Path("/Users/figo/cv/yolohub-roi-heavy-head")
HEAVY_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/heavy-head")
DICE_CODE = Path("/Users/figo/cv/yolohub-roi-dice-bce")
DICE_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/dice-bce")
BETTERBOX_CODE = Path("/Users/figo/cv/yolohub-roi-better-box")
BETTERBOX_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/better-box")
HIRES_CODE = Path("/Users/figo/cv/yolohub-proto-hires")
HIRES_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/proto-hires")
DATAAUG_CODE = Path("/Users/figo/cv/yolohub-data-aug")
DATAAUG_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/data-aug")
MASKIOU_CODE = Path("/Users/figo/cv/yolohub-maskiou")
MASKIOU_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/maskiou")
CASCADE_CODE = Path("/Users/figo/cv/yolohub-roi-cascade")
CASCADE_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/cascade")
IMGSZ1024_CODE = Path("/Users/figo/cv/yolohub-imgsz-1024")
IMGSZ1024_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/imgsz-1024")
IMGSZ1280_CODE = Path("/Users/figo/cv/yolohub-imgsz-1280")
IMGSZ1280_OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/imgsz-1280")

WEIGHTS = {
    "proto": Path("/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt"),
    "roi14": Path("/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt"),
    "roi28": Path("/Users/figo/cv/yolohub/runs/segment/balloon-roi-28/weights/best.pt"),
    "pointrend": Path("/Users/figo/cv/yolohub/runs/segment/balloon-roi-pointrend/weights/best.pt"),
    "smooth": Path("/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt"),
    "p2": Path("/Users/figo/cv/yolohub-roi-p2/runs/segment/balloon-roi-p2/weights/best.pt"),
    "heavy": Path("/Users/figo/cv/yolohub-roi-heavy-head/runs/segment/balloon-roi-heavy-head/weights/best.pt"),
    "dicebce": Path("/Users/figo/cv/yolohub-roi-dice-bce/runs/segment/balloon-roi-dice-bce/weights/best.pt"),
    "betterbox": Path("/Users/figo/cv/yolohub-roi-better-box/runs/segment/balloon-roi-better-box/weights/best.pt"),
    "protohires": Path("/Users/figo/cv/yolohub-proto-hires/runs/segment/balloon-proto-hires/weights/best.pt"),
    "dataaug": Path("/Users/figo/cv/yolohub-data-aug/runs/segment/balloon-data-aug/weights/best.pt"),
    "maskiou": Path("/Users/figo/cv/yolohub-maskiou/runs/segment/balloon-roi-maskiou/weights/best.pt"),
    "cascade": Path("/Users/figo/cv/yolohub-roi-cascade/runs/segment/balloon-roi-cascade/weights/best.pt"),
    "imgsz1024": Path("/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt"),
    "imgsz1280": Path("/Users/figo/cv/yolohub-imgsz-1280/runs/segment/balloon-proto-imgsz-1280/weights/best.pt"),
}

METHODS = {
    "proto": {
        "title": "官方 proto",
        "code": "smooth-paste",
        "smooth": None,  # proto does not call paste_roi_masks
        "weights_note": "balloon-proto-seg/weights/best.pt",
    },
    "roi14": {
        "title": "RoI joint 14/28",
        "code": "smooth-paste",
        "smooth": 0.0,
        "weights_note": "balloon-roi-joint/weights/best.pt, smooth=0",
    },
    "roi28": {
        "title": "RoI 28/56",
        "code": "smooth-paste",
        "smooth": 0.0,
        "weights_note": "balloon-roi-28/weights/best.pt, yaml copy in eval-protocol",
    },
    "pointrend": {
        "title": "轻量 PointRend",
        "code": "yolohub-pointrend",
        "smooth": None,  # yolohub paste_roi_masks has no smooth arg
        "weights_note": "balloon-roi-pointrend/weights/best.pt, code read-only",
    },
    "smooth": {
        "title": "14/28 + smooth paste",
        "code": "smooth-paste",
        "smooth": "default",  # 0.4, do not change
        "weights_note": "same best.pt as roi14, default smooth=0.4, no retraining",
    },
    "p2": {
        "title": "RoI P2 14/28",
        "code": "yolohub-roi-p2",
        "smooth": None,  # this worktree paste_roi_masks has no smooth arg
        "weights_note": "balloon-roi-p2/weights/best.pt, P2 RoIAlign, mask 14/28",
    },
    "heavy": {
        "title": "RoI 加重头 14/28",
        "code": "yolohub-roi-heavy-head",
        "smooth": None,  # this worktree paste_roi_masks has no smooth arg
        "weights_note": "balloon-roi-heavy-head/weights/best.pt, 4x3x3 mask head, mask 14/28, no P2",
    },
    "dicebce": {
        "title": "RoI Dice+BCE 14/28",
        "code": "yolohub-roi-dice-bce",
        "smooth": None,  # this worktree paste_roi_masks has no smooth arg
        "weights_note": "balloon-roi-dice-bce/weights/best.pt, default 14/28 head, P3/P4/P5, Dice+BCE mask loss",
    },
    "betterbox": {
        "title": "RoI better-box 14/28",
        "code": "yolohub-roi-better-box",
        "smooth": None,  # this worktree paste_roi_masks has no smooth arg
        "weights_note": "balloon-roi-better-box/weights/best.pt, default 14/28 head, P3/P4/P5, BCE, init from proto detect",
    },
    "protohires": {
        "title": "官方 proto 320",
        "code": "yolohub-proto-hires",
        "smooth": None,  # official proto path, no RoI paste
        "weights_note": "balloon-proto-hires/weights/best.pt, Segment26HiRes 4x proto (~320x320), mask_ratio=2, no RoI",
    },
    "dataaug": {
        "title": "官方 proto + 数据增强",
        "code": "yolohub-data-aug",
        "smooth": None,  # official proto path, no RoI paste
        "weights_note": "balloon-data-aug/weights/best.pt, default Segment26 proto (~160x160), copy_paste=0.5 mixup, scale=(0.8, 2.0)",
    },
    "maskiou": {
        "title": "RoI MaskIoU 14/28",
        "code": "yolohub-maskiou",
        "smooth": None,  # this worktree paste_roi_masks has no smooth arg
        "weights_note": "balloon-roi-maskiou/weights/best.pt, default 14/28 RoI on P3/P4/P5 plus MaskIoU branch, score *= pred_mask_iou",
    },
    "cascade": {
        "title": "RoI Cascade 14/28",
        "code": "yolohub-roi-cascade",
        "smooth": None,  # this worktree paste_roi_masks has no smooth arg
        "weights_note": "balloon-roi-cascade/weights/best.pt, default 14/28 RoI on P3/P4/P5 plus second-stage box refine; masks cropped and pasted on refined boxes",
    },
    "imgsz1024": {
        "title": "官方 proto 1024",
        "code": "yolohub-imgsz-1024",
        "smooth": None,  # official proto path, no RoI paste
        "imgsz": 1024,
        "weights_note": "balloon-proto-imgsz-1024/weights/best.pt, default Segment26 2x proto (~256x256 at imgsz=1024), mask_ratio default 4, no RoI",
    },
    "imgsz1280": {
        "title": "官方 proto 1280",
        "code": "yolohub-imgsz-1280",
        "smooth": None,  # official proto path, no RoI paste
        "imgsz": 1280,
        "weights_note": "balloon-proto-imgsz-1280/weights/best.pt, default Segment26 2x proto (~320x320 at imgsz=1280), mask_ratio default 4, no RoI",
    },
}

# Visualisation threshold only. Metrics use val-style conf=0.001.
VIS_CONF = 0.25
MATCH_IOU = 0.5
# COCO "large" is mask area > 96^2.
LARGE_AREA = 96 * 96

sys.path.insert(0, str(EVAL_DIR))
from boundary_iou import DILATION_RATIO, boundary_iou, boundary_width, mask_iou  # noqa: E402


def load_crops():
    return json.loads((EVAL_DIR / "crops.json").read_text(encoding="utf-8"))


def list_val_images():
    return sorted(IMG_DIR.glob("*.jpg"))


def load_gt_masks(stem: str, width: int, height: int):
    path = LBL_DIR / f"{stem}.txt"
    masks = []
    areas = []
    boxes = []
    if not path.exists():
        return masks, areas, boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        pts = np.array(list(map(float, parts[1:])), dtype=np.float64).reshape(-1, 2)
        pts[:, 0] *= width
        pts[:, 1] *= height
        canvas = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(canvas, [np.round(pts).astype(np.int32)], 1)
        ys, xs = np.where(canvas > 0)
        if len(xs) == 0:
            continue
        masks.append(canvas)
        areas.append(int(canvas.sum()))
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
    return masks, areas, boxes


def image_d(h: int, w: int) -> int:
    return boundary_width(h, w, DILATION_RATIO)


def greedy_match(gt_masks, pred_masks, thresh=MATCH_IOU):
    """One-to-one greedy matching by Mask IoU. Returns list of (gi, pi, mask_iou) and unmatched gt/pred."""
    if not gt_masks or not pred_masks:
        return [], list(range(len(gt_masks))), list(range(len(pred_masks)))
    pairs = []
    for gi, g in enumerate(gt_masks):
        for pi, p in enumerate(pred_masks):
            iou = mask_iou(g, p)
            if iou >= thresh:
                pairs.append((iou, gi, pi))
    pairs.sort(reverse=True)
    used_g, used_p, matches = set(), set(), []
    for iou, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, iou))
    unmatched_g = [i for i in range(len(gt_masks)) if i not in used_g]
    unmatched_p = [i for i in range(len(pred_masks)) if i not in used_p]
    return matches, unmatched_g, unmatched_p


def prepare_imports(method: str):
    """Import ultralytics from the correct worktree. Must run in a fresh process."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    # Drop any previously imported ultralytics (should be none in a fresh process).
    doomed = [k for k in sys.modules if k == "ultralytics" or k.startswith("ultralytics.")]
    for k in doomed:
        del sys.modules[k]
    if method == "pointrend":
        code = str(POINTREND_CODE)
    elif method == "p2":
        code = str(P2_CODE)
    elif method == "heavy":
        code = str(HEAVY_CODE)
    elif method == "dicebce":
        code = str(DICE_CODE)
    elif method == "betterbox":
        code = str(BETTERBOX_CODE)
    elif method == "protohires":
        code = str(HIRES_CODE)
    elif method == "dataaug":
        code = str(DATAAUG_CODE)
    elif method == "maskiou":
        code = str(MASKIOU_CODE)
    elif method == "cascade":
        code = str(CASCADE_CODE)
    elif method == "imgsz1024":
        code = str(IMGSZ1024_CODE)
    elif method == "imgsz1280":
        code = str(IMGSZ1280_CODE)
    else:
        code = str(SMOOTH_CODE)
    # Put the chosen tree first.
    while code in sys.path:
        sys.path.remove(code)
    sys.path.insert(0, code)
    import ultralytics
    from ultralytics.utils import ops

    print(f"ultralytics file: {ultralytics.__file__}")
    print(f"ops file: {ops.__file__}")
    if method == "roi14":
        # Force unsmoothed bilinear paste. Do not edit the worktree file.
        print("paste_roi_masks defaults before patch:", ops.paste_roi_masks.__defaults__)
        ops.paste_roi_masks.__defaults__ = (0.0,)
        print("paste_roi_masks defaults after patch:", ops.paste_roi_masks.__defaults__)
    elif method == "smooth":
        print("paste_roi_masks defaults (keep default smooth):", ops.paste_roi_masks.__defaults__)
    elif method == "roi28":
        # 28/56 also uses paste_roi_masks in the smooth-paste tree; force smooth=0
        # so this run is the 28/56 trained head, not inference-time blur.
        print("paste_roi_masks defaults before patch:", ops.paste_roi_masks.__defaults__)
        ops.paste_roi_masks.__defaults__ = (0.0,)
        print("paste_roi_masks defaults after patch:", ops.paste_roi_masks.__defaults__)
    from ultralytics import YOLO

    return YOLO


def run_method(method: str):
    if method not in METHODS:
        raise SystemExit(f"unknown method {method}")
    meta = METHODS[method]
    YOLO = prepare_imports(method)
    weights = WEIGHTS[method]
    if not weights.is_file():
        raise SystemExit(f"missing weights: {weights}")
    print(f"loading {weights}")
    model = YOLO(str(weights))
    print("model task", getattr(model, "task", None), "type", type(model.model))

    out_pred = EVAL_DIR / "preds" / method
    out_pred.mkdir(parents=True, exist_ok=True)

    predict_imgsz = int(meta.get("imgsz", 640))
    results = model.predict(
        source=str(IMG_DIR),
        imgsz=predict_imgsz,
        device="mps",
        workers=0,
        conf=0.001,
        iou=0.7,
        max_det=300,
        retina_masks=True,
        stream=False,
        verbose=True,
        save=False,
        project=str(EVAL_DIR / "preds"),
        name=f"_ultralytics_{method}",
        exist_ok=True,
    )

    per_image = []
    all_gt_biou = []  # unmatched = 0, one entry per GT instance
    all_matched_biou = []
    all_gt_miou = []
    all_matched_miou = []
    large_gt_biou = []
    n_gt_total = 0
    n_matched = 0
    n_large = 0
    n_large_matched = 0

    for r in results:
        path = Path(r.path)
        stem = path.stem
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        d = image_d(h, w)
        gt_masks, gt_areas, gt_boxes = load_gt_masks(stem, w, h)
        n_gt_total += len(gt_masks)

        pred_masks = []
        pred_conf = []
        pred_boxes = []
        if r.masks is not None and r.boxes is not None and len(r.masks) > 0:
            # masks.data: (N, H, W) at original size when retina_masks=True
            mdata = r.masks.data.detach().cpu().numpy()
            # sometimes mask hw may be model size; resize if needed
            for i in range(mdata.shape[0]):
                m = mdata[i]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                pred_masks.append((m > 0.5).astype(np.uint8))
            pred_conf = [float(x) for x in r.boxes.conf.detach().cpu().numpy()]
            pred_boxes = r.boxes.xyxy.detach().cpu().numpy().tolist()

        matches, unmatched_g, unmatched_p = greedy_match(gt_masks, pred_masks, MATCH_IOU)
        n_matched += len(matches)

        inst_rows = []
        biou_for_gt = [0.0] * len(gt_masks)
        miou_for_gt = [0.0] * len(gt_masks)
        for gi, pi, miou in matches:
            biou = boundary_iou(gt_masks[gi], pred_masks[pi], d=d)
            biou_for_gt[gi] = biou
            miou_for_gt[gi] = miou
            all_matched_biou.append(biou)
            all_matched_miou.append(miou)
            inst_rows.append(
                {
                    "gt_index": gi,
                    "pred_index": pi,
                    "gt_area": gt_areas[gi],
                    "mask_iou": miou,
                    "boundary_iou": biou,
                    "pred_conf": pred_conf[pi] if pi < len(pred_conf) else None,
                }
            )
        for gi in range(len(gt_masks)):
            all_gt_biou.append(biou_for_gt[gi])
            all_gt_miou.append(miou_for_gt[gi])
            if gt_areas[gi] > LARGE_AREA:
                n_large += 1
                large_gt_biou.append(biou_for_gt[gi])
                if biou_for_gt[gi] > 0 or gi not in unmatched_g:
                    # matched if gi was in matches
                    if any(g == gi for g, _, _ in matches):
                        n_large_matched += 1

        # persist compact predictions for compose / debug
        np.savez_compressed(
            out_pred / f"{stem}.npz",
            pred_masks=np.stack(pred_masks) if pred_masks else np.zeros((0, h, w), dtype=np.uint8),
            pred_conf=np.array(pred_conf, dtype=np.float32),
            pred_boxes=np.array(pred_boxes, dtype=np.float32) if pred_boxes else np.zeros((0, 4), dtype=np.float32),
            gt_masks=np.stack(gt_masks) if gt_masks else np.zeros((0, h, w), dtype=np.uint8),
            d=np.array(d),
        )

        per_image.append(
            {
                "image": path.name,
                "width": w,
                "height": h,
                "d": d,
                "n_gt": len(gt_masks),
                "n_pred": len(pred_masks),
                "n_matched": len(matches),
                "mean_boundary_iou_all_gt": float(np.mean(biou_for_gt)) if biou_for_gt else None,
                "mean_boundary_iou_matched": float(np.mean([biou_for_gt[g] for g, _, _ in matches])) if matches else None,
                "mean_mask_iou_all_gt": float(np.mean(miou_for_gt)) if miou_for_gt else None,
                "instances": inst_rows,
            }
        )
        print(
            f"{path.name}: d={d} gt={len(gt_masks)} pred={len(pred_masks)} "
            f"matched={len(matches)} BIoU_all={per_image[-1]['mean_boundary_iou_all_gt']}"
        )

    def mean_or_none(xs):
        return float(np.mean(xs)) if len(xs) else None

    summary = {
        "method": method,
        "title": meta["title"],
        "weights": str(weights),
        "weights_note": meta["weights_note"],
        "code_tree": str(
            IMGSZ1280_CODE
            if method == "imgsz1280"
            else IMGSZ1024_CODE
            if method == "imgsz1024"
            else CASCADE_CODE
            if method == "cascade"
            else MASKIOU_CODE
            if method == "maskiou"
            else DATAAUG_CODE
            if method == "dataaug"
            else HIRES_CODE
            if method == "protohires"
            else BETTERBOX_CODE
            if method == "betterbox"
            else DICE_CODE
            if method == "dicebce"
            else HEAVY_CODE
            if method == "heavy"
            else P2_CODE
            if method == "p2"
            else POINTREND_CODE
            if method == "pointrend"
            else SMOOTH_CODE
        ),
        "dataset": "Matterport balloon-seg",
        "split": "val",
        "n_images": 13,
        "n_gt_instances": n_gt_total,
        "matching": "greedy one-to-one Mask IoU >= 0.5; unmatched GT count as Boundary IoU = 0",
        "mask_resolution": "original image pixels via predict(retina_masks=True)",
        "predict_settings": {
            "imgsz": predict_imgsz,
            "device": "mps",
            "workers": 0,
            "conf": 0.001,
            "iou": 0.7,
            "max_det": 300,
            "retina_masks": True,
            "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        },
        "boundary_iou_definition": {
            "paper": "Cheng et al., Boundary IoU, CVPR 2021, Eq. 1",
            "formula": "| (G_d ∩ G) ∩ (P_d ∩ P) | / | (G_d ∩ G) ∪ (P_d ∩ P) |",
            "dilation_ratio": DILATION_RATIO,
            "d": "max(1, round(0.02 * image_diagonal)); official API default; d is per image, not per instance",
            "distance": "Chebyshev, 3x3 erosion x d, 1px padded (official code)",
            "not_trimap": True,
        },
        "metrics": {
            "n_matched": n_matched,
            "recall_at_maskiou50": n_matched / n_gt_total if n_gt_total else None,
            "mean_boundary_iou_all_gt": mean_or_none(all_gt_biou),
            "mean_boundary_iou_matched": mean_or_none(all_matched_biou),
            "mean_mask_iou_all_gt": mean_or_none(all_gt_miou),
            "mean_mask_iou_matched": mean_or_none(all_matched_miou),
            "n_large_gt": n_large,
            "n_large_matched": n_large_matched,
            "mean_boundary_iou_large_all_gt": mean_or_none(large_gt_biou),
        },
        "per_image": per_image,
    }

    out_json = EVAL_DIR / "metrics" / f"{method}.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", out_json)
    if method == "p2":
        P2_OUT.mkdir(parents=True, exist_ok=True)
        p2_json = P2_OUT / "metrics-p2.json"
        p2_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", p2_json)
    if method == "heavy":
        HEAVY_OUT.mkdir(parents=True, exist_ok=True)
        heavy_json = HEAVY_OUT / "metrics-heavy.json"
        heavy_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", heavy_json)
    if method == "dicebce":
        DICE_OUT.mkdir(parents=True, exist_ok=True)
        dice_json = DICE_OUT / "metrics-dicebce.json"
        dice_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", dice_json)
    if method == "betterbox":
        BETTERBOX_OUT.mkdir(parents=True, exist_ok=True)
        bb_json = BETTERBOX_OUT / "metrics-betterbox.json"
        bb_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", bb_json)
    if method == "protohires":
        HIRES_OUT.mkdir(parents=True, exist_ok=True)
        hires_json = HIRES_OUT / "metrics-protohires.json"
        hires_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", hires_json)
    if method == "dataaug":
        DATAAUG_OUT.mkdir(parents=True, exist_ok=True)
        dataaug_json = DATAAUG_OUT / "metrics-dataaug.json"
        dataaug_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", dataaug_json)
    if method == "maskiou":
        MASKIOU_OUT.mkdir(parents=True, exist_ok=True)
        maskiou_json = MASKIOU_OUT / "metrics-maskiou.json"
        maskiou_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", maskiou_json)
    if method == "cascade":
        CASCADE_OUT.mkdir(parents=True, exist_ok=True)
        cascade_json = CASCADE_OUT / "metrics-cascade.json"
        cascade_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", cascade_json)
    if method == "imgsz1024":
        IMGSZ1024_OUT.mkdir(parents=True, exist_ok=True)
        imgsz_json = IMGSZ1024_OUT / "metrics-imgsz1024.json"
        imgsz_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", imgsz_json)
    if method == "imgsz1280":
        IMGSZ1280_OUT.mkdir(parents=True, exist_ok=True)
        imgsz_json = IMGSZ1280_OUT / "metrics-imgsz1280.json"
        imgsz_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", imgsz_json)
    print("SUMMARY", json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    return summary


def _font(size=18):
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_overlay(image_rgb, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF):
    """Crop xyxy and draw GT contours plus pred masks (conf>=vis_conf) and their contours."""
    x1, y1, x2, y2 = xyxy
    crop = image_rgb[y1:y2, x1:x2].copy()
    canvas = crop.copy()
    # pred fill + contour
    pred_union = np.zeros(crop.shape[:2], dtype=np.uint8)
    for m, conf in zip(pred_masks, pred_conf):
        if conf < vis_conf:
            continue
        mc = m[y1:y2, x1:x2]
        pred_union = np.logical_or(pred_union, mc > 0)
    if pred_union.any():
        color = np.array([30, 90, 255], dtype=np.int16)  # blue-ish fill
        overlay = canvas.astype(np.int16)
        overlay[pred_union] = (overlay[pred_union] * 0.45 + color * 0.55).astype(np.int16)
        canvas = np.clip(overlay, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(pred_union.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (20, 40, 255), 2)
    # GT contour in yellow/green
    gt_union = np.zeros(crop.shape[:2], dtype=np.uint8)
    for g in gt_masks:
        gt_union = np.logical_or(gt_union, g[y1:y2, x1:x2] > 0)
    if gt_union.any():
        contours, _ = cv2.findContours(gt_union.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (0, 220, 80), 2)
    return canvas


def compose():
    crops_doc = load_crops()
    methods = ["proto", "roi14", "roi28", "pointrend", "smooth"]
    missing = [m for m in methods if not (EVAL_DIR / "metrics" / f"{m}.json").exists()]
    if missing:
        raise SystemExit(f"compose needs metrics for all methods, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}

    # per-crop and per-image BIoU from already saved npz
    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            # also save single-method crop
            single = Image.fromarray(panel)
            (EVAL_DIR / "crops" / f"{cid}_{m}.jpg").parent.mkdir(parents=True, exist_ok=True)
            single.save(EVAL_DIR / "crops" / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            # BIoU of GT instances whose box overlaps this crop, all-GT (unmatched=0)
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                # instance intersects crop?
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        # compose a titled strip, same size panels (already same crop)
        ph, pw = panels[0].shape[:2]
        # scale if very large so the strip is viewable
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = EVAL_DIR / "aligned" / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    # overall table
    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )

    # per-image d table from proto (same for all methods)
    d_table = [
        {"image": row["image"], "width": row["width"], "height": row["height"], "d": row["d"]}
        for row in summaries["proto"]["per_image"]
    ]

    summary_path = EVAL_DIR / "metrics" / "summary.json"
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "boundary_width_per_image": d_table,
        "existing_mask_map_not_recomputed": True,
        "notes": [
            "Boundary IoU is an additional column, not a replacement for Mask mAP50 / mAP50-95.",
            "Existing Mask mAP numbers come from best.pt final_eval / model.val at Ultralytics default mask resolution (imgsz/4) and must not be overwritten.",
            "Boundary IoU here is computed on original-resolution masks (retina_masks=True), which is the right scale for looking at jagged edges.",
            "No trimap / edge-band IoU is reported, to avoid mixing definitions.",
        ],
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))


def compose_p2():
    """Align P2 against official proto and RoI joint 14/28. Writes under p2-roi/, not over experiment 8 files."""
    crops_doc = load_crops()
    methods = ["proto", "roi14", "p2"]
    missing = []
    for m in methods:
        if m == "p2":
            pred = EVAL_DIR / "preds" / "p2"
            met = EVAL_DIR / "metrics" / "p2.json"
        else:
            pred = EVAL_DIR / "preds" / m
            met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-p2 needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = P2_OUT / "aligned"
    out_crops = P2_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "P2 comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
        ],
    }
    summary_path = P2_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))


def compose_heavy():
    """Align the heavy mask head against official proto and RoI joint 14/28.

    Writes under heavy-head/, not over experiment 8 or experiment 9 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "heavy"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-heavy needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = HEAVY_OUT / "aligned"
    out_crops = HEAVY_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "Heavy-head comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "P2 is not a primary baseline for this comparison.",
        ],
    }
    summary_path = HEAVY_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))


def compose_dicebce():
    """Align Dice+BCE against official proto and RoI joint 14/28.

    Writes under dice-bce/, not over experiment 8, 9, or 10 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "dicebce"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-dicebce needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = DICE_OUT / "aligned"
    out_crops = DICE_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "Dice+BCE comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Experiment 10 heavy-head aligned images and heavy-head/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "P2 and the heavier mask head are not stacked into this run, and are not primary baselines.",
        ],
    }
    summary_path = DICE_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))



def compose_betterbox():
    """Align better-box against official proto and RoI joint 14/28.

    Writes under better-box/, not over experiment 8, 9, 10, or 11 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "betterbox"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-betterbox needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = BETTERBOX_OUT / "aligned"
    out_crops = BETTERBOX_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "Better-box comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Experiment 10 heavy-head aligned images and heavy-head/summary.json were not rewritten.",
            "Experiment 11 Dice+BCE aligned images and dice-bce/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "P2, the heavier mask head, and Dice+BCE are not stacked into this run, and are not primary baselines.",
        ],
    }
    summary_path = BETTERBOX_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))



def compose_protohires():
    """Align higher-res official proto against default proto and RoI joint 14/28.

    Writes under proto-hires/, not over experiment 8, 9, 10, 11, or 12 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "protohires"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-protohires needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = HIRES_OUT / "aligned"
    out_crops = HIRES_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "Higher-res official proto comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Experiment 10 heavy-head aligned images and heavy-head/summary.json were not rewritten.",
            "Experiment 11 Dice+BCE aligned images and dice-bce/summary.json were not rewritten.",
            "Experiment 12 better-box aligned images and better-box/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "This run only raises official proto spatial size; it does not mix proto with RoI, and does not stack P2, a heavier head, Dice+BCE, or better-box init.",
        ],
    }
    summary_path = HIRES_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))


def compose_dataaug():
    """Align official proto + data/aug against default proto and RoI joint 14/28.

    Writes under data-aug/, not over experiment 8, 9, 10, 11, 12, or 13 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "dataaug"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-dataaug needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = DATAAUG_OUT / "aligned"
    out_crops = DATAAUG_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "Official proto + data/aug comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Experiment 10 heavy-head aligned images and heavy-head/summary.json were not rewritten.",
            "Experiment 11 Dice+BCE aligned images and dice-bce/summary.json were not rewritten.",
            "Experiment 12 better-box aligned images and better-box/summary.json were not rewritten.",
            "Experiment 13 proto-hires aligned images and proto-hires/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "This run only changes training augmentation on official proto (copy_paste=0.5 mixup, scale=(0.8, 2.0)); it does not change architecture or stack P2, a heavier head, Dice+BCE, better-box init, or 320 proto.",
        ],
    }
    summary_path = DATAAUG_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))


def compose_maskiou():
    """Align RoI MaskIoU 14/28 against default proto and RoI joint 14/28.

    Writes under maskiou/, not over experiment 8, 9, 10, 11, 12, 13, or 14 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "maskiou"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-maskiou needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = MASKIOU_OUT / "aligned"
    out_crops = MASKIOU_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "RoI MaskIoU 14/28 comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Experiment 10 heavy-head aligned images and heavy-head/summary.json were not rewritten.",
            "Experiment 11 Dice+BCE aligned images and dice-bce/summary.json were not rewritten.",
            "Experiment 12 better-box aligned images and better-box/summary.json were not rewritten.",
            "Experiment 13 proto-hires aligned images and proto-hires/summary.json were not rewritten.",
            "Experiment 14 data-aug aligned images and data-aug/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "This run only adds a Mask Scoring R-CNN style MaskIoU branch on default RoI 14/28 (P3/P4/P5); it does not stack data-aug, P2, a heavier head, Dice+BCE, better-box init, or 320 proto.",
        ],
    }
    summary_path = MASKIOU_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))


def compose_cascade():
    """Align RoI Cascade 14/28 against default proto and RoI joint 14/28.

    Writes under cascade/, not over experiment 8, 9, 10, 11, 12, 13, 14, or 15 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "cascade"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-cascade needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = CASCADE_OUT / "aligned"
    out_crops = CASCADE_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "RoI Cascade 14/28 comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Experiment 10 heavy-head aligned images and heavy-head/summary.json were not rewritten.",
            "Experiment 11 Dice+BCE aligned images and dice-bce/summary.json were not rewritten.",
            "Experiment 12 better-box aligned images and better-box/summary.json were not rewritten.",
            "Experiment 13 proto-hires aligned images and proto-hires/summary.json were not rewritten.",
            "Experiment 14 data-aug aligned images and data-aug/summary.json were not rewritten.",
            "Experiment 15 maskiou aligned images and maskiou/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "This run only adds a second-stage box refine head on default RoI 14/28 (P3/P4/P5); masks are cropped and pasted on the refined boxes. It does not stack MaskIoU, data-aug, P2, a heavier head, Dice+BCE, better-box init, or 320 proto.",
        ],
    }
    summary_path = CASCADE_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))



def compose_imgsz1024():
    """Align official proto imgsz=1024 against default proto 640 and RoI joint 14/28.

    Writes under imgsz-1024/, not over experiment 8, 9, 10, 11, 12, 13, 14, 15, or 16 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "roi14", "imgsz1024"]
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-imgsz1024 needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = IMGSZ1024_OUT / "aligned"
    out_crops = IMGSZ1024_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(METHODS[m]["title"])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": METHODS[m]["title"],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "Official proto imgsz=1024 comparison only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiment 9 P2 aligned images and p2-roi/summary.json were not rewritten.",
            "Experiment 10 heavy-head aligned images and heavy-head/summary.json were not rewritten.",
            "Experiment 11 Dice+BCE aligned images and dice-bce/summary.json were not rewritten.",
            "Experiment 12 better-box aligned images and better-box/summary.json were not rewritten.",
            "Experiment 13 proto-hires aligned images and proto-hires/summary.json were not rewritten.",
            "Experiment 14 data-aug aligned images and data-aug/summary.json were not rewritten.",
            "Experiment 15 maskiou aligned images and maskiou/summary.json were not rewritten.",
            "Experiment 16 cascade aligned images and cascade/summary.json were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and roi14 are not recomputed here.",
            "This run only raises official 2x proto train/infer imgsz from 640 to 1024 (proto ~256). It does not change the head, mask_ratio, or stack Copy-Paste, P2, a heavier head, Dice+BCE, MaskIoU, Cascade, better-box, PointRend, or 4x proto.",
        ],
    }
    summary_path = IMGSZ1024_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))



def compose_imgsz1280():
    """Align official proto imgsz=1280 against official proto 640 and proto 1024.

    Writes under imgsz-1280/, not over experiment 8 or experiments 9-17 files.
    """
    crops_doc = load_crops()
    methods = ["proto", "imgsz1024", "imgsz1280"]
    titles_override = {
        "proto": "官方 proto 640",
        "imgsz1024": "官方 proto 1024",
        "imgsz1280": "官方 proto 1280",
    }
    missing = []
    for m in methods:
        pred = EVAL_DIR / "preds" / m
        met = EVAL_DIR / "metrics" / f"{m}.json"
        if not met.exists() or not pred.exists():
            missing.append(m)
    if missing:
        raise SystemExit(f"compose-imgsz1280 needs metrics and preds for {methods}, missing: {missing}")

    summaries = {m: json.loads((EVAL_DIR / "metrics" / f"{m}.json").read_text(encoding="utf-8")) for m in methods}
    out_aligned = IMGSZ1280_OUT / "aligned"
    out_crops = IMGSZ1280_OUT / "crops"
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)

    crop_rows = []
    font_title = _font(22)
    font_small = _font(16)

    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels = []
        titles = []
        crop_scores = {}
        for m in methods:
            data = np.load(EVAL_DIR / "preds" / m / f"{stem}.npz", allow_pickle=False)
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            pred_conf = list(data["pred_conf"]) if data["pred_conf"].shape[0] else []
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            titles.append(titles_override[m])
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = image_d(h, w)
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            crop_scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }

        ph, pw = panels[0].shape[:2]
        max_panel_w = 420
        scale = min(1.0, max_panel_w / pw)
        if scale < 1.0:
            new_w, new_h = int(round(pw * scale)), int(round(ph * scale))
            panels = [cv2.resize(p, (new_w, new_h), interpolation=cv2.INTER_AREA) for p in panels]
            ph, pw = panels[0].shape[:2]
        pad = 10
        header_h = 36
        title_h = 36
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask/轮廓（仅可视化 conf≥{VIS_CONF}）"
        draw.text((pad, pad), header, fill=(20, 20, 20), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            score = crop_scores[methods[i]]["mean_boundary_iou_all_gt"]
            label = title if score is None else f"{title}  BIoU={score:.3f}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_title)
            canvas.paste(Image.fromarray(panel), (x, y + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=93)
        print("wrote", out_path)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": crop_scores})

    table = []
    for m in methods:
        met = summaries[m]["metrics"]
        table.append(
            {
                "method": m,
                "title": titles_override[m],
                "weights": summaries[m]["weights"],
                "n_matched": met["n_matched"],
                "recall_at_maskiou50": met["recall_at_maskiou50"],
                "mean_boundary_iou_all_gt": met["mean_boundary_iou_all_gt"],
                "mean_boundary_iou_matched": met["mean_boundary_iou_matched"],
                "mean_mask_iou_all_gt": met["mean_mask_iou_all_gt"],
                "mean_mask_iou_matched": met["mean_mask_iou_matched"],
                "n_large_gt": met["n_large_gt"],
                "mean_boundary_iou_large_all_gt": met["mean_boundary_iou_large_all_gt"],
            }
        )
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "table": table,
        "per_crop": crop_rows,
        "notes": [
            "Official proto imgsz=1280 comparison against proto 640 and proto 1024 only. Experiment 8 five-method aligned images and summary.json were not rewritten.",
            "Experiments 9-17 aligned images and their summary.json files were not rewritten.",
            "Boundary IoU uses the same definition and crops.json as experiment 8.",
            "Existing Mask mAP numbers for proto and imgsz1024 are not recomputed here.",
            "This run only raises official 2x proto train/infer imgsz from 640/1024 to 1280 (proto ~320). It does not change the head, mask_ratio, or stack other experiments.",
        ],
    }
    summary_path = IMGSZ1280_OUT / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps(table, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=list(METHODS), help="run one baseline, p2, heavy, dicebce, betterbox, protohires, dataaug, maskiou, or cascade")
    parser.add_argument("--compose", action="store_true", help="compose the original five-method aligned crops (experiment 8, unchanged)")
    parser.add_argument("--compose-p2", action="store_true", help="compose proto / roi14 / p2 aligned crops under ../p2-roi/")
    parser.add_argument("--compose-heavy", action="store_true", help="compose proto / roi14 / heavy aligned crops under ../heavy-head/")
    parser.add_argument("--compose-dicebce", action="store_true", help="compose proto / roi14 / dicebce aligned crops under ../dice-bce/")
    parser.add_argument("--compose-betterbox", action="store_true", help="compose proto / roi14 / betterbox aligned crops under ../better-box/")
    parser.add_argument("--compose-protohires", action="store_true", help="compose proto / roi14 / protohires aligned crops under ../proto-hires/")
    parser.add_argument("--compose-dataaug", action="store_true", help="compose proto / roi14 / dataaug aligned crops under ../data-aug/")
    parser.add_argument("--compose-maskiou", action="store_true", help="compose proto / roi14 / maskiou aligned crops under ../maskiou/")
    parser.add_argument("--compose-cascade", action="store_true", help="compose proto / roi14 / cascade aligned crops under ../cascade/")
    parser.add_argument("--compose-imgsz1024", action="store_true", help="compose proto / roi14 / imgsz1024 aligned crops under ../imgsz-1024/")
    parser.add_argument("--compose-imgsz1280", action="store_true", help="compose proto 640 / proto 1024 / imgsz1280 aligned crops under ../imgsz-1280/")
    args = parser.parse_args()
    if args.method:
        run_method(args.method)
    if args.compose:
        compose()
    if args.compose_p2:
        compose_p2()
    if args.compose_heavy:
        compose_heavy()
    if args.compose_dicebce:
        compose_dicebce()
    if args.compose_betterbox:
        compose_betterbox()
    if args.compose_protohires:
        compose_protohires()
    if args.compose_dataaug:
        compose_dataaug()
    if args.compose_maskiou:
        compose_maskiou()
    if args.compose_cascade:
        compose_cascade()
    if args.compose_imgsz1024:
        compose_imgsz1024()
    if args.compose_imgsz1280:
        compose_imgsz1280()
    if not args.method and not args.compose and not args.compose_p2 and not args.compose_heavy and not args.compose_dicebce and not args.compose_betterbox and not args.compose_protohires and not args.compose_dataaug and not args.compose_maskiou and not args.compose_cascade and not args.compose_imgsz1024 and not args.compose_imgsz1280:
        parser.error("pass --method and/or --compose and/or --compose-p2 and/or --compose-heavy and/or --compose-dicebce and/or --compose-betterbox and/or --compose-protohires and/or --compose-dataaug and/or --compose-maskiou and/or --compose-cascade and/or --compose-imgsz1024 and/or --compose-imgsz1280")


if __name__ == "__main__":
    main()
