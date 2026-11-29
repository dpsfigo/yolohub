#!/usr/bin/env python3
"""Same-protocol eval for experiment 31 (standalone official RTMDet-Ins).

Writes predictions, custom 101-point COCO AP, Boundary IoU / HD95 / ASSD,
scale-stratified bins, five close-up BIoUs, and an aligned montage.
Does not overwrite experiment 8 official files or earlier experiment artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cpu_mmcv_stub  # noqa: E402,F401

EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
IMG_DIR = Path("/Users/figo/cv/datasets/balloon-seg/images/val")
DEFAULT_CONFIG = ROOT / "configs" / "rtmdet_ins_m_balloon.py"
METHOD = "rtmdet-ins"
TITLE = "RTMDet-Ins CSPNeXt-M"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--out-dir", type=Path, default=ROOT)
    return p.parse_args()


def _force_device(device: str) -> None:
    import os
    import torch

    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        if not torch.backends.mps.is_available():
            raise SystemExit("MPS requested but unavailable")
    # Do not monkeypatch torch.backends.mps.is_available (breaks torchvision).
    import mmengine.device.utils as du

    du.DEVICE = device
    du.get_device = lambda: device  # type: ignore[method-assign]


def _to_uint8_masks(masks, h: int, w: int):
    if masks is None:
        return []
    if hasattr(masks, "to_ndarray"):
        arr = masks.to_ndarray()
    elif hasattr(masks, "cpu"):
        arr = masks.cpu().numpy()
    else:
        arr = np.asarray(masks)
    if arr.size == 0:
        return []
    if arr.ndim == 2:
        arr = arr[None, ...]
    out = []
    for m in arr:
        m = (m > 0.5).astype(np.uint8)
        if m.shape != (h, w):
            # RTMDet-Ins mask post-process can be 1px short after ceil(scale)*crop.
            aligned = np.zeros((h, w), dtype=np.uint8)
            hh, ww = min(h, m.shape[0]), min(w, m.shape[1])
            aligned[:hh, :ww] = m[:hh, :ww]
            # If the mismatch is larger than a few pixels, resize instead of pad/crop.
            if abs(m.shape[0] - h) > 4 or abs(m.shape[1] - w) > 4:
                import cv2
                aligned = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                aligned = (aligned > 0).astype(np.uint8)
            m = aligned
        out.append(m)
    return out


def _boxes_from_instances(ins, masks, h: int, w: int):
    # SOLOv2 is box-free. Some mmdet builds leave pred_instances.bboxes as zeros;
    # always prefer a tight box from the mask when official boxes are degenerate.
    if hasattr(ins, "bboxes") and ins.bboxes is not None and len(ins.bboxes):
        boxes = ins.bboxes
        if hasattr(boxes, "cpu"):
            boxes = boxes.cpu().numpy()
        boxes = np.asarray(boxes, dtype=np.float32)
        if boxes.ndim == 2 and boxes.shape[1] >= 4:
            boxes = boxes[:, :4].astype(np.float32)
            if len(boxes) == len(masks) and float((boxes[:, 2:] - boxes[:, :2]).clip(min=0).prod(1).sum()) > 0:
                return boxes
    boxes = []
    for m in masks:
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            boxes.append([0, 0, 0, 0])
        else:
            boxes.append(
                [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            )
    return np.asarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def run_infer(config: Path, checkpoint: Path, device: str) -> dict:
    from mmdet.apis import inference_detector, init_detector
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    model = init_detector(str(config), str(checkpoint), device=device)
    paths = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) != 13:
        raise SystemExit(f"expected 13 val images, found {len(paths)}")

    sys.path.insert(0, str(EVAL_DIR))
    from boundary_iou import boundary_iou
    from run_eval_protocol import MATCH_IOU, greedy_match, image_d, load_gt_masks

    pred_index = {}
    all_gt_biou = []
    n_gt = n_matched = 0
    n_pred = 0
    for path in paths:
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        d = image_d(h, w)
        gt_masks, _, _ = load_gt_masks(path.stem, w, h)
        t0 = time.time()
        result = inference_detector(model, str(path))
        dt = time.time() - t0
        ins = result.pred_instances if hasattr(result, "pred_instances") else result
        masks = _to_uint8_masks(getattr(ins, "masks", None), h, w)
        if hasattr(ins, "scores") and ins.scores is not None and len(ins.scores):
            scores = ins.scores
            if hasattr(scores, "cpu"):
                scores = scores.cpu().numpy()
            scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        else:
            scores = np.zeros((len(masks),), dtype=np.float32)
        if len(scores) != len(masks):
            n = min(len(scores), len(masks))
            scores = scores[:n]
            masks = masks[:n]
        boxes = _boxes_from_instances(ins, masks, h, w)
        if len(boxes) != len(masks):
            boxes = _boxes_from_instances(type("T", (), {"bboxes": None})(), masks, h, w)
        n_pred += len(masks)
        matches, _, _ = greedy_match(gt_masks, masks, MATCH_IOU)
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
        for gi, pi, _ in matches:
            biou_for_gt[gi] = boundary_iou(gt_masks[gi], masks[pi], d=d)
        all_gt_biou.extend(biou_for_gt)
        pred_index[path.stem] = {
            "pred_masks": np.stack(masks) if masks else np.zeros((0, h, w), dtype=np.uint8),
            "pred_conf": scores,
            "pred_boxes": boxes,
            "gt_masks": np.stack(gt_masks) if gt_masks else np.zeros((0, h, w), dtype=np.uint8),
            "d": int(d),
            "width": w,
            "height": h,
        }
        print(
            f"  {path.name}  n_pred={len(masks)}  matched={len(matches)}/{len(gt_masks)}  "
            f"sec={dt:.1f}",
            flush=True,
        )
    mean_biou = float(np.mean(all_gt_biou)) if all_gt_biou else 0.0
    print(
        f"INFER DONE  n_pred={n_pred}  matched={n_matched}/{n_gt}  all-GT BIoU={mean_biou:.6f}",
        flush=True,
    )
    return {
        "pred_index": pred_index,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "n_matched": n_matched,
        "all_gt_biou": mean_biou,
    }


def main() -> None:
    args = parse_args()
    _force_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(EVAL_DIR))
    from eval_experiment import (
        _assert_not_official,
        compose_aligned,
        crop_biou,
        load_existing_preds,
        save_preds,
        scale_report,
    )
    from run_eval_protocol import load_crops
    from score_coco_ap import score as score_ap

    _assert_not_official(out_dir)
    print(f"EVAL RTMDet-Ins  ckpt={args.checkpoint}  device={args.device}", flush=True)
    infer = run_infer(args.config, args.checkpoint, args.device)
    pred_index = infer["pred_index"]

    save_preds(pred_index, out_dir / "preds")
    proto_pred = EVAL_DIR / "preds" / METHOD
    _assert_not_official(proto_pred)
    save_preds(pred_index, proto_pred)

    crops = load_crops()["crops"]
    baselines = {
        "imgsz1024": ("官方 proto 1024", load_existing_preds("imgsz1024")),
        "refine-pidnet": ("YOLO 框外扩 + PIDNet-S RGB", load_existing_preds("refine-pidnet")),
        "yolo-box-maskrcnn": ("YOLO 框 + 教师 mask", load_existing_preds("yolo-box-maskrcnn")),
        "maskrcnn-teacher": ("Mask R-CNN 教师", load_existing_preds("maskrcnn-teacher")),
        "solov2": ("SOLOv2 R-50 FPN", load_existing_preds("solov2")),
    }
    extra = {
        "refine": ("YOLO + 边界 ROI U-Net 128", "refine"),
        "refine256": ("YOLO 框外扩 + U-Net 256", "refine256"),
        "refine-pidnet-guidemask": ("PIDNet-S + 粗 mask 引导", "refine-pidnet-guidemask"),
    }
    for key, (title, folder) in extra.items():
        folder_path = EVAL_DIR / "preds" / folder
        if folder_path.is_dir():
            baselines[key] = (title, load_existing_preds(folder))

    scale_payload = scale_report(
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
        ["imgsz1024", "refine-pidnet", "maskrcnn-teacher", "solov2"],
        ["官方 proto 1024", "PIDNet-S exp 28", "Mask R-CNN 教师", "SOLOv2 R-50 FPN", TITLE],
        crops,
    )

    ap_rows = {}
    for name, title, pred_dir in [
        ("imgsz1024", "官方 proto 1024", EVAL_DIR / "preds" / "imgsz1024"),
        ("refine-pidnet", "PIDNet-S exp 28", EVAL_DIR / "preds" / "refine-pidnet"),
        ("yolo-box-maskrcnn", "YOLO 框 + 教师 mask", EVAL_DIR / "preds" / "yolo-box-maskrcnn"),
        ("maskrcnn-teacher", "Mask R-CNN 教师", EVAL_DIR / "preds" / "maskrcnn-teacher"),
        ("solov2", "SOLOv2 R-50 FPN", EVAL_DIR / "preds" / "solov2"),
        (METHOD, TITLE, out_dir / "preds"),
    ]:
        ap_rows[name] = score_ap(name, title, pred_dir)

    closeups = []
    print("CLOSE-UPS", flush=True)
    for crop in crops:
        row = {"crop": crop["id"]}
        parts = []
        for name, (title, index) in list(baselines.items()) + [(METHOD, (TITLE, pred_index))]:
            val = crop_biou(index, crop)
            row[name] = val
            if name in {"imgsz1024", "refine-pidnet", "maskrcnn-teacher", "solov2", "yolo-box-maskrcnn", METHOD}:
                parts.append(f"{name}={val:.4f}")
        closeups.append(row)
        print(f"  {crop['id']}: " + " ".join(parts), flush=True)

    metrics = {
        "method": METHOD,
        "title": TITLE,
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "n_pred": infer["n_pred"],
        "n_gt": infer["n_gt"],
        "n_matched": infer["n_matched"],
        "all_gt_biou": infer["all_gt_biou"],
        "ap": ap_rows,
        "closeups": closeups,
        "scale": {
            "all": scale_payload["methods"][METHOD]["all"],
            "bins": scale_payload["methods"][METHOD]["bins"],
        },
    }
    out_json = out_dir / "metrics-ap.json"
    out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    proto_metrics = EVAL_DIR / "metrics" / f"{METHOD}.json"
    _assert_not_official(proto_metrics)
    proto_metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", out_json, flush=True)
    print(
        f"EVAL COMPLETE  matched={infer['n_matched']}/{infer['n_gt']}  "
        f"all-GT BIoU={infer['all_gt_biou']:.6f}  n_pred={infer['n_pred']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
