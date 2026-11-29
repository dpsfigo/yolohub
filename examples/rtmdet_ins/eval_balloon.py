#!/usr/bin/env python3
"""Same-protocol eval of the yolohub-ported RTMDet-Ins against experiment 31.

Loads experiment 31 ``weights/best_state.pth`` (or another checkpoint) into the
pure-PyTorch port, runs official-style Resize+Pad preprocess, and scores the
custom 101-point COCO AP / BIoU / HD95 protocol. Does not use mmdet CocoMetric.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Always import the worktree package, not a dirty checkout on PYTHONPATH.
WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

DEFAULT_YAML = Path("/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml")
DEFAULT_CKPT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best_state.pth")
EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
IMG_DIR = Path("/Users/figo/cv/datasets/balloon-seg/images/val")
EXP31 = {
    "box_ap50": 0.897105633900090,
    "box_ap": 0.735858527067411,
    "mask_ap50": 0.897105633900090,
    "mask_ap": 0.817438756315272,
    "all_gt_biou": 0.8843484123650478,
    "n_matched": 49,
    "n_gt": 50,
    "n_pred": 1300,
    "hd95": 0.697844101798708,
    "assd": 0.1101061660341452,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--data", type=Path, default=DEFAULT_YAML)
    p.add_argument("--device", default="mps", choices=["cpu", "mps"])
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--out-dir", type=Path, default=Path("/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins-yolohub-port"))
    p.add_argument("--score-protocol", action="store_true", default=True)
    p.add_argument("--no-score-protocol", action="store_false", dest="score_protocol")
    return p.parse_args()


def _to_uint8_masks(masks, h: int, w: int):
    if masks is None:
        return []
    if hasattr(masks, "cpu"):
        arr = masks.detach().cpu().numpy()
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
            # Official mask post-process can be 1px short after ceil(scale)*crop.
            aligned = np.zeros((h, w), dtype=np.uint8)
            hh, ww = min(h, m.shape[0]), min(w, m.shape[1])
            aligned[:hh, :ww] = m[:hh, :ww]
            if abs(m.shape[0] - h) > 4 or abs(m.shape[1] - w) > 4:
                import cv2
                aligned = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                aligned = (aligned > 0).astype(np.uint8)
            m = aligned
        out.append(m)
    return out


def run_infer(checkpoint: Path, device: str, imgsz: int):
    from ultralytics import RTMDetIns
    from ultralytics.models.rtmdet_ins.data import preprocess_image

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    dev = torch.device(device)
    wrapper = RTMDetIns("rtmdet-ins-m.yaml")
    wrapper.load_official(checkpoint, num_classes=1)
    model = wrapper.model.to(dev)
    model.eval()
    report = {"path": str(checkpoint), "api": "RTMDetIns.load_official"}
    paths = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) != 13:
        raise SystemExit(f"expected 13 val images, found {len(paths)}")

    pred_index = {}
    n_pred = 0
    for path in paths:
        bgr = __import__("cv2").imread(str(path), __import__("cv2").IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        padded, meta = preprocess_image(bgr, scale=(imgsz, imgsz), pad_size=(imgsz, imgsz))
        meta["img_path"] = str(path)
        tensor = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).float().unsqueeze(0).to(dev)
        t0 = time.time()
        with torch.no_grad():
            results = model.predict(tensor, [meta], rescale=True)
        dt = time.time() - t0
        inst = results[0]
        h, w = meta["ori_shape"]
        masks = _to_uint8_masks(getattr(inst, "masks", None), h, w)
        if hasattr(inst, "scores") and inst.scores is not None and len(inst.scores):
            scores = inst.scores.detach().cpu().numpy().astype(np.float32).reshape(-1)
        else:
            scores = np.zeros((len(masks),), dtype=np.float32)
        if len(scores) != len(masks):
            n = min(len(scores), len(masks))
            scores, masks = scores[:n], masks[:n]
        if hasattr(inst, "bboxes") and inst.bboxes is not None and len(inst.bboxes):
            boxes = inst.bboxes.detach().cpu().numpy().astype(np.float32)
            if boxes.ndim == 2 and boxes.shape[1] >= 4:
                boxes = boxes[:, :4]
            else:
                boxes = np.zeros((len(masks), 4), np.float32)
        else:
            boxes = np.zeros((len(masks), 4), np.float32)
        if len(boxes) != len(masks):
            boxes = np.zeros((len(masks), 4), np.float32)
        n_pred += len(masks)
        pred_index[path.stem] = {
            "pred_masks": np.stack(masks) if masks else np.zeros((0, h, w), dtype=np.uint8),
            "pred_conf": scores,
            "pred_boxes": boxes,
            "width": w,
            "height": h,
        }
        print(f"  {path.name}  n_pred={len(masks)}  sec={dt:.2f}", flush=True)
    print(f"INFER DONE  n_pred={n_pred}", flush=True)
    return {"pred_index": pred_index, "n_pred": n_pred, "load_report": report}


def maybe_score(pred_index, out_dir: Path, checkpoint: Path, device: str, n_pred: int):
    if not EVAL_DIR.is_dir():
        print("eval-protocol not found; writing preds only", flush=True)
        return {}
    score_dir = Path("/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins")
    sys.path.insert(0, str(EVAL_DIR))
    sys.path.insert(0, str(score_dir))
    from boundary_iou import boundary_iou
    from eval_experiment import save_preds, scale_report, crop_biou, compose_aligned
    from run_eval_protocol import MATCH_IOU, greedy_match, image_d, load_gt_masks, load_crops
    from score_coco_ap import score as score_ap

    # attach GT for BIoU
    for stem, rec in pred_index.items():
        w, h = rec["width"], rec["height"]
        gt_masks, _, _ = load_gt_masks(stem, w, h)
        rec["gt_masks"] = np.stack(gt_masks) if gt_masks else np.zeros((0, h, w), dtype=np.uint8)
        rec["d"] = int(image_d(h, w))
    all_gt_biou = []
    n_gt = n_matched = 0
    for stem, rec in pred_index.items():
        gt_masks = list(rec["gt_masks"])
        masks = list(rec["pred_masks"])
        matches, _, _ = greedy_match(gt_masks, masks, MATCH_IOU)
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
        d = rec["d"]
        for gi, pi, _ in matches:
            biou_for_gt[gi] = boundary_iou(gt_masks[gi], masks[pi], d=d)
        all_gt_biou.extend(biou_for_gt)
    mean_biou = float(np.mean(all_gt_biou)) if all_gt_biou else 0.0

    save_preds(pred_index, out_dir / "preds")
    ap = score_ap("rtmdet-ins-yolohub", "RTMDet-Ins yolohub port", out_dir / "preds")

    # scale / close-ups if helpers exist
    closeups = []
    scale_payload = None
    try:
        crops = load_crops()["crops"]
        scale_payload = scale_report(
            "rtmdet-ins-yolohub",
            "RTMDet-Ins yolohub port",
            pred_index,
            crops,
            out_dir / "scale-metrics.json",
            out_dir / "scale-metrics.md",
            {},
        )
        for crop in crops:
            closeups.append({"crop": crop["id"], "biou": crop_biou(pred_index, crop)})
    except Exception as exc:
        print("scale/close-up optional failed:", exc, flush=True)

    metrics = {
        "method": "rtmdet-ins-yolohub-port",
        "title": "RTMDet-Ins CSPNeXt-M (yolohub port)",
        "checkpoint": str(checkpoint),
        "device": device,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "n_matched": n_matched,
        "all_gt_biou": mean_biou,
        "ap": ap,
        "closeups": closeups,
        "experiment_31": EXP31,
        "delta_vs_exp31": {},
    }
    # parse AP numbers if present
    def _get(d, *keys, default=None):
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    # score_coco_ap row shape may vary; keep raw + best-effort deltas
    try:
        box50 = ap.get("box", ap).get("ap50", ap.get("metrics", {}).get("box_ap50"))
    except Exception:
        box50 = None
    metrics["ap_raw"] = ap
    out_json = out_dir / "metrics-ap.json"
    out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print("WROTE", out_json, flush=True)
    print(
        f"EVAL  matched={n_matched}/{n_gt}  all-GT BIoU={mean_biou:.6f}  n_pred={n_pred}",
        flush=True,
    )
    print(
        f"EXP31 matched={EXP31['n_matched']}/{EXP31['n_gt']}  all-GT BIoU={EXP31['all_gt_biou']:.6f}  n_pred={EXP31['n_pred']}",
        flush=True,
    )
    return metrics


def main():
    args = parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"EVAL ported RTMDet-Ins  ckpt={args.checkpoint}  device={args.device}", flush=True)
    infer = run_infer(args.checkpoint, args.device, args.imgsz)
    metrics = {}
    if args.score_protocol:
        metrics = maybe_score(infer["pred_index"], args.out_dir, args.checkpoint, args.device, infer["n_pred"])
    else:
        # still dump raw preds as npz
        pred_dir = args.out_dir / "preds"
        pred_dir.mkdir(parents=True, exist_ok=True)
        for stem, rec in infer["pred_index"].items():
            np.savez_compressed(pred_dir / f"{stem}.npz", **{k: v for k, v in rec.items() if k != "gt_masks"})
    print("DONE", flush=True)
    return metrics


if __name__ == "__main__":
    main()
