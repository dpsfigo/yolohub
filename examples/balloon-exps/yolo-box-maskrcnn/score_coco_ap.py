#!/usr/bin/env python3
"""Same-script 101-point COCO AP for experiment 26 vs official 1024 proto and refine.

AP copies the experiment 19/20/24 evaluator: 101-point COCO interpolation,
10 IoU thresholds 0.5:0.95, Ultralytics non-scipy assignment, original-resolution
boxes/masks. Official imgsz1024 and experiment-24 refine preds are scored with
the same functions so the numbers are comparable to each other, not to
historical trainer.final_eval.

Does not write into experiment-8 official files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
ROOT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/yolo-box-maskrcnn")
sys.path.insert(0, str(EVAL_DIR))
from run_eval_protocol import load_gt_masks  # noqa: E402

IOU_THRS = np.linspace(0.5, 0.95, 10)


def pairwise_box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.clip(aa[:, None] + bb[None, :] - inter, 1e-9, None)


def pairwise_mask_iou(pred_masks, gt_masks) -> np.ndarray:
    n, m = len(pred_masks), len(gt_masks)
    iou = np.zeros((m, n), dtype=np.float64)
    if n == 0 or m == 0:
        return iou
    g = np.stack([(x > 0).reshape(-1) for x in gt_masks], 0)
    p = np.stack([(x > 0).reshape(-1) for x in pred_masks], 0)
    inter = g.astype(np.uint32) @ p.T.astype(np.uint32)
    ga = g.sum(1, dtype=np.uint32)
    pa = p.sum(1, dtype=np.uint32)
    union = ga[:, None] + pa[None, :] - inter
    np.divide(inter, union, out=iou, where=union > 0)
    return iou


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


def match_correct(iou_mxn: np.ndarray, pred_sorted: bool = True) -> np.ndarray:
    n = iou_mxn.shape[1]
    t = len(IOU_THRS)
    correct = np.zeros((n, t), dtype=bool)
    if iou_mxn.size == 0:
        return correct
    matched = np.zeros((iou_mxn.shape[0], t), dtype=bool)
    for j in np.flatnonzero((iou_mxn >= IOU_THRS.min()).any(0)):
        available = np.where(matched, 0.0, iou_mxn[:, j, None])
        k = available.argmax(0)
        correct[j] = available[k, range(t)] >= IOU_THRS
        matched[k, range(t)] |= correct[j]
    return correct


def coco_map(images, use_mask: bool) -> dict:
    tps, confs, n_gt = [], [], 0
    for im in images:
        gt_masks = im["gt_masks"]
        gt_boxes = im["gt_boxes"]
        items = im["items"]
        n_gt += len(gt_masks)
        if not items:
            continue
        order = np.argsort([-it["conf"] for it in items])
        items = [items[i] for i in order]
        confs.extend(it["conf"] for it in items)
        if use_mask:
            iou = pairwise_mask_iou([it["mask"] for it in items], gt_masks)
        else:
            pred_boxes = np.array([it["box"] for it in items], dtype=np.float64)
            gt_b = np.array(gt_boxes, dtype=np.float64) if gt_boxes else np.zeros((0, 4))
            iou = pairwise_box_iou(gt_b, pred_boxes) if len(gt_b) else np.zeros((0, len(items)))
        tps.append(match_correct(iou))
    if not tps:
        tp = np.zeros((0, 10), dtype=bool)
        confs_arr = np.zeros((0,), dtype=np.float64)
    else:
        tp = np.concatenate(tps, 0)
        confs_arr = np.asarray(confs, dtype=np.float64)
    if n_gt == 0 or tp.shape[0] == 0:
        return {"mAP50": 0.0, "mAP50-95": 0.0, "P_at_maxF1": 0.0, "R_at_maxF1": 0.0, "n_gt": n_gt, "n_pred": int(tp.shape[0])}
    order = np.argsort(-confs_arr)
    tp = tp[order]
    fpc = (1 - tp.astype(np.int32)).cumsum(0)
    tpc = tp.astype(np.int32).cumsum(0)
    aps = []
    for j in range(10):
        recall = tpc[:, j] / n_gt
        precision = tpc[:, j] / np.clip(tpc[:, j] + fpc[:, j], 1, None)
        aps.append(compute_ap(recall, precision))
    x = np.linspace(0, 1, 1000)
    recall50 = tpc[:, 0] / n_gt
    precision50 = tpc[:, 0] / np.clip(tpc[:, 0] + fpc[:, 0], 1, None)
    conf_sorted = confs_arr[order]
    r_curve = np.interp(-x, -conf_sorted, recall50, left=0)
    p_curve = np.interp(-x, -conf_sorted, precision50, left=1)
    f1 = 2 * p_curve * r_curve / np.clip(p_curve + r_curve, 1e-16, None)
    k = int(np.argmax(f1))
    return {
        "mAP50": float(aps[0]),
        "mAP50-95": float(np.mean(aps)),
        "P_at_maxF1": float(p_curve[k]),
        "R_at_maxF1": float(r_curve[k]),
        "n_gt": n_gt,
        "n_pred": int(tp.shape[0]),
        "ap_per_iou": [float(a) for a in aps],
    }


def load_images(pred_dir: Path):
    images = []
    for p in sorted(pred_dir.glob("*.npz")):
        data = np.load(p)
        pred_masks = data["pred_masks"]
        pred_conf = data["pred_conf"]
        pred_boxes = data["pred_boxes"]
        gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
        if "height" in data.files and "width" in data.files:
            h, w = int(data["height"]), int(data["width"])
        elif gt_masks:
            h, w = gt_masks[0].shape[:2]
        else:
            raise SystemExit(f"no size in {p}")
        _, _, gt_boxes = load_gt_masks(p.stem, w, h)
        items = []
        n = int(pred_masks.shape[0]) if pred_masks.ndim == 3 else 0
        for i in range(n):
            items.append(
                {
                    "conf": float(pred_conf[i]) if len(pred_conf) else 0.0,
                    "box": pred_boxes[i].astype(np.float64).tolist() if len(pred_boxes) else [0, 0, 0, 0],
                    "mask": pred_masks[i],
                }
            )
        images.append({"stem": p.stem, "gt_masks": gt_masks, "gt_boxes": gt_boxes, "items": items})
    return images


def score(name: str, title: str, pred_dir: Path) -> dict:
    images = load_images(pred_dir)
    box = coco_map(images, use_mask=False)
    mask = coco_map(images, use_mask=True)
    rec = {
        "method": name,
        "title": title,
        "eval": {
            "kind": "self_written_coco_ap",
            "notes": [
                "Cannot use trainer.final_eval on a Mask R-CNN teacher or a frozen-YOLO + teacher mask-head pipeline.",
                "AP is 101-point COCO interpolation on original-resolution boxes/masks, 10 IoU thresholds 0.5:0.95.",
                "Assignment copies Ultralytics match_predictions (non-scipy, preds sorted by descending confidence).",
                "GT boxes are tight boxes of the label polygons (same as eval-protocol load_gt_masks).",
                "Official proto 1024 baseline uses existing eval-protocol/preds/imgsz1024 (predict conf=0.001, iou=0.7, retina_masks=True).",
                "Refine baseline uses existing boundary-refine / eval-protocol/preds/refine (same first-stage boxes).",
                "YOLO-box + teacher-mask uses the same first-stage boxes/conf and teacher mask-head masks.",
                "Teacher-alone uses the teacher's own boxes, scores, and masks, score_thresh=0.001, default NMS 0.5.",
                "Do not mix these AP numbers with historical trainer.final_eval or results.csv.",
            ],
        },
        "box": box,
        "mask": mask,
        "n_images": len(images),
    }
    print(
        f"{name:22s} Box {box['mAP50']:.3f}/{box['mAP50-95']:.3f}  "
        f"Mask {mask['mAP50']:.3f}/{mask['mAP50-95']:.3f}  "
        f"n_gt={box['n_gt']} n_pred={box['n_pred']}",
        flush=True,
    )
    return rec


def main():
    base = score("imgsz1024", "官方 proto 1024", EVAL_DIR / "preds" / "imgsz1024")
    expect_box = 0.8904487477944206
    expect_mask = 0.8934255028270577
    if abs(base["box"]["mAP50"] - expect_box) > 1e-9 or abs(base["mask"]["mAP50"] - expect_mask) > 1e-9:
        print(
            "WARNING: imgsz1024 AP did not reproduce hybrid/iso-contour/refine baseline: "
            f"box {base['box']['mAP50']} vs {expect_box}, mask {base['mask']['mAP50']} vs {expect_mask}",
            flush=True,
        )
    else:
        print("SANITY ok: imgsz1024 AP matches experiment 19/20/24 same-script baseline", flush=True)

    refine = score("refine", "YOLO + 边界 ROI U-Net", EVAL_DIR / "preds" / "refine")
    expect_refine_mask = 0.8968724647603897
    if abs(refine["mask"]["mAP50"] - expect_refine_mask) > 1e-9:
        print(
            "WARNING: refine Mask mAP50 did not reproduce experiment 24: "
            f"{refine['mask']['mAP50']} vs {expect_refine_mask}",
            flush=True,
        )
    else:
        print("SANITY ok: refine AP matches experiment 24 same-script number", flush=True)

    teacher = score("maskrcnn-teacher", "Mask R-CNN 教师单独", ROOT / "preds" / "maskrcnn-teacher")
    combo = score("yolo-box-maskrcnn", "YOLO 框 + 教师 mask 头", ROOT / "preds" / "yolo-box-maskrcnn")

    # Box AP of the combo arm must match the official 1024 baseline if boxes/conf were unchanged.
    if abs(combo["box"]["mAP50"] - base["box"]["mAP50"]) > 1e-12 or abs(combo["box"]["mAP50-95"] - base["box"]["mAP50-95"]) > 1e-12:
        print(
            "WARNING: yolo-box-maskrcnn Box AP differs from imgsz1024; boxes or conf may have changed: "
            f"{combo['box']} vs {base['box']}",
            flush=True,
        )
    else:
        print("SANITY ok: yolo-box-maskrcnn Box AP identical to official proto 1024", flush=True)

    out = {
        "imgsz1024": base,
        "refine": refine,
        "maskrcnn-teacher": teacher,
        "yolo-box-maskrcnn": combo,
    }
    (ROOT / "metrics-ap.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", ROOT / "metrics-ap.json", flush=True)


if __name__ == "__main__":
    main()
