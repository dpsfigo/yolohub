#!/usr/bin/env python3
"""Same-script 101-point COCO AP for experiment 29 vs 17 / 24 / 26 / 27 / 28 baselines.

AP copies the experiment 19/20/24/26/27 evaluator. Official imgsz1024, experiment-24
refine, experiment-26 teacher / yolo-box-maskrcnn, experiment-27 refine256, and
experiment-28 refine-pidnet preds are scored with the same functions and must
stay bit-identical to the recorded numbers. This script only reads those
folders; it does not write into them or into experiment-8 files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
ROOT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-pidnet-guidemask")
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
                "Cannot use trainer.final_eval on a frozen-YOLO + second-stage PIDNet pipeline.",
                "AP is 101-point COCO interpolation on original-resolution boxes/masks, 10 IoU thresholds 0.5:0.95.",
                "Assignment copies Ultralytics match_predictions (non-scipy, preds sorted by descending confidence).",
                "Do not mix these AP numbers with historical trainer.final_eval or results.csv.",
            ],
        },
        "box": box,
        "mask": mask,
        "n_images": len(images),
        "pred_dir": str(pred_dir),
    }
    print(
        f"{name:22s} Box {box['mAP50']:.3f}/{box['mAP50-95']:.3f}  "
        f"Mask {mask['mAP50']:.3f}/{mask['mAP50-95']:.3f}  "
        f"n_gt={box['n_gt']} n_pred={box['n_pred']}",
        flush=True,
    )
    return rec


def _check(name, rec, expect):
    ok = True
    for key, val in expect.items():
        part, field = key.split(".")
        got = rec[part][field]
        if abs(got - val) > 1e-9:
            print(f"WARNING: {name} {key}={got} vs expected {val}", flush=True)
            ok = False
    if ok:
        print(f"SANITY ok: {name} matches the recorded same-script number", flush=True)


def main():
    base = score("imgsz1024", "官方 proto 1024", EVAL_DIR / "preds" / "imgsz1024")
    _check(
        "imgsz1024",
        base,
        {"box.mAP50": 0.8904487477944206, "mask.mAP50": 0.8934255028270577, "mask.mAP50-95": 0.6947609358988991},
    )
    refine = score("refine", "YOLO + 边界 ROI U-Net 128", EVAL_DIR / "preds" / "refine")
    _check(
        "refine",
        refine,
        {"box.mAP50": 0.8904487477944206, "mask.mAP50": 0.8968724647603897, "mask.mAP50-95": 0.7479965633378105},
    )
    teacher = score("maskrcnn-teacher", "Mask R-CNN 教师单独", EVAL_DIR / "preds" / "maskrcnn-teacher")
    _check(
        "maskrcnn-teacher",
        teacher,
        {"mask.mAP50": 0.95581215152035, "mask.mAP50-95": 0.8586505112313138},
    )
    combo = score("yolo-box-maskrcnn", "YOLO 框 + 教师 mask 头", EVAL_DIR / "preds" / "yolo-box-maskrcnn")
    _check(
        "yolo-box-maskrcnn",
        combo,
        {"box.mAP50": 0.8904487477944206, "mask.mAP50": 0.8904487477944206, "mask.mAP50-95": 0.8134619504811743},
    )

    refine256 = score("refine256", "YOLO 框外扩 + U-Net 256", EVAL_DIR / "preds" / "refine256")
    _check(
        "refine256",
        refine256,
        {"box.mAP50": 0.8904487477944206, "mask.mAP50": 0.8934255028270577, "mask.mAP50-95": 0.7607835298823808},
    )

    pidnet = score("refine-pidnet", "YOLO 框外扩 + PIDNet-S RGB", EVAL_DIR / "preds" / "refine-pidnet")
    _check(
        "refine-pidnet",
        pidnet,
        {"box.mAP50": 0.8904487477944206, "mask.mAP50": 0.8851231691304243, "mask.mAP50-95": 0.7903984304279398},
    )

    this = score("refine-pidnet-guidemask", "YOLO 框外扩 + PIDNet-S 引导 mask", ROOT / "preds")
    if abs(this["box"]["mAP50"] - base["box"]["mAP50"]) > 1e-12 or abs(this["box"]["mAP50-95"] - base["box"]["mAP50-95"]) > 1e-12:
        print(
            "WARNING: refine-pidnet-guidemask Box AP differs from imgsz1024; boxes or conf may have changed: "
            f"{this['box']} vs {base['box']}",
            flush=True,
        )
    else:
        print("SANITY ok: refine-pidnet-guidemask Box AP identical to official proto 1024", flush=True)

    out = {
        "imgsz1024": base,
        "refine": refine,
        "maskrcnn-teacher": teacher,
        "yolo-box-maskrcnn": combo,
        "refine256": refine256,
        "refine-pidnet": pidnet,
        "refine-pidnet-guidemask": this,
    }
    (ROOT / "metrics-ap.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", ROOT / "metrics-ap.json", flush=True)


if __name__ == "__main__":
    main()
