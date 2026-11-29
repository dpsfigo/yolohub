#!/usr/bin/env python3
"""Experiment 19: inference-only reverse hybrid routing.

Large, isolated objects keep the official proto box+mask wholesale.
Small or crowded instances take the RoI 14/28 box+mask wholesale.
No blending of proto contours with RoI edges. No new training.

Variants
  A: official proto 640 (balloon-proto-seg) + RoI joint 14/28
  B: official proto 1024 (experiment 17) + RoI joint 14/28

Preds are reused from eval-protocol (predict conf=0.001, iou=0.7,
retina_masks=True, each model at its own imgsz). This script does not
edit any yolohub worktree and does not touch experiment-8 aligned/ or
metrics/summary.json.

Usage:
  /opt/miniconda3/envs/yolo/bin/python /Users/figo/cv/yolo26-roi-balloon-exps/hybrid/run_hybrid.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HYBRID_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/hybrid")
EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
sys.path.insert(0, str(EVAL_DIR))

from boundary_iou import boundary_iou, mask_to_boundary  # noqa: E402
from run_eval_protocol import (  # noqa: E402
    IMG_DIR,
    LARGE_AREA,
    LBL_DIR,
    MATCH_IOU,
    VIS_CONF,
    _font,
    draw_overlay,
    greedy_match,
    image_d,
    load_crops,
    load_gt_masks,
)
from run_scale_metrics import hd95_assd, mean_or_none  # noqa: E402
from scale_bins import BIN_NAMES, LARGE_MIN, size_bin  # noqa: E402

# Routing thresholds (original-image pixels on predicted boxes).
LARGE_BOX = 96 * 96  # 9216, COCO large by box area
ALIGN_IOU = 0.5
ALIGN_IOU_SOFT = 0.3
SAME_OBJECT_IOU = 0.5
SAME_OBJECT_CONTAIN = 0.5
CROWD_IOU = 0.1
CROWD_CENTER_SLACK = 1.05  # dist < slack * mean short side
CROWD_CONF = 0.25  # only conf>=this can be a crowding neighbor
PRED_CONF_KEEP = 0.001  # keep low-conf leftovers for the PR curve
IOU_THRS = np.linspace(0.5, 0.95, 10)

SOURCES = {
    "proto": {
        "title": "官方 proto 640",
        "preds": EVAL_DIR / "preds" / "proto",
        "weights": "/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt",
        "imgsz": 640,
    },
    "imgsz1024": {
        "title": "官方 proto 1024",
        "preds": EVAL_DIR / "preds" / "imgsz1024",
        "weights": "/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt",
        "imgsz": 1024,
    },
    "roi14": {
        "title": "RoI joint 14/28",
        "preds": EVAL_DIR / "preds" / "roi14",
        "weights": "/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt",
        "imgsz": 640,
    },
}

VARIANTS = {
    "hybridA": {"title": "反向混合 A（proto 640 + RoI 14/28）", "proto": "proto", "roi": "roi14"},
    "hybridB": {"title": "反向混合 B（proto 1024 + RoI 14/28）", "proto": "imgsz1024", "roi": "roi14"},
}


def box_area(b) -> float:
    return float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


def box_short(b) -> float:
    return float(min(max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1])))


def box_center(b) -> tuple[float, float]:
    return (float(b[0] + b[2]) / 2.0, float(b[1] + b[3]) / 2.0)


def box_iou(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = box_area(a) + box_area(b) - inter
    return float(inter / ua) if ua > 0 else 0.0


def intersection_area(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))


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


def pairwise_mask_iou(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray]) -> np.ndarray:
    n, m = len(pred_masks), len(gt_masks)
    iou = np.zeros((m, n), dtype=np.float64)
    if n == 0 or m == 0:
        return iou
    # GT rows, pred columns, matching ultralytics match_predictions.
    g = np.stack([(x > 0).reshape(-1) for x in gt_masks], 0)
    p = np.stack([(x > 0).reshape(-1) for x in pred_masks], 0)
    inter = g.astype(np.uint32) @ p.T.astype(np.uint32)
    ga = g.sum(1, dtype=np.uint32)
    pa = p.sum(1, dtype=np.uint32)
    union = ga[:, None] + pa[None, :] - inter
    np.divide(inter, union, out=iou, where=union > 0)
    return iou


def greedy_box_match(boxes_a, boxes_b, thresh: float) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return [], list(range(len(boxes_a))), list(range(len(boxes_b)))
    iou = pairwise_box_iou(np.asarray(boxes_a, dtype=np.float64), np.asarray(boxes_b, dtype=np.float64))
    pairs = []
    for i in range(iou.shape[0]):
        for j in range(iou.shape[1]):
            if iou[i, j] >= thresh:
                pairs.append((float(iou[i, j]), i, j))
    pairs.sort(reverse=True)
    used_a, used_b, matches = set(), set(), []
    for v, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append((i, j, v))
    return (
        matches,
        [i for i in range(len(boxes_a)) if i not in used_a],
        [j for j in range(len(boxes_b)) if j not in used_b],
    )


def is_same_object(a, b) -> bool:
    """Treat as the same detection only when box IoU is high enough.

    Containment is *not* used: a smaller balloon sitting in front of, or at
    the edge of, a larger one often has most of its box inside a loose large
    box (containment 0.5–0.95) while IoU stays 0.05–0.3. Merging those was
    deleting true instances and causing misses.
    """
    return box_iou(a, b) >= SAME_OBJECT_IOU


def connect_same_objects(items: list[dict]) -> list[list[int]]:
    n = len(items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            if is_same_object(items[i]["box"], items[j]["box"]):
                union(i, j)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def crowded_pairs(items: list[dict]) -> tuple[set[int], list[dict]]:
    """Mark crowding after same-object merge, then take connected components."""
    n = len(items)
    links = []
    adj = defaultdict(set)
    for i in range(n):
        for j in range(i + 1, n):
            if is_same_object(items[i]["box"], items[j]["box"]):
                continue
            a, b = items[i]["box"], items[j]["box"]
            iou = box_iou(a, b)
            dist = float(np.hypot(*(np.array(box_center(a)) - np.array(box_center(b)))))
            mean_short = 0.5 * (box_short(a) + box_short(b))
            by_iou = iou >= CROWD_IOU
            by_center = dist < (CROWD_CENTER_SLACK * mean_short)
            if by_iou or by_center:
                links.append(
                    {
                        "i": i,
                        "j": j,
                        "iou": iou,
                        "dist": dist,
                        "mean_short": mean_short,
                        "by_iou": by_iou,
                        "by_center": by_center,
                    }
                )
                adj[i].add(j)
                adj[j].add(i)
    crowded = set()
    seen = set()
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        comp = []
        seen.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(comp) >= 2:
            crowded.update(comp)
    return crowded, links


def load_pred_list(method: str) -> dict[str, dict]:
    src = SOURCES[method]["preds"]
    out = {}
    for path in sorted(src.glob("*.npz")):
        data = np.load(path, allow_pickle=False)
        masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
        conf = list(map(float, data["pred_conf"])) if data["pred_conf"].shape[0] else []
        boxes = [list(map(float, b)) for b in data["pred_boxes"]] if data["pred_boxes"].shape[0] else []
        items = []
        for i in range(len(conf)):
            items.append(
                {
                    "source": method,
                    "box": boxes[i],
                    "conf": conf[i],
                    "mask": masks[i].astype(np.uint8, copy=False),
                }
            )
        out[path.stem] = {
            "items": items,
            "gt_masks": list(data["gt_masks"]) if data["gt_masks"].shape[0] else [],
            "d": int(data["d"]),
        }
    return out


def pick_from_group(group_idx: list[int], items: list[dict]) -> dict:
    """Prefer proto when merging same-object leftovers; else highest conf."""
    proto = [items[i] for i in group_idx if items[i]["source"] != "roi14"]
    pool = proto or [items[i] for i in group_idx]
    return max(pool, key=lambda x: x["conf"])


def route_reason(area: float, is_crowd: bool) -> str:
    large = area > LARGE_BOX
    if (not large) and is_crowd:
        return "small_and_crowded"
    if not large:
        return "small_or_medium"
    if is_crowd:
        return "large_crowded"
    return "large_isolated"


def fuse_image(proto_items: list[dict], roi_items: list[dict], stem: str, variant: str) -> dict:
    # High-conf anchors used for scale / crowding; low-conf kept for mAP only.
    proto_hi = [p for p in proto_items if p["conf"] >= CROWD_CONF]
    roi_hi = [p for p in roi_items if p["conf"] >= CROWD_CONF]
    proto_lo = [p for p in proto_items if PRED_CONF_KEEP <= p["conf"] < CROWD_CONF]
    roi_lo = [p for p in roi_items if PRED_CONF_KEEP <= p["conf"] < CROWD_CONF]

    matches, proto_only, roi_only = greedy_box_match(
        [p["box"] for p in proto_hi], [p["box"] for p in roi_hi], ALIGN_IOU
    )
    # Second-pass soft match on leftovers so a slightly shifted box is not counted twice.
    if proto_only and roi_only:
        soft, po2, ro2 = greedy_box_match(
            [proto_hi[i]["box"] for i in proto_only],
            [roi_hi[j]["box"] for j in roi_only],
            ALIGN_IOU_SOFT,
        )
        for a, b, iou in soft:
            matches.append((proto_only[a], roi_only[b], iou))
        proto_only, roi_only = [proto_only[i] for i in po2], [roi_only[j] for j in ro2]

    anchors: list[dict] = []
    for pi, ri, iou in matches:
        p, r = proto_hi[pi], roi_hi[ri]
        anchors.append(
            {
                "kind": "matched",
                "box": p["box"],  # scale/crowd uses the proto box when both exist
                "proto": p,
                "roi": r,
                "align_iou": iou,
            }
        )
    for pi in proto_only:
        p = proto_hi[pi]
        anchors.append({"kind": "proto_only", "box": p["box"], "proto": p, "roi": None, "align_iou": None})
    for ri in roi_only:
        r = roi_hi[ri]
        anchors.append({"kind": "roi_only", "box": r["box"], "proto": None, "roi": r, "align_iou": None})

    # Merge duplicate / contained boxes (e.g. slivers of the same balloon) before crowding.
    groups = connect_same_objects(anchors)
    merged = []
    merge_log = []
    for g in groups:
        if len(g) == 1:
            merged.append(anchors[g[0]])
            continue
        # Prefer a matched proto box as the representative.
        preferred = None
        for i in g:
            if anchors[i]["kind"] == "matched":
                preferred = anchors[i] if preferred is None else preferred
        if preferred is None:
            preferred = max((anchors[i] for i in g), key=lambda x: (x["proto"] or x["roi"])["conf"])
        merge_log.append({"group": g, "kinds": [anchors[i]["kind"] for i in g]})
        merged.append(preferred)

    crowded, links = crowded_pairs(merged)
    fused = []
    decisions = []
    for idx, inst in enumerate(merged):
        area = box_area(inst["box"])
        is_crowd = idx in crowded
        reason = route_reason(area, is_crowd)
        want_roi = reason != "large_isolated"
        fallback = None
        if want_roi:
            chosen_src = "roi"
            chosen = inst["roi"]
            if chosen is None:
                chosen = inst["proto"]
                chosen_src = "proto"
                fallback = "roi_missing_keep_proto"
        else:
            chosen_src = "proto"
            chosen = inst["proto"]
            if chosen is None:
                chosen = inst["roi"]
                chosen_src = "roi"
                fallback = "proto_missing_keep_roi"
        rec = dict(chosen)
        rec["route"] = chosen_src
        rec["reason"] = reason
        rec["fallback"] = fallback
        rec["anchor_kind"] = inst["kind"]
        rec["area"] = area
        rec["crowded"] = is_crowd
        rec["align_iou"] = inst["align_iou"]
        rec["tier"] = "high"
        fused.append(rec)
        decisions.append(
            {
                "stem": stem,
                "variant": variant,
                "tier": "high",
                "kind": inst["kind"],
                "route": chosen_src,
                "reason": reason,
                "fallback": fallback,
                "area": area,
                "large_box": area > LARGE_BOX,
                "crowded": is_crowd,
                "conf": rec["conf"],
                "box": [round(x, 2) for x in rec["box"]],
                "align_iou": inst["align_iou"],
            }
        )

    def overlaps_fused(box) -> bool:
        for f in fused:
            if box_iou(box, f["box"]) >= ALIGN_IOU or is_same_object(box, f["box"]):
                return True
        return False

    lo_proto = [p for p in proto_lo if not overlaps_fused(p["box"])]
    lo_roi = [p for p in roi_lo if not overlaps_fused(p["box"])]
    lo_matches, lo_po, lo_ro = greedy_box_match([p["box"] for p in lo_proto], [p["box"] for p in lo_roi], ALIGN_IOU)
    if lo_po and lo_ro:
        soft, po2, ro2 = greedy_box_match(
            [lo_proto[i]["box"] for i in lo_po],
            [lo_roi[j]["box"] for j in lo_ro],
            ALIGN_IOU_SOFT,
        )
        for a, b, iou in soft:
            lo_matches.append((lo_po[a], lo_ro[b], iou))
        lo_po, lo_ro = [lo_po[i] for i in po2], [lo_ro[j] for j in ro2]

    lo_inst = []
    for pi, ri, iou in lo_matches:
        p, r = lo_proto[pi], lo_roi[ri]
        lo_inst.append({"kind": "matched", "box": p["box"], "proto": p, "roi": r, "align_iou": iou})
    for pi in lo_po:
        p = lo_proto[pi]
        lo_inst.append({"kind": "proto_only", "box": p["box"], "proto": p, "roi": None, "align_iou": None})
    for ri in lo_ro:
        r = lo_roi[ri]
        lo_inst.append({"kind": "roi_only", "box": r["box"], "proto": None, "roi": r, "align_iou": None})

    # Crowding for leftovers is against high-conf merged anchors (plus other leftovers of similar conf).
    # A leftover is crowded if it crowds any high-conf fused instance or another leftover.
    high_for_crowd = [{"box": f["box"], "source": f["source"]} for f in fused]
    for inst in lo_inst:
        area = box_area(inst["box"])
        crowd_probe = high_for_crowd + [{"box": inst["box"]}]
        # Use the same pairwise rule vs each high-conf box (no transitivity needed here).
        is_crowd = False
        for f in fused:
            if is_same_object(inst["box"], f["box"]):
                is_crowd = True
                break
            a, b = inst["box"], f["box"]
            iou = box_iou(a, b)
            dist = float(np.hypot(*(np.array(box_center(a)) - np.array(box_center(b)))))
            mean_short = 0.5 * (box_short(a) + box_short(b))
            if iou >= CROWD_IOU or dist < CROWD_CENTER_SLACK * mean_short:
                is_crowd = True
                break
        reason = route_reason(area, is_crowd)
        want_roi = reason != "large_isolated"
        fallback = None
        if want_roi:
            chosen_src = "roi"
            chosen = inst["roi"]
            if chosen is None:
                chosen = inst["proto"]
                chosen_src = "proto"
                fallback = "roi_missing_keep_proto"
        else:
            chosen_src = "proto"
            chosen = inst["proto"]
            if chosen is None:
                chosen = inst["roi"]
                chosen_src = "roi"
                fallback = "proto_missing_keep_roi"
        rec = dict(chosen)
        rec["route"] = chosen_src
        rec["reason"] = reason
        rec["fallback"] = fallback
        rec["anchor_kind"] = inst["kind"]
        rec["area"] = area
        rec["crowded"] = is_crowd
        rec["align_iou"] = inst["align_iou"]
        rec["tier"] = "low"
        fused.append(rec)
        decisions.append(
            {
                "stem": stem,
                "variant": variant,
                "tier": "low",
                "kind": inst["kind"],
                "route": chosen_src,
                "reason": reason,
                "fallback": fallback,
                "area": area,
                "large_box": area > LARGE_BOX,
                "crowded": is_crowd,
                "conf": rec["conf"],
                "box": [round(x, 2) for x in rec["box"]],
                "align_iou": inst["align_iou"],
            }
        )

    # Final one-to-one NMS at 0.5 in case a leftover still aliases a kept box.
    fused_sorted = sorted(fused, key=lambda x: (-(x["tier"] == "high"), -x["conf"]))
    kept = []
    for item in fused_sorted:
        if any(box_iou(item["box"], k["box"]) >= ALIGN_IOU or is_same_object(item["box"], k["box"]) for k in kept):
            continue
        kept.append(item)

    return {
        "items": kept,
        "decisions": decisions,
        "n_anchors": len(merged),
        "n_merged_away": len(anchors) - len(merged),
        "n_crowd_links": len(links),
        "links": links,
        "merge_log": merge_log,
    }


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


def match_correct(iou_mxn: np.ndarray, pred_sorted: bool = True) -> np.ndarray:
    """Ultralytics default (non-scipy) assignment. Columns must be pred in descending conf."""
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


def coco_map(images: list[dict], use_mask: bool) -> dict:
    tps = []
    confs = []
    n_gt = 0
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
        return {
            "mAP50": 0.0,
            "mAP50-95": 0.0,
            "P_at_maxF1": 0.0,
            "R_at_maxF1": 0.0,
            "n_gt": n_gt,
            "n_pred": int(tp.shape[0]),
        }
    order = np.argsort(-confs_arr)
    tp = tp[order]
    fpc = (1 - tp.astype(np.int32)).cumsum(0)
    tpc = tp.astype(np.int32).cumsum(0)
    aps = []
    for j in range(10):
        recall = tpc[:, j] / n_gt
        precision = tpc[:, j] / np.clip(tpc[:, j] + fpc[:, j], 1, None)
        aps.append(compute_ap(recall, precision))
    # P/R at max F1 on IoU=0.5, 1000-point confidence axis (YOLO-style).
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


def boundary_summary(images: list[dict]) -> dict:
    all_gt_biou, all_gt_miou = [], []
    matched_biou, matched_miou = [], []
    large_biou = []
    n_gt = n_matched = n_large = n_large_matched = 0
    per_image = []
    per_inst = []
    for im in images:
        gt_masks = im["gt_masks"]
        items = im["items"]
        pred_masks = [it["mask"] for it in items]
        pred_conf = [it["conf"] for it in items]
        d = im["d"]
        matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
        match_map = {gi: (pi, iou) for gi, pi, iou in matches}
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
        miou_for_gt = [0.0] * len(gt_masks)
        inst_rows = []
        for gi, g in enumerate(gt_masks):
            area = int((g > 0).sum())
            rec = {
                "image": im["stem"],
                "gt_index": gi,
                "gt_area": area,
                "bin": size_bin(area),
                "matched": gi in match_map,
                "mask_iou": None,
                "boundary_iou": 0.0,
                "hd95_px": None,
                "assd_px": None,
                "pred_route": None,
                "pred_reason": None,
                "pred_conf": None,
            }
            if gi in match_map:
                pi, miou = match_map[gi]
                rec["mask_iou"] = float(miou)
                rec["boundary_iou"] = float(boundary_iou(g, pred_masks[pi], d=d))
                hd, assd = hd95_assd(g, pred_masks[pi], d=d)
                rec["hd95_px"] = hd
                rec["assd_px"] = assd
                rec["pred_route"] = items[pi].get("route")
                rec["pred_reason"] = items[pi].get("reason")
                rec["pred_conf"] = float(pred_conf[pi])
                biou_for_gt[gi] = rec["boundary_iou"]
                miou_for_gt[gi] = rec["mask_iou"]
                matched_biou.append(rec["boundary_iou"])
                matched_miou.append(rec["mask_iou"])
            all_gt_biou.append(biou_for_gt[gi])
            all_gt_miou.append(miou_for_gt[gi])
            if area > LARGE_AREA:
                n_large += 1
                large_biou.append(biou_for_gt[gi])
                if gi in match_map:
                    n_large_matched += 1
            per_inst.append(rec)
            inst_rows.append(rec)
        per_image.append(
            {
                "image": im["stem"],
                "n_gt": len(gt_masks),
                "n_matched": len(matches),
                "mean_boundary_iou_all_gt": float(np.mean(biou_for_gt)) if biou_for_gt else None,
            }
        )
    by_bin = {}
    for b in BIN_NAMES:
        rows = [r for r in per_inst if r["bin"] == b]
        matched = [r for r in rows if r["matched"]]
        by_bin[b] = {
            "n_gt": len(rows),
            "n_matched": len(matched),
            "recall_at_maskiou50": (len(matched) / len(rows)) if rows else None,
            "mean_boundary_iou_all_gt": mean_or_none(r["boundary_iou"] for r in rows),
            "mean_boundary_iou_matched": mean_or_none(r["boundary_iou"] for r in matched),
            "mean_hd95_px_matched": mean_or_none(r["hd95_px"] for r in matched),
            "mean_assd_px_matched": mean_or_none(r["assd_px"] for r in matched),
        }
    return {
        "n_gt": n_gt,
        "n_matched": n_matched,
        "recall_at_maskiou50": (n_matched / n_gt) if n_gt else None,
        "mean_boundary_iou_all_gt": float(np.mean(all_gt_biou)) if all_gt_biou else None,
        "mean_boundary_iou_matched": float(np.mean(matched_biou)) if matched_biou else None,
        "mean_mask_iou_all_gt": float(np.mean(all_gt_miou)) if all_gt_miou else None,
        "mean_mask_iou_matched": float(np.mean(matched_miou)) if matched_miou else None,
        "n_large_gt": n_large,
        "n_large_matched": n_large_matched,
        "mean_boundary_iou_large_all_gt": float(np.mean(large_biou)) if large_biou else None,
        "by_bin": by_bin,
        "instances": per_inst,
        "per_image": per_image,
    }


def crop_scores(images_by_stem: dict[str, dict], method: str) -> list[dict]:
    crops_doc = load_crops()
    rows = []
    for crop in crops_doc["crops"]:
        stem = Path(crop["image"]).stem
        im = images_by_stem[stem]
        x1, y1, x2, y2 = crop["xyxy"]
        gt_masks = im["gt_masks"]
        pred_masks = [it["mask"] for it in im["items"]]
        matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
        match_map = {gi: (pi, iou) for gi, pi, iou in matches}
        bios = []
        routes = []
        for gi, g in enumerate(gt_masks):
            ys, xs = np.where(g > 0)
            if len(xs) == 0:
                continue
            if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                continue
            if gi in match_map:
                pi, _ = match_map[gi]
                bios.append(boundary_iou(g, pred_masks[pi], d=im["d"]))
                it = im["items"][pi]
                routes.append({"route": it.get("route"), "reason": it.get("reason"), "conf": it["conf"]})
            else:
                bios.append(0.0)
                routes.append({"route": None, "reason": "unmatched", "conf": None})
        rows.append(
            {
                "id": crop["id"],
                "image": crop["image"],
                "xyxy": crop["xyxy"],
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
                "routes": routes,
            }
        )
    return rows


def save_preds(method: str, images: list[dict]) -> None:
    out = HYBRID_DIR / "preds" / method
    out.mkdir(parents=True, exist_ok=True)
    for im in images:
        items = im["items"]
        h, w = im["hw"]
        masks = np.stack([it["mask"] for it in items], 0) if items else np.zeros((0, h, w), dtype=np.uint8)
        conf = np.array([it["conf"] for it in items], dtype=np.float32)
        boxes = np.array([it["box"] for it in items], dtype=np.float32) if items else np.zeros((0, 4), dtype=np.float32)
        routes = np.array([it.get("route") or method for it in items], dtype=object)
        reasons = np.array([it.get("reason") or "" for it in items], dtype=object)
        np.savez_compressed(
            out / f"{im['stem']}.npz",
            pred_masks=masks,
            pred_conf=conf,
            pred_boxes=boxes,
            gt_masks=np.stack(im["gt_masks"]) if im["gt_masks"] else np.zeros((0, h, w), dtype=np.uint8),
            d=np.array(im["d"]),
            routes=routes,
            reasons=reasons,
        )


def baseline_images(method: str, cache: dict) -> list[dict]:
    raw = cache[method]
    images = []
    for path in sorted(IMG_DIR.glob("*.jpg")):
        stem = path.stem
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        rec = raw[stem]
        gt_masks = rec["gt_masks"]
        if not gt_masks:
            gt_masks, _, _ = load_gt_masks(stem, w, h)
        _, _, gt_boxes = load_gt_masks(stem, w, h)
        items = rec["items"]
        images.append(
            {
                "stem": stem,
                "hw": (h, w),
                "d": rec["d"] if rec["d"] else image_d(h, w),
                "gt_masks": gt_masks,
                "gt_boxes": gt_boxes,
                "items": items,
            }
        )
    return images


def compose(methods: list[str], titles: list[str], out_aligned: Path, out_crops: Path, packs: dict) -> list[dict]:
    crops_doc = load_crops()
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)
    font_title = _font(22)
    font_small = _font(16)
    crop_rows = []
    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        h, w = im.shape[:2]
        panels, panel_titles, scores = [], [], {}
        for m, title in zip(methods, titles):
            pack = {x["stem"]: x for x in packs[m]}
            rec = pack[stem]
            pred_masks = [it["mask"] for it in rec["items"]]
            pred_conf = [it["conf"] for it in rec["items"]]
            gt_masks = rec["gt_masks"]
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{m}.jpg", quality=92)
            panels.append(panel)
            panel_titles.append(title)
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            d = rec["d"]
            routes = []
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                    it = rec["items"][pi]
                    routes.append({"route": it.get("route"), "reason": it.get("reason")})
                else:
                    bios.append(0.0)
                    routes.append({"route": None, "reason": "unmatched"})
            scores[m] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
                "routes": routes,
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
        title_h = 52
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask（可视化 conf≥{VIS_CONF}）"
        draw.text((pad, 8), header, fill=(30, 30, 30), font=font_small)
        for i, (panel, title) in enumerate(zip(panels, panel_titles)):
            x = pad + i * (pw + pad)
            y = pad + header_h
            biou = scores[methods[i]]["mean_boundary_iou_all_gt"]
            biou_s = f"BIoU={biou:.3f}" if biou is not None else "BIoU=—"
            label = f"{title}\n{biou_s}"
            draw.text((x, y), label, fill=(20, 20, 20), font=font_small)
            canvas.paste(Image.fromarray(panel), (x, pad + header_h + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=92)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": scores, "path": str(out_path)})
    return crop_rows


def pack_metrics(name: str, title: str, images: list[dict], extra: dict | None = None) -> dict:
    box = coco_map(images, use_mask=False)
    mask = coco_map(images, use_mask=True)
    biou = boundary_summary(images)
    by_stem = {im["stem"]: im for im in images}
    crops = crop_scores(by_stem, name)
    out = {
        "method": name,
        "title": title,
        "eval": {
            "kind": "self_written_coco_ap + experiment-8 Boundary IoU",
            "notes": [
                "Cannot use trainer.final_eval on a two-model routed set.",
                "AP is 101-point COCO interpolation on original-resolution boxes/masks, 10 IoU thresholds 0.5:0.95.",
                "Assignment copies Ultralytics match_predictions (non-scipy, preds sorted by descending confidence).",
                "GT boxes are tight boxes of the label polygons (same as eval-protocol load_gt_masks).",
                "Preds come from existing eval-protocol predict(..., conf=0.001, iou=0.7, retina_masks=True).",
                "Do not mix these AP numbers with results.csv or a later model.val of a single weight.",
            ],
        },
        "box": box,
        "mask": mask,
        "boundary": {
            k: biou[k]
            for k in (
                "n_gt",
                "n_matched",
                "recall_at_maskiou50",
                "mean_boundary_iou_all_gt",
                "mean_boundary_iou_matched",
                "mean_mask_iou_all_gt",
                "mean_mask_iou_matched",
                "n_large_gt",
                "n_large_matched",
                "mean_boundary_iou_large_all_gt",
                "by_bin",
            )
        },
        "per_crop": crops,
        "instances": biou["instances"],
        "per_image": biou["per_image"],
    }
    if extra:
        out.update(extra)
    return out


def routing_tally(decisions: list[dict]) -> dict:
    high = [d for d in decisions if d["tier"] == "high"]
    def count(key):
        c = defaultdict(int)
        for d in high:
            c[str(d[key])] += 1
        return dict(c)
    return {
        "n_high_conf_instances": len(high),
        "n_low_conf_kept": sum(1 for d in decisions if d["tier"] == "low"),
        "by_route": count("route"),
        "by_reason": count("reason"),
        "by_kind": count("kind"),
        "by_fallback": count("fallback"),
        "n_large_isolated_proto": sum(1 for d in high if d["reason"] == "large_isolated" and d["route"] == "proto"),
        "n_large_crowded_roi": sum(1 for d in high if d["reason"] == "large_crowded" and d["route"] == "roi"),
        "n_small_or_medium_roi": sum(1 for d in high if d["reason"] in {"small_or_medium", "small_and_crowded"} and d["route"] == "roi"),
    }


def write_scale_md(path: Path, metrics: dict) -> None:
    lines = [
        "# 反向混合尺度分层（实验 19）",
        "",
        "只写在 `hybrid/`，不覆盖 `eval-protocol/metrics/scale-stratified.json/.md`。",
        "分箱按 **GT mask 原图像素面积**（small < 32²，medium 32²–96²，large > 96²）。",
        "Boundary IoU 为全部 GT（未匹配记 0）；HD95 / ASSD 只在匹配实例上。",
        "",
        "| 方法 | 分箱 | n_gt | 匹配 | Recall@0.5 | BIoU 全部 GT | BIoU 匹配 | HD95 | ASSD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, rec in metrics.items():
        title = rec["title"]
        all_row = rec["boundary"]
        # all
        lines.append(
            f"| {title} | all | {all_row['n_gt']} | {all_row['n_matched']} | {all_row['recall_at_maskiou50']:.3f} | "
            f"{all_row['mean_boundary_iou_all_gt']:.3f} | {all_row['mean_boundary_iou_matched']:.3f} | "
            f"{mean_or_none(r['hd95_px'] for r in rec['instances'] if r['matched']) or 0:.3f} | "
            f"{mean_or_none(r['assd_px'] for r in rec['instances'] if r['matched']) or 0:.3f} |"
        )
        for b in BIN_NAMES:
            row = all_row["by_bin"][b]
            hd = row["mean_hd95_px_matched"]
            assd = row["mean_assd_px_matched"]
            rec50 = row["recall_at_maskiou50"]
            lines.append(
                f"| {title} | {b} | {row['n_gt']} | {row['n_matched']} | "
                f"{rec50 if rec50 is None else f'{rec50:.3f}'} | "
                f"{row['mean_boundary_iou_all_gt']:.3f} | "
                f"{'—' if row['mean_boundary_iou_matched'] is None else f'{row['mean_boundary_iou_matched']:.3f}'} | "
                f"{'—' if hd is None else f'{hd:.3f}'} | "
                f"{'—' if assd is None else f'{assd:.3f}'} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    HYBRID_DIR.mkdir(parents=True, exist_ok=True)
    print("loading cached eval-protocol preds (retina_masks=True)")
    cache = {k: load_pred_list(k) for k in SOURCES}
    packs = {}
    all_metrics = {}
    for name, meta in list(SOURCES.items()):
        print(f"scoring baseline {name}")
        images = baseline_images(name, cache)
        packs[name] = images
        all_metrics[name] = pack_metrics(name, meta["title"], images, extra={"weights": meta["weights"], "imgsz": meta["imgsz"]})
        b, m, bi = all_metrics[name]["box"], all_metrics[name]["mask"], all_metrics[name]["boundary"]
        print(
            f"  {name}: Box {b['mAP50']:.3f}/{b['mAP50-95']:.3f}  "
            f"Mask {m['mAP50']:.3f}/{m['mAP50-95']:.3f}  "
            f"BIoU {bi['mean_boundary_iou_all_gt']:.4f}  {bi['n_matched']}/{bi['n_gt']}"
        )

    routing_dump = {}
    for vname, vmeta in VARIANTS.items():
        print(f"fusing {vname}: {vmeta['title']}")
        proto_s, roi_s = vmeta["proto"], vmeta["roi"]
        images = []
        decisions = []
        fuse_stats = []
        for base in packs[proto_s]:
            stem = base["stem"]
            fused = fuse_image(cache[proto_s][stem]["items"], cache[roi_s][stem]["items"], stem, vname)
            items = fused["items"]
            images.append(
                {
                    "stem": stem,
                    "hw": base["hw"],
                    "d": base["d"],
                    "gt_masks": base["gt_masks"],
                    "gt_boxes": base["gt_boxes"],
                    "items": items,
                }
            )
            decisions.extend(fused["decisions"])
            fuse_stats.append(
                {
                    "stem": stem,
                    "n_fused": len(items),
                    "n_high": sum(1 for it in items if it.get("tier") == "high"),
                    "n_anchors": fused["n_anchors"],
                    "n_merged_away": fused["n_merged_away"],
                    "n_crowd_links": fused["n_crowd_links"],
                    "n_proto": sum(1 for it in items if it.get("route") == "proto" and it.get("tier") == "high"),
                    "n_roi": sum(1 for it in items if it.get("route") == "roi" and it.get("tier") == "high"),
                }
            )
        packs[vname] = images
        save_preds(vname, images)
        extra = {
            "weights": {
                "proto": SOURCES[proto_s]["weights"],
                "roi": SOURCES[roi_s]["weights"],
                "proto_imgsz": SOURCES[proto_s]["imgsz"],
                "roi_imgsz": SOURCES[roi_s]["imgsz"],
            },
            "routing_rules": {
                "large_box_area": LARGE_BOX,
                "align_iou": ALIGN_IOU,
                "align_iou_soft": ALIGN_IOU_SOFT,
                "crowd_iou": CROWD_IOU,
                "crowd_center": "dist < 1.05 * mean(short_side_i, short_side_j)",
                "crowd_conf": CROWD_CONF,
                "same_object_merge": "box IoU>=0.5 only (no containment; adjacent balloons must not be merged)",
                "crowding_components": "transitive: a component of size>=2 is crowded",
                "area_source": "predicted proto box in original pixels when matched, else the available box",
                "choice": "one model's complete box+mask, never RoI rewrite of a proto edge",
            },
            "routing_tally": routing_tally(decisions),
            "per_image_fuse": fuse_stats,
        }
        all_metrics[vname] = pack_metrics(vname, vmeta["title"], images, extra=extra)
        routing_dump[vname] = {"decisions": decisions, "per_image": fuse_stats, "tally": extra["routing_tally"]}
        b, m, bi = all_metrics[vname]["box"], all_metrics[vname]["mask"], all_metrics[vname]["boundary"]
        print(
            f"  {vname}: Box {b['mAP50']:.3f}/{b['mAP50-95']:.3f}  "
            f"Mask {m['mAP50']:.3f}/{m['mAP50-95']:.3f}  "
            f"BIoU {bi['mean_boundary_iou_all_gt']:.4f}  {bi['n_matched']}/{bi['n_gt']}"
        )
        print("  tally", extra["routing_tally"])

    # Close-ups: main strip is 1024 | 14/28 | hybrid B; A is a separate labeled set.
    print("composing close-ups")
    rows_b = compose(
        ["imgsz1024", "roi14", "hybridB"],
        [SOURCES["imgsz1024"]["title"], SOURCES["roi14"]["title"], VARIANTS["hybridB"]["title"]],
        HYBRID_DIR / "aligned",
        HYBRID_DIR / "crops",
        packs,
    )
    rows_a = compose(
        ["proto", "roi14", "hybridA"],
        [SOURCES["proto"]["title"], SOURCES["roi14"]["title"], VARIANTS["hybridA"]["title"]],
        HYBRID_DIR / "aligned-A",
        HYBRID_DIR / "crops-A",
        packs,
    )

    # Drop heavy instance lists from the compact summary, keep them in per-method json.
    compact = []
    for name in ["proto", "imgsz1024", "roi14", "hybridA", "hybridB"]:
        rec = all_metrics[name]
        compact.append(
            {
                "method": name,
                "title": rec["title"],
                "box_mAP50": rec["box"]["mAP50"],
                "box_mAP50_95": rec["box"]["mAP50-95"],
                "mask_mAP50": rec["mask"]["mAP50"],
                "mask_mAP50_95": rec["mask"]["mAP50-95"],
                "mean_boundary_iou_all_gt": rec["boundary"]["mean_boundary_iou_all_gt"],
                "n_matched": rec["boundary"]["n_matched"],
                "n_gt": rec["boundary"]["n_gt"],
                "by_bin": rec["boundary"]["by_bin"],
                "per_crop": rec["per_crop"],
                "routing_tally": rec.get("routing_tally"),
            }
        )
        slim = {k: v for k, v in rec.items() if k != "instances"}
        (HYBRID_DIR / f"metrics-{name}.json").write_text(
            json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "eval_source": "self-written COCO AP on eval-protocol retina_masks=True preds; experiment-8 all-GT Boundary IoU",
        "table": compact,
        "aligned_B": rows_b,
        "aligned_A": rows_a,
        "routing_rules": all_metrics["hybridB"]["routing_rules"],
    }
    (HYBRID_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (HYBRID_DIR / "routing.json").write_text(json.dumps(routing_dump, indent=2, ensure_ascii=False), encoding="utf-8")

    scale = {k: all_metrics[k] for k in ["proto", "imgsz1024", "roi14", "hybridA", "hybridB"]}
    (HYBRID_DIR / "scale-metrics.json").write_text(
        json.dumps(
            {
                k: {
                    "title": v["title"],
                    "boundary": v["boundary"],
                    "instances": v["instances"],
                }
                for k, v in scale.items()
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_scale_md(HYBRID_DIR / "scale-metrics.md", scale)

    print("\n===== SUMMARY =====")
    for row in compact:
        print(
            f"{row['method']:12s} Box {row['box_mAP50']:.3f}/{row['box_mAP50_95']:.3f}  "
            f"Mask {row['mask_mAP50']:.3f}/{row['mask_mAP50_95']:.3f}  "
            f"BIoU {row['mean_boundary_iou_all_gt']:.4f}  {row['n_matched']}/{row['n_gt']}"
        )
        print("  crops:", {c['id']: None if c['mean_boundary_iou_all_gt'] is None else round(c['mean_boundary_iou_all_gt'], 3) for c in row['per_crop']})
    print("wrote", HYBRID_DIR)
    print("HYBRID_EVAL_COMPLETE")


if __name__ == "__main__":
    main()
