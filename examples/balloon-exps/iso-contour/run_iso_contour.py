#!/usr/bin/env python3
"""Experiments 20–21: inference-only isoline decode, then Savitzky-Golay on those contours.

Experiment 20 replaces bilinear-upsample + hard-threshold with marching squares
(skimage.measure.find_contours) on native-resolution logits (level 0), then
rasterizes the polyline onto the original image.

Experiment 21 takes those same isolines and applies a periodic Savitzky-Golay
filter (not B-spline) before rasterizing. Parameters are fixed a priori, not
tuned on this val set.

No new training. No edits to any yolohub worktree. Does not touch experiment-8
aligned/ or metrics/summary.json. Does not mix hybrid routing, imgsz=1280,
mask_ratio, 4× proto, MaskIoU, or Cascade.

Usage:
  /opt/miniconda3/envs/yolo/bin/python /Users/figo/cv/yolo26-roi-balloon-exps/iso-contour/run_iso_contour.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import savgol_filter
from skimage.measure import find_contours

ISO_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/iso-contour")
EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
CODE = Path("/Users/figo/cv/yolohub-imgsz-1024")
sys.path.insert(0, str(EVAL_DIR))

from boundary_iou import boundary_iou  # noqa: E402
from run_eval_protocol import (  # noqa: E402
    IMG_DIR,
    LARGE_AREA,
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
from scale_bins import BIN_NAMES, size_bin  # noqa: E402

IOU_THRS = np.linspace(0.5, 0.95, 10)
# Savitzky-Golay, chosen a priori (experiment 21).
SG_POLYORDER = 3
SG_WINDOW_CAP = 21
SG_WINDOW_FRAC = 0.08  # ~8% of contour points, odd, at least 5

WEIGHTS = {
    "imgsz1024": {
        "title": "官方 proto 1024 默认解码",
        "weights": Path("/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt"),
        "imgsz": 1024,
        "kind": "proto",
    },
    "proto": {
        "title": "官方 proto 640 默认解码",
        "weights": Path("/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt"),
        "imgsz": 640,
        "kind": "proto",
    },
    "roi14": {
        "title": "RoI joint 14/28 默认解码",
        "weights": Path("/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt"),
        "imgsz": 640,
        "kind": "roi",
    },
}


def shoelace(pts_xy: np.ndarray) -> float:
    x, y = pts_xy[:, 0], pts_xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def pad_and_find_contours(logits: np.ndarray, level: float = 0.0) -> list[np.ndarray]:
    """find_contours at `level` on a negatively padded map so border blobs close.

    Returns (row, col) coordinates in the *unpadded* logit grid (may be slightly
    outside [0, H) if a crossing sits in the pad, which we clip later).
    """
    if logits.size == 0 or not np.isfinite(logits).any():
        return []
    pad = np.pad(logits.astype(np.float64, copy=False), 1, mode="constant", constant_values=-1.0e6)
    raw = find_contours(pad, level=level, fully_connected="low")
    out = []
    for c in raw:
        if c.shape[0] < 3:
            continue
        out.append(c - 1.0)
    return out


def letterbox_xy_to_orig(x: np.ndarray, y: np.ndarray, ih: int, iw: int, oh: int, ow: int) -> tuple[np.ndarray, np.ndarray]:
    """Map floating letterboxed pixel (x, y) to original-image pixels. Matches ops.scale_coords."""
    gain = min(ih / oh, iw / ow)
    new_h, new_w = max(round(oh * gain), 1), max(round(ow * gain), 1)
    gain_y, gain_x = new_h / oh, new_w / ow
    pad_x = round((iw - new_w) / 2 - 0.1)
    pad_y = round((ih - new_h) / 2 - 0.1)
    x = (x - pad_x) / gain_x
    y = (y - pad_y) / gain_y
    x = np.clip(x, 0, max(ow - 1e-6, 0))
    y = np.clip(y, 0, max(oh - 1e-6, 0))
    return x, y


def rasterize_contours(contours_rc: list[np.ndarray], h: int, w: int) -> np.ndarray:
    """Fill positive-orientation contours, punch out negative-orientation holes."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if not contours_rc:
        return mask
    pos, neg = [], []
    for c in contours_rc:
        if c.shape[0] < 3:
            continue
        # find_contours is (row, col) = (y, x)
        pts = np.stack([c[:, 1], c[:, 0]], 1)
        # Keep subpixel until rounding for fillPoly
        pts_i = np.round(pts).astype(np.int32)
        if len(pts_i) < 3:
            continue
        # Drop duplicate last==first for shoelace stability, then close
        if np.allclose(pts_i[0], pts_i[-1]):
            core = pts_i[:-1]
        else:
            core = pts_i
        if len(core) < 3:
            continue
        area = shoelace(core.astype(np.float64))
        ring = np.vstack([core, core[0]])
        (pos if area >= 0 else neg).append(ring)
    # Paint larger |area| first so holes punch correctly.
    def abs_area(ring):
        return abs(shoelace(ring[:-1].astype(np.float64))) if len(ring) >= 4 else 0.0

    pos.sort(key=abs_area, reverse=True)
    neg.sort(key=abs_area, reverse=True)
    if pos:
        cv2.fillPoly(mask, pos, 1)
    if neg:
        cv2.fillPoly(mask, neg, 0)
    return mask


def crop_to_box(mask: np.ndarray, box) -> np.ndarray:
    h, w = mask.shape
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    out = np.zeros_like(mask)
    if x2 > x1 and y2 > y1:
        out[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    return out



def box_iou_one(a, b) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def align_capture_indices(result_boxes, cap_boxes, iou_thresh: float = 0.99) -> list[int]:
    """Official construct_result drops detections whose default mask is empty.

    Capture hooks run *before* that filter, so logits/boxes are a superset.
    Result boxes are a subsequence of capture boxes; match them in order.
    """
    if len(result_boxes) == 0:
        return []
    rb = [list(map(float, b)) for b in result_boxes]
    cb = [list(map(float, b)) for b in cap_boxes]
    idx = []
    j = 0
    for box in rb:
        found = None
        for k in range(j, len(cb)):
            if box_iou_one(box, cb[k]) >= iou_thresh:
                found = k
                break
        if found is None:
            raise RuntimeError(f"could not align result box {box} to capture boxes starting at {j} (n_cap={len(cb)})")
        idx.append(found)
        j = found + 1
    return idx


def proto_isoline_mask(logits: np.ndarray, box, orig_hw, imgsz_hw, smooth: bool = False) -> tuple[np.ndarray, list[np.ndarray]]:
    """Native proto-grid isoline → original-image mask.

    logits: (mh, mw) at letterboxed proto resolution. Contours are extracted
    here (not after bilinear upsample to the full image), then vertices are
    mapped to original pixels and rasterized.
    """
    oh, ow = orig_hw
    ih, iw = imgsz_hw
    mh, mw = logits.shape
    contours = pad_and_find_contours(logits, level=0.0)
    mapped = []
    for c in contours:
        row, col = c[:, 0], c[:, 1]
        lx = col * (iw / mw)
        ly = row * (ih / mh)
        x, y = letterbox_xy_to_orig(lx, ly, ih, iw, oh, ow)
        mapped.append(np.stack([y, x], 1))
    if smooth:
        mapped = [smooth_contour_rc(c) for c in mapped]
    mask = rasterize_contours(mapped, oh, ow)
    return crop_to_box(mask, box), mapped


def roi_isoline_mask(logits: np.ndarray, box, orig_hw, smooth: bool = False) -> tuple[np.ndarray, list[np.ndarray]]:
    """Native RoI-grid isoline → original-image mask.

    Coordinate convention matches paste_roi_masks: the rounded, clamped box
    [left, top, right, bottom] is the canvas, and align_corners=False style
    mapping is u in [0, mw] → x = left + u * (right-left)/mw.
    """
    oh, ow = orig_hw
    mh, mw = logits.shape
    x1, y1, x2, y2 = [float(v) for v in box]
    left = int(round(min(max(x1, 0), ow)))
    right = int(round(min(max(x2, 0), ow)))
    top = int(round(min(max(y1, 0), oh)))
    bottom = int(round(min(max(y2, 0), oh)))
    if right <= left or bottom <= top:
        return np.zeros((oh, ow), dtype=np.uint8), []
    contours = pad_and_find_contours(logits, level=0.0)
    mapped = []
    bw, bh = right - left, bottom - top
    for c in contours:
        row, col = c[:, 0], c[:, 1]
        x = left + col * (bw / mw)
        y = top + row * (bh / mh)
        x = np.clip(x, 0, max(ow - 1e-6, 0))
        y = np.clip(y, 0, max(oh - 1e-6, 0))
        mapped.append(np.stack([y, x], 1))
    if smooth:
        mapped = [smooth_contour_rc(c) for c in mapped]
    mask = rasterize_contours(mapped, oh, ow)
    return crop_to_box(mask, (left, top, right, bottom)), mapped


def sg_window(n: int) -> int | None:
    """Odd window length, a priori: ~8% of points, clipped to [5, 21], and <= n if n odd else n-1."""
    if n < 5:
        return None
    raw = int(round(n * SG_WINDOW_FRAC))
    if raw % 2 == 0:
        raw += 1
    window = max(5, min(SG_WINDOW_CAP, raw))
    max_allowed = n if n % 2 == 1 else n - 1
    if window > max_allowed:
        window = max_allowed
    if window < SG_POLYORDER + 2 or window % 2 == 0:
        return None
    return int(window)


def smooth_contour_rc(c: np.ndarray) -> np.ndarray:
    """Periodic Savitzky-Golay on a (row, col) isoline. Short contours are left as-is."""
    if c.shape[0] < 4:
        return c
    closed = np.allclose(c[0], c[-1], atol=1e-6)
    pts = c[:-1] if closed and len(c) > 1 else c
    n = len(pts)
    window = sg_window(n)
    if window is None:
        return c
    y = savgol_filter(pts[:, 0], window_length=window, polyorder=SG_POLYORDER, mode="wrap")
    x = savgol_filter(pts[:, 1], window_length=window, polyorder=SG_POLYORDER, mode="wrap")
    out = np.stack([y, x], 1)
    if closed:
        out = np.vstack([out, out[0]])
    return out


def load_yolo_ops():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    doomed = [k for k in sys.modules if k == "ultralytics" or k.startswith("ultralytics.")]
    for k in doomed:
        del sys.modules[k]
    code = str(CODE)
    while code in sys.path:
        sys.path.remove(code)
    sys.path.insert(0, code)
    from ultralytics import YOLO
    from ultralytics.utils import ops

    return YOLO, ops


class Capture:
    """Stash native logits from process_mask_native / paste_roi_masks without editing the worktree."""

    def __init__(self, ops):
        self.ops = ops
        self.items = []
        self._orig_native = ops.process_mask_native
        self._orig_paste = ops.paste_roi_masks

    def install(self):
        ops = self.ops
        cap = self

        def process_mask_native(protos, masks_in, bboxes, shape, imgsz=None):
            c, mh, mw = protos.shape
            logits = None
            if masks_in.shape[0] > 0:
                logits = (masks_in @ protos.float().view(c, -1)).view(-1, mh, mw).detach().cpu().numpy()
            ih = iw = None
            if imgsz is None:
                ih = iw = 4 * mh
            elif isinstance(imgsz, (list, tuple)):
                ih = int(imgsz[0])
                iw = int(imgsz[-1] if len(imgsz) > 1 else imgsz[0])
            else:
                ih = iw = int(imgsz)
            boxes = bboxes.detach().cpu().numpy() if masks_in.shape[0] else np.zeros((0, 4), dtype=np.float32)
            cap.items.append(
                {
                    "kind": "proto",
                    "logits": logits,
                    "boxes": boxes,
                    "orig_hw": (int(shape[0]), int(shape[1])),
                    "imgsz_hw": (int(ih), int(iw)),
                    "proto_hw": (int(mh), int(mw)),
                }
            )
            return cap._orig_native(protos, masks_in, bboxes, shape, imgsz=imgsz)

        def paste_roi_masks(masks, boxes, shape):
            logits = masks.detach().cpu().numpy() if masks.shape[0] else None
            cap.items.append(
                {
                    "kind": "roi",
                    "logits": logits,
                    "boxes": boxes.detach().cpu().numpy() if masks.shape[0] else np.zeros((0, 4), dtype=np.float32),
                    "orig_hw": (int(shape[0]), int(shape[1])),
                    "imgsz_hw": None,
                    "proto_hw": tuple(int(x) for x in masks.shape[-2:]) if masks.ndim >= 2 else None,
                }
            )
            return cap._orig_paste(masks, boxes, shape)

        ops.process_mask_native = process_mask_native
        ops.paste_roi_masks = paste_roi_masks

    def restore(self):
        self.ops.process_mask_native = self._orig_native
        self.ops.paste_roi_masks = self._orig_paste


def decode_from_capture(cap_item: dict, smooth: bool) -> list[np.ndarray]:
    logits = cap_item["logits"]
    boxes = cap_item["boxes"]
    oh, ow = cap_item["orig_hw"]
    if logits is None or len(boxes) == 0:
        return []
    masks = []
    for i in range(len(boxes)):
        if cap_item["kind"] == "proto":
            m, _ = proto_isoline_mask(logits[i], boxes[i], cap_item["orig_hw"], cap_item["imgsz_hw"], smooth=smooth)
        else:
            m, _ = roi_isoline_mask(logits[i], boxes[i], cap_item["orig_hw"], smooth=smooth)
        masks.append(m)
    return masks


def run_model(key: str) -> list[dict]:
    meta = WEIGHTS[key]
    weights = meta["weights"]
    if not weights.is_file():
        raise SystemExit(f"missing weights: {weights}")
    YOLO, ops = load_yolo_ops()
    print(f"loading {weights} via {CODE} (read-only)")
    model = YOLO(str(weights))
    cap = Capture(ops)
    cap.install()
    try:
        results = model.predict(
            source=str(IMG_DIR),
            imgsz=meta["imgsz"],
            device="mps",
            workers=0,
            conf=0.001,
            iou=0.7,
            max_det=300,
            retina_masks=True,
            stream=False,
            verbose=True,
            save=False,
            project=str(ISO_DIR / "preds"),
            name=f"_ultralytics_{key}",
            exist_ok=True,
        )
    finally:
        cap.restore()
    if len(cap.items) != len(results):
        raise SystemExit(f"capture/result mismatch for {key}: {len(cap.items)} vs {len(results)}")
    images = []
    for r, cap_item in zip(results, cap.items):
        path = Path(r.path)
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        gt_masks, _, gt_boxes = load_gt_masks(path.stem, w, h)
        default_masks, default_conf, default_boxes = [], [], []
        if r.masks is not None and r.boxes is not None and len(r.masks) > 0:
            mdata = r.masks.data.detach().cpu().numpy()
            for i in range(mdata.shape[0]):
                m = mdata[i]
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                default_masks.append((m > 0.5).astype(np.uint8))
            default_conf = [float(x) for x in r.boxes.conf.detach().cpu().numpy()]
            default_boxes = r.boxes.xyxy.detach().cpu().numpy().tolist()
        # Align capture boxes to results (same order). If hook boxes exist, prefer result boxes/conf.
        iso_all = decode_from_capture(cap_item, smooth=False)
        sg_all = decode_from_capture(cap_item, smooth=True)
        n_cap = 0 if cap_item["logits"] is None else len(cap_item["boxes"])
        if n_cap != len(default_masks):
            align_idx = align_capture_indices(default_boxes, cap_item["boxes"])
            print(f"  align {path.name}: official kept {len(default_masks)}/{n_cap} after empty-mask filter")
            iso_masks = [iso_all[i] for i in align_idx]
            sg_masks = [sg_all[i] for i in align_idx]
        else:
            iso_masks, sg_masks = iso_all, sg_all
        if len(iso_masks) != len(default_masks):
            raise RuntimeError(f"{path.name}: still misaligned default {len(default_masks)} vs isoline {len(iso_masks)}")
        print(
            f"  {path.name}: det={len(default_masks)} proto/roi={cap_item['kind']} "
            f"grid={cap_item.get('proto_hw')} imgsz={meta['imgsz']}"
        )
        images.append(
            {
                "stem": path.stem,
                "image_name": path.name,
                "hw": (h, w),
                "d": image_d(h, w),
                "gt_masks": gt_masks,
                "gt_boxes": gt_boxes,
                "conf": default_conf,
                "boxes": default_boxes,
                "default": default_masks,
                "iso": iso_masks,
                "savgol": sg_masks,
                "capture_kind": cap_item["kind"],
                "grid": cap_item.get("proto_hw"),
            }
        )
    return images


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
    g = np.stack([(x > 0).reshape(-1) for x in gt_masks], 0)
    p = np.stack([(x > 0).reshape(-1) for x in pred_masks], 0)
    inter = g.astype(np.uint32) @ p.T.astype(np.uint32)
    ga = g.sum(1, dtype=np.uint32)
    pa = p.sum(1, dtype=np.uint32)
    union = ga[:, None] + pa[None, :] - inter
    np.divide(inter, union, out=iou, where=union > 0)
    return iou


def match_correct(iou_mxn: np.ndarray) -> np.ndarray:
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


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


def coco_map(images: list[dict], pred_key: str, use_mask: bool) -> dict:
    tps, confs, n_gt = [], [], 0
    for im in images:
        gt_masks = im["gt_masks"]
        gt_boxes = im["gt_boxes"]
        items = im[pred_key]
        conf = im["conf"]
        n_gt += len(gt_masks)
        if not items:
            continue
        order = np.argsort([-c for c in conf])
        items = [items[i] for i in order]
        boxes = [im["boxes"][i] for i in order]
        confs.extend(conf[i] for i in order)
        if use_mask:
            iou = pairwise_mask_iou(items, gt_masks)
        else:
            pred_boxes = np.array(boxes, dtype=np.float64) if boxes else np.zeros((0, 4))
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


def boundary_summary(images: list[dict], pred_key: str) -> dict:
    all_gt_biou, all_gt_miou, matched_biou, matched_miou, large_biou = [], [], [], [], []
    n_gt = n_matched = n_large = n_large_matched = 0
    per_inst, per_image = [], []
    from boundary_iou import mask_iou as b_mask_iou

    for im in images:
        gt_masks = im["gt_masks"]
        pred_masks = im[pred_key]
        d = im["d"]
        matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
        match_map = {gi: (pi, iou) for gi, pi, iou in matches}
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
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
                "pred_conf": None,
            }
            if gi in match_map:
                pi, miou = match_map[gi]
                rec["mask_iou"] = float(miou)
                rec["boundary_iou"] = float(boundary_iou(g, pred_masks[pi], d=d))
                hd, assd = hd95_assd(g, pred_masks[pi], d=d)
                rec["hd95_px"], rec["assd_px"] = hd, assd
                rec["pred_conf"] = float(im["conf"][pi]) if pi < len(im["conf"]) else None
                biou_for_gt[gi] = rec["boundary_iou"]
                matched_biou.append(rec["boundary_iou"])
                matched_miou.append(rec["mask_iou"])
            all_gt_biou.append(biou_for_gt[gi])
            all_gt_miou.append(rec["mask_iou"] or 0.0)
            if area > LARGE_AREA:
                n_large += 1
                large_biou.append(biou_for_gt[gi])
                if gi in match_map:
                    n_large_matched += 1
            per_inst.append(rec)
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


def crop_scores(images_by_stem: dict[str, dict], pred_key: str) -> list[dict]:
    rows = []
    for crop in load_crops()["crops"]:
        stem = Path(crop["image"]).stem
        im = images_by_stem[stem]
        x1, y1, x2, y2 = crop["xyxy"]
        gt_masks = im["gt_masks"]
        pred_masks = im[pred_key]
        matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
        match_map = {gi: (pi, iou) for gi, pi, iou in matches}
        bios = []
        for gi, g in enumerate(gt_masks):
            ys, xs = np.where(g > 0)
            if len(xs) == 0:
                continue
            if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                continue
            if gi in match_map:
                pi, _ = match_map[gi]
                bios.append(boundary_iou(g, pred_masks[pi], d=im["d"]))
            else:
                bios.append(0.0)
        rows.append(
            {
                "id": crop["id"],
                "image": crop["image"],
                "xyxy": crop["xyxy"],
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": float(np.mean(bios)) if bios else None,
            }
        )
    return rows


def pack_metrics(name: str, title: str, images: list[dict], pred_key: str, extra: dict | None = None) -> dict:
    box = coco_map(images, pred_key, use_mask=False)
    mask = coco_map(images, pred_key, use_mask=True)
    biou = boundary_summary(images, pred_key)
    by_stem = {im["stem"]: im for im in images}
    out = {
        "method": name,
        "title": title,
        "eval": {
            "kind": "self_written_coco_ap + experiment-8 Boundary IoU",
            "notes": [
                "Cannot use trainer.final_eval on a custom decoder.",
                "AP is 101-point COCO interpolation on original-resolution boxes/masks, 10 IoU thresholds 0.5:0.95.",
                "Assignment copies Ultralytics match_predictions (non-scipy, preds sorted by descending confidence).",
                "Default-decode baselines are produced in the same predict pass (retina_masks=True, official process_mask_native / paste_roi_masks) and scored with this same evaluator.",
                "Do not mix these AP numbers with historical trainer.final_eval or results.csv.",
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
        "per_crop": crop_scores(by_stem, pred_key),
        "instances": biou["instances"],
        "per_image": biou["per_image"],
    }
    if extra:
        out.update(extra)
    return out


def save_preds(method: str, images: list[dict], pred_key: str) -> None:
    out = ISO_DIR / "preds" / method
    out.mkdir(parents=True, exist_ok=True)
    for im in images:
        items = im[pred_key]
        h, w = im["hw"]
        masks = np.stack(items, 0) if items else np.zeros((0, h, w), dtype=np.uint8)
        conf = np.array(im["conf"], dtype=np.float32)
        boxes = np.array(im["boxes"], dtype=np.float32) if im["boxes"] else np.zeros((0, 4), dtype=np.float32)
        np.savez_compressed(
            out / f"{im['stem']}.npz",
            pred_masks=masks,
            pred_conf=conf,
            pred_boxes=boxes,
            gt_masks=np.stack(im["gt_masks"]) if im["gt_masks"] else np.zeros((0, h, w), dtype=np.uint8),
            d=np.array(im["d"]),
        )


def compose(panelspec: list[tuple[str, str, list[dict], str]], out_aligned: Path, out_crops: Path) -> list[dict]:
    """panelspec: list of (method_key, title, images, pred_key)."""
    crops_doc = load_crops()
    out_aligned.mkdir(parents=True, exist_ok=True)
    out_crops.mkdir(parents=True, exist_ok=True)
    font_small = _font(16)
    packs = []
    for method, title, images, pred_key in panelspec:
        packs.append((method, title, {im["stem"]: im for im in images}, pred_key))
    crop_rows = []
    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        xyxy = crop["xyxy"]
        im = np.array(Image.open(IMG_DIR / image_name).convert("RGB"))
        panels, titles, scores = [], [], {}
        for method, title, by_stem, pred_key in packs:
            rec = by_stem[stem]
            pred_masks = rec[pred_key]
            pred_conf = rec["conf"]
            gt_masks = rec["gt_masks"]
            panel = draw_overlay(im, pred_masks, pred_conf, gt_masks, xyxy, vis_conf=VIS_CONF)
            Image.fromarray(panel).save(out_crops / f"{cid}_{method}.jpg", quality=92)
            panels.append(panel)
            titles.append(title)
            x1, y1, x2, y2 = xyxy
            bios = []
            matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
            match_map = {gi: (pi, iou) for gi, pi, iou in matches}
            for gi, g in enumerate(gt_masks):
                ys, xs = np.where(g > 0)
                if len(xs) == 0:
                    continue
                if xs.max() < x1 or xs.min() >= x2 or ys.max() < y1 or ys.min() >= y2:
                    continue
                if gi in match_map:
                    pi, _ = match_map[gi]
                    bios.append(boundary_iou(g, pred_masks[pi], d=rec["d"]))
                else:
                    bios.append(0.0)
            scores[method] = {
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
        pad, header_h, title_h = 10, 36, 52
        n = len(panels)
        canvas_w = pad + n * (pw + pad)
        canvas_h = pad + header_h + title_h + ph + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        header = f"{cid}  |  {image_name}  |  xyxy={xyxy}  |  绿=GT轮廓，蓝=预测 mask（可视化 conf≥{VIS_CONF}）"
        draw.text((pad, 8), header, fill=(30, 30, 30), font=font_small)
        methods = [p[0] for p in packs]
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x = pad + i * (pw + pad)
            biou = scores[methods[i]]["mean_boundary_iou_all_gt"]
            biou_s = f"BIoU={biou:.3f}" if biou is not None else "BIoU=—"
            draw.text((x, pad + header_h), f"{title}\n{biou_s}", fill=(20, 20, 20), font=font_small)
            canvas.paste(Image.fromarray(panel), (x, pad + header_h + title_h))
        out_path = out_aligned / f"{cid}.jpg"
        canvas.save(out_path, quality=92)
        crop_rows.append({"id": cid, "image": image_name, "xyxy": xyxy, "scores": scores, "path": str(out_path)})
    return crop_rows


def write_scale_md(path: Path, metrics: dict, order: list[str]) -> None:
    lines = [
        "# 等值线 / 轮廓拟合尺度分层（实验 20–21）",
        "",
        "只写在 `iso-contour/`，不覆盖 `eval-protocol/metrics/scale-stratified.json/.md`。",
        "分箱按 **GT mask 原图像素面积**（small < 32²，medium 32²–96²，large > 96²）。",
        "Boundary IoU 为全部 GT（未匹配记 0）；HD95 / ASSD 只在匹配实例上。",
        "",
        "| 方法 | 分箱 | n_gt | 匹配 | Recall@0.5 | BIoU 全部 GT | BIoU 匹配 | HD95 | ASSD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in order:
        rec = metrics[method]
        title = rec["title"]
        all_row = rec["boundary"]
        hd_all = mean_or_none(r["hd95_px"] for r in rec["instances"] if r["matched"])
        assd_all = mean_or_none(r["assd_px"] for r in rec["instances"] if r["matched"])
        lines.append(
            f"| {title} | all | {all_row['n_gt']} | {all_row['n_matched']} | {all_row['recall_at_maskiou50']:.3f} | "
            f"{all_row['mean_boundary_iou_all_gt']:.3f} | {all_row['mean_boundary_iou_matched']:.3f} | "
            f"{0 if hd_all is None else hd_all:.3f} | {0 if assd_all is None else assd_all:.3f} |"
        )
        for b in BIN_NAMES:
            row = all_row["by_bin"][b]
            hd, assd, rec50 = row["mean_hd95_px_matched"], row["mean_assd_px_matched"], row["recall_at_maskiou50"]
            lines.append(
                f"| {title} | {b} | {row['n_gt']} | {row['n_matched']} | "
                f"{rec50 if rec50 is None else f'{rec50:.3f}'} | "
                f"{row['mean_boundary_iou_all_gt']:.3f} | "
                f"{'—' if row['mean_boundary_iou_matched'] is None else f'{row['mean_boundary_iou_matched']:.3f}'} | "
                f"{'—' if hd is None else f'{hd:.3f}'} | "
                f"{'—' if assd is None else f'{assd:.3f}'} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_row(name, rec):
    b, m, bi = rec["box"], rec["mask"], rec["boundary"]
    return (
        f"{name:22s} Box {b['mAP50']:.3f}/{b['mAP50-95']:.3f}  "
        f"Mask {m['mAP50']:.3f}/{m['mAP50-95']:.3f}  "
        f"BIoU {bi['mean_boundary_iou_all_gt']:.4f}  {bi['n_matched']}/{bi['n_gt']}"
    )


def main() -> None:
    ISO_DIR.mkdir(parents=True, exist_ok=True)
    (ISO_DIR / "preds").mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    packs = {}
    decode_keys = ("default", "iso", "savgol")
    titles = {
        "imgsz1024": {
            "default": "官方 proto 1024 默认解码",
            "iso": "官方 proto 1024 + 等值线",
            "savgol": "官方 proto 1024 + 等值线 + Savitzky-Golay",
        },
        "proto": {
            "default": "官方 proto 640 默认解码",
            "iso": "官方 proto 640 + 等值线",
            "savgol": "官方 proto 640 + 等值线 + Savitzky-Golay",
        },
        "roi14": {
            "default": "RoI joint 14/28 默认解码",
            "iso": "RoI 14/28 + 等值线",
            "savgol": "RoI 14/28 + 等值线 + Savitzky-Golay",
        },
    }
    # One model at a time on MPS.
    for key in ("imgsz1024", "roi14", "proto"):
        print(f"\n===== predict + decode {key} =====")
        images = run_model(key)
        packs[key] = images
        extra = {
            "weights": str(WEIGHTS[key]["weights"]),
            "imgsz": WEIGHTS[key]["imgsz"],
            "kind": WEIGHTS[key]["kind"],
            "iso_rules": {
                "level": 0,
                "tool": "skimage.measure.find_contours, fully_connected=low",
                "grid": "native proto (imgsz/4) or native RoI mask logits (28x28), not after bilinear upsample",
                "pad": "1-pixel strongly negative pad so border blobs close",
                "raster": "fill CCW/positive shoelace as foreground, CW as holes, then crop to the detection box",
            },
            "savgol_rules": {
                "filter": "scipy.signal.savgol_filter",
                "polyorder": SG_POLYORDER,
                "window": f"odd, max(5, min({SG_WINDOW_CAP}, round(n*{SG_WINDOW_FRAC}))), skipped if too short",
                "mode": "wrap (periodic, closed contours)",
                "applied_to": "the same experiment-20 isolines, before rasterization",
            },
        }
        for dk in decode_keys:
            name = key if dk == "default" else f"{key}_{dk}"
            rec = pack_metrics(name, titles[key][dk], images, dk, extra=extra)
            all_metrics[name] = rec
            save_preds(name, images, dk)
            print("  ", fmt_row(name, rec))
            print("     crops:", {c["id"]: None if c["mean_boundary_iou_all_gt"] is None else round(c["mean_boundary_iou_all_gt"], 3) for c in rec["per_crop"]})

    print("\ncomposing close-ups")
    aligned = {}
    aligned["main_1024_iso"] = compose(
        [
            ("imgsz1024", titles["imgsz1024"]["default"], packs["imgsz1024"], "default"),
            ("roi14", titles["roi14"]["default"], packs["roi14"], "default"),
            ("imgsz1024_iso", titles["imgsz1024"]["iso"], packs["imgsz1024"], "iso"),
        ],
        ISO_DIR / "aligned",
        ISO_DIR / "crops",
    )
    aligned["roi_iso"] = compose(
        [
            ("imgsz1024", titles["imgsz1024"]["default"], packs["imgsz1024"], "default"),
            ("roi14", titles["roi14"]["default"], packs["roi14"], "default"),
            ("roi14_iso", titles["roi14"]["iso"], packs["roi14"], "iso"),
        ],
        ISO_DIR / "aligned-roi-iso",
        ISO_DIR / "crops-roi-iso",
    )
    aligned["savgol_1024"] = compose(
        [
            ("imgsz1024", titles["imgsz1024"]["default"], packs["imgsz1024"], "default"),
            ("imgsz1024_iso", titles["imgsz1024"]["iso"], packs["imgsz1024"], "iso"),
            ("imgsz1024_savgol", titles["imgsz1024"]["savgol"], packs["imgsz1024"], "savgol"),
        ],
        ISO_DIR / "smooth" / "aligned",
        ISO_DIR / "smooth" / "crops",
    )
    aligned["savgol_roi"] = compose(
        [
            ("roi14", titles["roi14"]["default"], packs["roi14"], "default"),
            ("roi14_iso", titles["roi14"]["iso"], packs["roi14"], "iso"),
            ("roi14_savgol", titles["roi14"]["savgol"], packs["roi14"], "savgol"),
        ],
        ISO_DIR / "smooth" / "aligned-roi",
        ISO_DIR / "smooth" / "crops-roi",
    )

    order = [
        "imgsz1024",
        "imgsz1024_iso",
        "imgsz1024_savgol",
        "roi14",
        "roi14_iso",
        "roi14_savgol",
        "proto",
        "proto_iso",
        "proto_savgol",
    ]
    compact = []
    for name in order:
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
            }
        )
        slim = {k: v for k, v in rec.items() if k != "instances"}
        (ISO_DIR / f"metrics-{name}.json").write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "eval_source": "self-written COCO AP on retina_masks=True preds; experiment-8 all-GT Boundary IoU",
        "table": compact,
        "aligned": {k: v for k, v in aligned.items()},
        "savgol": {
            "polyorder": SG_POLYORDER,
            "window_cap": SG_WINDOW_CAP,
            "window_frac": SG_WINDOW_FRAC,
            "mode": "wrap",
        },
    }
    (ISO_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_scale_md(ISO_DIR / "scale-metrics.md", all_metrics, order)
    (ISO_DIR / "scale-metrics.json").write_text(
        json.dumps(
            {
                k: {"title": all_metrics[k]["title"], "boundary": all_metrics[k]["boundary"], "instances": all_metrics[k]["instances"]}
                for k in order
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n===== SUMMARY =====")
    for name in order:
        print(fmt_row(name, all_metrics[name]))
        print("  crops:", {c["id"]: None if c["mean_boundary_iou_all_gt"] is None else round(c["mean_boundary_iou_all_gt"], 3) for c in all_metrics[name]["per_crop"]})
    print("wrote", ISO_DIR)
    print("ISO_EVAL_COMPLETE")


if __name__ == "__main__":
    main()
