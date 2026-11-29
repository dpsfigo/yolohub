#!/usr/bin/env python3
"""Scale-stratified Boundary IoU + HD95/ASSD, and official close-up crop scores.

Reads existing experiment-8-style preds under eval-protocol/preds/ (original
resolution, retina_masks=True). Does not retrain, does not overwrite
eval-protocol/metrics/summary.json or eval-protocol/aligned/.

Usage:
  /opt/miniconda3/envs/yolo/bin/python run_scale_metrics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
sys.path.insert(0, str(EVAL_DIR))

from boundary_iou import DILATION_RATIO, boundary_iou, mask_to_boundary  # noqa: E402
from run_eval_protocol import (  # noqa: E402
    EVAL_DIR as _EVAL,
    MATCH_IOU,
    METHODS,
    greedy_match,
    load_crops,
)
from scale_bins import BIN_NAMES, LARGE_MIN, SMALL_MAX, bin_definition, size_bin  # noqa: E402

# Official close-up / large-object contrast. heavy-head is the best RoI row
# in the training table and is included as an extra reference only.
METHODS_TO_SCORE = ("proto", "roi14", "heavy")

OUT_JSON = EVAL_DIR / "metrics" / "scale-stratified.json"
OUT_MD = EVAL_DIR / "metrics" / "scale-stratified.md"


def _ckdtree():
    try:
        from scipy.spatial import cKDTree  # type: ignore

        return cKDTree
    except Exception:
        return None


CKDTree = _ckdtree()


def boundary_xy(mask: np.ndarray, d: int) -> np.ndarray:
    band = mask_to_boundary(mask, d=d)
    ys, xs = np.where(band > 0)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack([xs, ys], 1).astype(np.float64)


def _min_dists(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """For each point in src, Euclidean distance to the nearest point in dst."""
    if len(src) == 0:
        return np.zeros((0,), dtype=np.float64)
    if len(dst) == 0:
        return np.full((len(src),), np.inf, dtype=np.float64)
    if CKDTree is not None:
        return CKDTree(dst).query(src, k=1)[0].astype(np.float64)
    # Chunked brute force fallback.
    out = np.empty((len(src),), dtype=np.float64)
    step = 512
    for i in range(0, len(src), step):
        sl = src[i : i + step]
        d2 = ((sl[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        out[i : i + step] = np.sqrt(d2.min(1))
    return out


def hd95_assd(gt: np.ndarray, pred: np.ndarray, d: int) -> tuple[float | None, float | None]:
    """HD95 (max of 95th-percentile directed Hausdorff) and ASSD in pixels.

    Boundary points are the Cheng et al. interior boundary band used for BIoU,
    so d is the same per-image width. Empty band on either side → (None, None).
    """
    g = boundary_xy(gt, d)
    p = boundary_xy(pred, d)
    if len(g) == 0 or len(p) == 0:
        return None, None
    d_gp = _min_dists(g, p)
    d_pg = _min_dists(p, g)
    hd95 = float(max(np.percentile(d_gp, 95), np.percentile(d_pg, 95)))
    assd = float(np.concatenate([d_gp, d_pg]).mean())
    return hd95, assd


def mean_or_none(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def score_method(method: str) -> dict:
    pred_dir = EVAL_DIR / "preds" / method
    if not pred_dir.exists():
        raise SystemExit(f"missing preds for {method}: {pred_dir}")
    per_inst = []
    n_gt = 0
    n_matched = 0
    for npz_path in sorted(pred_dir.glob("*.npz")):
        data = np.load(npz_path, allow_pickle=False)
        gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
        pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
        d = int(data["d"]) if "d" in data.files else None
        if d is None:
            # should be present; recover from image shape
            h, w = (gt_masks[0].shape if gt_masks else pred_masks[0].shape)[:2]
            from boundary_iou import boundary_width

            d = boundary_width(h, w)
        matches, unmatched_g, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
        match_map = {gi: (pi, iou) for gi, pi, iou in matches}
        n_gt += len(gt_masks)
        n_matched += len(matches)
        for gi, g in enumerate(gt_masks):
            area = int((g > 0).sum())
            rec = {
                "image": npz_path.name.replace(".npz", ""),
                "gt_index": gi,
                "gt_area": area,
                "bin": size_bin(area),
                "matched": gi in match_map,
                "mask_iou": None,
                "boundary_iou": 0.0,
                "hd95_px": None,
                "assd_px": None,
            }
            if gi in match_map:
                pi, miou = match_map[gi]
                rec["mask_iou"] = float(miou)
                rec["boundary_iou"] = float(boundary_iou(g, pred_masks[pi], d=d))
                hd, assd = hd95_assd(g, pred_masks[pi], d=d)
                rec["hd95_px"] = hd
                rec["assd_px"] = assd
            per_inst.append(rec)

    def summarize(rows: list[dict]) -> dict:
        matched = [r for r in rows if r["matched"]]
        return {
            "n_gt": len(rows),
            "n_matched": len(matched),
            "recall_at_maskiou50": (len(matched) / len(rows)) if rows else None,
            "mean_boundary_iou_all_gt": mean_or_none(r["boundary_iou"] for r in rows),
            "mean_boundary_iou_matched": mean_or_none(r["boundary_iou"] for r in matched),
            "mean_hd95_px_matched": mean_or_none(r["hd95_px"] for r in matched),
            "mean_assd_px_matched": mean_or_none(r["assd_px"] for r in matched),
        }

    by_bin = {b: summarize([r for r in per_inst if r["bin"] == b]) for b in BIN_NAMES}
    return {
        "method": method,
        "title": METHODS[method]["title"],
        "n_gt_total": n_gt,
        "n_matched_total": n_matched,
        "all": summarize(per_inst),
        "by_bin": by_bin,
        "instances": per_inst,
    }


def score_crops(method_summaries: dict) -> list[dict]:
    """Per-crop all-GT Boundary IoU on the experiment-8 fixed close-ups."""
    crops_doc = load_crops()
    rows = []
    for crop in crops_doc["crops"]:
        cid = crop["id"]
        image_name = crop["image"]
        stem = Path(image_name).stem
        x1, y1, x2, y2 = crop["xyxy"]
        item = {"id": cid, "image": image_name, "xyxy": crop["xyxy"], "scores": {}}
        for method in METHODS_TO_SCORE:
            data = np.load(EVAL_DIR / "preds" / method / f"{stem}.npz", allow_pickle=False)
            gt_masks = list(data["gt_masks"]) if data["gt_masks"].shape[0] else []
            pred_masks = list(data["pred_masks"]) if data["pred_masks"].shape[0] else []
            d = int(data["d"])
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
                    bios.append(boundary_iou(g, pred_masks[pi], d=d))
                else:
                    bios.append(0.0)
            item["scores"][method] = {
                "n_gt_in_crop": len(bios),
                "mean_boundary_iou_all_gt": mean_or_none(bios),
            }
        rows.append(item)
    return rows


def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def write_markdown(payload: dict) -> str:
    lines = []
    lines.append("# 尺度分层与近景质量指标")
    lines.append("")
    lines.append("协议可复用，定义见 `scale_bins.py`。本表是新增报表，**没有改写**实验 8 的 `metrics/summary.json`、`aligned/`，也没有改旧表 mAP / 全部 GT 的 Boundary IoU 主列。")
    lines.append("")
    lines.append("## 协议")
    lines.append("")
    lines.append("- 验证集：Matterport balloon-seg val，13 张 / 50 实例，原图像素。")
    lines.append("- 预测：已有 `eval-protocol/preds/`，`predict(retina_masks=True, conf=0.001, iou=0.7, imgsz=640)`。")
    lines.append("- 匹配：贪心一对一 Mask IoU ≥ 0.5；未匹配 GT 的 Boundary IoU 记 0。")
    lines.append("- Boundary IoU：Cheng et al. CVPR 2021 Eq. 1，内边缘带，`d = max(1, round(0.02 × 图像对角线))`（每张全图，不是每个实例）。")
    lines.append("- 尺度分层：按 **GT mask 在原图上的面积** 分箱（COCO 口径）：")
    lines.append(f"  - small：面积 < {SMALL_MAX}（32²）")
    lines.append(f"  - medium：{SMALL_MAX} ≤ 面积 ≤ {LARGE_MIN}（96²）")
    lines.append(f"  - large：面积 > {LARGE_MIN}（96²）")
    lines.append("  - 与实验 8 已有 large 列兼容（val 上 large = 30 / 50）。")
    lines.append("- HD95 / ASSD：仅在匹配成功的实例上、用同一条 Boundary 像素带，单位是像素；未匹配不编造距离。HD95 取两个单方向 95 分位 Hausdorff 的较大值；ASSD 是双向最近邻距离的平均。气球集没有尺寸测量真值，这两项只描述轮廓偏差，不是测量误差。")
    lines.append("- 近景：沿用 `crops.json` 的五张固定裁剪，报裁剪内全部 GT 的 Boundary IoU。")
    lines.append("")
    lines.append("## 全 val，按尺度")
    lines.append("")
    lines.append("| 方法 | 范围 | n_GT | 匹配 | 召回 | BIoU 全部 GT | BIoU 仅匹配 | HD95 仅匹配 (px) | ASSD 仅匹配 (px) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for method in METHODS_TO_SCORE:
        block = payload["methods"][method]
        title = block["title"]
        for scope, rec in [("all", block["all"]), *[(b, block["by_bin"][b]) for b in BIN_NAMES]]:
            lines.append(
                f"| {title} | {scope} | {rec['n_gt']} | {rec['n_matched']} | {fmt(rec['recall_at_maskiou50'])} | "
                f"{fmt(rec['mean_boundary_iou_all_gt'])} | {fmt(rec['mean_boundary_iou_matched'])} | "
                f"{fmt(rec['mean_hd95_px_matched'])} | {fmt(rec['mean_assd_px_matched'])} |"
            )
    lines.append("")
    lines.append("## 固定近景裁剪（全部 GT 的 Boundary IoU）")
    lines.append("")
    # header
    titles = [payload["methods"][m]["title"] for m in METHODS_TO_SCORE]
    lines.append("| 裁剪 | n_GT | " + " | ".join(titles) + " |")
    lines.append("| --- | ---: | " + " | ".join(["---:"] * len(titles)) + " |")
    for crop in payload["closeups"]:
        n = next(iter(crop["scores"].values()))["n_gt_in_crop"]
        cells = [fmt(crop["scores"][m]["mean_boundary_iou_all_gt"]) for m in METHODS_TO_SCORE]
        lines.append(f"| {crop['id']} | {n} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("日期：2026-11-27（Asia/Shanghai）。")
    lines.append("")
    return "\n".join(lines)


def main():
    methods = {}
    for m in METHODS_TO_SCORE:
        print("scoring", m, flush=True)
        methods[m] = score_method(m)
        # drop bulky instance list from printed preview, keep in json
        print("  all", methods[m]["all"], "bins", {k: v for k, v in methods[m]["by_bin"].items()}, flush=True)
    closeups = score_crops(methods)
    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "protocol": {
            "size_bins": bin_definition(),
            "boundary_iou": {
                "paper": "Cheng et al., Boundary IoU, CVPR 2021, Eq. 1",
                "dilation_ratio": DILATION_RATIO,
                "unmatched_gt": 0,
            },
            "distances": {
                "hd95": "max(P95(GT→Pred), P95(Pred→GT)) over interior boundary-band pixels, pixels",
                "assd": "mean of all GT→Pred and Pred→GT nearest-neighbour distances, pixels",
                "reported_on": "matched instances only",
            },
            "closeups": "eval-protocol/crops.json, same five crops as experiment 8",
            "preds": "eval-protocol/preds/<method>/*.npz from retina_masks=True predict",
        },
        "notes": [
            "New report only. Experiment 8 metrics/summary.json and aligned/ were not rewritten.",
            "Old table Mask mAP and all-GT Boundary IoU numbers were not changed.",
            "heavy-head is included as the best RoI training-table row, not as a new experiment.",
        ],
        "methods": methods,
        "closeups": closeups,
    }
    # Strip per-instance arrays from a slim copy? Keep them — useful for later experiments.
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(write_markdown(payload), encoding="utf-8")
    print("WROTE", OUT_JSON)
    print("WROTE", OUT_MD)


if __name__ == "__main__":
    main()
