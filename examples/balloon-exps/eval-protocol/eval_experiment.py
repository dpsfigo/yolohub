#!/usr/bin/env python3
"""Score one new official-proto (or compatible) checkpoint with the experiment-8 protocol.

Writes metrics, retina preds, five aligned close-up crops, and scale-stratified
tables into --out-dir only. Never rewrites:

  eval-protocol/aligned/
  eval-protocol/metrics/summary.json
  eval-protocol/metrics/scale-stratified.json
  eval-protocol/metrics/scale-stratified.md

Optionally also writes a copy of the per-method JSON / npz under
eval-protocol/metrics/<method>.json and eval-protocol/preds/<method>/,
which are the new method's own files (not the experiment-8 originals).

Usage (after a 1024 proto train, from the yolo env):

  /opt/miniconda3/envs/yolo/bin/python eval_experiment.py \\
      --method boundary --title "官方 proto 1024 + 边界损失" \\
      --worktree /Users/figo/cv/yolohub-boundary-loss \\
      --weights /Users/figo/cv/yolohub-boundary-loss/runs/segment/balloon-proto-boundary-1024/weights/best.pt \\
      --imgsz 1024 \\
      --out-dir /Users/figo/cv/yolo26-roi-balloon-exps/boundary-loss \\
      --compose-with proto imgsz1024 \\
      --compose-titles "官方 proto,官方 proto 1024,官方 proto 1024 + 边界损失"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
sys.path.insert(0, str(EVAL_DIR))

from boundary_iou import DILATION_RATIO, boundary_iou, mask_to_boundary  # noqa: E402
from run_eval_protocol import (  # noqa: E402
    IMG_DIR,
    MATCH_IOU,
    METHODS,
    VIS_CONF,
    draw_overlay,
    greedy_match,
    image_d,
    list_val_images,
    load_crops,
    load_gt_masks,
)
from run_scale_metrics import (  # noqa: E402
    CKDTree,
    _min_dists,
    boundary_xy,
    hd95_assd,
)
from scale_bins import BIN_NAMES, bin_definition, size_bin  # noqa: E402

OFFICIAL_FORBIDDEN = [
    EVAL_DIR / "aligned",
    EVAL_DIR / "metrics" / "summary.json",
    EVAL_DIR / "metrics" / "scale-stratified.json",
    EVAL_DIR / "metrics" / "scale-stratified.md",
]


def _assert_not_official(path: Path) -> None:
    resolved = path.resolve()
    for forbidden in OFFICIAL_FORBIDDEN:
        forb = forbidden.resolve()
        if resolved == forb or (forb.is_dir() and forb in resolved.parents):
            raise SystemExit(f"refusing to write official experiment-8 path: {path}")


def _font(size=18):
    for p in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def prepare_yolo(worktree: Path):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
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


def run_predict(YOLO, weights: Path, imgsz: int, pred_dir: Path, method: str):
    pred_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    results = model.predict(
        source=str(IMG_DIR),
        imgsz=imgsz,
        device="mps",
        workers=0,
        conf=0.001,
        iou=0.7,
        max_det=300,
        retina_masks=True,
        stream=False,
        verbose=True,
        save=False,
        project=str(pred_dir.parent),
        name=f"_ultralytics_{method}",
        exist_ok=True,
    )
    return results


def score_results(results, method: str, title: str, weights: Path, worktree: Path, imgsz: int):
    per_image = []
    all_gt_biou, all_matched_biou = [], []
    all_gt_miou, all_matched_miou = [], []
    large_gt_biou = []
    n_gt_total = n_matched = n_large = n_large_matched = 0
    pred_index = {}

    from run_eval_protocol import LARGE_AREA

    for r in results:
        path = Path(r.path)
        stem = path.stem
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        d = image_d(h, w)
        gt_masks, gt_areas, gt_boxes = load_gt_masks(stem, w, h)
        n_gt_total += len(gt_masks)

        pred_masks, pred_conf, pred_boxes = [], [], []
        if r.masks is not None and r.boxes is not None and len(r.masks) > 0:
            mdata = r.masks.data.detach().cpu().numpy()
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
                if any(g == gi for g, _, _ in matches):
                    n_large_matched += 1

        pred_index[stem] = {
            "pred_masks": np.stack(pred_masks) if pred_masks else np.zeros((0, h, w), dtype=np.uint8),
            "pred_conf": np.array(pred_conf, dtype=np.float32),
            "pred_boxes": np.array(pred_boxes, dtype=np.float32) if pred_boxes else np.zeros((0, 4), dtype=np.float32),
            "gt_masks": np.stack(gt_masks) if gt_masks else np.zeros((0, h, w), dtype=np.uint8),
            "gt_areas": np.array(gt_areas, dtype=np.int64),
            "d": int(d),
            "width": w,
            "height": h,
        }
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
            f"matched={len(matches)} BIoU_all={per_image[-1]['mean_boundary_iou_all_gt']}",
            flush=True,
        )

    def mean_or_none(xs):
        return float(np.mean(xs)) if len(xs) else None

    summary = {
        "method": method,
        "title": title,
        "weights": str(weights),
        "code_tree": str(worktree),
        "dataset": "Matterport balloon-seg",
        "split": "val",
        "n_images": 13,
        "n_gt_instances": n_gt_total,
        "matching": "greedy one-to-one Mask IoU >= 0.5; unmatched GT count as Boundary IoU = 0",
        "mask_resolution": "original image pixels via predict(retina_masks=True)",
        "predict_settings": {
            "imgsz": imgsz,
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
            "dilation_ratio": DILATION_RATIO,
            "d": "max(1, round(0.02 * image_diagonal)); official API default; d is per image, not per instance",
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
    return summary, pred_index


def save_preds(pred_index: dict, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    _assert_not_official(dest)
    for stem, payload in pred_index.items():
        np.savez_compressed(dest / f"{stem}.npz", **{k: v for k, v in payload.items() if k != "gt_areas"})


def load_existing_preds(method: str) -> dict:
    folder = EVAL_DIR / "preds" / method
    out = {}
    if not folder.is_dir():
        raise SystemExit(f"missing existing preds for compose baseline {method}: {folder}")
    for p in sorted(folder.glob("*.npz")):
        data = np.load(p)
        out[p.stem] = {k: data[k] for k in data.files}
    return out


def crop_biou(pred_index: dict, crop) -> float:
    """All-GT Boundary IoU inside one experiment-8 close-up crop."""
    stem = Path(crop["image"]).stem
    item = pred_index[stem]
    x1, y1, x2, y2 = [int(v) for v in crop["xyxy"]]
    gt = item["gt_masks"]
    pred = item["pred_masks"]
    d = int(item["d"] if not hasattr(item["d"], "item") else item["d"].item())
    gt_c = []
    areas = []
    for g in gt:
        g = g[y1:y2, x1:x2]
        if int(g.sum()) == 0:
            continue
        gt_c.append(g)
        areas.append(int(g.sum()))
    pred_c = [p[y1:y2, x1:x2] for p in pred] if len(pred) else []
    if not gt_c:
        return float("nan")
    matches, _, _ = greedy_match(gt_c, pred_c, MATCH_IOU)
    bios = [0.0] * len(gt_c)
    for gi, pi, _ in matches:
        bios[gi] = boundary_iou(gt_c[gi], pred_c[pi], d=d)
    return float(np.mean(bios))


def scale_report(method: str, title: str, pred_index: dict, closeups: list, out_json: Path, out_md: Path, baselines: dict):
    """Write scale-stratified BIoU / HD95 / ASSD for this method plus already-scored baselines.

    `baselines` maps method name -> (title, pred_index). Official scale-stratified files are not written.
    """
    _assert_not_official(out_json)
    _assert_not_official(out_md)

    def score_one(name, title_, index):
        rows = {b: [] for b in BIN_NAMES}
        all_rows = []
        for stem, item in index.items():
            gt_masks = item["gt_masks"]
            pred_masks = item["pred_masks"]
            d = int(item["d"] if not hasattr(item["d"], "item") else item["d"].item())
            matches, _, _ = greedy_match(list(gt_masks), list(pred_masks) if len(pred_masks) else [], MATCH_IOU)
            match_map = {g: p for g, p, _ in matches}
            for gi, g in enumerate(gt_masks):
                area = int(g.sum())
                bname = size_bin(area)
                matched = gi in match_map
                biou = boundary_iou(g, pred_masks[match_map[gi]], d=d) if matched else 0.0
                hd = assd = None
                if matched:
                    hd, assd = hd95_assd(g, pred_masks[match_map[gi]], d)
                rec = {
                    "area": area,
                    "matched": matched,
                    "boundary_iou": biou,
                    "hd95": hd,
                    "assd": assd,
                }
                rows[bname].append(rec)
                all_rows.append(rec)

        def pack(recs):
            n = len(recs)
            n_m = sum(1 for r in recs if r["matched"])
            bios_all = [r["boundary_iou"] for r in recs]
            bios_m = [r["boundary_iou"] for r in recs if r["matched"]]
            hd = [r["hd95"] for r in recs if r["matched"] and r["hd95"] is not None]
            assd = [r["assd"] for r in recs if r["matched"] and r["assd"] is not None]
            return {
                "n_gt": n,
                "n_matched": n_m,
                "recall_at_maskiou50": (n_m / n) if n else None,
                "mean_boundary_iou_all_gt": float(np.mean(bios_all)) if bios_all else None,
                "mean_boundary_iou_matched": float(np.mean(bios_m)) if bios_m else None,
                "mean_hd95_px_matched": float(np.mean(hd)) if hd else None,
                "mean_assd_px_matched": float(np.mean(assd)) if assd else None,
            }

        bins = {b: pack(rows[b]) for b in BIN_NAMES}
        return {
            "method": name,
            "title": title_,
            "n_gt_total": len(all_rows),
            "n_matched_total": sum(1 for r in all_rows if r["matched"]),
            "all": pack(all_rows),
            "bins": bins,
        }

    methods = {}
    order = []
    for name, (title_, index) in baselines.items():
        methods[name] = score_one(name, title_, index)
        order.append(name)
    methods[method] = score_one(method, title, pred_index)
    order.append(method)

    crop_rows = []
    for crop in closeups:
        row = {"crop": crop["id"], "n_gt": None}
        # n_gt from first available
        for name, (title_, index) in list(baselines.items()) + [(method, (title, pred_index))]:
            stem = Path(crop["image"]).stem
            if stem in index:
                # recount GT in crop
                item = index[stem]
                x1, y1, x2, y2 = [int(v) for v in crop["xyxy"]]
                n_gt = sum(int(g[y1:y2, x1:x2].sum()) > 0 for g in item["gt_masks"])
                row["n_gt"] = n_gt
                break
        for name, (title_, index) in list(baselines.items()) + [(method, (title, pred_index))]:
            row[name] = crop_biou(index, crop)
        crop_rows.append(row)

    payload = {
        "dataset": "Matterport balloon-seg val, 13 images / 50 instances",
        "protocol": bin_definition(),
        "notes": [
            "New report only. Experiment 8 metrics/summary.json, aligned/, and scale-stratified.* were not rewritten.",
        ],
        "methods": methods,
        "closeups": crop_rows,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def fmt(v, nd=3):
        return "—" if v is None else f"{v:.{nd}f}"

    lines = [
        "# 尺度分层与近景质量指标",
        "",
        "本表写在本次实验目录，**没有改写**实验 8 的 `metrics/summary.json`、`aligned/` 和官方 `scale-stratified.*`。",
        "",
        "## 全 val，按尺度",
        "",
        "| 方法 | 范围 | n_GT | 匹配 | 召回 | BIoU 全部 GT | BIoU 仅匹配 | HD95 仅匹配 (px) | ASSD 仅匹配 (px) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in order:
        m = methods[name]
        title_ = m["title"]
        for scope, rec in [("all", m["all"]), *[(b, m["bins"][b]) for b in BIN_NAMES]]:
            lines.append(
                f"| {title_} | {scope} | {rec['n_gt']} | {rec['n_matched']} | {fmt(rec['recall_at_maskiou50'])} "
                f"| {fmt(rec['mean_boundary_iou_all_gt'])} | {fmt(rec['mean_boundary_iou_matched'])} "
                f"| {fmt(rec['mean_hd95_px_matched'])} | {fmt(rec['mean_assd_px_matched'])} |"
            )
    header = "| 裁剪 | n_GT | " + " | ".join(methods[n]["title"] for n in order) + " |"
    sep = "| --- | ---: | " + " | ".join(["---:"] * len(order)) + " |"
    lines += ["", "## 固定近景裁剪（全部 GT 的 Boundary IoU）", "", header, sep]
    for row in crop_rows:
        cells = " | ".join(fmt(row[n]) for n in order)
        lines.append(f"| {row['crop']} | {row['n_gt']} | {cells} |")
    lines += ["", "日期：按本次评测写入（Asia/Shanghai）。", ""]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("WROTE", out_json)
    print("WROTE", out_md)
    return payload


def compose_aligned(out_dir: Path, method: str, title: str, pred_index: dict, compose_with: list[str], titles: list[str], crops):
    aligned = out_dir / "aligned"
    crops_dir = out_dir / "crops"
    aligned.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    _assert_not_official(aligned)
    _assert_not_official(crops_dir)

    columns = []
    # compose_with baselines first, then this method
    for m in compose_with:
        if m not in METHODS and m != method:
            # still allow known pred folders
            pass
        columns.append((m, METHODS.get(m, {}).get("title", m)))
    columns.append((method, title))
    if titles and len(titles) == len(columns):
        columns = [(columns[i][0], titles[i]) for i in range(len(columns))]

    indices = {}
    for m, _t in columns:
        if m == method:
            indices[m] = pred_index
        else:
            indices[m] = load_existing_preds(m)

    font = _font(20)
    for crop in crops:
        name = crop["id"]
        stem = Path(crop["image"]).stem
        x1, y1, x2, y2 = [int(v) for v in crop["xyxy"]]
        img = np.array(Image.open(IMG_DIR / crop["image"]).convert("RGB"))
        panels = []
        for m, t in columns:
            item = indices[m][stem]
            overlay = draw_overlay(
                img,
                list(item["pred_masks"]) if len(item["pred_masks"]) else [],
                list(item["pred_conf"]) if "pred_conf" in item else [],
                list(item["gt_masks"]),
                (x1, y1, x2, y2),
                vis_conf=VIS_CONF,
            )
            panel = Image.fromarray(overlay)
            # caption bar
            bar_h = 36
            canvas = Image.new("RGB", (panel.width, panel.height + bar_h), (255, 255, 255))
            canvas.paste(panel, (0, bar_h))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 6), t, fill=(0, 0, 0), font=font)
            panels.append(canvas)
            # also save this method's single crop
            if m == method:
                crop_path = crops_dir / f"{name}.jpg"
                panel.save(crop_path, quality=90)

        w = sum(p.width for p in panels)
        h = max(p.height for p in panels)
        sheet = Image.new("RGB", (w, h), (255, 255, 255))
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width
        out = aligned / f"{name}.jpg"
        sheet.save(out, quality=90)
        print("WROTE", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--worktree", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--compose-with", nargs="*", default=["proto", "imgsz1024"])
    parser.add_argument("--compose-titles", type=str, default="", help="comma-separated titles, including this method last")
    parser.add_argument("--also-copy-protocol-preds", action="store_true", help="also write eval-protocol/preds/<method> and metrics/<method>.json (not official exp-8 files)")
    args = parser.parse_args()

    if not args.weights.is_file():
        raise SystemExit(f"missing weights: {args.weights}")
    if not args.worktree.is_dir():
        raise SystemExit(f"missing worktree: {args.worktree}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _assert_not_official(args.out_dir)

    YOLO = prepare_yolo(args.worktree)
    results = run_predict(YOLO, args.weights, args.imgsz, args.out_dir / "preds", args.method)
    summary, pred_index = score_results(results, args.method, args.title, args.weights, args.worktree, args.imgsz)

    metrics_path = args.out_dir / f"metrics-{args.method}.json"
    _assert_not_official(metrics_path)
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WROTE", metrics_path, flush=True)
    save_preds(pred_index, args.out_dir / "preds")

    if args.also_copy_protocol_preds:
        proto_pred = EVAL_DIR / "preds" / args.method
        proto_json = EVAL_DIR / "metrics" / f"{args.method}.json"
        _assert_not_official(proto_pred)
        _assert_not_official(proto_json)
        if proto_json.name in {"summary.json", "scale-stratified.json"}:
            raise SystemExit("refusing to overwrite official metric filenames")
        save_preds(pred_index, proto_pred)
        proto_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", proto_json, flush=True)

    crops = load_crops()["crops"]
    baselines = {}
    for m in args.compose_with:
        baselines[m] = (METHODS.get(m, {}).get("title", m), load_existing_preds(m))
    scale_report(
        args.method,
        args.title,
        pred_index,
        crops,
        args.out_dir / "scale-metrics.json",
        args.out_dir / "scale-metrics.md",
        baselines,
    )
    titles = [t.strip() for t in args.compose_titles.split(",")] if args.compose_titles else []
    compose_aligned(args.out_dir, args.method, args.title, pred_index, args.compose_with, titles, crops)

    close = {row["crop"]: None for row in []}
    # print close-up BIoU for the new method
    print("CLOSE-UPS", flush=True)
    for crop in crops:
        v = crop_biou(pred_index, crop)
        print(f"  {crop['id']}: {v:.4f}", flush=True)
    print("SUMMARY", json.dumps(summary["metrics"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
