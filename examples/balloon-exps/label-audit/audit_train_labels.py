#!/usr/bin/env python3
"""Overlay Matterport balloon-seg train GT polygons and flag suspicious edges.

Does not rewrite any label files. Writes images and a JSON inventory under label-audit/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Users/figo/cv/datasets/balloon-seg")
OUT = Path("/Users/figo/cv/yolo26-roi-balloon-exps/label-audit")
SPLIT = "train"

# COCO-style absolute mask-area bins (original image pixels), same as eval protocol.
SMALL_MAX = 32 * 32  # 1024
LARGE_MIN = 96 * 96  # 9216

COLORS = [
    (0, 220, 80),
    (40, 120, 255),
    (255, 80, 40),
    (240, 200, 0),
    (200, 60, 200),
    (0, 200, 200),
    (255, 120, 180),
    (120, 255, 80),
]


def font(size: int):
    for p in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def parse_label(txt: Path, w: int, h: int):
    insts = []
    if not txt.exists():
        return insts
    for i, line in enumerate(txt.read_text().strip().splitlines() or []):
        parts = line.split()
        if len(parts) < 7:
            continue
        nums = list(map(float, parts[1:]))
        xs = np.array(nums[0::2], dtype=np.float64) * w
        ys = np.array(nums[1::2], dtype=np.float64) * h
        pts = np.stack([xs, ys], 1)
        insts.append({"idx": i, "cls": int(float(parts[0])), "pts": pts})
    return insts


def rasterize(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask


def contour_length(mask: np.ndarray) -> float:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0
    return float(sum(cv2.arcLength(c, True) for c in cnts))


def convexity_and_compactness(mask: np.ndarray) -> tuple[float, float, float]:
    area = float(mask.sum())
    peri = contour_length(mask)
    compact = (4.0 * math.pi * area / (peri * peri)) if peri > 0 and area > 0 else 0.0
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return compact, 1.0, 0.0
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull))
    convexity = (area / hull_area) if hull_area > 0 else 1.0
    return compact, convexity, peri


def polygon_self_intersects(pts: np.ndarray) -> bool:
    """Naive segment-intersection test, ignoring shared vertices of adjacent edges."""
    if len(pts) < 4:
        return False
    p = pts
    # Drop a repeated closing vertex if the converter stored the first point twice.
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    n = len(p)
    if n < 4:
        return False

    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def on_seg(a, b, c, eps=1e-9):
        return (
            min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
        )

    def intersects(a, b, c, d):
        o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
        if o1 != o2 and o3 != o4:
            return True
        if o1 == 0 and on_seg(a, b, c):
            return True
        if o2 == 0 and on_seg(a, b, d):
            return True
        if o3 == 0 and on_seg(c, d, a):
            return True
        if o4 == 0 and on_seg(c, d, b):
            return True
        return False

    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 1, n):
            # Skip adjacent edges and any pair that shares a vertex (closed ring).
            vi = {i, (i + 1) % n, j, (j + 1) % n}
            if len(vi) < 4:
                continue
            c, d = p[j], p[(j + 1) % n]
            if intersects(a, b, c, d):
                return True
    return False


def size_bin(area: int) -> str:
    if area < SMALL_MAX:
        return "small"
    if area <= LARGE_MIN:
        return "medium"
    return "large"


def flags_for(rec: dict) -> list[str]:
    flags = []
    if rec["border"]:
        flags.append("touches_border")
    if rec["area"] == 0:
        flags.append("empty_mask")
    if rec["self_intersects"]:
        flags.append("self_intersects")
    if rec["nvert"] < 8:
        flags.append("very_few_vertices")
    if rec["bin"] == "large" and rec["nvert"] < 16:
        flags.append("large_but_coarse_polygon")
    # Balloons should be fairly compact. Very low compactness / convexity is worth a look.
    if rec["bin"] == "large" and rec["compactness"] < 0.70:
        flags.append("low_compactness")
    if rec["bin"] == "large" and rec["convexity"] < 0.92:
        flags.append("low_convexity")
    if rec["bin"] == "small":
        flags.append("tiny_instance")
    return flags


def draw_overlay(im: Image.Image, insts: list[dict], recs: list[dict]) -> Image.Image:
    arr = np.array(im.convert("RGB"))
    overlay = arr.copy()
    for rec, inst in zip(recs, insts):
        color = COLORS[rec["idx"] % len(COLORS)]
        mask = rec["_mask"]
        overlay[mask > 0] = (0.55 * overlay[mask > 0] + 0.45 * np.array(color)).astype(np.uint8)
        pts = np.round(inst["pts"]).astype(np.int32)
        cv2.polylines(overlay, [pts], True, color, 2, cv2.LINE_AA)
        ys, xs = np.where(mask > 0)
        if len(xs):
            cx, cy = int(xs.mean()), int(ys.mean())
            cv2.putText(
                overlay,
                f"#{rec['idx']} {rec['bin'][0].upper()} {rec['area']}",
                (max(2, cx - 40), max(16, cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                f"#{rec['idx']} {rec['bin'][0].upper()} {rec['area']}",
                (max(2, cx - 40), max(16, cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    out = Image.fromarray(overlay)
    bar_h = 36
    canvas = Image.new("RGB", (out.width, out.height + bar_h), (20, 20, 20))
    canvas.paste(out, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    nflag = sum(1 for r in recs if r["flags"])
    title = (
        f"{recs[0]['image'] if recs else ''}  |  {im.width}x{im.height}  |  "
        f"{len(recs)} inst  |  flagged={nflag}  |  green/color = GT fill+contour"
    )
    draw.text((8, 8), title, fill=(240, 240, 240), font=font(18))
    return canvas


def shrink(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    s = min(1.0, max_side / max(w, h))
    if s < 1:
        return im.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
    return im


def main():
    (OUT / "overlays").mkdir(parents=True, exist_ok=True)
    (OUT / "overlays-sm").mkdir(parents=True, exist_ok=True)
    (OUT / "large-crops").mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)

    img_dir = ROOT / "images" / SPLIT
    lbl_dir = ROOT / "labels" / SPLIT
    inventory = []
    thumbs = []  # (thumb_image, name, nflag)

    for img_p in sorted(img_dir.iterdir()):
        if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        im = Image.open(img_p).convert("RGB")
        w, h = im.size
        insts = parse_label(lbl_dir / f"{img_p.stem}.txt", w, h)
        recs = []
        for inst in insts:
            mask = rasterize(inst["pts"], w, h)
            area = int(mask.sum())
            compact, convexity, peri = convexity_and_compactness(mask)
            ys, xs = np.where(mask > 0)
            if len(xs):
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                border = x1 == 0 or y1 == 0 or x2 == w or y2 == h
            else:
                x1 = y1 = x2 = y2 = 0
                border = False
            rec = {
                "split": SPLIT,
                "image": img_p.name,
                "idx": inst["idx"],
                "w": w,
                "h": h,
                "area": area,
                "rel_area": area / float(w * h),
                "box": [x1, y1, x2, y2],
                "box_area": (x2 - x1) * (y2 - y1),
                "nvert": int(len(inst["pts"])),
                "border": border,
                "compactness": round(compact, 4),
                "convexity": round(convexity, 4),
                "perimeter": round(peri, 2),
                "self_intersects": polygon_self_intersects(inst["pts"]),
                "bin": size_bin(area),
                "_mask": mask,
            }
            rec["flags"] = flags_for(rec)
            recs.append(rec)

        overlay = draw_overlay(im, insts, recs)
        overlay_sm = shrink(overlay, 1280)
        overlay_sm.save(OUT / "overlays-sm" / f"{img_p.stem}.jpg", quality=90)
        # keep a slightly larger copy for inspection
        shrink(overlay, 2000).save(OUT / "overlays" / f"{img_p.stem}.jpg", quality=90)

        # large-instance close-ups
        for rec, inst in zip(recs, insts):
            if rec["bin"] != "large" and "low_compactness" not in rec["flags"] and "low_convexity" not in rec["flags"]:
                continue
            x1, y1, x2, y2 = rec["box"]
            pad = int(0.08 * max(x2 - x1, y2 - y1, 32))
            xa, ya = max(0, x1 - pad), max(0, y1 - pad)
            xb, yb = min(w, x2 + pad), min(h, y2 + pad)
            crop = np.array(im)[ya:yb, xa:xb].copy()
            pts = inst["pts"] - np.array([xa, ya])
            color = COLORS[rec["idx"] % len(COLORS)]
            cv2.polylines(crop, [np.round(pts).astype(np.int32)], True, color, 2, cv2.LINE_AA)
            flag = "F" if rec["flags"] else "ok"
            cv2.putText(
                crop,
                f"#{rec['idx']} {rec['bin']} A={rec['area']} C={rec['compactness']:.2f} X={rec['convexity']:.2f} {flag}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            crop_im = shrink(Image.fromarray(crop), 800)
            crop_im.save(OUT / "large-crops" / f"{img_p.stem}__{rec['idx']}.jpg", quality=90)

        thumb = shrink(overlay, 420)
        thumbs.append((thumb, img_p.name, sum(1 for r in recs if r["flags"]), len(recs)))

        for rec in recs:
            rec.pop("_mask", None)
            inventory.append(rec)

    # contact sheets, 6 columns, ~10 images per sheet
    cols = 6
    per_sheet = 12
    font_s = font(16)
    for s in range(0, len(thumbs), per_sheet):
        chunk = thumbs[s : s + per_sheet]
        tw, th = chunk[0][0].size
        rows = math.ceil(len(chunk) / cols)
        header = 28
        canvas = Image.new("RGB", (cols * tw + 8, rows * (th + header) + 8), (30, 30, 30))
        draw = ImageDraw.Draw(canvas)
        for i, (thumb, name, nflag, ninst) in enumerate(chunk):
            r, c = divmod(i, cols)
            x, y = 4 + c * tw, 4 + r * (th + header)
            canvas.paste(thumb, (x, y + header))
            label = f"{name}  n={ninst}  flag={nflag}"
            draw.text((x + 4, y + 4), label, fill=(255, 220, 80) if nflag else (230, 230, 230), font=font_s)
        outp = OUT / "sheets" / f"train_sheet_{s // per_sheet + 1:02d}.jpg"
        canvas.save(outp, quality=88)
        print("wrote", outp)

    # summary json
    areas = [r["area"] for r in inventory]
    summary = {
        "dataset": "Matterport balloon-seg",
        "split": "train",
        "n_images": len({r["image"] for r in inventory}),
        "n_instances": len(inventory),
        "size_bins": {
            "definition": "COCO-style absolute GT mask area in original image pixels",
            "small": f"area < {SMALL_MAX} (32^2)",
            "medium": f"{SMALL_MAX} <= area <= {LARGE_MIN} (96^2)",
            "large": f"area > {LARGE_MIN} (96^2)",
            "counts": {
                "small": sum(r["bin"] == "small" for r in inventory),
                "medium": sum(r["bin"] == "medium" for r in inventory),
                "large": sum(r["bin"] == "large" for r in inventory),
            },
        },
        "n_flagged_instances": sum(1 for r in inventory if r["flags"]),
        "n_flagged_images": len({r["image"] for r in inventory if r["flags"]}),
        "flag_counts": {},
        "instances": inventory,
    }
    from collections import Counter

    c = Counter(f for r in inventory for f in r["flags"])
    summary["flag_counts"] = dict(c)
    (OUT / "inventory.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("instances", len(inventory), "flagged", summary["n_flagged_instances"], "images", summary["n_flagged_images"])
    print("flags", dict(c))


if __name__ == "__main__":
    main()
