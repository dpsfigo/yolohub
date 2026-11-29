#!/usr/bin/env python3
"""Convert balloon-seg YOLO-seg polygons to COCO instance JSON for MMDetection."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

DATA_ROOT = Path("/Users/figo/cv/datasets/balloon-seg")
OUT_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/solov2/annotations")
SPLITS = {"train": 61, "val": 13}
EXPECTED_INST = {"train": 255, "val": 50}


def _polygon_area(xs, ys) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        j = (i + 1) % n
        acc += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(acc) / 2.0


def convert_split(split: str) -> dict:
    img_dir = DATA_ROOT / "images" / split
    lab_dir = DATA_ROOT / "labels" / split
    images = []
    anns = []
    img_id = 1
    ann_id = 1
    paths = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(paths) != SPLITS[split]:
        raise SystemExit(f"{split}: expected {SPLITS[split]} images, found {len(paths)}")
    for path in paths:
        with Image.open(path) as im:
            w, h = im.size
        images.append(
            {
                "id": img_id,
                "file_name": path.name,
                "width": w,
                "height": h,
            }
        )
        label = lab_dir / f"{path.stem}.txt"
        if not label.is_file():
            raise SystemExit(f"missing label: {label}")
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            cls = int(float(parts[0]))
            if cls != 0:
                raise SystemExit(f"unexpected class {cls} in {label}")
            coords = [float(x) for x in parts[1:]]
            if len(coords) < 6 or len(coords) % 2:
                raise SystemExit(f"bad polygon in {label}: {len(coords)} values")
            xs = [coords[i] * w for i in range(0, len(coords), 2)]
            ys = [coords[i] * h for i in range(1, len(coords), 2)]
            # clip to image
            xs = [min(max(x, 0.0), w - 1e-3) for x in xs]
            ys = [min(max(y, 0.0), h - 1e-3) for y in ys]
            poly = []
            for x, y in zip(xs, ys):
                poly.extend([float(x), float(y)])
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            bw, bh = x1 - x0, y1 - y0
            area = _polygon_area(xs, ys)
            if area <= 0 or bw <= 0 or bh <= 0:
                continue
            anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": [poly],
                    "area": float(area),
                    "bbox": [float(x0), float(y0), float(bw), float(bh)],
                    "iscrowd": 0,
                }
            )
            ann_id += 1
        img_id += 1
    n_exp = EXPECTED_INST[split]
    if len(anns) != n_exp:
        raise SystemExit(f"{split}: expected {n_exp} instances, found {len(anns)}")
    return {
        "info": {
            "description": f"Matterport balloon-seg {split} converted from YOLO-seg polygons",
            "year": 2026,
        },
        "licenses": [],
        "images": images,
        "annotations": anns,
        "categories": [{"id": 1, "name": "balloon", "supercategory": "object"}],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        coco = convert_split(split)
        out = OUT_DIR / f"instances_{split}.json"
        out.write_text(json.dumps(coco), encoding="utf-8")
        print(
            f"WROTE {out}  images={len(coco['images'])}  instances={len(coco['annotations'])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
