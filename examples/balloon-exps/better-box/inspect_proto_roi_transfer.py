#!/usr/bin/env python3
"""Inspect whether balloon proto best.pt weights can initialize a default RoI 14/28 model."""
import os
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

ROOT = Path("/Users/figo/cv/yolohub-roi-better-box")
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import SegmentationModel
import ultralytics

print("ultralytics", ultralytics.__file__, flush=True)

PROTO = "/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt"
ckpt = torch.load(PROTO, map_location="cpu", weights_only=False)
print("ckpt keys", list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt), flush=True)
for k in ("epoch", "best_fitness", "date", "version"):
    if isinstance(ckpt, dict) and k in ckpt:
        print(k, ckpt[k], flush=True)
if isinstance(ckpt, dict) and "train_args" in ckpt:
    v = ckpt["train_args"]
    keys = ("model", "data", "epochs", "imgsz", "batch", "device", "optimizer", "pretrained", "name", "project")
    print("train_args", {kk: v.get(kk) for kk in keys if isinstance(v, dict)}, flush=True)

src_model = ckpt.get("ema") or ckpt.get("model") if isinstance(ckpt, dict) else None
print("src type", type(src_model), flush=True)
print("src nc", getattr(src_model, "nc", None), "names", getattr(src_model, "names", None), flush=True)
head = src_model.model[-1] if hasattr(src_model, "model") else None
print("src head", type(head).__name__, "nc", getattr(head, "nc", None), "nl", getattr(head, "nl", None), flush=True)
print("src n_modules", len(src_model.model) if hasattr(src_model, "model") else None, flush=True)

roi80 = YOLO("yolo26n-seg-roi.yaml")
h80 = roi80.model.model[-1]
print("roi80 head", type(h80).__name__, "nc", h80.nc, "roi", h80.roi_size, "mask", h80.mask_size, "nl", h80.nl, flush=True)
print("roi80 n params", sum(p.numel() for p in roi80.model.parameters()), flush=True)

csd = src_model.float().state_dict()
dst80 = roi80.model.state_dict()


def classify(name):
    if name.startswith("model."):
        rest = name[len("model."):]
        idx = rest.split(".", 1)[0]
        if idx.isdigit():
            i = int(idx)
            if i < 23:
                return "backbone_neck"
            after = rest.split(".", 1)[1] if "." in rest else ""
            top = after.split(".")[0]
            if top in {"cv2", "one2one_cv2"}:
                return "detect_box"
            if top in {"cv3", "one2one_cv3"}:
                return "detect_cls"
            if top in {"cv4", "one2one_cv4", "proto"}:
                return "proto_mask"
            if top in {"roi_proj", "mask_head"}:
                return "roi_mask"
            return f"head_other:{top}"
    return "other"


def compare(csd, dsd, label):
    transferred, shape_mismatch = [], []
    src_keys, dst_keys = set(csd), set(dsd)
    for k in sorted(src_keys & dst_keys):
        if csd[k].shape == dsd[k].shape:
            transferred.append(k)
        else:
            shape_mismatch.append((k, tuple(csd[k].shape), tuple(dsd[k].shape)))
    skipped_src = sorted(src_keys - dst_keys)
    skipped_dst = sorted(dst_keys - src_keys)
    print(f"\n======= {label} =======", flush=True)
    print(f"src tensors {len(csd)} dst tensors {len(dsd)}", flush=True)
    print(f"transferred {len(transferred)} shape_mismatch {len(shape_mismatch)}", flush=True)
    print(f"src-only {len(skipped_src)} dst-only {len(skipped_dst)}", flush=True)

    def bucket(keys, is_tuple=False):
        b = defaultdict(int)
        for item in keys:
            k = item[0] if is_tuple else item
            b[classify(k)] += 1
        return dict(b)

    print("transferred by group", bucket(transferred), flush=True)
    print("shape_mismatch by group", bucket(shape_mismatch, True), flush=True)
    print("src-only by group", bucket(skipped_src), flush=True)
    print("dst-only by group", bucket(skipped_dst), flush=True)
    if shape_mismatch:
        print("shape mismatches:", flush=True)
        for row in shape_mismatch:
            print(" ", row, flush=True)
    print("src-only:", flush=True)
    for k in skipped_src:
        print(" ", k, tuple(csd[k].shape), flush=True)
    print("dst-only:", flush=True)
    for k in skipped_dst:
        print(" ", k, tuple(dsd[k].shape), flush=True)
    return transferred


compare(csd, dst80, "proto (nc=1) vs RoI yaml (nc=80)")

src_yaml = deepcopy(roi80.model.yaml)
print("\nroi80 yaml nc", src_yaml.get("nc"), "scale", src_yaml.get("scale"), "ch", src_yaml.get("ch"), flush=True)
src_yaml["nc"] = 1
m1 = SegmentationModel(src_yaml, ch=src_yaml.get("ch", 3), nc=1, verbose=False)
h1 = m1.model[-1]
print(
    "roi1 head", type(h1).__name__, "nc", h1.nc, "roi", h1.roi_size, "mask", h1.mask_size,
    "nl", h1.nl, "n_params", sum(p.numel() for p in m1.parameters()),
    flush=True,
)
compare(csd, m1.state_dict(), "proto (nc=1) vs RoI rebuilt (nc=1)")

dst1 = m1.state_dict()
for group in ("detect_box", "detect_cls", "backbone_neck", "roi_mask"):
    keys = [k for k in dst1 if classify(k) == group]
    ok = all(k in csd and csd[k].shape == dst1[k].shape for k in keys) if group != "roi_mask" else None
    print(f"{group}: n={len(keys)} all_transferable={ok}", flush=True)
print("DONE", flush=True)
