# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
# Preprocess follows official MMDetection RTMDet-Ins test/train pipelines
# (Apache 2.0), not YOLO letterbox, so experiment 31 weights can be compared
# bit-for-bit on the same 101-point protocol.
"""YOLO-seg yaml/polygon adapter + official keep-ratio resize and pad."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .structures import InstanceData

PAD_VALUE = 114


def rescale_size(old_size, scale):
    """Official mmcv.image.geometric.rescale_size + _scale_size (w, h)."""
    w, h = old_size
    if isinstance(scale, (float, int)):
        scale_factor = float(scale)
    else:
        max_long_edge = max(scale)
        max_short_edge = min(scale)
        scale_factor = min(max_long_edge / max(h, w), max_short_edge / min(h, w))
    new_w = int(w * float(scale_factor) + 0.5)
    new_h = int(h * float(scale_factor) + 0.5)
    return (new_w, new_h), scale_factor


def resize_keep_ratio(img_bgr: np.ndarray, scale=(1024, 1024)):
    h, w = img_bgr.shape[:2]
    (new_w, new_h), _ = rescale_size((w, h), scale)
    if (new_w, new_h) != (w, h):
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    w_scale = new_w / w
    h_scale = new_h / h
    return img_bgr, (w_scale, h_scale), (h, w), (new_h, new_w)


def pad_to_size(img_bgr: np.ndarray, size=(1024, 1024), pad_val=PAD_VALUE):
    """Official-style bottom/right pad (not YOLO center letterbox)."""
    # Official Pad size=(W, H).
    if isinstance(size, int):
        tw = th = size
    else:
        tw, th = size
    h, w = img_bgr.shape[:2]
    canvas = np.full((th, tw, img_bgr.shape[2]), pad_val, dtype=img_bgr.dtype)
    canvas[:h, :w] = img_bgr
    return canvas, (th, tw)


def preprocess_image(img_bgr: np.ndarray, scale=(1024, 1024), pad_size=(1024, 1024)):
    """Official test pipeline: Resize keep_ratio + Pad, return BGR 0-255 + meta."""
    resized, scale_factor, ori_shape, img_shape = resize_keep_ratio(img_bgr, scale=scale)
    padded, pad_shape = pad_to_size(resized, size=pad_size)
    meta = {
        "ori_shape": ori_shape,  # (h, w)
        "img_shape": img_shape,  # resized, before pad (h, w)
        "pad_shape": pad_shape,  # (h, w)
        "scale_factor": (float(scale_factor[0]), float(scale_factor[1])),
    }
    return padded, meta


def load_yolo_seg_yaml(yaml_path: str | Path) -> dict:
    yaml_path = Path(yaml_path)
    try:
        import yaml
        data = yaml.safe_load(yaml_path.read_text())
    except Exception:
        data = _parse_simple_yaml(yaml_path)
    root = Path(data.get("path") or yaml_path.parent)
    names = data.get("names") or {0: "object"}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    elif isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
    return {
        "path": root,
        "train": data.get("train", "images/train"),
        "val": data.get("val", "images/val"),
        "names": names,
        "nc": int(data.get("nc") or len(names)),
    }


def _parse_simple_yaml(path: Path) -> dict:
    data = {}
    names = {}
    in_names = False
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.strip().startswith("names:"):
            in_names = True
            rest = line.split(":", 1)[1].strip()
            if rest:
                in_names = False
            continue
        if in_names and ":" in line:
            k, v = line.strip().split(":", 1)
            names[int(k.strip())] = v.strip()
            continue
        if ":" in line and not line.startswith(" "):
            in_names = False
            k, v = line.split(":", 1)
            data[k.strip()] = v.strip()
    if names:
        data["names"] = names
    return data


def list_image_label_pairs(root: Path, split_rel: str) -> list[tuple[Path, Path]]:
    img_dir = root / split_rel if not Path(split_rel).is_absolute() else Path(split_rel)
    # YOLO convention: labels live next to images, with images/ -> labels/
    label_dir = Path(str(img_dir).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\"))
    if img_dir.name == "images":
        label_dir = img_dir.parent / "labels"
    elif "images" in img_dir.parts:
        parts = list(img_dir.parts)
        parts[parts.index("images")] = "labels"
        label_dir = Path(*parts)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    pairs = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts):
        lab = label_dir / (img.stem + ".txt")
        pairs.append((img, lab))
    return pairs


def load_yolo_polygons(label_path: Path, w: int, h: int, nc: int = 1) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Return cls (N,), list of (K,2) abs xy polygons, and xyxy boxes."""
    labels, polys, boxes = [], [], []
    if not label_path.is_file():
        return np.zeros((0,), np.int64), [], np.zeros((0, 4), np.float32)
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls = int(float(parts[0]))
        coords = np.asarray(list(map(float, parts[1:])), dtype=np.float32)
        if coords.size < 6 or coords.size % 2:
            continue
        xy = coords.reshape(-1, 2)
        xy[:, 0] *= w
        xy[:, 1] *= h
        x1, y1 = xy[:, 0].min(), xy[:, 1].min()
        x2, y2 = xy[:, 0].max(), xy[:, 1].max()
        labels.append(cls)
        polys.append(xy)
        boxes.append([x1, y1, x2, y2])
    if not labels:
        return np.zeros((0,), np.int64), [], np.zeros((0, 4), np.float32)
    return np.asarray(labels, np.int64), polys, np.asarray(boxes, np.float32)


def polygons_to_masks(polys: list[np.ndarray], h: int, w: int) -> np.ndarray:
    masks = np.zeros((len(polys), h, w), dtype=np.uint8)
    for i, xy in enumerate(polys):
        pts = np.round(xy).astype(np.int32)[None, ...]
        cv2.fillPoly(masks[i], [pts], 1)
    return masks


def resize_masks(masks: np.ndarray, new_hw, ori_hw) -> np.ndarray:
    nh, nw = new_hw
    oh, ow = ori_hw
    if (nh, nw) == (oh, ow) or masks.size == 0:
        return masks
    out = np.zeros((masks.shape[0], nh, nw), dtype=masks.dtype)
    for i, m in enumerate(masks):
        out[i] = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return out


def pad_masks(masks: np.ndarray, pad_hw) -> np.ndarray:
    ph, pw = pad_hw
    if masks.size == 0:
        return np.zeros((0, ph, pw), dtype=np.uint8)
    n, h, w = masks.shape
    if (h, w) == (ph, pw):
        return masks
    out = np.zeros((n, ph, pw), dtype=masks.dtype)
    out[:, :h, :w] = masks
    return out


def scale_boxes_numpy(boxes: np.ndarray, scale_factor, img_shape=None) -> np.ndarray:
    if boxes.size == 0:
        return boxes
    sx, sy = scale_factor
    out = boxes.copy()
    out[:, [0, 2]] *= sx
    out[:, [1, 3]] *= sy
    if img_shape is not None:
        h, w = img_shape[:2]
        out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
        out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out


class YOLOSegRTMDetDataset(Dataset):
    """Read YOLO-seg polygons from a balloon-style yaml; official Resize+Pad.

    Training also applies a horizontal flip with probability ``flip_prob``.
    This is intentionally not YOLO mosaic/mixup/letterbox.
    """

    def __init__(
        self,
        yaml_path: str | Path,
        split: str = "train",
        imgsz: int = 1024,
        flip_prob: float = 0.5,
        training: bool = True,
    ) -> None:
        cfg = load_yolo_seg_yaml(yaml_path)
        self.cfg = cfg
        self.split = split
        self.imgsz = int(imgsz)
        self.flip_prob = flip_prob if training else 0.0
        self.training = training
        rel = cfg["train"] if split == "train" else cfg["val"]
        self.pairs = list_image_label_pairs(cfg["path"], rel)
        if not self.pairs:
            raise FileNotFoundError(f"no images for split={split} under {cfg['path']}/{rel}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, lab_path = self.pairs[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(img_path)
        h, w = img.shape[:2]
        cls, polys, boxes = load_yolo_polygons(lab_path, w, h, nc=self.cfg["nc"])
        masks = polygons_to_masks(polys, h, w) if polys else np.zeros((0, h, w), np.uint8)
        boxes_ori = boxes.copy()
        masks_ori = masks.copy()
        resized, scale_factor, ori_shape, img_shape = resize_keep_ratio(img, scale=(self.imgsz, self.imgsz))
        boxes = scale_boxes_numpy(boxes, scale_factor, img_shape)
        masks = resize_masks(masks, img_shape, ori_shape)
        if self.training and self.flip_prob > 0 and np.random.rand() < self.flip_prob:
            resized = cv2.flip(resized, 1)
            rh, rw = resized.shape[:2]
            if boxes.size:
                x1 = boxes[:, 0].copy()
                x2 = boxes[:, 2].copy()
                boxes[:, 0] = rw - x2
                boxes[:, 2] = rw - x1
            if masks.size:
                masks = masks[:, :, ::-1].copy()
        padded, pad_shape = pad_to_size(resized, size=(self.imgsz, self.imgsz))
        masks = pad_masks(masks, pad_shape)
        image = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).float()  # BGR 0-255
        meta = {
            "img_path": str(img_path),
            "ori_shape": ori_shape,
            "img_shape": img_shape,
            "pad_shape": pad_shape,
            "scale_factor": (float(scale_factor[0]), float(scale_factor[1])),
            "stem": img_path.stem,
        }
        labels_t = torch.from_numpy(cls).long()
        gt = InstanceData(
            bboxes=torch.from_numpy(np.ascontiguousarray(boxes)).float(),
            labels=labels_t,
            masks=torch.from_numpy(np.ascontiguousarray(masks)).bool(),
        )
        gt_ori = InstanceData(
            bboxes=torch.from_numpy(np.ascontiguousarray(boxes_ori)).float(),
            labels=labels_t.clone(),
            masks=torch.from_numpy(np.ascontiguousarray(masks_ori)).bool(),
        )
        return image, gt, meta, gt_ori


def collate_rtmdet(batch):
    """Tuple collate used by the standalone (non-YOLO) trainer."""
    images, gts, metas = [], [], []
    for item in batch:
        images.append(item[0])
        gts.append(item[1])
        metas.append(item[2])
    return torch.stack(images, 0), list(gts), list(metas)


def collate_rtmdet_batch(batch):
    """YOLO BaseTrainer-style dict batch (official Resize+Pad images stay BGR 0-255)."""
    images, gts, metas, gts_ori = [], [], [], []
    for item in batch:
        images.append(item[0])
        gts.append(item[1])
        metas.append(item[2])
        gts_ori.append(item[3] if len(item) > 3 else item[1])
    images = torch.stack(images, 0)
    cls_list = [g.labels for g in gts if g.labels.numel()]
    cls = torch.cat(cls_list, 0) if cls_list else torch.zeros((0,), dtype=torch.long)
    return {
        "img": images,
        "gt_instances": list(gts),
        "gt_ori": list(gts_ori),
        "img_metas": list(metas),
        "im_file": [m["img_path"] for m in metas],
        "ori_shape": [m["ori_shape"] for m in metas],
        "cls": cls,
        "batch_idx": torch.zeros(0),  # placeholder; plots use gt_instances
    }
