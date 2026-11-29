#!/usr/bin/env python3
"""Experiment 26: same-protocol inference of the Mask R-CNN teacher, and of
YOLO boxes + the teacher's mask head only.

Inference only. Does not retrain, does not edit any yolohub worktree, and does
not rewrite experiment-8 official files (aligned/, metrics/summary.json,
metrics/scale-stratified.*).

Two arms:
  26a  teacher alone, CPU, same preprocess as train_maskrcnn_teacher.py
       (to_tensor, long-side cap at 1024, then the model's own transform).
       Predictions are mapped back to the original image size.
  26b  experiment-17 official proto 1024 boxes from the existing
       eval-protocol/preds/imgsz1024 (predict imgsz=1024, retina_masks=True,
       conf=0.001, iou=0.7). Those boxes are sent as RoIs to the teacher
       mask head; the teacher box / RPN heads are not used and the YOLO
       boxes/confidences are written back unchanged.

Teacher always runs on CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection.roi_heads import maskrcnn_inference
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent
EXPS = Path("/Users/figo/cv/yolo26-roi-balloon-exps")
EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
DATA_ROOT = Path("/Users/figo/cv/datasets/balloon-seg")
IMG_DIR = DATA_ROOT / "images" / "val"
TEACHER_SCRIPT_DIR = EXPS / "mask-distill"
TEACHER_WEIGHTS = TEACHER_SCRIPT_DIR / "teacher" / "best.pt"
YOLO_PRED_DIR = EVAL_DIR / "preds" / "imgsz1024"
REFINE_PRED_DIR = EVAL_DIR / "preds" / "refine"

sys.path.insert(0, str(TEACHER_SCRIPT_DIR))
from train_maskrcnn_teacher import MAX_SIDE, build_teacher, resize_to_max_side  # noqa: E402

sys.path.insert(0, str(EVAL_DIR))
from boundary_iou import boundary_iou  # noqa: E402
from eval_experiment import (  # noqa: E402
    _assert_not_official,
    compose_aligned,
    crop_biou,
    load_existing_preds,
    save_preds,
    scale_report,
)
from run_eval_protocol import MATCH_IOU, greedy_match, image_d, load_crops, load_gt_masks  # noqa: E402


def load_teacher(weights: Path, device: torch.device):
    if not weights.is_file():
        raise SystemExit(f"missing teacher weights: {weights}")
    model = build_teacher()
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise SystemExit(f"teacher state_dict mismatch missing={missing} unexpected={unexpected}")
    model.to(device)
    model.eval()
    # Keep enough low-score detections for 101-point COCO AP. NMS stays at the
    # torchvision default (0.5); this is the teacher's own detector, not YOLO.
    model.roi_heads.score_thresh = 0.001
    meta = {
        "weights": str(weights),
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "val_mask_iou_training": ckpt.get("val_mask_iou") if isinstance(ckpt, dict) else None,
        "device": str(device),
        "score_thresh": float(model.roi_heads.score_thresh),
        "nms_thresh": float(model.roi_heads.nms_thresh),
        "detections_per_img": int(model.roi_heads.detections_per_img),
        "max_side": int(MAX_SIDE),
        "transform_min_size": int(model.transform.min_size[-1]),
        "transform_max_size": int(model.transform.max_size),
    }
    return model, meta


def resize_image_max_side(image: torch.Tensor, max_side: int) -> tuple[torch.Tensor, int, int]:
    """Scale a CHW float image so max(H, W) <= max_side. Same rule as training."""
    _, h, w = image.shape
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale >= 1.0:
        return image, h, w
    nh, nw = int(round(h * scale)), int(round(w * scale))
    image = TF.resize(image, [nh, nw], antialias=True)
    return image, nh, nw


def _masks_to_original(masks: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    hs, ws = src_hw
    hd, wd = dst_hw
    if masks.size == 0:
        return np.zeros((0, hd, wd), dtype=np.uint8)
    if (hs, ws) == (hd, wd):
        return masks.astype(np.uint8, copy=False)
    out = np.zeros((masks.shape[0], hd, wd), dtype=np.uint8)
    for i, m in enumerate(masks):
        resized = cv2.resize(m.astype(np.float32), (wd, hd), interpolation=cv2.INTER_LINEAR)
        out[i] = (resized > 0.5).astype(np.uint8)
    return out


@torch.no_grad()
def predict_teacher_alone(model, image_chw: torch.Tensor, orig_hw: tuple[int, int]) -> dict:
    """Full teacher forward (RPN + box head + mask head). Boxes may differ from YOLO."""
    h0, w0 = orig_hw
    image_rs, hrs, wrs = resize_image_max_side(image_chw, MAX_SIDE)
    device = next(model.parameters()).device
    out = model([image_rs.to(device)])[0]
    boxes = out["boxes"].detach().cpu().numpy().astype(np.float32)
    scores = out["scores"].detach().cpu().numpy().astype(np.float32)
    labels = out["labels"].detach().cpu().numpy().astype(np.int64)
    if out["masks"].numel():
        masks = out["masks"].detach().cpu()
        if masks.ndim == 4:
            masks = masks[:, 0]
        masks = (masks.numpy() > 0.5).astype(np.uint8)
    else:
        masks = np.zeros((0, hrs, wrs), dtype=np.uint8)
    # Detections should already be the balloon class, but keep only label==1.
    if len(labels):
        keep = labels == 1
        boxes, scores, masks = boxes[keep], scores[keep], masks[keep]
    if len(boxes):
        boxes[:, [0, 2]] *= w0 / float(wrs)
        boxes[:, [1, 3]] *= h0 / float(hrs)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w0)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h0)
    masks = _masks_to_original(masks, (hrs, wrs), (h0, w0))
    return {
        "pred_boxes": boxes if len(boxes) else np.zeros((0, 4), dtype=np.float32),
        "pred_conf": scores if len(scores) else np.zeros((0,), dtype=np.float32),
        "pred_masks": masks,
        "resized_hw": [int(hrs), int(wrs)],
        "n_dropped_non_balloon": int((labels != 1).sum()) if len(labels) else 0,
    }


@torch.no_grad()
def masks_from_yolo_boxes(model, image_chw: torch.Tensor, boxes_xyxy: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
    """Run backbone+FPN and the mask head only, using the given boxes as RoIs.

    The teacher RPN / box head are not called. Returned masks are at the
    original image size, one per input box, same order. Invalid/degenerate
    boxes after scaling get an empty mask but stay in the list so the YOLO
    box set is unchanged.
    """
    h0, w0 = orig_hw
    n = 0 if boxes_xyxy is None else int(len(boxes_xyxy))
    if n == 0:
        return np.zeros((0, h0, w0), dtype=np.uint8)

    image_rs, hrs, wrs = resize_image_max_side(image_chw, MAX_SIDE)
    device = next(model.parameters()).device
    image_rs = image_rs.to(device)
    boxes = torch.as_tensor(boxes_xyxy, dtype=torch.float32, device=device)
    boxes_rs = boxes.clone()
    boxes_rs[:, [0, 2]] *= wrs / float(w0)
    boxes_rs[:, [1, 3]] *= hrs / float(h0)
    boxes_rs[:, [0, 2]].clamp_(0, wrs)
    boxes_rs[:, [1, 3]].clamp_(0, hrs)

    images, _ = model.transform([image_rs], None)
    features = model.backbone(images.tensors)
    if isinstance(features, torch.Tensor):
        features = OrderedDict([("0", features)])

    h1, w1 = images.image_sizes[0]
    boxes_t = boxes_rs.clone()
    boxes_t[:, [0, 2]] *= w1 / float(wrs)
    boxes_t[:, [1, 3]] *= h1 / float(hrs)
    boxes_t[:, [0, 2]].clamp_(0, w1)
    boxes_t[:, [1, 3]].clamp_(0, h1)

    valid = (boxes_t[:, 2] - boxes_t[:, 0] >= 1.0) & (boxes_t[:, 3] - boxes_t[:, 1] >= 1.0)
    masks_rs = np.zeros((n, hrs, wrs), dtype=np.uint8)
    if int(valid.sum()) > 0:
        boxes_valid = boxes_t[valid]
        labels = [torch.ones((boxes_valid.shape[0],), dtype=torch.int64, device=device)]
        mask_features = model.roi_heads.mask_roi_pool(features, [boxes_valid], list(images.image_sizes))
        mask_features = model.roi_heads.mask_head(mask_features)
        mask_logits = model.roi_heads.mask_predictor(mask_features)
        mask_probs = maskrcnn_inference(mask_logits, labels)
        det = [
            {
                "boxes": boxes_valid,
                "masks": mask_probs[0],
                "labels": labels[0],
                "scores": torch.ones((boxes_valid.shape[0],), dtype=torch.float32, device=device),
            }
        ]
        det = model.transform.postprocess(det, list(images.image_sizes), [(hrs, wrs)])
        m = det[0]["masks"].detach().cpu()
        if m.ndim == 4:
            m = m[:, 0]
        m = (m.numpy() > 0.5).astype(np.uint8)
        valid_idx = torch.where(valid)[0].detach().cpu().numpy()
        for i, vi in enumerate(valid_idx):
            masks_rs[int(vi)] = m[i]
    return _masks_to_original(masks_rs, (hrs, wrs), (h0, w0))


def list_val_images() -> list[Path]:
    paths = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) != 13:
        raise SystemExit(f"expected 13 val images, found {len(paths)} in {IMG_DIR}")
    return paths


def pack_item(stem: str, w: int, h: int, pred_masks, pred_conf, pred_boxes, gt_masks) -> dict:
    d = image_d(h, w)
    return {
        "pred_masks": pred_masks if pred_masks.size else np.zeros((0, h, w), dtype=np.uint8),
        "pred_conf": np.asarray(pred_conf, dtype=np.float32),
        "pred_boxes": pred_boxes if getattr(pred_boxes, "size", 0) else np.zeros((0, 4), dtype=np.float32),
        "gt_masks": np.stack(gt_masks) if gt_masks else np.zeros((0, h, w), dtype=np.uint8),
        "d": int(d),
        "width": int(w),
        "height": int(h),
    }


def summarize_biou(pred_index: dict, name: str, extra: dict) -> dict:
    all_gt_biou = []
    n_gt = n_matched = 0
    per_image = []
    for stem, item in pred_index.items():
        gt_masks = list(item["gt_masks"]) if len(item["gt_masks"]) else []
        pred_masks = list(item["pred_masks"]) if len(item["pred_masks"]) else []
        d = int(item["d"] if not hasattr(item["d"], "item") else item["d"].item())
        matches, _, _ = greedy_match(gt_masks, pred_masks, MATCH_IOU)
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
        for gi, pi, _ in matches:
            biou_for_gt[gi] = boundary_iou(gt_masks[gi], pred_masks[pi], d=d)
        all_gt_biou.extend(biou_for_gt)
        per_image.append(
            {
                "image": stem,
                "n_gt": len(gt_masks),
                "n_pred": len(pred_masks),
                "n_matched": len(matches),
                "mean_boundary_iou_all_gt": float(np.mean(biou_for_gt)) if biou_for_gt else None,
            }
        )
        print(
            f"{name} {stem}: gt={len(gt_masks)} pred={len(pred_masks)} matched={len(matches)} "
            f"BIoU={per_image[-1]['mean_boundary_iou_all_gt']}",
            flush=True,
        )
    rec = {
        "method": name,
        "n_gt_instances": n_gt,
        "n_matched": n_matched,
        "mean_boundary_iou_all_gt": float(np.mean(all_gt_biou)) if all_gt_biou else None,
        "per_image": per_image,
        **extra,
    }
    return rec


def copy_preds(src: Path, dest: Path):
    dest = dest.resolve()
    _assert_not_official(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for p in dest.glob("*.npz"):
        p.unlink()
    for p in sorted(src.glob("*.npz")):
        shutil.copy2(p, dest / p.name)


def infer(args):
    device = torch.device("cpu")
    if str(device) != "cpu":
        raise SystemExit("teacher must run on CPU")
    print(f"loading teacher from {args.teacher} on {device}", flush=True)
    model, meta = load_teacher(args.teacher, device)
    print("TEACHER META", json.dumps(meta, ensure_ascii=False), flush=True)

    paths = list_val_images()
    yolo_preds = load_existing_preds("imgsz1024")
    if set(p.stem for p in paths) != set(yolo_preds):
        raise SystemExit("YOLO imgsz1024 pred stems do not match val images")

    teacher_index = {}
    combo_index = {}
    box_identical = True
    conf_identical = True
    n_yolo_boxes = 0
    n_degenerate = 0

    t0 = time.time()
    for path in paths:
        im = Image.open(path).convert("RGB")
        w, h = im.size
        image = TF.to_tensor(im)
        gt_masks, _, _ = load_gt_masks(path.stem, w, h)

        teacher = predict_teacher_alone(model, image, (h, w))
        teacher_index[path.stem] = pack_item(
            path.stem, w, h, teacher["pred_masks"], teacher["pred_conf"], teacher["pred_boxes"], gt_masks
        )

        yolo = yolo_preds[path.stem]
        yolo_boxes = np.asarray(yolo["pred_boxes"], dtype=np.float32)
        yolo_conf = np.asarray(yolo["pred_conf"], dtype=np.float32)
        n_yolo_boxes += int(len(yolo_boxes))
        masks = masks_from_yolo_boxes(model, image, yolo_boxes, (h, w))
        # Keep YOLO boxes and conf exactly as stored in the existing preds.
        out_boxes = np.asarray(yolo["pred_boxes"], dtype=np.float32).copy()
        out_conf = np.asarray(yolo["pred_conf"], dtype=np.float32).copy()
        if not np.array_equal(out_boxes, np.asarray(yolo["pred_boxes"])):
            box_identical = False
        if not np.array_equal(out_conf, np.asarray(yolo["pred_conf"])):
            conf_identical = False
        if len(out_boxes):
            # Count boxes that would have been degenerate after the first resize,
            # for the record only; they still appear in the output with empty masks.
            scale_w = (min(1.0, float(MAX_SIDE) / float(max(h, w))) if max(h, w) else 1.0)
            # Use rounded size, same as resize.
            _, hrs, wrs = resize_image_max_side(image, MAX_SIDE)
            tmp = out_boxes.copy()
            tmp[:, [0, 2]] *= wrs / float(w)
            tmp[:, [1, 3]] *= hrs / float(h)
            deg = (tmp[:, 2] - tmp[:, 0] < 1.0) | (tmp[:, 3] - tmp[:, 1] < 1.0)
            n_degenerate += int(deg.sum())
        combo_index[path.stem] = pack_item(path.stem, w, h, masks, out_conf, out_boxes, gt_masks)
        print(
            f"done {path.name}: teacher_pred={len(teacher['pred_boxes'])} "
            f"yolo_boxes={len(out_boxes)} teacher_resized={teacher['resized_hw']}",
            flush=True,
        )

    elapsed = time.time() - t0
    out_dir = Path(args.out_dir)
    teacher_pred_dir = out_dir / "preds" / "maskrcnn-teacher"
    combo_pred_dir = out_dir / "preds" / "yolo-box-maskrcnn"
    save_preds(teacher_index, teacher_pred_dir)
    save_preds(combo_index, combo_pred_dir)
    copy_preds(teacher_pred_dir, EVAL_DIR / "preds" / "maskrcnn-teacher")
    copy_preds(combo_pred_dir, EVAL_DIR / "preds" / "yolo-box-maskrcnn")

    infer_meta = {
        "teacher": meta,
        "elapsed_sec": elapsed,
        "n_images": len(paths),
        "yolo_box_source": str(YOLO_PRED_DIR),
        "yolo_box_source_note": (
            "Existing experiment-17 eval-protocol/preds/imgsz1024, produced by "
            "predict(imgsz=1024, retina_masks=True, conf=0.001, iou=0.7). "
            "Reused so Box AP stays identical to the experiment 17/24 same-script baseline."
        ),
        "yolo_boxes_unchanged": bool(box_identical),
        "yolo_conf_unchanged": bool(conf_identical),
        "n_yolo_boxes": n_yolo_boxes,
        "n_degenerate_after_resize": n_degenerate,
        "teacher_box_head_used_for_combo": False,
        "combo_mask_path": "backbone+FPN + mask_roi_pool + mask_head + mask_predictor; no RPN, no box head",
    }
    (out_dir / "infer-meta.json").write_text(json.dumps(infer_meta, indent=2, ensure_ascii=False) + "\n")
    print("INFER COMPLETE", json.dumps({k: infer_meta[k] for k in infer_meta if k != "teacher"}, ensure_ascii=False), flush=True)
    return teacher_index, combo_index, infer_meta


def load_pred_dir(folder: Path) -> dict:
    out = {}
    for p in sorted(folder.glob("*.npz")):
        data = np.load(p)
        out[p.stem] = {k: data[k] for k in data.files}
    return out


def score(args):
    out_dir = Path(args.out_dir)
    teacher_index = load_pred_dir(out_dir / "preds" / "maskrcnn-teacher")
    combo_index = load_pred_dir(out_dir / "preds" / "yolo-box-maskrcnn")
    if len(teacher_index) != 13 or len(combo_index) != 13:
        raise SystemExit(f"expected 13 pred files in each arm, got {len(teacher_index)} / {len(combo_index)}")

    infer_meta = {}
    meta_path = out_dir / "infer-meta.json"
    if meta_path.is_file():
        infer_meta = json.loads(meta_path.read_text())

    teacher_metrics = summarize_biou(
        teacher_index,
        "maskrcnn-teacher",
        {"title": "Mask R-CNN 教师单独", "infer": infer_meta.get("teacher", {}), "box_source": "teacher detector"},
    )
    combo_metrics = summarize_biou(
        combo_index,
        "yolo-box-maskrcnn",
        {
            "title": "YOLO 框 + 教师 mask 头",
            "box_source": infer_meta.get("yolo_box_source"),
            "yolo_boxes_unchanged": infer_meta.get("yolo_boxes_unchanged"),
            "teacher_box_head_used": False,
        },
    )
    metrics = {"maskrcnn-teacher": teacher_metrics, "yolo-box-maskrcnn": combo_metrics}
    metrics_path = out_dir / "metrics-biou.json"
    _assert_not_official(metrics_path)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    print("WROTE", metrics_path, flush=True)

    for name, rec in metrics.items():
        proto_json = EVAL_DIR / "metrics" / f"{name}.json"
        _assert_not_official(proto_json)
        if proto_json.name in {"summary.json", "scale-stratified.json"}:
            raise SystemExit("refusing to overwrite official metric filenames")
        proto_json.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
        print("WROTE", proto_json, flush=True)

    crops = load_crops()["crops"]
    baselines = {
        "imgsz1024": ("官方 proto 1024", load_existing_preds("imgsz1024")),
        "refine": ("YOLO + 边界 ROI U-Net", load_existing_preds("refine")),
        "maskrcnn-teacher": ("Mask R-CNN 教师", teacher_index),
    }
    scale_report(
        "yolo-box-maskrcnn",
        "YOLO 框 + 教师 mask",
        combo_index,
        crops,
        out_dir / "scale-metrics.json",
        out_dir / "scale-metrics.md",
        baselines,
    )
    compose_aligned(
        out_dir,
        "yolo-box-maskrcnn",
        "YOLO 框 + 教师 mask",
        combo_index,
        ["imgsz1024", "refine", "maskrcnn-teacher"],
        ["官方 proto 1024", "YOLO + 边界 ROI U-Net", "Mask R-CNN 教师", "YOLO 框 + 教师 mask"],
        crops,
    )
    print("CLOSE-UPS", flush=True)
    for crop in crops:
        t = crop_biou(teacher_index, crop)
        c = crop_biou(combo_index, crop)
        b1024 = crop_biou(baselines["imgsz1024"][1], crop)
        bref = crop_biou(baselines["refine"][1], crop)
        print(
            f"  {crop['id']}: imgsz1024={b1024:.4f} refine={bref:.4f} teacher={t:.4f} yolo+teacher={c:.4f}",
            flush=True,
        )
    return metrics


def score_ap(args):
    # Import locally so a missing optional file does not break inference.
    sys.path.insert(0, str(ROOT))
    from score_coco_ap import main as ap_main

    ap_main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["infer", "score", "ap", "all"], default="all")
    parser.add_argument("--teacher", type=Path, default=TEACHER_WEIGHTS)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _assert_not_official(args.out_dir)
    print("EXPERIMENT 26 YOLO-box + Mask R-CNN teacher, inference only", flush=True)
    print(f"stage={args.stage}  teacher={args.teacher}  out={args.out_dir}", flush=True)
    print(f"device=cpu (teacher)  max_side={MAX_SIDE}", flush=True)
    if args.stage in {"infer", "all"}:
        infer(args)
    if args.stage in {"score", "all"}:
        score(args)
    if args.stage in {"ap", "all"}:
        score_ap(args)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
