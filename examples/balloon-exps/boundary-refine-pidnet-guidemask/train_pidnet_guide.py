#!/usr/bin/env python3
"""Experiment 29 (CV-30): same YOLO boxes, original-image 256 crops, and
official PIDNet-S as experiment 28, plus a current-instance YOLO coarse-mask
guide that does not rewrite the pretrained 3-channel stem.

Unchanged vs experiment 28:
  - no YOLO retrain; val boxes from eval-protocol/preds/imgsz1024
    (591 boxes, imgsz=1024, retina_masks=True, conf=0.001, iou=0.7)
  - crops from the original image, each YOLO box expanded 12.5% per side,
    resized to 256x256 (BOX_EXPAND=0.125, not searched on val)
  - training crops reused from experiment 27 (255 npz, already contain
    uint8 0/1 coarse masks aligned to the same crop)
  - official XuJiacong/PIDNet-S, ImageNet load, CE+BondaryLoss, AdamW recipe
  - paste-back and eval protocol reused from 28/27/26

Changed:
  - 1-channel coarse mask is encoded by a 3x3 stride-2 conv + BN (32 ch)
    and added to the official stem after the first Conv-BN-ReLU. BN gamma
    is zero-initialized so the network starts as the RGB-only pretrained
    path. The official 3x3 stem stays 3-channel.

Does not edit any yolohub worktree or rewrite experiments 8 / 24 / 26 / 27 / 28.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
EXP28 = Path("/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-pidnet")


def _resolve_existing(*cands: Path) -> Path:
    for p in cands:
        if p.exists():
            return p
    return cands[0]


VENDOR = _resolve_existing(ROOT / "vendor" / "PIDNet", EXP28 / "vendor" / "PIDNet")
sys.path.insert(0, str(VENDOR))

EVAL_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol")
DATA_ROOT = Path("/Users/figo/cv/datasets/balloon-seg")
DEFAULT_WEIGHTS = Path(
    "/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt"
)
DEFAULT_CROP_DIR = Path("/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-256/crops")
DEFAULT_IMAGENET = _resolve_existing(
    ROOT / "pretrained" / "pidnet-s_imagenet1k_20230306-715e6273.pth",
    EXP28 / "pretrained" / "pidnet-s_imagenet1k_20230306-715e6273.pth",
)

CROP_SIZE = 256
BOX_EXPAND = 0.125
METHOD = "refine-pidnet-guidemask"
TITLE = "YOLO 框外扩 + PIDNet-S 引导 mask"
NUM_CLASSES = 2
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ALIGN_CORNERS = True
BD_EDGE_SIZE = 4
IGNORE_LABEL = 255
CE_BALANCE = (0.4, 1.0)
BD_LOSS_COEFF = 20.0
BD_SB_THRESH = 0.8

from models.pidnet import PIDNet  # noqa: E402


def build_pidnet_s(num_classes: int = NUM_CLASSES, augment: bool = True) -> PIDNet:
    # Official PIDNet-S: m=2, n=3, planes=32, ppm_planes=96, head_planes=128
    return PIDNet(
        m=2,
        n=3,
        num_classes=num_classes,
        planes=32,
        ppm_planes=96,
        head_planes=128,
        augment=augment,
    )


GUIDE_PLANES = 32  # official PIDNet-S stem width


class GuidedPIDNet(nn.Module):
    """Official PIDNet-S with a zero-init residual coarse-mask adapter.

    Fusion (logged and fixed in advance, not searched on val):
      1. RGB still goes through the official 3-channel conv1 stem, so ImageNet
         stem weights load unchanged.
      2. The current-instance YOLO coarse mask (1 channel, 0/1, same 256 crop
         and 12.5% expand as experiments 24/27) is encoded by Conv 3x3
         (stride 2, 32 channels, no bias) + BatchNorm2d.
      3. That 32-channel map is added to the official stem feature after the
         first Conv-BN-ReLU (resolution H/2, W/2, 32 ch).
      4. BN gamma and beta start at 0, so at step 0 the adapter adds exactly
         zero in eval and a near-zero residual at the start of training.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, augment: bool = True):
        super().__init__()
        self.pidnet = build_pidnet_s(num_classes, augment=augment)
        self.guide = nn.Sequential(
            nn.Conv2d(1, GUIDE_PLANES, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(GUIDE_PLANES, momentum=0.1),
        )
        nn.init.kaiming_normal_(self.guide[0].weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.guide[1].weight)
        nn.init.zeros_(self.guide[1].bias)

    def forward(self, rgb, coarse):
        net = self.pidnet
        width_output = rgb.shape[-1] // 8
        height_output = rgb.shape[-2] // 8
        # official algc is False for in-network interpolations
        algc = False
        c = net.conv1
        x = c[2](c[1](c[0](rgb)))
        x = x + self.guide(coarse)
        x = c[5](c[4](c[3](x)))
        # remainder copied from official PIDNet.forward after self.conv1(x)
        x = net.layer1(x)
        x = net.relu(net.layer2(net.relu(x)))
        x_ = net.layer3_(x)
        x_d = net.layer3_d(x)

        x = net.relu(net.layer3(x))
        x_ = net.pag3(x_, net.compression3(x))
        x_d = x_d + F.interpolate(
            net.diff3(x),
            size=[height_output, width_output],
            mode="bilinear",
            align_corners=algc,
        )
        if net.augment:
            temp_p = x_

        x = net.relu(net.layer4(x))
        x_ = net.layer4_(net.relu(x_))
        x_d = net.layer4_d(net.relu(x_d))

        x_ = net.pag4(x_, net.compression4(x))
        x_d = x_d + F.interpolate(
            net.diff4(x),
            size=[height_output, width_output],
            mode="bilinear",
            align_corners=algc,
        )
        if net.augment:
            temp_d = x_d

        x_ = net.layer5_(net.relu(x_))
        x_d = net.layer5_d(net.relu(x_d))
        x = F.interpolate(
            net.spp(net.layer5(x)),
            size=[height_output, width_output],
            mode="bilinear",
            align_corners=algc,
        )

        x_ = net.final_layer(net.dfm(x_, x, x_d))

        if net.augment:
            x_extra_p = net.seghead_p(temp_p)
            x_extra_d = net.seghead_d(temp_d)
            return [x_extra_p, x_, x_extra_d]
        return x_


def build_guided_pidnet(num_classes: int = NUM_CLASSES, augment: bool = True) -> GuidedPIDNet:
    return GuidedPIDNet(num_classes=num_classes, augment=augment)


# OpenMMLab mmsegmentation converted official ImageNet keys into ConvModule
# names (stem / i_branch_layers / p_branch_layers / pag_* / compression_*).
# Invert that rename so the official XuJiacong/PIDNet module can load them.
# ImageNet weights cover the I/P stem only; D-branch, SPP, DFM and heads stay
# randomly initialized, same as official get_seg_model(imgnet_pretrained=True).
_MMSEG_PREFIXES = [
    ("stem.0.conv.", "conv1.0."),
    ("stem.0.bn.", "conv1.1."),
    ("stem.1.conv.", "conv1.3."),
    ("stem.1.bn.", "conv1.4."),
    ("stem.2.", "layer1."),
    ("stem.4.", "layer2."),
    ("i_branch_layers.0.", "layer3."),
    ("i_branch_layers.1.", "layer4."),
    ("i_branch_layers.2.", "layer5."),
    ("p_branch_layers.0.", "layer3_."),
    ("p_branch_layers.1.", "layer4_."),
    ("p_branch_layers.2.", "layer5_."),
    ("compression_1.conv.", "compression3.0."),
    ("compression_1.bn.", "compression3.1."),
    ("compression_2.conv.", "compression4.0."),
    ("compression_2.bn.", "compression4.1."),
    ("pag_1.f_p.conv.", "pag3.f_x.0."),
    ("pag_1.f_p.bn.", "pag3.f_x.1."),
    ("pag_1.f_i.conv.", "pag3.f_y.0."),
    ("pag_1.f_i.bn.", "pag3.f_y.1."),
    ("pag_2.f_p.conv.", "pag4.f_x.0."),
    ("pag_2.f_p.bn.", "pag4.f_x.1."),
    ("pag_2.f_i.conv.", "pag4.f_y.0."),
    ("pag_2.f_i.bn.", "pag4.f_y.1."),
]


def _rewrite_block_keys(key: str) -> str:
    key = re.sub(r"\.conv1\.conv\.", ".conv1.", key)
    key = re.sub(r"\.conv1\.bn\.", ".bn1.", key)
    key = re.sub(r"\.conv2\.conv\.", ".conv2.", key)
    key = re.sub(r"\.conv2\.bn\.", ".bn2.", key)
    key = re.sub(r"\.conv3\.conv\.", ".conv3.", key)
    key = re.sub(r"\.conv3\.bn\.", ".bn3.", key)
    key = re.sub(r"\.downsample\.conv\.", ".downsample.0.", key)
    key = re.sub(r"\.downsample\.bn\.", ".downsample.1.", key)
    return key


def remap_mmseg_imagenet(state: dict, model_dict: dict) -> dict:
    mapped = {}
    unused = 0
    mismatch = 0
    for k, v in state.items():
        nk = None
        for src, dst in _MMSEG_PREFIXES:
            if k.startswith(src):
                nk = dst + k[len(src):]
                break
        if nk is None:
            unused += 1
            continue
        nk = _rewrite_block_keys(nk)
        if nk not in model_dict or model_dict[nk].shape != v.shape:
            if nk in model_dict:
                mismatch += 1
            else:
                unused += 1
            continue
        mapped[nk] = v
    return mapped, unused, mismatch


def load_imagenet_weights(model: nn.Module, path: Path) -> dict:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw and not any(torch.is_tensor(v) for v in raw.values()):
        sd = raw["state_dict"]
        kind = "official_state_dict"
    elif isinstance(raw, dict) and any(torch.is_tensor(v) for v in raw.values()):
        sd = raw
        kind = "flat_state_dict"
    else:
        raise SystemExit(f"unrecognized checkpoint structure: {path}")

    model_dict = model.state_dict()
    # Official ImageNet keys already match PIDNet module names.
    direct = {k: v for k, v in sd.items() if k in model_dict and model_dict[k].shape == v.shape}
    if len(direct) >= 200:
        mapped, unused, mismatch, src = direct, 0, 0, "official-key-match"
    else:
        mapped, unused, mismatch = remap_mmseg_imagenet(sd, model_dict)
        src = "openmmlab-mmseg-key-remap"
    model_dict.update(mapped)
    model.load_state_dict(model_dict, strict=False)
    rec = {
        "path": str(path),
        "source": src,
        "kind": kind,
        "n_ckpt_tensors": len(sd),
        "n_loaded": len(mapped),
        "n_model_tensors": len(model.state_dict()),
        "n_unused_or_unmapped": unused,
        "n_shape_mismatch": mismatch,
        "n_loaded_params": int(sum(v.numel() for v in mapped.values())),
        "note": (
            "ImageNet weights fill stem + I/P branches only. "
            "D-branch, SPP, DFM and segmentation heads stay randomly initialized, "
            "matching official get_seg_model(imgnet_pretrained=True)."
        ),
    }
    print(
        f"ImageNet load: source={src} loaded={rec['n_loaded']}/{rec['n_model_tensors']} "
        f"params={rec['n_loaded_params']} unused={unused} mismatch={mismatch}",
        flush=True,
    )
    if rec["n_loaded"] < 200:
        raise SystemExit(f"too few ImageNet tensors loaded: {rec}")
    return rec


def weighted_bce(bd_pre, target):
    """Official PIDNet utils/criterion.py weighted_bce."""
    log_p = bd_pre.permute(0, 2, 3, 1).contiguous().view(1, -1)
    target_t = target.view(1, -1).float()
    pos_index = target_t == 1
    neg_index = target_t == 0
    weight = torch.zeros_like(log_p)
    pos_num = pos_index.sum()
    neg_num = neg_index.sum()
    sum_num = pos_num + neg_num
    if float(sum_num) > 0:
        weight[pos_index] = neg_num * 1.0 / sum_num
        weight[neg_index] = pos_num * 1.0 / sum_num
    return F.binary_cross_entropy_with_logits(log_p, target_t, weight, reduction="mean")


class BondaryLoss(nn.Module):
    """Official PIDNet BondaryLoss (spelling kept). coeff_bce=20."""

    def __init__(self, coeff_bce: float = BD_LOSS_COEFF):
        super().__init__()
        self.coeff_bce = coeff_bce

    def forward(self, bd_pre, bd_gt):
        return self.coeff_bce * weighted_bce(bd_pre, bd_gt)


def interpolate_outputs(outputs, size):
    out = []
    for t in outputs:
        if t.shape[-2:] != size:
            t = F.interpolate(t, size=size, mode="bilinear", align_corners=ALIGN_CORNERS)
        out.append(t)
    return out


def official_pidnet_loss(outputs, labels, bd_gt):
    """Official FullModel loss without OHEM.

    loss = CE(aux_p)*0.4 + CE(main)*1.0 + BondaryLoss(bd) + CE(main, bd_label)
    where bd_label keeps GT only on pixels with sigmoid(bd)>0.8, else ignore.
    Difference vs official Cityscapes recipe: standard CE instead of OHEM
    (OHEMTHRES=0.9, OHEMKEEP=131072) and AdamW instead of SGD.
    """
    h, w = labels.shape[-2:]
    outputs = interpolate_outputs(outputs, (h, w))
    aux_p, main, bd = outputs[0], outputs[1], outputs[2]
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE_LABEL)
    loss_s = CE_BALANCE[0] * ce(aux_p, labels) + CE_BALANCE[1] * ce(main, labels)
    loss_b = BondaryLoss()(bd, bd_gt)
    filler = torch.ones_like(labels) * IGNORE_LABEL
    bd_label = torch.where(torch.sigmoid(bd[:, 0]) > BD_SB_THRESH, labels, filler)
    loss_sb = ce(main, bd_label)
    loss = loss_s + loss_b + loss_sb
    return loss, {"loss_s": float(loss_s.detach()), "loss_b": float(loss_b.detach()), "loss_sb": float(loss_sb.detach())}


def make_boundary(gt: np.ndarray, edge_size: int = BD_EDGE_SIZE, edge_pad: bool = True) -> np.ndarray:
    """Official datasets/base_dataset.py gen_sample edge GT.

    Official Canny runs on class-id maps (0..18). For a binary balloon mask we
    scale {0,1} to {0,255} so Canny(0.1, 0.2) still fires on the contour,
    then use the same 4x4 dilate and 6-pixel edge_pad.
    """
    lab = (gt > 0.5).astype(np.uint8) * 255
    edge = cv2.Canny(lab, 0.1, 0.2)
    kernel = np.ones((edge_size, edge_size), np.uint8)
    if edge_pad:
        y_k, x_k = 6, 6
        if edge.shape[0] > 2 * y_k and edge.shape[1] > 2 * x_k:
            edge = edge[y_k:-y_k, x_k:-x_k]
            edge = np.pad(edge, ((y_k, y_k), (x_k, x_k)), mode="constant")
    edge = (cv2.dilate(edge, kernel, iterations=1) > 50) * 1.0
    return edge.astype(np.float32)


def expand_box(box, h: int, w: int, expand: float = BOX_EXPAND, min_size: int = 4):
    """Same as experiment 27: pad each side by `expand` * box w/h, clamp."""
    if box is None or len(box) != 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 1.0 or bh < 1.0:
        return None
    x1 = int(np.floor(x1 - expand * bw))
    y1 = int(np.floor(y1 - expand * bh))
    x2 = int(np.ceil(x2 + expand * bw))
    y2 = int(np.ceil(y2 + expand * bh))
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(int(w), x2)
    y2 = min(int(h), y2)
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return x1, y1, x2, y2


def _box_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0]


def _resize(arr, size=CROP_SIZE, is_mask=False):
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interp)


def _normalize_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    rgb = rgb_uint8.astype(np.float32) / 255.0
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, -1)
    return (rgb - IMAGENET_MEAN) / IMAGENET_STD


class CropDataset(Dataset):
    """Read experiment-27 256 crops: ImageNet-normalized RGB plus 0/1 coarse mask."""

    def __init__(self, crop_dir: Path):
        self.paths = sorted(p for p in crop_dir.glob("*.npz"))
        if not self.paths:
            raise SystemExit(f"no crops in {crop_dir}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data = np.load(self.paths[idx])
        rgb = data["rgb"]
        if "coarse" not in data.files:
            raise SystemExit(f"no coarse mask in {self.paths[idx]}; do not change crop geometry")
        coarse = data["coarse"]
        if coarse.ndim == 3:
            coarse = coarse[..., 0]
        coarse = (coarse > 0.5).astype(np.float32)
        gt = data["gt"].astype(np.float32)
        if rgb.shape[0] != CROP_SIZE or rgb.shape[1] != CROP_SIZE:
            raise SystemExit(f"expected {CROP_SIZE}x{CROP_SIZE} crop, got {rgb.shape} in {self.paths[idx]}")
        if coarse.shape[0] != CROP_SIZE or coarse.shape[1] != CROP_SIZE:
            raise SystemExit(f"coarse mask size mismatch in {self.paths[idx]}: {coarse.shape}")
        x = _normalize_rgb(rgb).transpose(2, 0, 1)
        label = (gt > 0.5).astype(np.int64)
        bd = make_boundary(gt)
        return (
            torch.from_numpy(x.copy()),
            torch.from_numpy(coarse[None].copy()),
            torch.from_numpy(label),
            torch.from_numpy(bd),
        )


def train_pidnet(args):
    crop_dir = Path(args.crop_dir)
    ds = CropDataset(crop_dir)
    if len(ds) != 255:
        print(f"WARNING: expected 255 experiment-27 crops, found {len(ds)} in {crop_dir}", flush=True)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=False)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    model = build_guided_pidnet(NUM_CLASSES, augment=True)
    imagenet_rec = load_imagenet_weights(model.pidnet, Path(args.imagenet))
    n_guide = sum(p.numel() for p in model.guide.parameters())
    print(
        f"guide adapter: Conv3x3-s2 + BN, add after first stem Conv-BN-ReLU; "
        f"params={n_guide}  BN-gamma-init=0 (starts as RGB-only path)",
        flush=True,
    )
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    out_w = Path(args.out_dir) / "weights"
    out_w.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"train PIDNet-S on {len(ds)} crops  crop={CROP_SIZE}  expand={BOX_EXPAND}  "
        f"in_ch=3+guide1  classes={NUM_CLASSES}  params={n_params}  "
        f"batch={args.batch}  epochs={args.epochs}  device={device}  "
        f"loss=CE[0.4,1.0]+BondaryLoss({BD_LOSS_COEFF})+sb  opt=AdamW lr={args.lr} wd=1e-4",
        flush=True,
    )
    t0 = time.time()
    best = 1e9
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        parts = {"loss_s": [], "loss_b": [], "loss_sb": []}
        for rgb, coarse, y, bd in loader:
            rgb, coarse, y, bd = rgb.to(device), coarse.to(device), y.to(device), bd.to(device)
            outputs = model(rgb, coarse)
            loss, det = official_pidnet_loss(outputs, y, bd)
            if not torch.isfinite(loss):
                print("non-finite loss, skip batch", flush=True)
                continue
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
            for k, v in det.items():
                parts[k].append(v)
        mean = float(np.mean(losses)) if losses else float("nan")
        rec_e = {
            "epoch": epoch,
            "loss": mean,
            "loss_s": float(np.mean(parts["loss_s"])) if parts["loss_s"] else None,
            "loss_b": float(np.mean(parts["loss_b"])) if parts["loss_b"] else None,
            "loss_sb": float(np.mean(parts["loss_sb"])) if parts["loss_sb"] else None,
        }
        history.append(rec_e)
        print(
            f"epoch {epoch}/{args.epochs}  loss={mean:.4f}  "
            f"sem={rec_e['loss_s']:.4f}  bd={rec_e['loss_b']:.4f}  sb={rec_e['loss_sb']:.4f}",
            flush=True,
        )
        payload = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "epoch": epoch,
            "loss": mean,
            "arch": "official-XuJiacong-PIDNet-S + zero-init coarse-mask residual adapter",
            "num_classes": NUM_CLASSES,
            "in_channels": 3,
            "guide": "coarse-mask Conv3x3-s2+BN add after first stem Conv-BN-ReLU, BN gamma=0",
        }
        torch.save(payload, out_w / "last.pt")
        if mean < best:
            best = mean
            torch.save(payload, out_w / "best.pt")
            print(f"  saved best.pt  loss={best:.4f}", flush=True)
    rec = {
        "best_loss": best,
        "epochs": args.epochs,
        "elapsed_sec": time.time() - t0,
        "n_crops": len(ds),
        "crop_dir": str(crop_dir),
        "crop_size": CROP_SIZE,
        "box_expand": BOX_EXPAND,
        "batch": args.batch,
        "lr": args.lr,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "device": str(device),
        "in_channels": 3,
        "guide": {
            "kind": "residual_add_after_first_stem_conv_bn_relu",
            "encoder": "Conv2d(1,32,kernel=3,stride=2,padding=1,bias=False)+BatchNorm2d(32)",
            "init": "kaiming_normal on conv, BN gamma=0 beta=0",
            "coarse_value_range": "uint8 0/1, same as experiments 24/27",
            "stem_unchanged": True,
            "n_guide_params": int(n_guide),
        },
        "input_norm": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
        "num_classes": NUM_CLASSES,
        "n_params": n_params,
        "pretrained": imagenet_rec,
        "loss": {
            "semantic": "CrossEntropy aux_p*0.4 + main*1.0 (no OHEM)",
            "boundary": f"official BondaryLoss weighted BCE, coeff={BD_LOSS_COEFF}",
            "sb": f"CE(main, GT) on pixels with sigmoid(bd)>{BD_SB_THRESH}, else ignore {IGNORE_LABEL}",
            "vs_official_cityscapes": (
                "Official Cityscapes uses SGD lr=0.01 wd=0.0005 and OHEM CE "
                "(OHEMTHRES=0.9, OHEMKEEP=131072) for a long schedule. "
                "This run keeps experiment-27's AdamW / 100 epoch / batch=8 so the "
                "only intended change is the second-stage network."
            ),
            "vs_exp27": "Exp 27 used BCE+Dice on a 4-ch SmallUNet; exp 28/29 use official PIDNet losses.",
            "vs_exp28": "Same AdamW/100 epoch/batch=8/CE+BondaryLoss as exp 28; the only intended change is the coarse-mask residual adapter.",
        },
        "code": {
            "repo": "https://github.com/XuJiacong/PIDNet",
            "commit": "4c158cf",
            "vendor": str(VENDOR),
            "imagenet_weights": (
                "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/pidnet/"
                "pidnet-s_imagenet1k_20230306-715e6273.pth"
            ),
            "imagenet_weights_note": (
                "OpenMMLab conversion of official PIDNet-S ImageNet weights "
                "(mmseg configs: 'converted from the official repo'). Official "
                "Google Drive file 1hIBp_8maRr60-B3PF0NVtaA6TYBvO4y- is dead."
            ),
        },
        "history": history,
    }
    (Path(args.out_dir) / "train-metrics.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"PIDNET TRAINING COMPLETE  best_loss={best:.4f}  elapsed={rec['elapsed_sec']/3600:.3f}h", flush=True)


def _load_refiner(weights: Path, device):
    model = build_guided_pidnet(NUM_CLASSES, augment=True)
    payload = torch.load(weights, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _refine_full_mask(rgb, coarse, box, refiner, device):
    h, w = coarse.shape
    exp = expand_box(box, h, w)
    if exp is None:
        return coarse, False
    x1, y1, x2, y2 = exp
    crop_rgb = _resize(rgb[y1:y2, x1:x2], CROP_SIZE, is_mask=False)
    crop_c = _resize(coarse[y1:y2, x1:x2].astype(np.float32), CROP_SIZE, is_mask=True)
    crop_c = (crop_c > 0.5).astype(np.float32)[None, None]
    x = _normalize_rgb(crop_rgb).transpose(2, 0, 1)[None]
    with torch.no_grad():
        outs = refiner(torch.from_numpy(x).to(device), torch.from_numpy(crop_c).to(device))
        main = outs[1] if isinstance(outs, (list, tuple)) else outs
        main = F.interpolate(main, size=(CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=ALIGN_CORNERS)
        pred = torch.argmax(main, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    pred_full = cv2.resize(pred.astype(np.float32), (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    pred_full = (pred_full > 0.5).astype(np.uint8)
    out = coarse.copy()
    out[y1:y2, x1:x2] = pred_full
    return out, True


def eval_refine(args):
    """Refine existing experiment-17 val preds; do not call YOLO predict on val."""
    sys.path.insert(0, str(EVAL_DIR))
    from boundary_iou import boundary_iou
    from eval_experiment import (
        _assert_not_official,
        compose_aligned,
        crop_biou,
        load_existing_preds,
        save_preds,
        scale_report,
    )
    from run_eval_protocol import IMG_DIR, MATCH_IOU, greedy_match, image_d, load_crops, load_gt_masks

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _assert_not_official(out_dir)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    refiner = _load_refiner(Path(args.out_dir) / "weights" / "best.pt", device)
    yolo_preds = load_existing_preds("imgsz1024")
    paths = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) != 13:
        raise SystemExit(f"expected 13 val images, found {len(paths)}")
    if set(p.stem for p in paths) != set(yolo_preds):
        raise SystemExit("imgsz1024 pred stems do not match val images")

    pred_index = {}
    all_gt_biou = []
    n_gt = n_matched = 0
    n_refined = n_passthrough = 0
    boxes_unchanged = True
    conf_unchanged = True
    n_yolo_boxes = 0

    for path in paths:
        im = np.array(Image.open(path).convert("RGB"))
        h, w = im.shape[:2]
        d = image_d(h, w)
        gt_masks, _, _ = load_gt_masks(path.stem, w, h)
        yolo = yolo_preds[path.stem]
        yolo_masks = list(yolo["pred_masks"]) if len(yolo["pred_masks"]) else []
        yolo_boxes = np.asarray(yolo["pred_boxes"], dtype=np.float32)
        yolo_conf = np.asarray(yolo["pred_conf"], dtype=np.float32)
        n_yolo_boxes += int(len(yolo_boxes))
        refined = []
        for i, coarse in enumerate(yolo_masks):
            if coarse.shape != (h, w):
                coarse = cv2.resize(coarse.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                coarse = (coarse > 0.5).astype(np.uint8)
            else:
                coarse = (coarse > 0.5).astype(np.uint8)
            box = yolo_boxes[i] if i < len(yolo_boxes) else _box_from_mask(coarse)
            out, used = _refine_full_mask(im, coarse, box, refiner, device)
            refined.append(out)
            if used:
                n_refined += 1
            else:
                n_passthrough += 1
        out_boxes = yolo_boxes.copy() if len(yolo_boxes) else np.zeros((0, 4), dtype=np.float32)
        out_conf = yolo_conf.copy() if len(yolo_conf) else np.zeros((0,), dtype=np.float32)
        raw_boxes = np.asarray(yolo["pred_boxes"], dtype=np.float32) if len(yolo["pred_boxes"]) else np.zeros((0, 4), dtype=np.float32)
        raw_conf = np.asarray(yolo["pred_conf"], dtype=np.float32) if len(yolo["pred_conf"]) else np.zeros((0,), dtype=np.float32)
        if not np.array_equal(out_boxes, raw_boxes):
            boxes_unchanged = False
        if not np.array_equal(out_conf, raw_conf):
            conf_unchanged = False
        matches, _, _ = greedy_match(gt_masks, refined, MATCH_IOU)
        n_gt += len(gt_masks)
        n_matched += len(matches)
        biou_for_gt = [0.0] * len(gt_masks)
        for gi, pi, _ in matches:
            biou_for_gt[gi] = boundary_iou(gt_masks[gi], refined[pi], d=d)
        all_gt_biou.extend(biou_for_gt)
        pred_index[path.stem] = {
            "pred_masks": np.stack(refined) if refined else np.zeros((0, h, w), dtype=np.uint8),
            "pred_conf": out_conf,
            "pred_boxes": out_boxes,
            "gt_masks": np.stack(gt_masks) if gt_masks else np.zeros((0, h, w), dtype=np.uint8),
            "d": int(d),
            "width": w,
            "height": h,
        }
        print(
            f"{path.name}: gt={len(gt_masks)} refined={len(refined)} matched={len(matches)} "
            f"BIoU={float(np.mean(biou_for_gt)) if biou_for_gt else None}",
            flush=True,
        )

    metrics = {
        "n_gt_instances": n_gt,
        "n_matched": n_matched,
        "mean_boundary_iou_all_gt": float(np.mean(all_gt_biou)) if all_gt_biou else None,
        "first_stage_weights": str(args.weights),
        "first_stage_preds": str(EVAL_DIR / "preds" / "imgsz1024"),
        "refiner_weights": str(Path(args.out_dir) / "weights" / "best.pt"),
        "crop_size": CROP_SIZE,
        "box_expand": BOX_EXPAND,
        "in_channels": 3,
        "guide": "residual_add_after_first_stem_conv_bn_relu",
        "yolo_predict_rerun_on_val": False,
        "yolo_boxes_unchanged": bool(boxes_unchanged),
        "yolo_conf_unchanged": bool(conf_unchanged),
        "n_yolo_boxes": n_yolo_boxes,
        "n_refined": n_refined,
        "n_passthrough_coarse": n_passthrough,
        "device": str(device),
        "arch": "official-XuJiacong-PIDNet-S + zero-init coarse-mask residual adapter",
    }
    (out_dir / "metrics-refine.json").write_text(json.dumps(metrics, indent=2) + "\n")
    save_preds(pred_index, out_dir / "preds")
    proto_pred = EVAL_DIR / "preds" / METHOD
    _assert_not_official(proto_pred)
    if proto_pred.exists() and METHOD in {"proto", "imgsz1024", "refine", "refine256", "maskrcnn-teacher", "yolo-box-maskrcnn", "refine-pidnet"}:
        raise SystemExit(f"refusing to overwrite existing comparison preds: {proto_pred}")
    save_preds(pred_index, proto_pred)
    crops = load_crops()["crops"]
    baselines = {
        "imgsz1024": ("官方 proto 1024", load_existing_preds("imgsz1024")),
        "refine": ("YOLO + 边界 ROI U-Net 128", load_existing_preds("refine")),
        "refine256": ("YOLO 框外扩 + U-Net 256", load_existing_preds("refine256")),
        "refine-pidnet": ("YOLO 框外扩 + PIDNet-S RGB", load_existing_preds("refine-pidnet")),
        "maskrcnn-teacher": ("Mask R-CNN 教师", load_existing_preds("maskrcnn-teacher")),
        "yolo-box-maskrcnn": ("YOLO 框 + 教师 mask", load_existing_preds("yolo-box-maskrcnn")),
    }
    scale_report(
        METHOD,
        TITLE,
        pred_index,
        crops,
        out_dir / "scale-metrics.json",
        out_dir / "scale-metrics.md",
        baselines,
    )
    compose_aligned(
        out_dir,
        METHOD,
        TITLE,
        pred_index,
        ["imgsz1024", "refine", "refine256", "refine-pidnet", "maskrcnn-teacher", "yolo-box-maskrcnn"],
        ["官方 proto 1024", "YOLO + U-Net 128", "YOLO + U-Net 256", "PIDNet-S RGB", "Mask R-CNN 教师", "YOLO 框 + 教师 mask", TITLE],
        crops,
    )
    print("CLOSE-UPS", flush=True)
    for crop in crops:
        print(
            f"  {crop['id']}: imgsz1024={crop_biou(baselines['imgsz1024'][1], crop):.4f} "
            f"refine128={crop_biou(baselines['refine'][1], crop):.4f} "
            f"refine256={crop_biou(baselines['refine256'][1], crop):.4f} "
            f"pidnet={crop_biou(baselines['refine-pidnet'][1], crop):.4f} "
            f"teacher={crop_biou(baselines['maskrcnn-teacher'][1], crop):.4f} "
            f"yolo+teacher={crop_biou(baselines['yolo-box-maskrcnn'][1], crop):.4f} "
            f"pidnet+guide={crop_biou(pred_index, crop):.4f}",
            flush=True,
        )
    print("EVAL COMPLETE", json.dumps(metrics, indent=2), flush=True)


def score_ap(args):
    sys.path.insert(0, str(ROOT))
    from score_coco_ap import main as ap_main

    ap_main()


def dry_run(args):
    model = build_guided_pidnet(NUM_CLASSES, augment=True)
    rec = load_imagenet_weights(model.pidnet, Path(args.imagenet))
    x = torch.zeros(2, 3, CROP_SIZE, CROP_SIZE)
    g = torch.zeros(2, 1, CROP_SIZE, CROP_SIZE)
    g[:, :, 80:180, 80:180] = 1
    model.eval()
    with torch.no_grad():
        y = model(x, g)
        y0 = model(x, torch.zeros_like(g))
        y1 = model(x, g)
    assert isinstance(y, (list, tuple)) and len(y) == 3, type(y)
    # With BN gamma=0 the adapter output is 0 in eval, so a nonempty guide
    # must not change the logits at initialization.
    max_diff = max(float((a - b).abs().max()) for a, b in zip(y0, y1))
    print(
        f"Guided PIDNet-S dry-run ok: rgb={tuple(x.shape)} guide={tuple(g.shape)} "
        f"outs={[tuple(t.shape) for t in y]} params={sum(p.numel() for p in model.parameters())} "
        f"guide_params={sum(p.numel() for p in model.guide.parameters())} "
        f"imagenet_loaded={rec['n_loaded']}  eval_guide_max_diff={max_diff}",
        flush=True,
    )
    if max_diff > 1e-6:
        raise SystemExit(f"zero-init guide changed eval logits: max_diff={max_diff}")
    model.train()
    labels = torch.zeros(2, CROP_SIZE, CROP_SIZE, dtype=torch.long)
    labels[:, 80:180, 80:180] = 1
    bd = torch.stack([torch.from_numpy(make_boundary(labels[i].numpy())) for i in range(2)], 0)
    loss, det = official_pidnet_loss(model(x, g), labels, bd)
    print(f"loss dry-run ok: loss={float(loss.detach()):.4f} {det}", flush=True)
    box = expand_box([100, 50, 300, 250], 1000, 1000, 0.125)
    assert box == (75, 25, 325, 275), box
    print(f"expand_box dry-run ok: [100,50,300,250] -> {box}", flush=True)
    crop_dir = Path(args.crop_dir)
    n = len(list(crop_dir.glob('*.npz')))
    print(f"reuse experiment-27 crops: {n} npz in {crop_dir}", flush=True)
    if n != 255:
        raise SystemExit(f"expected 255 crops, found {n}")
    print("DRY-RUN complete, not training", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "eval", "ap", "all", "dry-run"], default="dry-run")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out-dir", type=Path, default=ROOT)
    parser.add_argument("--crop-dir", type=Path, default=DEFAULT_CROP_DIR)
    parser.add_argument("--imagenet", type=Path, default=DEFAULT_IMAGENET)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("EXPERIMENT 29  CV-30  YOLO-box expand + PIDNet-S + coarse-mask guide", flush=True)
    print(
        f"stage={args.stage}  yolo={args.weights}  crop_dir={args.crop_dir}  "
        f"imagenet={args.imagenet}  imgsz=1024  crop={CROP_SIZE}  expand={BOX_EXPAND}  in_ch=3+guide1",
        flush=True,
    )
    if args.stage == "dry-run":
        dry_run(args)
        return
    if args.stage in {"train", "all"}:
        train_pidnet(args)
    if args.stage in {"eval", "ap", "all"} and args.stage != "train":
        if args.stage in {"eval", "all"}:
            eval_refine(args)
        if args.stage in {"ap", "all"}:
            score_ap(args)
    elif args.stage == "train":
        pass
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
