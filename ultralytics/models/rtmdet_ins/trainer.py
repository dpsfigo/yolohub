# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Standalone RTMDet-Ins trainer that reuses YOLO-seg yaml/polygons and
a BaseTrainer-like loop (AdamW, paramwise decay, official EMA, device, ckpt).

This does not go through YOLO Segment26 losses or assigners.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import YOLOSegRTMDetDataset, collate_rtmdet
from .detector import RTMDetInsDetector, build_rtmdet_ins_m
from .ema import ExpMomentumEMA


def param_groups_no_decay(model, weight_decay: float = 0.05, lr: float = 0.00025):
    """Official paramwise_cfg: norm and bias have decay 0."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith(".bias") or ".bn." in name or name.endswith(".bn.weight"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay, "lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr},
    ]


def build_param_scheduler(optimizer, base_lr, warmup_iters=100, warmup_start=1e-5, epochs=50, cosine_begin=25, iter_per_epoch=None):
    """Linear warmup (by iter) then cosine from cosine_begin to epochs (by iter)."""

    def lr_at(step, epoch):
        if step < warmup_iters:
            # LinearLR start_factor=1e-5 over first 100 iters
            factor = warmup_start + (1.0 - warmup_start) * (step / max(warmup_iters, 1))
            return factor
        if epoch < cosine_begin:
            return 1.0
        # CosineAnnealingLR eta_min = 0.05 * base_lr, T_max = epochs - cosine_begin
        t_max = max(epochs - cosine_begin, 1)
        progress = min(max(epoch - cosine_begin, 0) / t_max, 1.0)
        eta_min_ratio = 0.05
        return eta_min_ratio + 0.5 * (1.0 - eta_min_ratio) * (1 + math.cos(math.pi * progress))

    return lr_at


def _move_gt(gt, device):
    gt.bboxes = gt.bboxes.to(device)
    gt.labels = gt.labels.to(device)
    gt.masks = gt.masks.to(device)
    return gt


def sum_losses(loss_dict):
    total = 0.0
    out = {}
    for k, v in loss_dict.items():
        if isinstance(v, (list, tuple)):
            val = sum(x if torch.is_tensor(x) else x for x in v)
        else:
            val = v
        out[k] = float(val.detach()) if torch.is_tensor(val) else float(val)
        total = total + val
    return total, out


class RTMDetInsTrainer:
    """Minimal trainer for the ported detector. Not a YOLO Segment trainer."""

    def __init__(
        self,
        data_yaml,
        imgsz=1024,
        batch=2,
        epochs=50,
        lr=0.00025,
        weight_decay=0.05,
        device="mps",
        workers=0,
        work_dir="runs/rtmdet-ins",
        pretrained=None,
        num_classes=1,
        flip_prob=0.5,
        use_ema=True,
    ):
        self.data_yaml = data_yaml
        self.imgsz = imgsz
        self.batch = batch
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = torch.device(device)
        self.workers = workers
        self.work_dir = Path(work_dir)
        self.pretrained = pretrained
        self.num_classes = num_classes
        self.flip_prob = flip_prob
        self.use_ema = use_ema
        self.model = build_rtmdet_ins_m(num_classes=num_classes)
        if pretrained:
            self.model.load_checkpoint(pretrained, map_location="cpu")
        self.model.to(self.device)

    def build_loaders(self):
        train_set = YOLOSegRTMDetDataset(self.data_yaml, split="train", imgsz=self.imgsz, flip_prob=self.flip_prob, training=True)
        val_set = YOLOSegRTMDetDataset(self.data_yaml, split="val", imgsz=self.imgsz, flip_prob=0.0, training=False)
        train_loader = DataLoader(train_set, batch_size=self.batch, shuffle=True, num_workers=self.workers, collate_fn=collate_rtmdet, pin_memory=False)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=self.workers, collate_fn=collate_rtmdet, pin_memory=False)
        return train_loader, val_loader

    def dry_run(self, steps: int = 1) -> dict:
        """Short forward+backward smoke test (no checkpointing)."""
        self.model.train()
        loader, _ = self.build_loaders()
        opt = torch.optim.AdamW(param_groups_no_decay(self.model, self.weight_decay, self.lr), lr=self.lr)
        images, gts, metas = next(iter(loader))
        images = images.to(self.device)
        gts = [_move_gt(g, self.device) for g in gts]
        losses = None
        t0 = time.time()
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            loss_dict = self.model.loss(images, gts, metas)
            total, logs = sum_losses(loss_dict)
            if not torch.isfinite(total):
                raise RuntimeError(f"non-finite loss at dry-run step {i}: {logs}")
            total.backward()
            opt.step()
            losses = logs
            losses["total"] = float(total.detach())
        return {"seconds": time.time() - t0, "losses": losses, "device": str(self.device)}

    def train(self):
        self.work_dir.mkdir(parents=True, exist_ok=True)
        train_loader, val_loader = self.build_loaders()
        opt = torch.optim.AdamW(param_groups_no_decay(self.model, self.weight_decay, self.lr), lr=self.lr)
        ema = ExpMomentumEMA(self.model, momentum=0.0002, update_buffers=True) if self.use_ema else None
        lr_fn = build_param_scheduler(opt, self.lr, warmup_iters=100, epochs=self.epochs, cosine_begin=max(self.epochs // 2, 1))
        step = 0
        for epoch in range(self.epochs):
            self.model.train()
            for images, gts, metas in train_loader:
                factor = lr_fn(step, epoch)
                for pg in opt.param_groups:
                    pg["lr"] = self.lr * factor
                images = images.to(self.device)
                gts = [_move_gt(g, self.device) for g in gts]
                opt.zero_grad(set_to_none=True)
                loss_dict = self.model.loss(images, gts, metas)
                total, logs = sum_losses(loss_dict)
                total.backward()
                opt.step()
                if ema is not None:
                    ema.update(self.model)
                step += 1
            # end-of-epoch ckpt of EMA weights (matches official "saved state is EMA")
            state = ema.state_dict() if ema is not None else self.model.state_dict()
            torch.save(state, self.work_dir / "last_state.pth")
            print(f"epoch {epoch+1}/{self.epochs} last_total={logs} lr={opt.param_groups[0]['lr']:.6g}", flush=True)
        return self.work_dir / "last_state.pth"
