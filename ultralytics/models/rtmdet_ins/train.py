# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""YOLO BaseTrainer subclass for official RTMDet-Ins (independent of Segment26)."""
from __future__ import annotations

import math
from copy import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from .data import YOLOSegRTMDetDataset, collate_rtmdet_batch
from .detector import RTMDetInsModel, build_rtmdet_ins_m
from .ema import ExpMomentumEMA
from .plots import plot_train_batch
from .val import RTMDetInsValidator


# Official RTMDet-Ins-M + balloon overrides (experiment 31).
RTMDET_TRAIN_DEFAULTS = dict(
    task="segment",
    imgsz=1024,
    batch=2,
    nbs=2,
    optimizer="AdamW",
    lr0=0.00025,
    lrf=0.05,
    momentum=0.9,
    weight_decay=0.05,
    warmup_epochs=3.0,
    warmup_bias_lr=0.0,
    warmup_momentum=0.9,
    amp=False,
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    close_mosaic=0,
    cos_lr=False,
    plots=True,
    val=True,
    save=True,
)


def official_param_groups(model, weight_decay: float = 0.05, lr: float = 0.00025):
    """Official paramwise_cfg: bias and norm have decay 0."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith(".bias") or ".bn." in name or name.endswith(".bn.weight"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay, "lr": lr, "initial_lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr, "initial_lr": lr},
    ]


class RTMDetInsTrainer(BaseTrainer):
    """Train RTMDet-Ins through the YOLO engine: runs/segment, best.pt / last.pt, results.csv, plots.

    Algorithm, assigner, losses, decode/NMS and official Resize+Pad preprocess stay those of
    RTMDet-Ins. This is not a Segment26 trainer.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict | None = None, _callbacks: dict | None = None):
        overrides = dict(overrides or {})
        overrides["task"] = "segment"
        for k, v in RTMDET_TRAIN_DEFAULTS.items():
            overrides.setdefault(k, v)
        # Keep official weight-decay unscaled: accumulate = nbs / batch should stay 1 unless the user set nbs.
        if "nbs" not in overrides:
            overrides["nbs"] = overrides.get("batch", RTMDET_TRAIN_DEFAULTS["batch"])
        super().__init__(cfg, overrides, _callbacks)

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        nc = int(self.data["nc"])
        model = RTMDetInsModel(cfg=cfg, nc=nc, verbose=verbose and RANK == -1)
        model.names = self.data.get("names") or model.names
        model.task = "segment"
        if weights is not None:
            model.load(weights)
        return model

    def setup_model(self):
        if isinstance(self.model, torch.nn.Module):
            return
        cfg, weights, ckpt = self.model, None, None
        model_path = str(self.model)
        if model_path.lower().endswith(".pt"):
            try:
                weights, ckpt = load_checkpoint(self.model)
                cfg = getattr(weights, "yaml", cfg)
            except (TypeError, Exception):
                weights = self.model  # official / exp-31 raw state, loaded in get_model
        if self.resume and ckpt is not None:
            weights = ckpt.get("ema") or ckpt.get("model")
        elif isinstance(getattr(self.args, "pretrained", None), (str, Path)) and str(self.args.pretrained) not in {
            "True",
            "False",
            "true",
            "false",
        }:
            pre = Path(self.args.pretrained)
            if pre.suffix.lower() == ".pt":
                try:
                    weights, _ = load_checkpoint(pre)
                except Exception:
                    weights = str(pre)
            else:
                weights = str(pre)
        elif self.args.pretrained is False:
            weights = None
        self.model = self.get_model(cfg=cfg, weights=weights, verbose=RANK in {-1, 0})
        return ckpt

    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        split = "train" if mode == "train" else (self.args.split or "val")
        if split not in {"train", "val", "test"}:
            split = "val"
        # balloon-seg has no test split; fall back to val.
        yaml_path = self.args.data
        return YOLOSegRTMDetDataset(
            yaml_path,
            split=split if split != "test" else "val",
            imgsz=int(self.args.imgsz),
            flip_prob=0.5 if mode == "train" else 0.0,
            training=(mode == "train"),
        )

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        dataset = self.build_dataset(dataset_path, mode=mode, batch=batch_size)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(mode == "train"),
            num_workers=int(self.args.workers or 0),
            collate_fn=collate_rtmdet_batch,
            pin_memory=False,
            drop_last=False,
        )

    def preprocess_batch(self, batch: dict) -> dict:
        """Keep official BGR 0-255; only move tensors / InstanceData to the device."""
        device = self.device
        batch["img"] = batch["img"].to(device, dtype=torch.float32)
        for key in ("gt_instances", "gt_ori"):
            if key not in batch:
                continue
            moved = []
            for gt in batch[key]:
                gt.bboxes = gt.bboxes.to(device)
                gt.labels = gt.labels.to(device)
                gt.masks = gt.masks.to(device)
                moved.append(gt)
            batch[key] = moved
        if torch.is_tensor(batch.get("cls")):
            batch["cls"] = batch["cls"].to(device)
        return batch

    def get_validator(self):
        return RTMDetInsValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Official AdamW + paramwise decay (do not use YOLO's auto optimizer or scaled wd)."""
        lr = float(self.args.lr0)
        wd = float(self.args.weight_decay)
        beta1 = float(self.args.momentum)
        LOGGER.info(f"{colorstr('optimizer:')} official AdamW(lr={lr}, wd={wd}, betas=({beta1}, 0.999)) paramwise")
        return torch.optim.AdamW(
            official_param_groups(model, weight_decay=wd, lr=lr),
            lr=lr,
            betas=(beta1, 0.999),
        )

    def _setup_scheduler(self):
        """Official-like policy: stay at lr0 until mid-training, then cosine to lr0 * lrf."""

        def lf(epoch):
            cosine_begin = max(self.epochs // 2, 1)
            if epoch < cosine_begin:
                return 1.0
            t_max = max(self.epochs - cosine_begin, 1)
            progress = min(max(epoch - cosine_begin, 0) / t_max, 1.0)
            eta_min = float(self.args.lrf)
            return eta_min + 0.5 * (1.0 - eta_min) * (1.0 + math.cos(math.pi * progress))

        self.lf = lf
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def _get_warmup_iterations(self, num_batches):
        # Official LinearLR over the first 100 iterations (not a fraction of epochs).
        return 100 if self.epochs > 0 else 0

    def _setup_train(self):
        super()._setup_train()
        # Official ExpMomentumEMA (momentum=0.0002, gamma=2000), replacing YOLO ModelEMA.
        self.ema = ExpMomentumEMA(unwrap_model(self.model), momentum=0.0002, gamma=2000, update_buffers=True)
        # Prevent BaseTrainer from scaling official weight decay after a batch-size change.
        for group in self.optimizer.param_groups:
            if group.get("weight_decay", 0) > 0:
                group["weight_decay"] = float(self.args.weight_decay)

    def progress_string(self):
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Instances",
            "Size",
        )

    def plot_training_samples(self, batch, ni):
        try:
            plot_train_batch(batch, self.save_dir / f"train_batch{ni}.jpg", names=self.data.get("names"))
        except Exception as e:
            LOGGER.warning(f"train_batch plot failed: {e}")

    def plot_training_labels(self):
        """Skip YOLO letterbox label-distribution plots; RTMDet-Ins uses a different dataset object."""
        return

    def set_model_attributes(self):
        self.model.nc = self.data["nc"]
        self.model.names = self.data["names"]
        self.model.task = "segment"
        self.model.args = self.args
