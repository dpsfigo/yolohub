# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported to pure PyTorch for yolohub from MMDetection 3.3.0
# (commit cfd5d3a985b0249de009b67d04f37263e11cdf3d).
# Original source: https://github.com/open-mmlab/mmdetection

"""RTMDet-Ins detector: CSPNeXt + PAFPN + Ins head + official BGR preprocess."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from .cspnext import CSPNeXt
from .head import RTMDetInsSepBNHead
from .pafpn import CSPNeXtPAFPN
from .structures import InstanceData

# Official DetDataPreprocessor for RTMDet (BGR / Caffe).
PIXEL_MEAN = (103.53, 116.28, 123.675)
PIXEL_STD = (57.375, 57.12, 58.395)
PAD_VALUE = 114


def build_rtmdet_ins_m(num_classes: int = 1, norm_cfg=None, test_cfg=None, train_cfg=None) -> "RTMDetInsDetector":
    """CSPNeXt-M RTMDet-Ins (no DCN), same as official ins_m + balloon overrides."""
    if norm_cfg is None:
        # Experiment 31 balloon config: type=BN, requires_grad=True (PyTorch BN defaults).
        norm_cfg = dict(type="BN", requires_grad=True)
    act_cfg = dict(type="SiLU", inplace=True)
    if test_cfg is None:
        test_cfg = dict(
            nms_pre=1000,
            min_bbox_size=0,
            score_thr=0.001,
            nms=dict(type="nms", iou_threshold=0.6),
            max_per_img=100,
            mask_thr_binary=0.5,
        )
    if train_cfg is None:
        train_cfg = dict(
            assigner=dict(type="DynamicSoftLabelAssigner", topk=13),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        )
    return RTMDetInsDetector(
        num_classes=num_classes,
        deepen_factor=0.67,
        widen_factor=0.75,
        neck_in_channels=(192, 384, 768),
        neck_out_channels=192,
        num_csp_blocks=2,
        feat_channels=192,
        norm_cfg=norm_cfg,
        act_cfg=act_cfg,
        train_cfg=train_cfg,
        test_cfg=test_cfg,
    )


class RTMDetInsDetector(nn.Module):
    """Pure-PyTorch RTMDet-Ins with official key names: backbone / neck / bbox_head."""

    def __init__(
        self,
        num_classes: int = 1,
        deepen_factor: float = 0.67,
        widen_factor: float = 0.75,
        neck_in_channels=(192, 384, 768),
        neck_out_channels: int = 192,
        num_csp_blocks: int = 2,
        feat_channels: int = 192,
        stacked_convs: int = 2,
        norm_cfg=dict(type="BN", requires_grad=True),
        act_cfg=dict(type="SiLU", inplace=True),
        train_cfg=None,
        test_cfg=None,
        pixel_mean=PIXEL_MEAN,
        pixel_std=PIXEL_STD,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(1, 3, 1, 1), persistent=False)
        self.backbone = CSPNeXt(
            arch="P5",
            deepen_factor=deepen_factor,
            widen_factor=widen_factor,
            expand_ratio=0.5,
            channel_attention=True,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            out_indices=(2, 3, 4),
        )
        self.neck = CSPNeXtPAFPN(
            in_channels=list(neck_in_channels),
            out_channels=neck_out_channels,
            num_csp_blocks=num_csp_blocks,
            expand_ratio=0.5,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        self.bbox_head = RTMDetInsSepBNHead(
            num_classes=num_classes,
            in_channels=neck_out_channels,
            feat_channels=feat_channels,
            stacked_convs=stacked_convs,
            share_conv=True,
            with_objectness=False,
            pred_kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            anchor_generator=dict(type="MlvlPointGenerator", offset=0, strides=[8, 16, 32]),
            train_cfg=train_cfg,
            test_cfg=test_cfg,
        )
        # YOLO Model / BaseTrainer attributes (do not affect official key names).
        self.nc = num_classes
        self.names = {i: str(i) for i in range(num_classes)}
        self.task = "segment"
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        self.yaml = {"nc": num_classes, "type": "RTMDetIns", "variant": "m", "task": "segment"}
        self.args = {}
        self.criterion = None  # BaseTrainer checks unwrap_model(model).criterion.update

    def extract_feat(self, x: Tensor) -> tuple[Tensor, ...]:
        return self.neck(self.backbone(x))

    def preprocess(self, imgs_bgr: Tensor) -> Tensor:
        """imgs_bgr: float tensor (N,3,H,W) in 0-255 BGR, already padded."""
        return (imgs_bgr - self.pixel_mean) / self.pixel_std

    def forward(self, imgs_bgr, *args, **kwargs):
        """Tensor input returns official head features; a YOLO batch dict returns (loss, items)."""
        if isinstance(imgs_bgr, dict):
            return self.loss(imgs_bgr, *args, **kwargs)
        x = self.preprocess(imgs_bgr)
        return self.bbox_head(self.extract_feat(x))

    def _reduce_loss_dict(self, loss_dict: dict):
        items = {}
        total = 0
        for k, v in loss_dict.items():
            val = sum(v) if isinstance(v, (list, tuple)) else v
            items[k] = val.detach()
            total = total + val
        return total, items

    def loss(self, imgs_bgr, batch_gt_instances=None, batch_img_metas=None, batch_gt_instances_ignore=None, preds=None):
        """Official head losses. Accepts a YOLO-style batch dict or explicit (imgs, gts, metas).

        When called with a dict, returns ``(total_loss, loss_items)`` for BaseTrainer.
        The standalone trainer still uses the raw official ``loss_dict``.
        """
        yolo_style = isinstance(imgs_bgr, dict)
        if yolo_style:
            batch = imgs_bgr
            imgs_bgr = batch["img"]
            batch_gt_instances = batch["gt_instances"]
            batch_img_metas = batch["img_metas"]
        x = self.preprocess(imgs_bgr)
        feats = self.extract_feat(x)
        loss_dict = self.bbox_head.loss(feats, batch_gt_instances, batch_img_metas, batch_gt_instances_ignore)
        if yolo_style:
            return self._reduce_loss_dict(loss_dict)
        return loss_dict

    @torch.no_grad()
    def predict(self, imgs_bgr: Tensor, batch_img_metas, rescale: bool = True):
        self.eval()
        x = self.preprocess(imgs_bgr)
        feats = self.extract_feat(x)
        return self.bbox_head.predict(feats, batch_img_metas, rescale=rescale, cfg=self.test_cfg)

    def load(self, weights, map_location="cpu", strict: bool = False, log=print) -> dict | None:
        """Load an official / exp-31 state dict, a YOLO-style .pt, or another module."""
        if weights is None:
            return None
        if isinstance(weights, nn.Module):
            missing, unexpected = self.load_state_dict(weights.state_dict(), strict=False)
            return {"loaded": "module", "missing_in_ckpt": list(missing), "unexpected": list(unexpected)}
        if isinstance(weights, (str, Path)):
            return self.load_checkpoint(weights, map_location=map_location, strict=strict, log=log)
        if isinstance(weights, dict):
            from .weights import load_state_dict_into

            return load_state_dict_into(self, weights, strict=strict, log=log)
        raise TypeError(f"Unsupported weights type: {type(weights)}")

    def load_checkpoint(self, path, map_location="cpu", strict: bool = False, log=print) -> dict:
        from .weights import load_official_state_dict

        return load_official_state_dict(self, path, map_location=map_location, strict=strict, log=log)


class RTMDetInsModel(RTMDetInsDetector):
    """Constructor compatible with YOLO Model._new / Trainer.get_model (cfg dict, nc, verbose)."""

    def __init__(self, cfg=None, ch: int = 3, nc: int | None = None, verbose: bool = True):
        yaml_cfg = dict(cfg) if isinstance(cfg, dict) else {"type": "RTMDetIns", "variant": "m", "task": "segment"}
        num_classes = int(nc if nc is not None else yaml_cfg.get("nc", 80))
        super().__init__(num_classes=num_classes)
        yaml_cfg = dict(yaml_cfg)
        yaml_cfg["nc"] = num_classes
        yaml_cfg.setdefault("type", "RTMDetIns")
        yaml_cfg.setdefault("variant", "m")
        yaml_cfg.setdefault("task", "segment")
        self.yaml = yaml_cfg
        self.nc = num_classes
        self.names = {i: str(i) for i in range(num_classes)}
        self.task = "segment"
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        if verbose:
            n = sum(p.numel() for p in self.parameters())
            print(f"RTMDet-Ins-M: {n:,} parameters, nc={num_classes}")
