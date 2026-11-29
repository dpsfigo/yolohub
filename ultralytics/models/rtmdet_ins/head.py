# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported to pure PyTorch for yolohub from MMDetection 3.3.0
# (commit cfd5d3a985b0249de009b67d04f37263e11cdf3d).
# Original source: https://github.com/open-mmlab/mmdetection

"""RTMDet-Ins SepBN head, mask prototype branch, assign/loss and post-process."""
from __future__ import annotations

import copy
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .assigner import DynamicSoftLabelAssigner
from .box_ops import (
    DistancePointBBoxCoder,
    MlvlPointGenerator,
    anchor_inside_flags,
    batched_nms,
    cat_boxes,
    distance2bbox,
    filter_scores_and_topk,
    get_box_tensor,
    get_box_wh,
    images_to_levels,
    multi_apply,
    scale_boxes,
    select_single_mlvl,
    unmap,
)
from .bricks import ConvModule
from .losses import DiceLoss, GIoULoss, QualityFocalLoss
from .structures import InstanceData, PseudoSampler


def reduce_mean(tensor: Tensor) -> Tensor:
    """Single-process stand-in for official dist-reduce_mean."""
    return tensor


def normal_init(module, mean=0, std=0.01, bias=0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def constant_init(module, val, bias=0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def bias_init_with_prob(prior_prob: float) -> float:
    return float(-math.log((1 - prior_prob) / prior_prob))


class MaskFeatModule(nn.Module):
    """Fuses P3-P5 into 8 mask prototypes (official MaskFeatModule)."""

    def __init__(
        self,
        in_channels: int,
        feat_channels: int = 256,
        stacked_convs: int = 4,
        num_levels: int = 3,
        num_prototypes: int = 8,
        act_cfg=dict(type="ReLU", inplace=True),
        norm_cfg=dict(type="BN"),
    ) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.fusion_conv = nn.Conv2d(num_levels * in_channels, in_channels, 1)
        convs = []
        for i in range(stacked_convs):
            in_c = in_channels if i == 0 else feat_channels
            convs.append(ConvModule(in_c, feat_channels, 3, padding=1, act_cfg=act_cfg, norm_cfg=norm_cfg))
        self.stacked_convs = nn.Sequential(*convs)
        self.projection = nn.Conv2d(feat_channels, num_prototypes, kernel_size=1)

    def forward(self, features: tuple[Tensor, ...]) -> Tensor:
        fusion_feats = [features[0]]
        size = features[0].shape[-2:]
        for i in range(1, self.num_levels):
            f = F.interpolate(features[i], size=size, mode="bilinear")
            fusion_feats.append(f)
        fusion_feats = torch.cat(fusion_feats, dim=1)
        fusion_feats = self.fusion_conv(fusion_feats)
        mask_features = self.stacked_convs(fusion_feats)
        return self.projection(mask_features)


class RTMDetInsSepBNHead(nn.Module):
    """Official RTMDetInsSepBNHead (share_conv=True, with_objectness=False).

    Note: official MMDetection 3.3.0 appends ``cls_convs`` into ``reg_convs``
    (the locally built ``reg_convs`` tower is discarded). Experiment 31
    checkpoints therefore have identical cls/reg towers. This port keeps
    that behavior so official keys and forward both match.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int,
        feat_channels: int = 256,
        stacked_convs: int = 2,
        share_conv: bool = True,
        with_objectness: bool = False,
        pred_kernel_size: int = 1,
        num_prototypes: int = 8,
        dyconv_channels: int = 8,
        num_dyconvs: int = 3,
        mask_loss_stride: int = 4,
        conv_cfg=None,
        norm_cfg=dict(type="BN", requires_grad=True),
        act_cfg=dict(type="SiLU", inplace=True),
        anchor_generator=None,
        bbox_coder=None,
        loss_cls=None,
        loss_bbox=None,
        loss_mask=None,
        train_cfg=None,
        test_cfg=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.stacked_convs = stacked_convs
        self.share_conv = share_conv
        self.with_objectness = with_objectness
        self.pred_kernel_size = pred_kernel_size
        self.num_prototypes = num_prototypes
        self.dyconv_channels = dyconv_channels
        self.num_dyconvs = num_dyconvs
        self.mask_loss_stride = mask_loss_stride
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.train_cfg = train_cfg or {}
        self.test_cfg = test_cfg or {}
        self.use_sigmoid_cls = True
        self.cls_out_channels = num_classes
        strides = (anchor_generator or {}).get("strides", [8, 16, 32])
        offset = (anchor_generator or {}).get("offset", 0)
        self.prior_generator = MlvlPointGenerator(strides=strides, offset=offset)
        self.num_base_priors = self.prior_generator.num_base_priors[0]
        self.bbox_coder = DistancePointBBoxCoder()
        self.loss_cls = QualityFocalLoss(use_sigmoid=True, beta=2.0, loss_weight=1.0)
        self.loss_bbox = GIoULoss(loss_weight=2.0)
        self.loss_mask = DiceLoss(loss_weight=2.0, eps=5e-6, reduction="mean")
        assigner_cfg = (self.train_cfg or {}).get("assigner", {})
        self.assigner = DynamicSoftLabelAssigner(topk=assigner_cfg.get("topk", 13))
        self.sampler = PseudoSampler()
        self._init_layers()

    def _init_layers(self) -> None:
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.kernel_convs = nn.ModuleList()
        self.rtm_cls = nn.ModuleList()
        self.rtm_reg = nn.ModuleList()
        self.rtm_kernel = nn.ModuleList()
        self.rtm_obj = nn.ModuleList()

        weight_nums, bias_nums = [], []
        for i in range(self.num_dyconvs):
            if i == 0:
                weight_nums.append((self.num_prototypes + 2) * self.dyconv_channels)
                bias_nums.append(self.dyconv_channels)
            elif i == self.num_dyconvs - 1:
                weight_nums.append(self.dyconv_channels)
                bias_nums.append(1)
            else:
                weight_nums.append(self.dyconv_channels * self.dyconv_channels)
                bias_nums.append(self.dyconv_channels)
        self.weight_nums = weight_nums
        self.bias_nums = bias_nums
        self.num_gen_params = sum(weight_nums) + sum(bias_nums)
        pred_pad_size = self.pred_kernel_size // 2

        for n in range(len(self.prior_generator.strides)):
            cls_convs = nn.ModuleList()
            reg_convs = nn.ModuleList()
            kernel_convs = nn.ModuleList()
            for i in range(self.stacked_convs):
                chn = self.in_channels if i == 0 else self.feat_channels
                cls_convs.append(
                    ConvModule(chn, self.feat_channels, 3, stride=1, padding=1, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
                )
                reg_convs.append(
                    ConvModule(chn, self.feat_channels, 3, stride=1, padding=1, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
                )
                kernel_convs.append(
                    ConvModule(chn, self.feat_channels, 3, stride=1, padding=1, conv_cfg=self.conv_cfg, norm_cfg=self.norm_cfg, act_cfg=self.act_cfg)
                )
            self.cls_convs.append(cls_convs)
            # Official typo reproduced on purpose (see class docstring).
            self.reg_convs.append(cls_convs)
            self.kernel_convs.append(kernel_convs)
            self.rtm_cls.append(
                nn.Conv2d(self.feat_channels, self.num_base_priors * self.cls_out_channels, self.pred_kernel_size, padding=pred_pad_size)
            )
            self.rtm_reg.append(
                nn.Conv2d(self.feat_channels, self.num_base_priors * 4, self.pred_kernel_size, padding=pred_pad_size)
            )
            self.rtm_kernel.append(
                nn.Conv2d(self.feat_channels, self.num_gen_params, self.pred_kernel_size, padding=pred_pad_size)
            )
            if self.with_objectness:
                self.rtm_obj.append(nn.Conv2d(self.feat_channels, 1, self.pred_kernel_size, padding=pred_pad_size))

        if self.share_conv:
            for n in range(len(self.prior_generator.strides)):
                for i in range(self.stacked_convs):
                    self.cls_convs[n][i].conv = self.cls_convs[0][i].conv
                    self.reg_convs[n][i].conv = self.reg_convs[0][i].conv

        self.mask_head = MaskFeatModule(
            in_channels=self.in_channels,
            feat_channels=self.feat_channels,
            stacked_convs=4,
            num_levels=len(self.prior_generator.strides),
            num_prototypes=self.num_prototypes,
            act_cfg=self.act_cfg,
            norm_cfg=self.norm_cfg,
        )

    def init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                normal_init(m, mean=0, std=0.01)
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm, nn.GroupNorm)):
                constant_init(m, 1)
        bias_cls = bias_init_with_prob(0.01)
        for rtm_cls, rtm_reg, rtm_kernel in zip(self.rtm_cls, self.rtm_reg, self.rtm_kernel):
            normal_init(rtm_cls, std=0.01, bias=bias_cls)
            normal_init(rtm_reg, std=0.01, bias=1)
        if self.with_objectness:
            for rtm_obj in self.rtm_obj:
                normal_init(rtm_obj, std=0.01, bias=bias_cls)

    def forward(self, feats: tuple[Tensor, ...]):
        mask_feat = self.mask_head(feats)
        cls_scores, bbox_preds, kernel_preds = [], [], []
        for idx, (x, stride) in enumerate(zip(feats, self.prior_generator.strides)):
            cls_feat = x
            reg_feat = x
            kernel_feat = x
            for cls_layer in self.cls_convs[idx]:
                cls_feat = cls_layer(cls_feat)
            cls_score = self.rtm_cls[idx](cls_feat)
            for kernel_layer in self.kernel_convs[idx]:
                kernel_feat = kernel_layer(kernel_feat)
            kernel_pred = self.rtm_kernel[idx](kernel_feat)
            for reg_layer in self.reg_convs[idx]:
                reg_feat = reg_layer(reg_feat)
            if self.with_objectness:
                raise NotImplementedError("objectness branch is disabled in official RTMDet-Ins")
            reg_dist = F.relu(self.rtm_reg[idx](reg_feat)) * stride[0]
            cls_scores.append(cls_score)
            bbox_preds.append(reg_dist)
            kernel_preds.append(kernel_pred)
        return tuple(cls_scores), tuple(bbox_preds), tuple(kernel_preds), mask_feat

    def predict(self, feats, batch_img_metas, rescale: bool = True, cfg=None):
        outs = self.forward(feats)
        return self.predict_by_feat(*outs, batch_img_metas=batch_img_metas, cfg=cfg, rescale=rescale, with_nms=True)

    def predict_by_feat(
        self,
        cls_scores,
        bbox_preds,
        kernel_preds,
        mask_feat,
        score_factors=None,
        batch_img_metas=None,
        cfg=None,
        rescale: bool = False,
        with_nms: bool = True,
    ):
        assert len(cls_scores) == len(bbox_preds)
        with_score_factors = score_factors is not None
        num_levels = len(cls_scores)
        featmap_sizes = [cls_scores[i].shape[-2:] for i in range(num_levels)]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes, dtype=cls_scores[0].dtype, device=cls_scores[0].device, with_stride=True
        )
        result_list = []
        for img_id in range(len(batch_img_metas)):
            img_meta = batch_img_metas[img_id]
            cls_score_list = select_single_mlvl(cls_scores, img_id, detach=True)
            bbox_pred_list = select_single_mlvl(bbox_preds, img_id, detach=True)
            kernel_pred_list = select_single_mlvl(kernel_preds, img_id, detach=True)
            if with_score_factors:
                score_factor_list = select_single_mlvl(score_factors, img_id, detach=True)
            else:
                score_factor_list = [None for _ in range(num_levels)]
            result_list.append(
                self._predict_by_feat_single(
                    cls_score_list=cls_score_list,
                    bbox_pred_list=bbox_pred_list,
                    kernel_pred_list=kernel_pred_list,
                    mask_feat=mask_feat[img_id],
                    score_factor_list=score_factor_list,
                    mlvl_priors=mlvl_priors,
                    img_meta=img_meta,
                    cfg=cfg,
                    rescale=rescale,
                    with_nms=with_nms,
                )
            )
        return result_list

    def _predict_by_feat_single(
        self,
        cls_score_list,
        bbox_pred_list,
        kernel_pred_list,
        mask_feat,
        score_factor_list,
        mlvl_priors,
        img_meta,
        cfg,
        rescale=False,
        with_nms=True,
    ):
        with_score_factors = score_factor_list[0] is not None
        cfg = self.test_cfg if cfg is None else cfg
        cfg = copy.deepcopy(cfg)
        img_shape = img_meta["img_shape"]
        nms_pre = cfg.get("nms_pre", -1)
        mlvl_bbox_preds, mlvl_kernels, mlvl_valid_priors = [], [], []
        mlvl_scores, mlvl_labels = [], []
        mlvl_score_factors = [] if with_score_factors else None
        for cls_score, bbox_pred, kernel_pred, score_factor, priors in zip(
            cls_score_list, bbox_pred_list, kernel_pred_list, score_factor_list, mlvl_priors
        ):
            dim = self.bbox_coder.encode_size
            bbox_pred = bbox_pred.permute(1, 2, 0).reshape(-1, dim)
            if with_score_factors:
                score_factor = score_factor.permute(1, 2, 0).reshape(-1).sigmoid()
            cls_score = cls_score.permute(1, 2, 0).reshape(-1, self.cls_out_channels)
            kernel_pred = kernel_pred.permute(1, 2, 0).reshape(-1, self.num_gen_params)
            scores = cls_score.sigmoid() if self.use_sigmoid_cls else cls_score.softmax(-1)[:, :-1]
            score_thr = cfg.get("score_thr", 0)
            results = filter_scores_and_topk(
                scores, score_thr, nms_pre, dict(bbox_pred=bbox_pred, priors=priors, kernel_pred=kernel_pred)
            )
            scores, labels, keep_idxs, filtered_results = results
            bbox_pred = filtered_results["bbox_pred"]
            priors = filtered_results["priors"]
            kernel_pred = filtered_results["kernel_pred"]
            mlvl_bbox_preds.append(bbox_pred)
            mlvl_valid_priors.append(priors)
            mlvl_scores.append(scores)
            mlvl_labels.append(labels)
            mlvl_kernels.append(kernel_pred)
            if with_score_factors:
                mlvl_score_factors.append(score_factor[keep_idxs])
        bbox_pred = torch.cat(mlvl_bbox_preds)
        priors = cat_boxes(mlvl_valid_priors)
        bboxes = self.bbox_coder.decode(priors[..., :2], bbox_pred, max_shape=img_shape)
        results = InstanceData()
        results.bboxes = bboxes
        results.priors = priors
        results.scores = torch.cat(mlvl_scores)
        results.labels = torch.cat(mlvl_labels)
        results.kernels = torch.cat(mlvl_kernels)
        if with_score_factors:
            results.score_factors = torch.cat(mlvl_score_factors)
        return self._bbox_mask_post_process(
            results=results, mask_feat=mask_feat, cfg=cfg, rescale=rescale, with_nms=with_nms, img_meta=img_meta
        )

    def _bbox_mask_post_process(self, results, mask_feat, cfg, rescale=False, with_nms=True, img_meta=None):
        stride = self.prior_generator.strides[0][0]
        if rescale:
            assert img_meta.get("scale_factor") is not None
            scale_factor = [1 / s for s in img_meta["scale_factor"]]
            results.bboxes = scale_boxes(results.bboxes, scale_factor)
        if hasattr(results, "score_factors"):
            score_factors = results.pop("score_factors")
            results.scores = results.scores * score_factors
        if cfg.get("min_bbox_size", -1) >= 0:
            w, h = get_box_wh(results.bboxes)
            valid_mask = (w > cfg["min_bbox_size"]) & (h > cfg["min_bbox_size"])
            if not valid_mask.all():
                results = results[valid_mask]
        assert with_nms, "with_nms must be True for RTMDet-Ins"
        if results.bboxes.numel() > 0:
            bboxes = get_box_tensor(results.bboxes)
            nms_cfg = cfg.get("nms", cfg)
            det_bboxes, keep_idxs = batched_nms(bboxes, results.scores, results.labels, nms_cfg)
            results = results[keep_idxs]
            results.scores = det_bboxes[:, -1]
            results = results[: cfg.get("max_per_img", 100)]
            mask_logits = self._mask_predict_by_feat_single(mask_feat, results.kernels, results.priors)
            mask_logits = F.interpolate(mask_logits.unsqueeze(0), scale_factor=stride, mode="bilinear")
            if rescale:
                ori_h, ori_w = img_meta["ori_shape"][:2]
                mask_logits = F.interpolate(
                    mask_logits,
                    size=[
                        math.ceil(mask_logits.shape[-2] * scale_factor[0]),
                        math.ceil(mask_logits.shape[-1] * scale_factor[1]),
                    ],
                    mode="bilinear",
                    align_corners=False,
                )[..., :ori_h, :ori_w]
            masks = mask_logits.sigmoid().squeeze(0)
            masks = masks > cfg.get("mask_thr_binary", 0.5)
            results.masks = masks
        else:
            h, w = img_meta["ori_shape"][:2] if rescale else img_meta["img_shape"][:2]
            results.masks = torch.zeros(size=(results.bboxes.shape[0], h, w), dtype=torch.bool, device=results.bboxes.device)
        return results

    def parse_dynamic_params(self, flatten_kernels: Tensor) -> tuple:
        n_inst = flatten_kernels.size(0)
        n_layers = len(self.weight_nums)
        params_splits = list(torch.split_with_sizes(flatten_kernels, self.weight_nums + self.bias_nums, dim=1))
        weight_splits = params_splits[:n_layers]
        bias_splits = params_splits[n_layers:]
        for i in range(n_layers):
            if i < n_layers - 1:
                weight_splits[i] = weight_splits[i].reshape(n_inst * self.dyconv_channels, -1, 1, 1)
                bias_splits[i] = bias_splits[i].reshape(n_inst * self.dyconv_channels)
            else:
                weight_splits[i] = weight_splits[i].reshape(n_inst, -1, 1, 1)
                bias_splits[i] = bias_splits[i].reshape(n_inst)
        return weight_splits, bias_splits

    def _mask_predict_by_feat_single(self, mask_feat: Tensor, kernels: Tensor, priors: Tensor) -> Tensor:
        num_inst = priors.shape[0]
        h, w = mask_feat.size()[-2:]
        if num_inst < 1:
            return torch.empty(size=(num_inst, h, w), dtype=mask_feat.dtype, device=mask_feat.device)
        if len(mask_feat.shape) < 4:
            mask_feat.unsqueeze(0)  # official no-op, kept for fidelity
        coord = self.prior_generator.single_level_grid_priors((h, w), level_idx=0, device=mask_feat.device).reshape(1, -1, 2)
        points = priors[:, :2].reshape(-1, 1, 2)
        strides = priors[:, 2:].reshape(-1, 1, 2)
        relative_coord = (points - coord).permute(0, 2, 1) / (strides[..., 0].reshape(-1, 1, 1) * 8)
        relative_coord = relative_coord.reshape(num_inst, 2, h, w)
        mask_feat = torch.cat([relative_coord, mask_feat.repeat(num_inst, 1, 1, 1)], dim=1)
        weights, biases = self.parse_dynamic_params(kernels)
        n_layers = len(weights)
        x = mask_feat.reshape(1, -1, h, w)
        for i, (weight, bias) in enumerate(zip(weights, biases)):
            x = F.conv2d(x, weight, bias=bias, stride=1, padding=0, groups=num_inst)
            if i < n_layers - 1:
                x = F.relu(x)
        return x.reshape(num_inst, h, w)

    def loss(self, feats, batch_gt_instances, batch_img_metas, batch_gt_instances_ignore=None):
        outs = self.forward(feats)
        return self.loss_by_feat(*outs, batch_gt_instances, batch_img_metas, batch_gt_instances_ignore)

    def loss_mask_by_feat(self, mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances):
        batch_pos_mask_logits = []
        pos_gt_masks = []
        for mask_feat, kernels, sampling_results, gt_instances in zip(
            mask_feats, flatten_kernels, sampling_results_list, batch_gt_instances
        ):
            pos_priors = sampling_results.pos_priors
            pos_inds = sampling_results.pos_inds
            pos_kernels = kernels[pos_inds]
            pos_mask_logits = self._mask_predict_by_feat_single(mask_feat, pos_kernels, pos_priors)
            if gt_instances.masks.numel() == 0:
                gt_masks = torch.empty_like(gt_instances.masks)
            else:
                gt_masks = gt_instances.masks[sampling_results.pos_assigned_gt_inds, :]
            batch_pos_mask_logits.append(pos_mask_logits)
            pos_gt_masks.append(gt_masks)
        pos_gt_masks = torch.cat(pos_gt_masks, 0)
        batch_pos_mask_logits = torch.cat(batch_pos_mask_logits, 0)
        num_pos = batch_pos_mask_logits.shape[0]
        num_pos = reduce_mean(mask_feats.new_tensor([num_pos])).clamp_(min=1).item()
        if batch_pos_mask_logits.shape[0] == 0:
            return mask_feats.sum() * 0
        scale = self.prior_generator.strides[0][0] // self.mask_loss_stride
        batch_pos_mask_logits = F.interpolate(
            batch_pos_mask_logits.unsqueeze(0), scale_factor=scale, mode="bilinear", align_corners=False
        ).squeeze(0)
        pos_gt_masks = pos_gt_masks[
            :,
            self.mask_loss_stride // 2 :: self.mask_loss_stride,
            self.mask_loss_stride // 2 :: self.mask_loss_stride,
        ]
        return self.loss_mask(batch_pos_mask_logits, pos_gt_masks, weight=None, avg_factor=num_pos)

    def loss_by_feat_single(self, cls_score, bbox_pred, labels, label_weights, bbox_targets, assign_metrics, stride):
        assert stride[0] == stride[1]
        cls_score = cls_score.permute(0, 2, 3, 1).reshape(-1, self.cls_out_channels).contiguous()
        bbox_pred = bbox_pred.reshape(-1, 4)
        bbox_targets = bbox_targets.reshape(-1, 4)
        labels = labels.reshape(-1)
        assign_metrics = assign_metrics.reshape(-1)
        label_weights = label_weights.reshape(-1)
        targets = (labels, assign_metrics)
        loss_cls = self.loss_cls(cls_score, targets, label_weights, avg_factor=1.0)
        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0) & (labels < bg_class_ind)).nonzero().squeeze(1)
        if len(pos_inds) > 0:
            pos_bbox_targets = bbox_targets[pos_inds]
            pos_bbox_pred = bbox_pred[pos_inds]
            pos_bbox_weight = assign_metrics[pos_inds]
            loss_bbox = self.loss_bbox(pos_bbox_pred, pos_bbox_targets, weight=pos_bbox_weight, avg_factor=1.0)
        else:
            loss_bbox = bbox_pred.sum() * 0
            pos_bbox_weight = bbox_targets.new_tensor(0.0)
        return loss_cls, loss_bbox, assign_metrics.sum(), pos_bbox_weight.sum()

    def get_anchors(self, featmap_sizes, batch_img_metas, device="cpu"):
        num_imgs = len(batch_img_metas)
        multi_level_anchors = self.prior_generator.grid_priors(featmap_sizes, device=device, with_stride=True)
        anchor_list = [multi_level_anchors for _ in range(num_imgs)]
        valid_flag_list = []
        for img_meta in batch_img_metas:
            pad_shape = img_meta.get("pad_shape", img_meta["img_shape"])
            valid_flag_list.append(self.prior_generator.valid_flags(featmap_sizes, pad_shape, device))
        return anchor_list, valid_flag_list

    def _get_targets_single(self, cls_scores, bbox_preds, flat_anchors, valid_flags, gt_instances, img_meta, gt_instances_ignore=None, unmap_outputs=True):
        inside_flags = anchor_inside_flags(flat_anchors, valid_flags, img_meta["img_shape"][:2], self.train_cfg.get("allowed_border", -1))
        if not inside_flags.any():
            return (None,) * 6
        anchors = flat_anchors[inside_flags, :]
        pred_instances = InstanceData(scores=cls_scores[inside_flags, :], bboxes=bbox_preds[inside_flags, :], priors=anchors)
        assign_result = self.assigner.assign(pred_instances, gt_instances, gt_instances_ignore)
        sampling_result = self.sampler.sample(assign_result, pred_instances, gt_instances)
        num_valid_anchors = anchors.shape[0]
        bbox_targets = torch.zeros_like(anchors)
        labels = anchors.new_full((num_valid_anchors,), self.num_classes, dtype=torch.long)
        label_weights = anchors.new_zeros(num_valid_anchors, dtype=torch.float)
        assign_metrics = anchors.new_zeros(num_valid_anchors, dtype=torch.float)
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        if len(pos_inds) > 0:
            bbox_targets[pos_inds, :] = sampling_result.pos_gt_bboxes
            labels[pos_inds] = sampling_result.pos_gt_labels
            if self.train_cfg.get("pos_weight", -1) <= 0:
                label_weights[pos_inds] = 1.0
            else:
                label_weights[pos_inds] = self.train_cfg["pos_weight"]
        if len(neg_inds) > 0:
            label_weights[neg_inds] = 1.0
        class_assigned_gt_inds = torch.unique(sampling_result.pos_assigned_gt_inds)
        for gt_inds in class_assigned_gt_inds:
            gt_class_inds = pos_inds[sampling_result.pos_assigned_gt_inds == gt_inds]
            assign_metrics[gt_class_inds] = assign_result.max_overlaps[gt_class_inds]
        if unmap_outputs:
            num_total_anchors = flat_anchors.size(0)
            anchors = unmap(anchors, num_total_anchors, inside_flags)
            labels = unmap(labels, num_total_anchors, inside_flags, fill=self.num_classes)
            label_weights = unmap(label_weights, num_total_anchors, inside_flags)
            bbox_targets = unmap(bbox_targets, num_total_anchors, inside_flags)
            assign_metrics = unmap(assign_metrics, num_total_anchors, inside_flags)
        return (anchors, labels, label_weights, bbox_targets, assign_metrics, sampling_result)

    def get_targets(self, cls_scores, bbox_preds, anchor_list, valid_flag_list, batch_gt_instances, batch_img_metas, batch_gt_instances_ignore=None, unmap_outputs=True):
        num_imgs = len(batch_img_metas)
        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]
        for i in range(num_imgs):
            anchor_list[i] = torch.cat(anchor_list[i])
            valid_flag_list[i] = torch.cat(valid_flag_list[i])
        if batch_gt_instances_ignore is None:
            batch_gt_instances_ignore = [None] * num_imgs
        (all_anchors, all_labels, all_label_weights, all_bbox_targets, all_assign_metrics, sampling_results_list) = multi_apply(
            self._get_targets_single,
            cls_scores.detach(),
            bbox_preds.detach(),
            anchor_list,
            valid_flag_list,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore,
            unmap_outputs=unmap_outputs,
        )
        if any(labels is None for labels in all_labels):
            return None
        anchors_list = images_to_levels(all_anchors, num_level_anchors)
        labels_list = images_to_levels(all_labels, num_level_anchors)
        label_weights_list = images_to_levels(all_label_weights, num_level_anchors)
        bbox_targets_list = images_to_levels(all_bbox_targets, num_level_anchors)
        assign_metrics_list = images_to_levels(all_assign_metrics, num_level_anchors)
        return (anchors_list, labels_list, label_weights_list, bbox_targets_list, assign_metrics_list, sampling_results_list)

    def loss_by_feat(self, cls_scores, bbox_preds, kernel_preds, mask_feat, batch_gt_instances, batch_img_metas, batch_gt_instances_ignore=None):
        num_imgs = len(batch_img_metas)
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        device = cls_scores[0].device
        anchor_list, valid_flag_list = self.get_anchors(featmap_sizes, batch_img_metas, device=device)
        flatten_cls_scores = torch.cat(
            [cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.cls_out_channels) for cls_score in cls_scores], 1
        )
        flatten_kernels = torch.cat(
            [kernel_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.num_gen_params) for kernel_pred in kernel_preds], 1
        )
        decoded_bboxes = []
        for anchor, bbox_pred in zip(anchor_list[0], bbox_preds):
            anchor = anchor.reshape(-1, 4)
            bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            bbox_pred = distance2bbox(anchor, bbox_pred)
            decoded_bboxes.append(bbox_pred)
        flatten_bboxes = torch.cat(decoded_bboxes, 1)
        for gt_instances in batch_gt_instances:
            masks = gt_instances.masks
            if hasattr(masks, "to_tensor"):
                gt_instances.masks = masks.to_tensor(dtype=torch.bool, device=device)
            else:
                gt_instances.masks = masks.to(device=device, dtype=torch.bool)
        cls_reg_targets = self.get_targets(
            flatten_cls_scores, flatten_bboxes, anchor_list, valid_flag_list, batch_gt_instances, batch_img_metas,
            batch_gt_instances_ignore=batch_gt_instances_ignore,
        )
        (anchor_list, labels_list, label_weights_list, bbox_targets_list, assign_metrics_list, sampling_results_list) = cls_reg_targets
        losses_cls, losses_bbox, cls_avg_factors, bbox_avg_factors = multi_apply(
            self.loss_by_feat_single,
            cls_scores,
            decoded_bboxes,
            labels_list,
            label_weights_list,
            bbox_targets_list,
            assign_metrics_list,
            self.prior_generator.strides,
        )
        cls_avg_factor = reduce_mean(sum(cls_avg_factors)).clamp_(min=1).item()
        losses_cls = list(map(lambda x: x / cls_avg_factor, losses_cls))
        bbox_avg_factor = reduce_mean(sum(bbox_avg_factors)).clamp_(min=1).item()
        losses_bbox = list(map(lambda x: x / bbox_avg_factor, losses_bbox))
        loss_mask = self.loss_mask_by_feat(mask_feat, flatten_kernels, sampling_results_list, batch_gt_instances)
        return dict(loss_cls=losses_cls, loss_bbox=losses_bbox, loss_mask=loss_mask)
