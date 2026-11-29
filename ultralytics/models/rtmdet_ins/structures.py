# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported to pure PyTorch for yolohub from MMDetection 3.3.0
# (commit cfd5d3a985b0249de009b67d04f37263e11cdf3d).
# Original source: https://github.com/open-mmlab/mmdetection

"""Minimal InstanceData / AssignResult / SamplingResult replacements."""
from __future__ import annotations

import torch
from torch import Tensor


def _index_tensor(value: Tensor, item):
    """Index a tensor, keeping bool masks as bool (never cast them to long).

    MPS Long indices are moved onto the value's device. A previous version
    converted every MPS index to CPU LongTensor, which turned a bool mask
    into 0/1 integer index and collapsed detections to the first boxes.
    """
    if torch.is_tensor(item):
        if item.dtype == torch.bool:
            return value[item.to(device=value.device)]
        item = item.detach().to(device=value.device, dtype=torch.long)
        return value[item]
    return value[item]


class InstanceData:
    """Lightweight stand-in for mmengine.structures.InstanceData."""

    def __init__(self, **kwargs) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __setattr__(self, key, value):
        super().__setattr__(key, value)

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def get(self, key, default=None):
        return getattr(self, key, default)

    def pop(self, key, default=None):
        if key in self.__dict__:
            val = self.__dict__[key]
            del self.__dict__[key]
            return val
        return default

    def items(self):
        return [(k, getattr(self, k)) for k in self.keys()]

    def __contains__(self, key):
        return key in self.__dict__

    def __len__(self):
        for k in self.keys():
            v = getattr(self, k)
            if torch.is_tensor(v):
                return int(v.shape[0])
        return 0

    def __getitem__(self, item):
        if isinstance(item, str):
            return getattr(self, item)
        out = InstanceData()
        for k in self.keys():
            v = getattr(self, k)
            if torch.is_tensor(v):
                setattr(out, k, _index_tensor(v, item))
            else:
                try:
                    setattr(out, k, v[item])
                except Exception:
                    setattr(out, k, v)
        return out

    def __repr__(self):
        return f"InstanceData({', '.join(self.keys())})"


class BitmapMasks:
    def __init__(self, masks: Tensor) -> None:
        self.masks = masks

    def to_tensor(self, dtype=torch.bool, device=None):
        t = self.masks
        if device is not None:
            t = t.to(device)
        return t.to(dtype=dtype)

    def __getitem__(self, item):
        return self.masks[item]

    @property
    def numel(self):
        return self.masks.numel()


class AssignResult:
    def __init__(self, num_gts, gt_inds, max_overlaps, labels=None) -> None:
        self.num_gts = num_gts
        self.gt_inds = gt_inds
        self.max_overlaps = max_overlaps
        self.labels = labels


class SamplingResult:
    def __init__(
        self,
        pos_inds,
        neg_inds,
        priors,
        gt_bboxes,
        assign_result: AssignResult,
        gt_flags,
        avg_factor_with_neg: bool = True,
    ) -> None:
        self.pos_inds = pos_inds
        self.neg_inds = neg_inds
        self.priors = priors
        self.num_pos = max(pos_inds.numel(), 1)
        self.num_neg = neg_inds.numel()
        self.avg_factor_with_neg = avg_factor_with_neg
        self.avg_factor = self.num_pos + self.num_neg if avg_factor_with_neg else self.num_pos
        self.pos_priors = priors[pos_inds]
        self.neg_priors = priors[neg_inds]
        self.num_gts = gt_bboxes.shape[0]
        self.pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1
        self.pos_gt_labels = assign_result.labels[pos_inds]
        if gt_bboxes.numel() == 0:
            box_dim = gt_bboxes.size(-1) if gt_bboxes.ndim > 1 else 4
            self.pos_gt_bboxes = gt_bboxes.view(-1, box_dim)
        else:
            self.pos_gt_bboxes = gt_bboxes[self.pos_assigned_gt_inds.long()]


class PseudoSampler:
    def sample(self, assign_result: AssignResult, pred_instances: InstanceData, gt_instances: InstanceData):
        gt_bboxes = gt_instances.bboxes
        priors = pred_instances.priors
        pos_inds = torch.nonzero(assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
        neg_inds = torch.nonzero(assign_result.gt_inds == 0, as_tuple=False).squeeze(-1).unique()
        gt_flags = priors.new_zeros(priors.shape[0], dtype=torch.uint8)
        return SamplingResult(
            pos_inds=pos_inds,
            neg_inds=neg_inds,
            priors=priors,
            gt_bboxes=gt_bboxes,
            assign_result=assign_result,
            gt_flags=gt_flags,
            avg_factor_with_neg=False,
        )
