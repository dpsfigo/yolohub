# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported from MMEngine ExpMomentumEMA (used by official RTMDet-Ins).
"""Exponential moving average with official ExpMomentumEMA schedule."""
from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import nn

try:
    from ultralytics.utils.torch_utils import copy_attr, unwrap_model
except Exception:  # standalone use without the rest of ultralytics
    def unwrap_model(m):
        return m
    def copy_attr(a, b, include=(), exclude=()):
        pass


class ExpMomentumEMA:
    """mmengine ExpMomentumEMA: momentum_t grows toward ``momentum``.

    Official default: momentum=0.0002, gamma=2000, update_buffers=True.
    ema_param = (1 - m_t) * ema_param + m_t * param
    with m_t = (1 - momentum) * exp(-(1 + steps) / gamma) + momentum
    """

    def __init__(self, model: nn.Module, momentum: float = 0.0002, gamma: int = 2000, update_buffers: bool = True):
        self.momentum = momentum
        self.gamma = gamma
        self.update_buffers = update_buffers
        self.steps = 0
        self.ema = deepcopy(model)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def _momentum(self) -> float:
        return (1.0 - self.momentum) * math.exp(-(1 + self.steps) / self.gamma) + self.momentum

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model = unwrap_model(model)
        m = self._momentum()
        src_params = dict(model.named_parameters())
        for name, ema_p in self.ema.named_parameters():
            ema_p.mul_(1.0 - m).add_(src_params[name].data, alpha=m)
        if self.update_buffers:
            src_bufs = dict(model.named_buffers())
            for name, ema_b in self.ema.named_buffers():
                if name in src_bufs and torch.is_floating_point(ema_b):
                    ema_b.mul_(1.0 - m).add_(src_bufs[name].data, alpha=m)
                elif name in src_bufs:
                    ema_b.copy_(src_bufs[name].data)
        self.steps += 1

    def state_dict(self):
        return self.ema.state_dict()

    @property
    def updates(self) -> int:
        """Alias used by BaseTrainer.save_model / resume."""
        return self.steps

    @updates.setter
    def updates(self, value: int) -> None:
        self.steps = int(value)

    def update_attr(self, model: nn.Module, include=(), exclude=()) -> None:
        copy_attr(self.ema, unwrap_model(model), include, exclude)
