#!/usr/bin/env python3
"""Small 4-channel U-Net for CV-25 boundary-ROI mask refinement."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    """3-level U-Net, default 4 input channels (RGB + coarse mask), 1 logit output.

    Base channels default to 32 so a 128x128 crop is cheap on MPS. This is a
    second-stage refiner, not a replacement for the YOLO head.
    """

    def __init__(self, in_ch: int = 4, base: int = 32, out_ch: int = 1):
        super().__init__()
        self.down1 = ConvBlock(in_ch, base)
        self.down2 = ConvBlock(base, base * 2)
        self.down3 = ConvBlock(base * 2, base * 4)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.up2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.up1 = ConvBlock(base * 2 + base, base)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(base, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        b = self.bottleneck(self.pool(d3))
        u3 = F.interpolate(b, size=d3.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.up3(torch.cat([u3, d3], 1))
        u2 = F.interpolate(u3, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2(torch.cat([u2, d2], 1))
        u1 = F.interpolate(u2, size=d1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1(torch.cat([u1, d1], 1))
        return self.head(u1)


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """BCE-with-logits + Dice, mean over the batch. Not the experiment-11 RoI loss."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1.0 - (2 * inter + eps) / (den + eps)
    return bce + dice.mean()
