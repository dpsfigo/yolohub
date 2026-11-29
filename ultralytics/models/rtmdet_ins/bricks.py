# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported to pure PyTorch for yolohub from MMDetection 3.3.0
# (commit cfd5d3a985b0249de009b67d04f37263e11cdf3d).
# Original source: https://github.com/open-mmlab/mmdetection

"""Conv/norm/act building blocks matching mmcv ConvModule attribute names."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def build_activation(act_cfg: dict | None, inplace: bool = True) -> nn.Module | None:
    if act_cfg is None:
        return None
    typ = act_cfg["type"]
    inplace = act_cfg.get("inplace", inplace)
    if typ in ("SiLU", "Swish"):
        return nn.SiLU(inplace=inplace)
    if typ == "ReLU":
        return nn.ReLU(inplace=inplace)
    if typ == "LeakyReLU":
        return nn.LeakyReLU(act_cfg.get("negative_slope", 0.01), inplace=inplace)
    if typ in ("Hardsigmoid", "HSigmoid"):
        return nn.Hardsigmoid(inplace=True)
    if typ == "GELU":
        return nn.GELU()
    if typ == "Sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unsupported act_cfg type: {typ}")


class ConvModule(nn.Module):
    """mmcv-compatible Conv + optional BN + optional activation.

    Attributes are named ``conv`` and ``bn`` so official RTMDet checkpoints
    load with no key remapping.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: str | bool = "auto",
        conv_cfg=None,
        norm_cfg: dict | None = None,
        act_cfg: dict | None = dict(type="ReLU"),
        inplace: bool = True,
        order: tuple[str, str, str] = ("conv", "norm", "act"),
        **kwargs,
    ) -> None:
        super().__init__()
        if conv_cfg is not None:
            raise ValueError("Only default nn.Conv2d (conv_cfg=None) is supported")
        self.order = order
        self.with_norm = norm_cfg is not None
        self.with_activation = act_cfg is not None
        self.act_cfg = act_cfg
        if bias == "auto":
            bias = not self.with_norm
        self.with_bias = bool(bias)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=self.with_bias,
        )
        self.norm_name: str | None = None
        if self.with_norm:
            assert norm_cfg is not None
            typ = norm_cfg.get("type", "BN")
            if typ not in ("BN", "BN2d", "SyncBN"):
                raise ValueError(f"Unsupported norm type {typ}; this port uses BN only")
            # After the balloon override, official exp 31 used default BN
            # (momentum=0.1, eps=1e-5) because norm_cfg was {type, requires_grad}.
            eps = float(norm_cfg.get("eps", 1e-5))
            momentum = float(norm_cfg.get("momentum", 0.1))
            bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)
            if not norm_cfg.get("requires_grad", True):
                for p in bn.parameters():
                    p.requires_grad = False
            self.norm_name = "bn"
            self.add_module("bn", bn)
        self.activate = build_activation(act_cfg, inplace=inplace) if self.with_activation else None

    @property
    def norm(self):
        return getattr(self, self.norm_name) if self.norm_name else None

    def forward(self, x: Tensor, activate: bool = True, norm: bool = True) -> Tensor:
        for layer in self.order:
            if layer == "conv":
                x = self.conv(x)
            elif layer == "norm" and norm and self.with_norm:
                x = self.norm(x)
            elif layer == "act" and activate and self.with_activation:
                x = self.activate(x)
        return x


class DepthwiseSeparableConvModule(nn.Module):
    """mmcv DepthwiseSeparableConvModule with depthwise_conv / pointwise_conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        norm_cfg: dict | None = None,
        act_cfg: dict | None = dict(type="ReLU"),
        dw_norm_cfg="default",
        dw_act_cfg="default",
        pw_norm_cfg="default",
        pw_act_cfg="default",
        **kwargs,
    ) -> None:
        super().__init__()
        dw_norm_cfg = norm_cfg if dw_norm_cfg == "default" else dw_norm_cfg
        dw_act_cfg = act_cfg if dw_act_cfg == "default" else dw_act_cfg
        pw_norm_cfg = norm_cfg if pw_norm_cfg == "default" else pw_norm_cfg
        pw_act_cfg = act_cfg if pw_act_cfg == "default" else pw_act_cfg
        self.depthwise_conv = ConvModule(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            norm_cfg=dw_norm_cfg,
            act_cfg=dw_act_cfg,
            **kwargs,
        )
        self.pointwise_conv = ConvModule(
            in_channels,
            out_channels,
            1,
            norm_cfg=pw_norm_cfg,
            act_cfg=pw_act_cfg,
            **kwargs,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class ChannelAttention(nn.Module):
    """CSPNeXt channel attention (global avg pool + 1x1 + hardsigmoid)."""

    def __init__(self, channels: int, init_cfg=None) -> None:
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.global_avgpool(x)
        out = self.fc(out)
        out = self.act(out)
        return x * out


class SPPBottleneck(nn.Module):
    """Spatial pyramid pooling used at the end of CSPNeXt (kernels 5, 9, 13)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_sizes=(5, 9, 13),
        conv_cfg=None,
        norm_cfg=dict(type="BN", momentum=0.03, eps=0.001),
        act_cfg=dict(type="Swish"),
        init_cfg=None,
    ):
        super().__init__()
        mid_channels = in_channels // 2
        self.conv1 = ConvModule(in_channels, mid_channels, 1, stride=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.poolings = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        conv2_channels = mid_channels * (len(kernel_sizes) + 1)
        self.conv2 = ConvModule(conv2_channels, out_channels, 1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = torch.cat([x] + [pooling(x) for pooling in self.poolings], dim=1)
        return self.conv2(x)


class DarknetBottleneck(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        expansion=0.5,
        add_identity=True,
        use_depthwise=False,
        conv_cfg=None,
        norm_cfg=dict(type="BN", momentum=0.03, eps=0.001),
        act_cfg=dict(type="Swish"),
        init_cfg=None,
    ):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        self.conv1 = ConvModule(in_channels, hidden_channels, 1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.conv2 = conv(hidden_channels, out_channels, 3, stride=1, padding=1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.add_identity = add_identity and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class CSPNeXtBlock(nn.Module):
    """CSPNeXt bottleneck: 3x3 conv + 5x5 depthwise-separable conv."""

    def __init__(
        self,
        in_channels,
        out_channels,
        expansion=0.5,
        add_identity=True,
        use_depthwise=False,
        kernel_size=5,
        conv_cfg=None,
        norm_cfg=dict(type="BN", momentum=0.03, eps=0.001),
        act_cfg=dict(type="SiLU"),
        init_cfg=None,
    ):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        self.conv1 = conv(in_channels, hidden_channels, 3, stride=1, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.conv2 = DepthwiseSeparableConvModule(
            hidden_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        self.add_identity = add_identity and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class CSPLayer(nn.Module):
    """Cross Stage Partial layer used in CSPNeXt backbone and PAFPN."""

    def __init__(
        self,
        in_channels,
        out_channels,
        expand_ratio=0.5,
        num_blocks=1,
        add_identity=True,
        use_depthwise=False,
        use_cspnext_block=False,
        channel_attention=False,
        conv_cfg=None,
        norm_cfg=dict(type="BN", momentum=0.03, eps=0.001),
        act_cfg=dict(type="Swish"),
        init_cfg=None,
    ):
        super().__init__()
        block = CSPNeXtBlock if use_cspnext_block else DarknetBottleneck
        mid_channels = int(out_channels * expand_ratio)
        self.channel_attention = channel_attention
        self.main_conv = ConvModule(in_channels, mid_channels, 1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.short_conv = ConvModule(in_channels, mid_channels, 1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.final_conv = ConvModule(2 * mid_channels, out_channels, 1, conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.blocks = nn.Sequential(
            *[
                block(
                    mid_channels,
                    mid_channels,
                    1.0,
                    add_identity,
                    use_depthwise,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                )
                for _ in range(num_blocks)
            ]
        )
        if channel_attention:
            self.attention = ChannelAttention(2 * mid_channels)

    def forward(self, x: Tensor) -> Tensor:
        x_short = self.short_conv(x)
        x_main = self.blocks(self.main_conv(x))
        x_final = torch.cat((x_main, x_short), dim=1)
        if self.channel_attention:
            x_final = self.attention(x_final)
        return self.final_conv(x_final)
