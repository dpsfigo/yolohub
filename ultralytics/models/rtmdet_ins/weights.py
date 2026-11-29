# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported to pure PyTorch for yolohub from MMDetection 3.3.0
# (commit cfd5d3a985b0249de009b67d04f37263e11cdf3d).
# Original source: https://github.com/open-mmlab/mmdetection

"""Load official MMDetection / experiment-31 checkpoints into the ported model."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def extract_state_dict(ckpt) -> dict:
    if isinstance(ckpt, nn.Module):
        return ckpt.state_dict()
    if isinstance(ckpt, dict):
        # Ultralytics BaseTrainer checkpoints store the EMA as a live nn.Module.
        for key in ("ema", "model"):
            if key in ckpt and isinstance(ckpt[key], nn.Module):
                return ckpt[key].state_dict()
        for key in ("state_dict", "ema_state_dict", "model", "params"):
            if key in ckpt and isinstance(ckpt[key], dict):
                sd = ckpt[key]
                if any(torch.is_tensor(v) for v in list(sd.values())[:8]):
                    return sd
        if any(torch.is_tensor(v) for v in list(ckpt.values())[:8]):
            return ckpt
    raise TypeError(f"Unrecognized checkpoint type: {type(ckpt)}")


def strip_prefix(state_dict: dict, prefixes=("module.", "ema_")) -> dict:
    out = {}
    for k, v in state_dict.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p) and not nk.startswith("ema_model"):
                # do not strip ema_model; only a leftover 'ema_' if present
                if p == "ema_" and nk.startswith("ema_"):
                    continue
                nk = nk[len(p):]
        # mmengine sometimes wraps as 'state_dict' already handled
        if nk.startswith("module."):
            nk = nk[len("module."):]
        out[nk] = v
    return out


def remap_keys(state_dict: dict) -> dict:
    """Identity for this port: module names already match official keys.

    Kept as an explicit hook so future layout tweaks can remap here.
    """
    return dict(state_dict)


def load_official_state_dict(model: nn.Module, path, map_location="cpu", strict: bool = False, log=print) -> dict:
    path = Path(path)
    ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
    report = load_state_dict_into(model, ckpt, strict=strict, log=log)
    report["path"] = str(path)
    if log:
        # load_state_dict_into already logged counts; add the filename.
        log(f"  source: {path}")
    return report


def load_state_dict_into(model: nn.Module, ckpt_or_sd, strict: bool = False, log=print) -> dict:
    """Load tensors from a raw state dict or a full checkpoint object into ``model``."""
    sd = remap_keys(strip_prefix(extract_state_dict(ckpt_or_sd)))
    model_sd = model.state_dict()
    compatible = {}
    skipped_shape = []
    skipped_missing_in_model = []
    for k, v in sd.items():
        if k not in model_sd:
            skipped_missing_in_model.append(k)
            continue
        if tuple(v.shape) != tuple(model_sd[k].shape):
            skipped_shape.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
            continue
        compatible[k] = v
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    report = {
        "ckpt_keys": len(sd),
        "loaded": len(compatible),
        "skipped_shape": skipped_shape,
        "skipped_missing_in_model": skipped_missing_in_model,
        "missing_in_ckpt": list(missing),
        "unexpected": list(unexpected),
    }
    if log:
        log(
            f"Loaded {len(compatible)}/{len(sd)} tensors; "
            f"shape-mismatch={len(skipped_shape)} not-in-model={len(skipped_missing_in_model)} "
            f"missing-in-ckpt={len(missing)}"
        )
        for k, a, b in skipped_shape[:12]:
            log(f"  skip shape {k}: ckpt{a} vs model{b}")
    if strict and (skipped_shape or missing or unexpected or skipped_missing_in_model):
        raise RuntimeError(f"strict load failed: {report}")
    return report
