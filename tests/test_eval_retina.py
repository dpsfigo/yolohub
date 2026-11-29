# Copyright 2026. Tests for retina_masks honoring and proto upsample factor in val / process_mask_native.
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.utils import ops


class _FakeUpsample(nn.Module):
    def __init__(self, stride: int):
        super().__init__()
        self.stride = stride


class _FakeHead(nn.Module):
    def __init__(self, up_stride: int | None = 2, proto_downsample: int | None = None):
        super().__init__()
        if up_stride is not None:
            self.proto = SimpleNamespace(upsample=_FakeUpsample(up_stride))
        if proto_downsample is not None:
            self.proto_downsample = proto_downsample


def _wrap(head: nn.Module) -> nn.Sequential:
    return nn.Sequential(nn.Identity(), head)


def test_infer_proto_downsample_from_upsample_stride():
    v = SegmentationValidator.__new__(SegmentationValidator)
    assert v._infer_proto_downsample(_wrap(_FakeHead(up_stride=2))) == 4
    assert v._infer_proto_downsample(_wrap(_FakeHead(up_stride=4))) == 2


def test_infer_proto_downsample_prefers_head_attribute():
    v = SegmentationValidator.__new__(SegmentationValidator)
    assert v._infer_proto_downsample(_wrap(_FakeHead(up_stride=2, proto_downsample=2))) == 2


def test_infer_proto_downsample_defaults_to_4_without_proto():
    v = SegmentationValidator.__new__(SegmentationValidator)
    assert v._infer_proto_downsample(_wrap(nn.Identity())) == 4


def test_init_metrics_honors_retina_masks(monkeypatch):
    # Avoid DetectionValidator.init_metrics (needs a real model); only test the mask-process branch.
    called = {}

    def _super_init(self, model):
        called["ok"] = True

    monkeypatch.setattr(
        SegmentationValidator.__mro__[1],  # DetectionValidator
        "init_metrics",
        _super_init,
    )
    monkeypatch.setattr(SegmentationValidator, "_roi_head", staticmethod(lambda model: None))
    monkeypatch.setattr(SegmentationValidator, "_infer_proto_downsample", lambda self, model: 4)

    v = SegmentationValidator.__new__(SegmentationValidator)
    v.args = SimpleNamespace(save_json=False, save_txt=False, tile=False, retina_masks=False)
    v.init_metrics(None)
    assert called["ok"]
    assert v.process is ops.process_mask

    v2 = SegmentationValidator.__new__(SegmentationValidator)
    v2.args = SimpleNamespace(save_json=False, save_txt=False, tile=False, retina_masks=True)
    v2.init_metrics(None)
    assert v2.process is ops.process_mask_native


def test_prepare_batch_uses_actual_proto_hw_not_hardcoded_quarter():
    v = SegmentationValidator.__new__(SegmentationValidator)
    v.process = ops.process_mask
    v._proto_hw = (320, 320)
    v._proto_downsample = 2
    v.args = SimpleNamespace(overlap_mask=False, tile=False)

    def _super_prep(self, si, batch):
        return {"cls": torch.zeros(1, 1), "imgsz": (640, 640)}

    import ultralytics.models.yolo.segment.val as valmod

    # Binding the instance method via type assignment would leak; patch the class for this test.
    orig = SegmentationValidator.__mro__[1]._prepare_batch
    try:
        SegmentationValidator.__mro__[1]._prepare_batch = _super_prep
        masks = torch.zeros(1, 640, 640)
        masks[0, 10:20, 10:20] = 1
        batch = {"masks": masks, "batch_idx": torch.zeros(1)}
        out = v._prepare_batch(0, batch)
        assert tuple(out["masks"].shape[-2:]) == (320, 320)
    finally:
        SegmentationValidator.__mro__[1]._prepare_batch = orig


def _circle_coeff(mh, mw, cy, cx, r, dim=4):
    """One prototype is a filled circle; coefficient [1,0,0,0] reconstructs it."""
    yy, xx = torch.meshgrid(torch.arange(mh), torch.arange(mw), indexing="ij")
    proto0 = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).float()
    protos = torch.zeros(dim, mh, mw)
    protos[0] = proto0
    coeff = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    # box covers the whole target later
    return protos, coeff


def test_process_mask_native_default_imgsz_matches_official_proto():
    # Official 2x-P3: proto 160 on letterboxed 640, target is already 640x640 (no pad).
    protos, coeff = _circle_coeff(160, 160, 80, 80, 40)
    bboxes = torch.tensor([[80.0, 80.0, 240.0, 240.0]])  # scaled to 640
    out = ops.process_mask_native(protos, coeff, bboxes, (640, 640))
    assert out.shape == (1, 640, 640)
    # Circle at proto (80,80) r=40 should map to (320,320) r=160 on 640.
    assert int(out[0].sum()) > 0


def test_process_mask_native_hires_proto_requires_actual_imgsz():
    # 4x-P3: proto 320 on letterboxed 640x640, original 639x640 so padding is 1px.
    # Default imgsz=4*mh=1280 picks a different integer upsample than imgsz=(640, 640).
    # When the original is already square, both paths use f=1 and look the same; the
    # hardcoded 4 only bites once letterbox padding enters the upsample-factor math.
    protos, coeff = _circle_coeff(320, 320, 160, 160, 80)
    bboxes = torch.tensor([[80.0, 80.0, 560.0, 560.0]])
    wrong = ops.process_mask_native(protos, coeff, bboxes, (639, 640))  # imgsz default 1280
    right = ops.process_mask_native(protos, coeff, bboxes, (639, 640), imgsz=(640, 640))
    assert wrong.shape == right.shape == (1, 639, 640)
    assert not torch.equal(wrong, right)
    assert int(right[0].sum()) > 0


def test_process_mask_native_empty_keeps_shape():
    protos = torch.zeros(4, 160, 160)
    out = ops.process_mask_native(protos, torch.zeros(0, 4), torch.zeros(0, 4), (480, 640))
    assert out.shape == (0, 480, 640)
