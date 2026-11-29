# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Build, train-step, and inference checks for the YOLO26 RoI mask head."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.modules.head import Segment26, Segment26RoI
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import ops


def test_roi_align_matches_torchvision():
    """Aligned RoIAlign crops and their feature gradients match torchvision."""
    from torchvision.ops import roi_align as tv_roi_align

    torch.manual_seed(0)
    feat = torch.randn(2, 3, 8, 10, requires_grad=True)
    feat_ref = feat.detach().clone().requires_grad_(True)
    rois = torch.tensor([[0, 1.2, 2.0, 7.5, 9.0], [1, 0.0, 0.0, 4.0, 5.0], [0, -1.0, 1.0, 3.0, 6.0]])
    got = ops.roi_align(feat, rois, 3, spatial_scale=0.5, sampling_ratio=2)
    ref = tv_roi_align(feat_ref, rois, output_size=3, spatial_scale=0.5, sampling_ratio=2, aligned=True)
    assert torch.allclose(got, ref, atol=1e-5)
    got.sum().backward()
    ref.sum().backward()
    assert torch.allclose(feat.grad, feat_ref.grad, atol=1e-5)
    assert ops.roi_align(feat, rois[:0], 3).shape == (0, 3, 3, 3)


def test_paste_roi_masks_places_logits_inside_the_box():
    """A positive window in the RoI logit map lands inside the box and nowhere else."""
    logits = torch.full((1, 4, 4), -5.0)
    logits[0, 1:3, 1:3] = 5
    boxes = torch.tensor([[10.0, 10.0, 20.0, 30.0]])
    pasted = ops.paste_roi_masks(logits, boxes, (40, 40))
    assert pasted.shape == (1, 40, 40)
    assert pasted.dtype == torch.uint8
    assert pasted[0, 15, 15] == 1
    assert pasted[0, 0, 0] == 0
    assert ops.paste_roi_masks(logits[:0], boxes[:0], (40, 40)).shape == (0, 40, 40)


def test_yolo26_seg_roi_forward_and_loss():
    """The RoI YAML builds, backprops a mask, and returns one mask per one-to-one box."""
    proto = SegmentationModel("yolo26n-seg.yaml", nc=4, verbose=False)
    assert type(proto.model[-1]) is Segment26
    assert not getattr(proto.model[-1], "roi_masks", False)
    proto.eval()
    proto_out = proto(torch.rand(1, 3, 64, 64))
    assert ops.roi_mask_pair(proto_out) is None
    assert ops.roi_mask_pair(list(proto_out)) is None

    yolo = YOLO("yolo26n-seg-roi.yaml")
    assert yolo.task == "segment"
    assert type(yolo.model.model[-1]) is Segment26RoI

    model = SegmentationModel("yolo26n-seg-roi.yaml", nc=4, verbose=False)
    head = model.model[-1]
    assert type(head) is Segment26RoI
    assert head.end2end is True
    assert not hasattr(head, "proto")
    model.args = get_cfg()

    imgsz = 64
    img = torch.rand(2, 3, imgsz, imgsz)
    model.train()
    raw = model(img)
    assert "roi_feats" in raw["one2one"]
    assert "roi_feats" not in raw["one2many"]
    assert "proto" not in raw["one2one"]
    boxes = torch.tensor([[[8.0, 8.0, 40.0, 48.0]], [[12.0, 16.0, 36.0, 44.0]]])
    logits = head.mask_logits(raw["one2one"]["roi_feats"], boxes)
    assert logits.shape == (2, 1, head.mask_size, head.mask_size)
    F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits)).backward()
    assert next(head.mask_head.parameters()).grad.abs().sum() > 0
    model.zero_grad()

    masks = torch.zeros(2, imgsz // 4, imgsz // 4)
    masks[0, 2:10, 2:10] = 1
    masks[1, 4:10, 3:9] = 1
    batch = {
        "img": img,
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.45, 0.45, 0.6, 0.6], [0.40, 0.50, 0.5, 0.5]]),
        "masks": masks,
    }
    loss, items = model.loss(batch)
    assert torch.isfinite(loss).all()
    assert "seg_loss" in items
    assert torch.isfinite(items["seg_loss"])
    loss.sum().backward()

    model.eval()
    pred = model(img)
    det, roi = ops.roi_mask_pair(pred)
    assert det.shape[-1] == 6
    assert roi.shape[:2] == det.shape[:2]
    assert roi.shape[-2:] == (head.mask_size, head.mask_size)
    assert head.mask_imgsz == (imgsz, imgsz)

    head.export = True
    with pytest.raises(NotImplementedError):
        model(img)
    head.export = False

    forced = roi.clone()
    forced[:, 0].fill_(5)
    predictor = SegmentationPredictor(overrides={"conf": 0, "imgsz": imgsz})
    predictor.model = model
    predictor.batch = (["a.jpg", "b.jpg"], None, None)
    blank = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    results = predictor.postprocess(((det, forced), pred[1]), img, [blank, blank])
    assert len(results) == 2
    assert results[0].masks is not None
    assert tuple(results[0].masks.data.shape[-2:]) == (imgsz, imgsz)

    assert SegmentationValidator._roi_head(model) is head
    validator = SegmentationValidator.__new__(SegmentationValidator)
    validator.args = get_cfg(overrides={"conf": 0, "iou": 0.7})
    validator.nc = head.nc
    validator.roi_head = head
    processed = validator._postprocess_roi(det, forced)
    assert processed[0]["masks"].shape[-2:] == (imgsz // 4, imgsz // 4)
    assert processed[0]["bboxes"].shape[-1] == 4

    head_index = len(model.model) - 1
    frozen = set(head.mask_only_freeze(head_index))
    assert f"{head_index}.roi_proj" not in frozen
    assert f"{head_index}.mask_head" not in frozen
    assert f"{head_index}.cv2" in frozen
    assert f"{head_index}.one2one_cv2" in frozen

    model.fuse()
    fused = model(img)
    fused_det, fused_roi = ops.roi_mask_pair(fused)
    assert fused_roi.shape[:2] == fused_det.shape[:2]


def test_segment26_roi_eval_postprocess_uses_roi_masks(monkeypatch):
    """Eval-mode RoI val and predict paste box masks and never call proto matmul."""

    def _forbid_proto(*args, **kwargs):
        raise AssertionError("proto mask matmul")

    monkeypatch.setattr(ops, "process_mask", _forbid_proto)
    monkeypatch.setattr(ops, "process_mask_native", _forbid_proto)

    model = SegmentationModel("yolo26n-seg-roi.yaml", nc=1, verbose=False)
    model.eval()
    imgsz = 64
    img = torch.rand(2, 3, imgsz, imgsz)
    backend = AutoBackend(model, device="cpu", verbose=False)
    preds = backend(img)
    head = SegmentationValidator._roi_head(backend)
    assert head is not None and head.mask_imgsz == (imgsz, imgsz)
    det, roi = preds[0]
    det, roi = det.clone(), roi.clone()
    det.zero_()
    roi.fill_(-4)
    det[0, 0, :6] = torch.tensor([8.0, 8.0, 40.0, 48.0, 0.95, 0.0])
    roi[0, 0].fill_(4)
    listed = [(det, roi), preds[1]]  # AutoBackend shape used by final_eval, val, and predict
    outputs = (listed, ((det, roi), preds[1]))

    validator = SegmentationValidator.__new__(SegmentationValidator)
    validator.args = get_cfg(overrides={"task": "segment", "conf": 0.25, "iou": 0.7})
    validator.nc = head.nc
    validator.roi_head = head
    validator.end2end = True
    validator.process = ops.process_mask
    for output in outputs:
        processed = validator.postprocess(output)
        masks = processed[0]["masks"]
        assert masks.dtype == torch.uint8
        assert masks.shape == (1, imgsz // 4, imgsz // 4)
        assert bool(masks[0, 2:12, 2:10].all())
        assert int(masks.sum()) == 80
        assert torch.allclose(processed[0]["bboxes"], torch.tensor([[8.0, 8.0, 40.0, 48.0]]))
        assert processed[1]["masks"].shape == (0, imgsz // 4, imgsz // 4)

    validator.args.save_json = True
    native = validator.postprocess(listed)[0]["masks"]
    assert native.shape == (1, imgsz, imgsz)
    assert bool(native[0, 8:48, 8:40].all())
    assert int(native.sum()) == 32 * 40

    predictor = SegmentationPredictor(overrides={"conf": 0.25, "imgsz": imgsz})
    predictor.model = backend
    predictor.batch = (["a.jpg", "b.jpg"], None, None)
    blank = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    results = predictor.postprocess(listed, img, [blank, blank])
    data = results[0].masks.data
    assert data.dtype == torch.uint8
    assert data.shape == (1, imgsz, imgsz)
    assert bool(data[0, 8:48, 8:40].all())
    assert int(data.sum()) == 32 * 40
    assert results[1].masks is None


def test_yolo26_seg_roi_pointrend_forward_and_loss():
    """PointRend yaml builds a 28/56 head, backprops the point head, and infers render_size masks."""
    from ultralytics.nn.modules.head import Segment26RoIPR

    baseline = SegmentationModel("yolo26n-seg-roi.yaml", nc=4, verbose=False)
    assert type(baseline.model[-1]) is Segment26RoI
    assert baseline.model[-1].pointrend is False
    assert baseline.model[-1].mask_size == 28

    model = SegmentationModel("/Users/figo/cv/yolohub/yolo26n-seg-roi-pointrend.yaml", nc=4, verbose=False)
    head = model.model[-1]
    assert type(head) is Segment26RoIPR
    assert head.pointrend is True
    assert head.roi_size == 28
    assert head.mask_size == 56
    assert head.render_size == 112
    model.args = get_cfg()

    imgsz = 64
    img = torch.rand(2, 3, imgsz, imgsz)
    model.train()
    raw = model(img)
    assert "roi_feats" in raw["one2one"]
    boxes = torch.tensor([[[8.0, 8.0, 40.0, 48.0]], [[12.0, 16.0, 36.0, 44.0]]])
    logits, feat = head.mask_logits(raw["one2one"]["roi_feats"], boxes, return_feat=True)
    assert logits.shape == (2, 1, head.mask_size, head.mask_size)
    point_pred, pts = head.sample_training_points(feat, logits.reshape(-1, *logits.shape[-2:]))
    assert point_pred.shape[0] == 2 and pts.shape[-1] == 2
    point_pred.sum().backward()
    assert next(head.point_head.parameters()).grad.abs().sum() > 0
    model.zero_grad()

    masks = torch.zeros(2, imgsz // 4, imgsz // 4)
    masks[0, 2:10, 2:10] = 1
    masks[1, 4:10, 3:9] = 1
    batch = {
        "img": img,
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.45, 0.45, 0.6, 0.6], [0.40, 0.50, 0.5, 0.5]]),
        "masks": masks,
    }
    loss, items = model.loss(batch)
    assert torch.isfinite(loss).all()
    assert "seg_loss" in items
    loss.sum().backward()
    assert next(head.point_head.parameters()).grad.abs().sum() > 0

    model.eval()
    ev_loss, ev_items = model.loss(batch)
    assert torch.isfinite(ev_loss).all()
    assert torch.isfinite(ev_items["seg_loss"])
    pred = model(img)
    det, roi = ops.roi_mask_pair(pred)
    assert det.shape[-1] == 6
    assert roi.shape[:2] == det.shape[:2]
    assert roi.shape[-2:] == (head.render_size, head.render_size)
