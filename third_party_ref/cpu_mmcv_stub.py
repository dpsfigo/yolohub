"""CPU/MPS-safe mmcv._ext stub, plus a torchvision batched_nms fallback.

This isolated env uses official mmcv-lite (no compiled ops).
`register_all_modules()` imports unused mmdet models that do
`from mmcv.ops import ...`. Official RTMDet-Ins (CSPNeXt, no DCN)
does call `batched_nms` at inference; that is implemented here with
`torchvision.ops.batched_nms`, matching the mmcv return format
`(dets[N,5], keep)`. QualityFocalLoss and DiceLoss are pure PyTorch.
Calling any other unimplemented compiled op raises RuntimeError.
"""
from __future__ import annotations

import importlib.machinery
import sys
import types

import torch


class _MissingExt(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mmcv._ext")
        self.__spec__ = importlib.machinery.ModuleSpec(
            name="mmcv._ext", loader=None, is_package=False
        )
        self.__file__ = None
        self.__package__ = "mmcv"

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)

        def _missing(*args, **kwargs):
            raise RuntimeError(
                f"mmcv._ext.{name} is unavailable because this env uses "
                "mmcv-lite (no compiled ops). Official RTMDet-Ins (no DCN) "
                "should only need batched_nms, which is provided in Python."
            )

        _missing.__name__ = name
        return _missing


def batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic: bool = False):
    """Drop-in replacement for mmcv.ops.batched_nms (torchvision backend)."""
    import torchvision

    if nms_cfg is None:
        scores, inds = scores.sort(descending=True)
        boxes = boxes[inds]
        return torch.cat([boxes, scores[:, None]], -1), inds

    cfg = dict(nms_cfg) if nms_cfg is not None else {}
    cfg.pop("type", None)
    iou_thr = cfg.get("iou_threshold", cfg.get("iou_thr", 0.5))
    if class_agnostic:
        idxs = boxes.new_zeros(boxes.shape[0], dtype=torch.long)
    boxes_xyxy = boxes[:, :4] if boxes.size(-1) >= 4 else boxes
    keep = torchvision.ops.batched_nms(
        boxes_xyxy.float(), scores.float(), idxs.long(), float(iou_thr)
    )
    dets = torch.cat([boxes_xyxy[keep], scores[keep, None]], dim=-1)
    # mmengine InstanceData.__getitem__ only accepts CPU/CUDA LongTensor,
    # not MPS tensors (see mmengine.structures.instance_data.IndexType).
    return dets, keep.detach().to("cpu").long()


def install() -> None:
    existing = sys.modules.get("mmcv._ext")
    if not isinstance(existing, _MissingExt):
        for key in list(sys.modules):
            if key == "mmcv._ext" or key.startswith("mmcv.ops"):
                del sys.modules[key]
        sys.modules["mmcv._ext"] = _MissingExt()
    # Import the lite wrappers (they only need mmcv._ext to exist), then
    # replace batched_nms with the torchvision implementation.
    import mmcv.ops  # noqa: F401
    import mmcv.ops.nms as nms_mod

    nms_mod.batched_nms = batched_nms
    mmcv.ops.batched_nms = batched_nms


install()
