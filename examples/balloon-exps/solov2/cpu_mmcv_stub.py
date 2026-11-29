"""Install a CPU-safe stub for mmcv._ext before importing mmdet.

This isolated env uses official mmcv-lite (no compiled CUDA/CPU ops).
`register_all_modules()` imports many unused mmdet models that do
`from mmcv.ops import ...`, which requires mmcv._ext. Official SOLOv2
ResNet-50 FPN (no DCN) does not call those ops at runtime:

- Matrix NMS is pure PyTorch (`mmdet.models.layers.matrix_nms`).
- FocalLoss uses the official `py_sigmoid_focal_loss` on non-CUDA
  devices (CPU and MPS); the CUDA extension is only used when
  `torch.cuda.is_available() and pred.is_cuda`.

Calling an unimplemented compiled op raises RuntimeError.
"""
from __future__ import annotations

import importlib.machinery
import sys
import types


class _MissingExt(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("mmcv._ext")
        # pkgutil.find_loader / importlib.util.find_spec require a non-None
        # __spec__. loader=None makes mmcv_full_available() correctly False.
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
                "mmcv-lite (no compiled ops). Official SOLOv2 R-50 FPN "
                "(no DCN) should not need this op at runtime."
            )

        _missing.__name__ = name
        return _missing


def install() -> None:
    if isinstance(sys.modules.get("mmcv._ext"), _MissingExt):
        return
    # A failed previous import may have left a partial mmcv.ops package.
    for key in list(sys.modules):
        if key == "mmcv._ext" or key.startswith("mmcv.ops"):
            del sys.modules[key]
    sys.modules["mmcv._ext"] = _MissingExt()


install()
