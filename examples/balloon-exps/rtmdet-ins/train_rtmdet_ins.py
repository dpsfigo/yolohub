#!/usr/bin/env python3
"""Fine-tune official MMDetection RTMDet-Ins CSPNeXt-M on balloon-seg.

Must be started with the isolated conda env `solov2`, not `yolo`.
Imports cpu_mmcv_stub before mmdet so mmcv-lite can register modules.
Defaults to CPU: the Mask R-CNN teacher previously hung twice on MPS.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cpu_mmcv_stub  # noqa: E402,F401  # install mmcv._ext stub first

DEFAULT_CONFIG = ROOT / "configs" / "rtmdet_ins_m_balloon.py"


def _force_mmengine_device(device: str) -> None:
    """mmengine.device.utils.DEVICE is computed at import and prefers MPS on Mac."""
    import mmengine.device.utils as du

    du.DEVICE = device
    if hasattr(du, "get_device"):
        du.get_device = lambda: device  # type: ignore[method-assign]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "mps"],
        help="Default cpu. Only use mps after a short dry-run is clearly stable.",
    )
    p.add_argument("--dry-run", action="store_true", help="One train step + one val image, then exit")
    p.add_argument("--work-dir", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch

    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but torch.backends.mps.is_available() is False")
    # Do not monkeypatch torch.backends.mps.is_available: torchvision / torch
    # dynamo expect the original wrapped function. Force CPU via mmengine only.

    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules

    _force_mmengine_device(device)
    register_all_modules(init_default_scope=True)

    cfg = Config.fromfile(str(args.config))
    if args.work_dir is not None:
        cfg.work_dir = str(args.work_dir)
    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    cfg.experiment_device = device

    if args.dry_run:
        print(f"DRY-RUN device={device} config={args.config}", flush=True)
        _dry_run(cfg, device)
        return

    print(
        f"TRAIN official RTMDet-Ins CSPNeXt-M  device={device}  "
        f"config={args.config}  work_dir={cfg.work_dir}",
        flush=True,
    )
    t0 = time.time()
    runner = Runner.from_cfg(cfg)
    runner.train()
    elapsed = time.time() - t0
    print(f"RTMDET-INS TRAINING COMPLETE  elapsed={elapsed/3600:.3f}h  device={device}", flush=True)


def _dry_run(cfg, device: str) -> None:
    """One official train_step (forward+backward+optimizer) and one val_step."""
    import torch
    from mmengine.runner import Runner

    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=1, val_interval=1)
    cfg.work_dir = str(Path(cfg.work_dir).parent / "dry_run")
    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    runner = Runner.from_cfg(cfg)
    # runner.train() calls before_run (creates EMA buffers) then load_or_resume.
    runner.call_hook("before_run")
    if hasattr(runner, "load_or_resume"):
        runner.load_or_resume()
    # optim_wrapper is a ConfigDict until train() builds it.
    if not hasattr(runner.optim_wrapper, "update_params"):
        runner.optim_wrapper = runner.build_optim_wrapper(runner.optim_wrapper)
    model = runner.model
    # Confirm the Runner actually placed the model on the requested device.
    p0 = next(model.parameters())
    print(f"DRY-RUN model device={p0.device}  requested={device}", flush=True)
    if device == "cpu" and p0.device.type != "cpu":
        raise SystemExit(f"refusing to continue: model landed on {p0.device}, expected cpu")
    model.train()
    batch = next(iter(runner.train_dataloader))
    t0 = time.time()
    log_vars = model.train_step(batch, runner.optim_wrapper)
    dt = time.time() - t0
    if not isinstance(log_vars, dict):
        raise SystemExit(f"unexpected train_step type: {type(log_vars)}")
    parts = []
    total = None
    for k, v in log_vars.items():
        if torch.is_tensor(v):
            val = float(v.detach())
        else:
            try:
                val = float(v)
            except (TypeError, ValueError):
                parts.append(f"{k}={v}")
                continue
        parts.append(f"{k}={val:.4f}")
        if k in {"loss", "loss"}:
            total = val
    if total is not None and not (total == total):  # NaN
        raise SystemExit(f"non-finite dry-run loss: {log_vars}")
    print(
        "DRY-RUN train step OK  " + " ".join(parts)
        + f"  sec={dt:.1f}  device={device}",
        flush=True,
    )
    model.eval()
    val_batch = next(iter(runner.val_dataloader))
    t1 = time.time()
    with torch.no_grad():
        _ = model.val_step(val_batch)
    print(f"DRY-RUN val step OK  sec={time.time()-t1:.1f}  device={device}", flush=True)
    print("DRY-RUN COMPLETE", flush=True)


if __name__ == "__main__":
    main()
