#!/usr/bin/env python3
"""Standalone dry-run / older train loop for the ported RTMDet-Ins.

The main YOLO-style training entry is the worktree-root script
``train_balloon_rtmdet_ins.py`` (same idea as yolohub's ``train_balloon_proto.py``).
Use this file for a short MPS dry-run (default) or the pre-YOLO trainer loop.
This does not start a 50-epoch fine-tune unless you ask for it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"))
    p.add_argument("--pretrained", type=Path, default=Path("/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/pretrained/rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth"))
    p.add_argument("--device", default="mps", choices=["cpu", "mps"])
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.00025)
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--dry-run-steps", type=int, default=1)
    p.add_argument("--epochs", type=int, default=0, help="0 means dry-run only")
    p.add_argument("--work-dir", type=Path, default=Path("/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins-yolohub-port/train"))
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from ultralytics.models.rtmdet_ins.trainer import RTMDetInsTrainer

    dry = args.dry_run or args.epochs <= 0
    trainer = RTMDetInsTrainer(
        data_yaml=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=max(args.epochs, 1),
        lr=args.lr,
        device=args.device,
        workers=0,
        work_dir=args.work_dir,
        pretrained=args.pretrained if args.pretrained and Path(args.pretrained).is_file() else None,
        num_classes=1,
    )
    if dry:
        print("DRY-RUN forward+backward", flush=True)
        out = trainer.dry_run(steps=args.dry_run_steps)
        print(json.dumps(out, indent=2), flush=True)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        (args.work_dir / "dry_run.json").write_text(json.dumps(out, indent=2) + "\n")
        return
    print(f"TRAIN epochs={args.epochs} device={args.device}", flush=True)
    ckpt = trainer.train()
    print("WROTE", ckpt, flush=True)


if __name__ == "__main__":
    main()
