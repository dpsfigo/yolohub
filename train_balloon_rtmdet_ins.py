"""Train RTMDet-Ins-M on balloon-seg, in the same style as yolohub's train_balloon_proto.py.

Edit the constants below and run:

    /opt/miniconda3/envs/yolo/bin/python train_balloon_rtmdet_ins.py

This is the main training entry. It calls RTMDetIns.train() and writes
runs/segment/<NAME>/. Official COCO .pth (and experiment 31 .pth) must be
passed as pretrained=, not loaded as an Ultralytics .pt.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Put this repo first so we import this checkout, not another yolohub worktree.
WORKTREE = Path(__file__).resolve().parent
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import RTMDetIns

DATA = "/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml"
# Official COCO 300e RTMDet-Ins-M — analogous to yolo26n.pt in train_balloon_proto.py.
# To continue experiment 31 instead, swap to:
# WEIGHTS = "/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best_state.pth"
WEIGHTS = "/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/pretrained/rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth"
PROJECT = str(WORKTREE / "runs" / "segment")
NAME = "balloon-rtmdet-ins"  # do not reuse the smoke-run name rtmdet-ins-m-smoke
EPOCHS = 50  # change this; running the script will train this many epochs
IMGSZ = 1024
BATCH = 2
DEVICE = "mps"
WORKERS = 0
LR0 = 0.00025
WEIGHT_DECAY = 0.05


def main():
    print("Official RTMDet-Ins-M: 50 epochs from COCO pth", flush=True)
    model = RTMDetIns("rtmdet-ins-m.yaml")
    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        device=DEVICE,
        project=PROJECT,
        name=NAME,
        exist_ok=True,
        workers=WORKERS,
        batch=BATCH,
        pretrained=WEIGHTS,  # official / exp-31 .pth via load_official, not model.load(.pt)
        amp=False,
        optimizer="AdamW",
        lr0=LR0,
        weight_decay=WEIGHT_DECAY,
    )
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
