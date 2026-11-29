# Balloon-seg experiment code (lab snapshot)

This directory is a **code, config, metrics, and notes** snapshot of the local balloon instance-segmentation experiments. It is not a training-run dump.

## What is included

- Experiment notes and the todo list (Chinese)
- Training and evaluation scripts, model configs, and `SOURCE.md` files
- Metric JSON / scale-metric writeups used in the lab table

## What is not included

- Weight files (`*.pt`, `*.pth`), official pretrains, teacher / best / last checkpoints
- `runs/`, `work_dirs/`, prediction images, close-up `aligned/` / `crops/` images
- The balloon dataset (`/Users/figo/cv/datasets/balloon-seg/` on the lab machine)
- Official vendor checkouts (do not vendor a full MMDetection or PIDNet tree here)

## Official sources to clone if you need the vendor trees

- MMDetection (SOLOv2 and the original RTMDet-Ins MMDet training path): https://github.com/open-mmlab/mmdetection  
  See `solov2/SOURCE.md` and `rtmdet-ins/SOURCE.md`.
- PIDNet: https://github.com/XuJiacong/PIDNet  
  See `boundary-refine-pidnet/SOURCE.md`.

The in-tree RTMDet-Ins port used with the YOLO trainer lives in this repository at `ultralytics/models/rtmdet_ins/` (not under this snapshot). The snapshot's `rtmdet-ins/` directory keeps the earlier MMDet training/eval scripts.

YOLO-side `train_balloon_*.py` entry scripts and yaml configs also live at the repository root / `ultralytics/cfg/models/`.
