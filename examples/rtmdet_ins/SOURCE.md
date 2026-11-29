# RTMDet-Ins as a YOLO subproject in yolohub

Pure-PyTorch port of official MMDetection 3.3.0 RTMDet-Ins (CSPNeXt-M, no DCN)
into this yolohub checkout, wired like other Ultralytics model families
(RT-DETR is the precedent). You can train and evaluate it under the YOLO
project with YOLO-seg annotation format and a YOLO-seg-style `runs/` layout.

The algorithm stays RTMDet-Ins: CSPNeXt + PAFPN + Ins head, Dynamic Soft
Label Assigner, QFL / GIoU / Dice mask loss, official decode + NMS, and
official keep-ratio Resize + right/bottom Pad 114 with BGR Caffe
normalization. It is **not** mixed into Segment26 heads or losses, and it
does not use mmengine Runner or YOLO letterbox (so experiment 31 weights
still load).

## Location

- Path: `/Users/figo/cv/yolohub` (same checkout as the PointRend work; not a second repo)
- Branch: `cursor/yolo26-roi-pointrend` (uncommitted; not committed or pushed)
- Base: PR #2 head `68d97f407ca938d127014060d0a3c2fb7f9bb614`
- RTMDet-Ins was merged into this tree alongside the existing uncommitted PointRend
  changes. A prior isolated worktree at `/Users/figo/cv/yolohub-rtmdet-ins` is no
  longer the main project.

Always put this checkout first on `PYTHONPATH`. Use conda env `yolo`
(`/opt/miniconda3/envs/yolo`). Do **not** install mmdet / mmcv / mmengine
into that env. On bogon use `workers=0` and `PYTORCH_ENABLE_MPS_FALLBACK=1`.

```bash
cd /Users/figo/cv/yolohub
export PYTHONPATH=/Users/figo/cv/yolohub
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## How to train (YOLO-style, this is the main entry)

Data is the existing YOLO-seg yaml + polygon txt files, e.g.
`/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`.

### Root script (same idea as yolohub `train_balloon_proto.py`)

The primary entry is the repo-root script
`/Users/figo/cv/yolohub/train_balloon_rtmdet_ins.py`. Edit the
constants at the top (`EPOCHS`, `WEIGHTS`, `NAME`, …) and run it directly.
Defaults match experiment 31 / this document (imgsz 1024, batch 2, AdamW
`lr0=0.00025`, official COCO `.pth` as `pretrained=`, `name=balloon-rtmdet-ins`).
`EPOCHS` defaults to 50 but is not started automatically — running the
script will train that many epochs.

```bash
cd /Users/figo/cv/yolohub
export PYTHONPATH=/Users/figo/cv/yolohub
export PYTORCH_ENABLE_MPS_FALLBACK=1
/opt/miniconda3/envs/yolo/bin/python train_balloon_rtmdet_ins.py
```

Results go to `runs/segment/balloon-rtmdet-ins/` (the script sets
`project` to this repo's `runs/segment`). That name is intentionally
not `rtmdet-ins-m-smoke`. To continue from experiment 31 instead of the
official COCO weights, change `WEIGHTS` at the top of the script to
`/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best_state.pth`.

The Python API and CLI below are equivalent to that script. The older
`examples/rtmdet_ins/train_balloon.py` is kept as a dry-run / standalone
loop helper; `eval_balloon.py` is unchanged as the same-protocol eval
entry.

### Python API

```bash
/opt/miniconda3/envs/yolo/bin/python - <<'PY'
from ultralytics import RTMDetIns  # or: from ultralytics import YOLO

model = RTMDetIns("rtmdet-ins-m.yaml")  # YOLO("rtmdet-ins-m.yaml") also routes here
model.train(
    data="/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml",
    epochs=2,            # use 50 only when you explicitly start a full fine-tune
    batch=2,
    imgsz=1024,
    device="mps",
    workers=0,
    name="rtmdet-ins-m-smoke",
    pretrained="/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best_state.pth",
    amp=False,
)
PY
```

`YOLO("rtmdet-ins-m.yaml")` is equivalent: the YOLO factory switches to
`RTMDetIns` when the yaml stem contains `rtmdet`, the same way `rtdetr`
yaml becomes `RTDETR`. Existing `YOLO("yolo26n-seg.yaml")` is unchanged
and still uses `SegmentationTrainer`.

### CLI

```bash
/opt/miniconda3/envs/yolo/bin/yolo segment train \
  model=rtmdet-ins-m.yaml \
  data=/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml \
  epochs=2 batch=2 imgsz=1024 device=mps workers=0 \
  name=rtmdet-ins-m-smoke amp=False \
  pretrained=/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best_state.pth
```

The `yolo` executable must see this checkout first on `PYTHONPATH`.
Defaults that differ from stock YOLO-seg: `imgsz=1024`, `batch=2`,
`optimizer=AdamW`, `lr0=0.00025`, `weight_decay=0.05`, official paramwise
decay (bias/norm = 0), official ExpMomentumEMA (`momentum=0.0002`),
`amp=False`, no Mosaic/MixUp, official 100-iteration warmup then
constant / cosine LR.

### Evaluate

```bash
# YOLO-style val (writes val_batch*.jpg, Box/Mask PR curves, confusion matrix)
/opt/miniconda3/envs/yolo/bin/python - <<'PY'
from ultralytics import RTMDetIns
model = RTMDetIns("/Users/figo/cv/yolohub-rtmdet-ins/runs/segment/rtmdet-ins-m-smoke/weights/best.pt")
model.val(
    data="/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml",
    imgsz=1024, device="mps", workers=0, batch=2, plots=True,
)
PY

# equivalent CLI
/opt/miniconda3/envs/yolo/bin/yolo segment val \
  model=/Users/figo/cv/yolohub-rtmdet-ins/runs/segment/rtmdet-ins-m-smoke/weights/best.pt \
  data=/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml \
  imgsz=1024 device=mps workers=0 batch=2

# same-protocol 101-point AP / BIoU / HD95 (supplement; do not mix with results.csv)
/opt/miniconda3/envs/yolo/bin/python examples/rtmdet_ins/eval_balloon.py \
  --checkpoint /Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best_state.pth \
  --device mps
```

`RTMDetIns(.../best.pt)` and `YOLO(.../best.pt)` both reload a training
checkpoint (including stripped `best.pt` after `final_eval`). Experiment 31
or official MMDetection `.pth` files are loaded with
`RTMDetIns("rtmdet-ins-m.yaml").load_official(path, num_classes=1)` or
`pretrained=` at train time — not by treating them as Ultralytics `.pt`.

## `runs/` layout vs YOLO-seg

Training writes the same layout as YOLO-seg, under `runs/segment/<name>/`
(default `runs_dir` + task `segment` + `name`):

```
runs/segment/<name>/
  args.yaml
  results.csv
  results.png
  train_batch0.jpg  train_batch1.jpg  train_batch2.jpg
  val_batch0_labels.jpg  val_batch0_pred.jpg
  val_batch1_labels.jpg  val_batch1_pred.jpg
  val_batch2_labels.jpg  val_batch2_pred.jpg
  BoxPR_curve.png  BoxF1_curve.png  BoxP_curve.png  BoxR_curve.png
  MaskPR_curve.png MaskF1_curve.png MaskP_curve.png MaskR_curve.png
  confusion_matrix.png  confusion_matrix_normalized.png
  weights/best.pt
  weights/last.pt
```

`best.pt` / `last.pt` are Ultralytics-style checkpoints (EMA module +
optimizer / args / results) and can be passed to `RTMDetIns` / `YOLO` /
`yolo segment val` / `resume=`. Images used for those plots are official
Resize+Pad canvases (BGR 0-255, pad 114), not YOLO letterbox canvases.

`results.csv` columns follow YOLO-seg names (`metrics/mAP50(B)`,
`metrics/mAP50(M)`, …). Those mid-training metrics use the YOLO
`SegmentMetrics` matcher on YOLO-seg polygon GT. They are **not** the
shared 101-point same-protocol numbers and must not be mixed with
historical `trainer.final_eval` or experiment 31 `metrics-ap.json`.

## Relation to YOLO-seg

| Item | Behaviour |
| --- | --- |
| Data | YOLO / YOLO-seg yaml + polygon `txt` (same balloon-seg dataset) |
| CLI / API | `yolo segment train/val` and `model.train()` / `model.val()` |
| `runs/` | Same `runs/segment/<name>/` artifacts as YOLO-seg |
| Trainer | `RTMDetInsTrainer` (subclass of `BaseTrainer`), **not** `SegmentationTrainer` |
| Head / loss | Official RTMDet-Ins, **not** Segment26 |
| Preprocess | Official keep-ratio Resize + right/bottom Pad 114, BGR Caffe |

## Code layout

All algorithm code lives under `ultralytics/models/rtmdet_ins/`. Model yaml:
`ultralytics/cfg/models/rtmdet/rtmdet-ins-m.yaml`.

| File | Role |
| --- | --- |
| `model.py` | `RTMDetIns(Model)` with `task_map` (like RT-DETR) |
| `train.py` | `RTMDetInsTrainer` (`BaseTrainer` subclass, official opt/EMA/data) |
| `val.py` | `RTMDetInsValidator` (official preprocess, YOLO-seg metric keys + plots) |
| `predict.py` | `RTMDetInsPredictor` (official Resize+Pad, not letterbox) |
| `detector.py` | `build_rtmdet_ins_m()`, BGR Caffe preprocess, `backbone` / `neck` / `bbox_head` keys |
| `data.py` | YOLO-seg yaml + polygon adapter; official Resize+Pad |
| `ema.py` | Official ExpMomentumEMA, with a BaseTrainer-compatible interface |
| `weights.py` | Official / exp-31 / Ultralytics `.pt` state_dict loading |
| `trainer.py` | Older standalone (non-`runs/`) loop, kept for dry-run compatibility |
| `head.py`, `assigner.py`, `losses.py`, `cspnext.py`, `pafpn.py`, `bricks.py`, `box_ops.py` | Algorithm port |

Registration (additive only; YOLO-seg is untouched unless the model stem or
checkpoint class is RTMDet):

- `from ultralytics import RTMDetIns`
- `YOLO("rtmdet-ins-m.yaml")` and `YOLO(".../best.pt")` when the loaded
  module is `RTMDetInsModel`
- CLI: `yolo segment train model=rtmdet-ins-m.yaml ...`

The main training entry is the repo-root script
`train_balloon_rtmdet_ins.py` (same idea as yolohub's
`train_balloon_proto.py`). Side scripts `examples/rtmdet_ins/train_balloon.py`
and `eval_balloon.py` remain as helpers (MPS dry-run, same-protocol eval).

## Weights

- Official COCO 300e RTMDet-Ins M:
  `/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/pretrained/rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth`
  SHA-256 `6eba602e5fb98ee993cffb1724bd6d51d2e86a69f261147f405e5582ad0098c1`
  The 80-class `bbox_head.rtm_cls.*` tensors are skipped when loading into a
  1-class balloon model; all other keys match.
- Experiment 31 EMA `best_state.pth` (1-class, best mmdet segm at epoch 12):
  `/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best_state.pth`
  All 762 keys and shapes match the ported 1-class model.

Module names were chosen so official keys (`backbone.*`, `neck.*`,
`bbox_head.*`) load without remapping. One official quirk is preserved on
purpose: MMDetection 3.3.0 `RTMDetInsSepBNHead._init_layers` appends the
`cls_convs` module list into `reg_convs`, so the cls/reg towers are the same
objects. Experiment 31 checkpoints have identical (shared-storage) cls and
reg weights.

## Relation to official MMDetection and experiment 31

- Source: vendored MMDetection 3.3.0 at
  `/Users/figo/cv/yolo26-roi-balloon-exps/solov2/vendor/mmdetection`
  commit `cfd5d3a985b0249de009b67d04f37263e11cdf3d`
- Config basis: `configs/rtmdet/rtmdet-ins_m_8xb32-300e_coco.py` plus the
  experiment 31 balloon overrides (1024 keep-ratio + pad, no Mosaic/MixUp,
  AdamW lr=0.00025, BN not SyncBN, score_thr=0.001, NMS IoU 0.6,
  max_per_img=100).
- Reference copies (not imported at runtime): `third_party_ref/`
- License: algorithm files keep Apache-2.0 notices; see `NOTICE`.

## Same-protocol alignment (experiment 31 weights, no retrain)

After wiring the YOLO entry, experiment 31 `best_state.pth` still loads
762/762 keys via `RTMDetIns.load_official(..., num_classes=1)`. Re-running
`examples/rtmdet_ins/eval_balloon.py` on that checkpoint produced the same
numbers as the earlier port (custom 101-point AP, not `results.csv`):

| metric | experiment 31 | port after YOLO wiring | delta |
| --- | --- | --- | --- |
| Box mAP50 / mAP50-95 | 0.897106 / 0.735859 | 0.897540 / 0.735024 | +0.00043 / -0.00083 |
| Mask mAP50 / mAP50-95 | 0.897106 / 0.817439 | 0.897540 / 0.817669 | +0.00043 / +0.00023 |
| all-GT BIoU | 0.8843484123650478 | 0.884383076731918 | +0.000035 |
| matched / n_gt | 49/50 | 49/50 | 0 |
| n_pred | 1300 | 1300 | 0 |

Close-up BIoU: three / right / yellow / puffles are bit-identical to
experiment 31 (0.9120265296415241, 0.9008156193213033, 0.9145939170020453,
0.9150138622295944). Purple differs by +3e-5 (0.9370024229837314 vs
0.9369723238069438).

The gap is very small and acceptable; it is not bit-identical. Likely
residual causes are MPS float and/or a tiny interpolation / scale_factor
difference vs mmcv Resize. A 50-epoch retrain was not run.

## 2-epoch YOLO-style smoke train (not a new official result)

Command: the Python API block above (`epochs=2`, `pretrained=` experiment
31, `device=mps`, `workers=0`). Wall time about 0.070 hours on Apple M5
MPS. Output directory (produced in the isolated worktree before the
merge into this repo):

`/Users/figo/cv/yolohub-rtmdet-ins/runs/segment/rtmdet-ins-m-smoke/`

New runs started from `/Users/figo/cv/yolohub` will go under
`/Users/figo/cv/yolohub/runs/segment/<name>/`.

Every artifact listed under “`runs/` layout” was written (including
`weights/best.pt`, `weights/last.pt`, `results.csv`, `results.png`,
`args.yaml`, train/val batch images, Box/Mask PR/F1/P/R curves, and
confusion matrices). `best.pt` / `last.pt` reload through
`RTMDetIns` / `YOLO` with `nc=1` and `RTMDetInsTrainer`.

`results.csv` YOLO-seg-style metrics after this short run (starting from
experiment 31, then 2 more epochs — **not** same-protocol, **not** a
replacement for experiment 31):

- epoch 1: Box mAP50 0.90063 / mAP50-95 0.76542, Mask mAP50 0.90063 / mAP50-95 0.82900
- epoch 2 / final `best.pt` val: Box mAP50 0.89010 / mAP50-95 0.77597, Mask mAP50 0.89010 / mAP50-95 0.82525

Existing YOLO-seg import and `yolo` help were checked (`YOLO("yolo26n-seg.yaml")`
still uses `SegmentationTrainer`). The balloon YOLO-seg 100-epoch training
was not rerun.

## Known limits

- This is a focused CSPNeXt-M / no-DCN port, not a general MMDetection
  runtime. SyncBN, DCN, Mosaic/MixUp, and mmengine hooks are not implemented.
- Official `reg_convs` typo is reproduced so weights load and the forward
  matches experiment 31; a "fixed" separate reg tower would not load those
  checkpoints correctly.
- Training-set GT masks are rasterized from YOLO-seg polygons (fillPoly).
  Experiment 31 itself trained on COCO JSON via MMDetection. Mid-training
  `results.csv` scores against those rasterized labels. The **same-protocol**
  eval path scores against the shared eval-protocol GT and is the one to
  compare with experiment 31.
- YOLO-style `model.val()` / `results.csv` AP is a different protocol from
  the custom 101-point script. Do not mix the two, and do not mix either
  with historical `trainer.final_eval`.
- After `strip_optimizer`, `best.pt` stores the EMA under the `model` key
  (`ema` is None). Load via `RTMDetIns` / `YOLO`, not by treating the file
  as a raw official state_dict.
- Official / experiment-31 `.pth` files are not Ultralytics checkpoints:
  use `pretrained=` or `load_official(..., num_classes=1)`.
- Run only on Mac bogon with `workers=0` and `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- InstanceData boolean indexing must keep the mask as bool. Casting an
  MPS bool mask to LongTensor (0/1 integer index) collapses detections
  to the first boxes and was a bug fixed during the earlier port validation.
