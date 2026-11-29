# Experiment 30 — official SOLOv2 R-50 FPN (no DCN) on balloon-seg

Standalone instance-segmentation baseline, analogous to experiment 26a
(Mask R-CNN teacher alone). Not a second-stage crop refiner and not a
“YOLO boxes + SOLOv2 mask head” hybrid. SOLOv2 is box-free.

## Implementation

- Official line: OpenMMLab MMDetection 3.x `configs/solov2` (preferred
  starting point; runs on the home Mac without CUDA/DCN).
- Repo: https://github.com/open-mmlab/mmdetection
- Vendored checkout: `solov2/vendor/mmdetection`
- Commit: `cfd5d3a985b0249de009b67d04f37263e11cdf3d`
  (`cfd5d3a`, 2024-02-05 +0800, “Release MM-GroundingDINO SwinB and SwinL Weights (#11460)”)
- Package version: mmdet 3.3.0 (installed from that checkout, non-editable
  wheel, into the isolated conda env `solov2`; the `yolo` env was not touched)
- Config (base): `vendor/mmdetection/configs/solov2/solov2_r50_fpn_1x_coco.py`
  — SOLOv2 ResNet-50 FPN, **no DCN**. DCN variants were not used.
- Fine-tune config: `solov2/configs/solov2_r50_fpn_balloon.py`

## Pretrained weights

- Official OpenMMLab COCO 1x checkpoint (R-50 FPN, no DCN):
  https://download.openmmlab.com/mmdetection/v2.0/solov2/solov2_r50_fpn_1x_coco/solov2_r50_fpn_1x_coco_20220512_125858-a357fa23.pth
- Local path: `solov2/pretrained/solov2_r50_fpn_1x_coco_20220512_125858-a357fa23.pth`
- SHA-256: `a357fa231fdc664fb78662fb31469a6d15bd6ac644a3efbb069e2cb21bd89073`
  (filename suffix `a357fa23` matches the official hash prefix). Official
  link was live; no HuggingFace / unofficial mirror was needed.
- When loading onto a 1-class head, only `mask_head.conv_cls.weight/bias`
  mismatch (80 vs 1). All other tensors, including the mask feature head,
  load from the official COCO weights.

## Isolated environment

- Conda env `solov2` at `/opt/miniconda3/envs/solov2` (Python 3.11.18).
  Created new; **not** installed into `/opt/miniconda3/envs/yolo`.
- torch 2.15.0, torchvision 0.29.2 (macOS arm64 official wheels)
- mmengine 0.10.7
- mmcv-lite 2.1.0 (2.2.0 was first installed but mmdet 3.3.0 requires
  `mmcv>=2.0.0rc4,<2.2.0`)
- Full mmcv compiled ops are not available on this Mac (no CUDA; `mmcv._ext`
  missing). Official SOLOv2 R-50 (no DCN) uses Matrix NMS in pure PyTorch
  and FocalLoss’s official `py_sigmoid_focal_loss` on non-CUDA devices, so
  compiled ops are not required at runtime. A small import stub
  (`cpu_mmcv_stub.py`) provides `mmcv._ext` so `register_all_modules()` can
  import unused DCN/NMS models; `mmcv_full_available()` stays False
  (`__spec__.loader is None`). Calling an unimplemented op raises.

## Fine-tune schedule (fixed in advance, not searched on val)

- Dataset: Matterport balloon-seg, train 61 / val 13 images, 255 / 50
  instances. YOLO-seg polygons converted to COCO JSON in
  `solov2/annotations/instances_{train,val}.json`.
- Input: `Resize(scale=(1024, 1024), keep_ratio=True)` so the long side is
  1024, comparable to the teacher (`MAX_SIDE=1024`). No multi-scale train.
- 50 epochs (same length as the teacher; teacher best was epoch 31).
  Best checkpoint is selected by MMDetection `coco/segm_mAP` on val each
  epoch (training checkpointing, not a hyperparameter search). Final
  reported numbers use the same custom 101-point COCO AP / BIoU protocol
  as experiments 19–21 and 24, 26–29, not mmdet `CocoMetric`.
- batch_size=2, workers=0, persistent_workers=False
- SGD lr=0.00125, momentum=0.9, weight_decay=0.0001, clip_grad max_norm=35.
  Official 1x uses lr=0.01 for batch 16; linear scale `0.01 * 2/16 = 0.00125`.
  `auto_scale_lr.enable=False`.
- Warmup: LinearLR start_factor=0.001, 100 iterations, then MultiStepLR
  milestones [36, 44] / 50 (analogous to official [8, 11] / 12).
- `filter_cfg.min_size=1` (do not drop small balloons; official COCO uses 32).
- Test: score_thr=0.001, filter_thr=0.001 (so the 101-point AP sees the
  full ranking, matching the teacher’s 0.001), mask_thr=0.5, max_per_img=100.
- `num_classes=1`, backbone `init_cfg=None` because the official SOLOv2
  checkpoint already contains the backbone.

## Device

- Machine: home Mac bogon only. The box and the office Ubuntu were not used
  for train/eval.
- A CPU dry-run (1 official `train_step` + 1 `val_step`) completed in
  3.3s + 0.8s with finite losses; model device was `cpu`.
- A short MPS dry-run with `PYTORCH_ENABLE_MPS_FALLBACK=1` then completed
  cleanly in 2.6s + 0.6s (`device=mps:0`), no hang. Training therefore
  uses MPS + that fallback flag, SGD (not AdamW; AdamW previously hung
  the teacher on this machine in `addcdiv_`). workers=0.
- mmengine auto-selects MPS on this Mac; the train/eval wrappers force the
  requested device via `mmengine.device.utils.DEVICE` / `get_device`. They
  do **not** monkeypatch `torch.backends.mps.is_available` (that breaks
  torchvision / torch dynamo, which expect the original wrapped function).

## Scripts

- `convert_balloon_to_coco.py`
- `train_solov2.py`
- `eval_solov2.py`
- `score_coco_ap.py` (copy of the experiment 19–21 / 24 / 26–29 101-point AP)
- `cpu_mmcv_stub.py`
- `configs/solov2_r50_fpn_balloon.py`

Training time, best epoch, and same-protocol metrics are filled in after
the run finishes.

## Run results (Asia/Shanghai)

- Training started 2026-11-28 17:43:59, finished 18:14:29; elapsed 0.508 h (~30.5 min) on MPS
  with `PYTORCH_ENABLE_MPS_FALLBACK=1`, SGD, workers=0.
- Best epoch by training-time mmdet `coco/segm_mAP`: **epoch 6** (0.746), iter 186.
  Epoch 50 finished at 0.715 / 0.844 (mmdet CocoMetric only; not the reported protocol).
- Reported metrics use `weights/best_state.pth` and the custom 101-point script:
  - Box 0.843551594091231 / 0.6600279539903429 (boxes from masks; SOLOv2 is box-free)
  - Mask 0.8805845041344585 / 0.745180029836304
  - all-GT BIoU 0.8411191850401507, matched 48/50, n_pred=1300
  - matched-only BIoU 0.8761658177501571, HD95 4.985210576728698, ASSD 0.8151793454388235
  - close-ups: three 0.9239670738658895, right 0.8853683990816114, yellow 0.9073825063133384,
    purple 0.9454685215608845, puffles 0.9165758189360809
- Torch 2.15 `torch.load` defaults to `weights_only=True`; the raw mmengine checkpoint
  (`weights/best.pth`, includes `HistoryBuffer`) cannot be loaded that way. Eval uses the
  extracted `state_dict` in `weights/best_state.pth`.
