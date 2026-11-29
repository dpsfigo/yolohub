# Experiment 31 — official RTMDet-Ins CSPNeXt-M on balloon-seg

Standalone instance-segmentation baseline, analogous to experiment 26a
(teacher alone) and experiment 30 (SOLOv2). Not a second-stage crop refiner
and not a hybrid with YOLO boxes.

## Implementation

- Official line: OpenMMLab MMDetection 3.x `configs/rtmdet/`
- Repo: https://github.com/open-mmlab/mmdetection
- Same vendored checkout as experiment 30:
  `/Users/figo/cv/yolo26-roi-balloon-exps/solov2/vendor/mmdetection`
  commit `cfd5d3a985b0249de009b67d04f37263e11cdf3d` (mmdet 3.3.0)
- Isolated conda env `solov2` (not `yolo`): Python 3.11.18, torch 2.15.0,
  torchvision 0.29.2, mmengine 0.10.7, mmcv-lite 2.1.0
- Mid-size official instance-seg config:
  `configs/rtmdet/rtmdet-ins_m_8xb32-300e_coco.py` (CSPNeXt-M, no DCN;
  official COCO box AP 48.8 / mask AP 42.1). Fine-tune config:
  `rtmdet-ins/configs/rtmdet_ins_m_balloon.py`.

## Pretrained weights

- Official OpenMMLab COCO 300e RTMDet-Ins M:
  https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet-ins_m_8xb32-300e_coco/rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth
- Local path: `rtmdet-ins/pretrained/rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth`
- SHA-256: `6eba602e5fb98ee993cffb1724bd6d51d2e86a69f261147f405e5582ad0098c1`
  (filename suffix `6eba602e` matches the official hash prefix). Official
  link was live; no unofficial mirror was used.

## Fine-tune schedule (fixed in advance, not searched on val)

Documented adjustments vs the official 8×B32 300e COCO recipe, for this
61-image set and to stay comparable with experiment 30 / the teacher:

- Dataset: same balloon-seg COCO JSON as experiment 30
  (`solov2/annotations/instances_{train,val}.json`, 61 / 13 images, 255 / 50 instances).
- Input: `Resize((1024, 1024), keep_ratio=True)` + `Pad` to 1024 (official RTMDet-Ins is 640).
- 50 epochs. No Mosaic / MixUp / stage-2 `PipelineSwitchHook` on this tiny set.
- batch=2, workers=0, persistent_workers=False, pin_memory=False.
- Official AdamW, lr pre-fixed at 0.00025 (= 0.004 × 2/32, scaling from the official per-GPU batch of 32; the total-batch-256 linear rule would be 3.125e-5 and was not used), weight_decay=0.05,
  `paramwise_cfg` norm/bias decay 0. Warmup 100 iters (LinearLR start_factor=1e-5),
  then CosineAnnealingLR from epoch 25 to 50, `eta_min=0.05 * lr`.
- Official EMA hook kept (`ExpMomentumEMA`, momentum=0.0002). SyncBN set to BN
  for a single-process Mac run.
- `filter_cfg.min_size=1`. Test `score_thr=0.001`, NMS IoU 0.6, `mask_thr_binary=0.5`,
  `max_per_img=100`.
- Best checkpoint by training-time mmdet `coco/segm_mAP` (checkpointing, not a
  hyperparameter search). Reported numbers use the custom 101-point protocol.

## Device and mmcv-lite

- CPU dry-run (1 official train_step + 1 val_step) completed in 4.4s + 1.0s.
- Short MPS dry-run with official AdamW and `PYTORCH_ENABLE_MPS_FALLBACK=1`
  then completed in 1.2s + 0.2s with finite losses, no hang. Training uses MPS.
- `batched_nms` is a torchvision implementation in `cpu_mmcv_stub.py` (mmcv-lite
  has no `mmcv._ext`). Keep indices are moved to a CPU LongTensor because
  mmengine `InstanceData` only type-checks CPU/CUDA LongTensor, not MPS tensors.

Training time, best epoch, and same-protocol metrics are filled in after
the run finishes.

## Run results (Asia/Shanghai)

- Training started 2026-11-28 18:28:31, finished 18:59:33; elapsed 0.517 h (~31.0 min)
  on MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1` and official AdamW, workers=0.
- Best epoch by training-time mmdet `coco/segm_mAP`: **epoch 12** (0.557), iter 372.
  Epoch 50 finished at mmdet segm 0.528 / bbox 0.777 (CocoMetric only; not the
  reported protocol). The saved `state_dict` is the EMA-averaged weights.
- Reported metrics use `weights/best_state.pth` and the custom 101-point script:
  - Box 0.897105633900090 / 0.735858527067411
  - Mask 0.897105633900090 / 0.817438756315272
  - all-GT BIoU 0.8843484123650478, matched 49/50, n_pred=1300
  - matched-only BIoU 0.902396339148008, HD95 0.697844101798708, ASSD 0.1101061660341452
  - close-ups: three 0.9120265296415241, right 0.9008156193213033,
    yellow 0.9145939170020453, purple 0.9369723238069438, puffles 0.9150138622295944
- Inference masks can be 1 px short of the original width after official
  `ceil(scale)` crop; eval pads on the right/bottom. Do not mix mmdet
  `CocoMetric` (best 0.557) with the custom 101-point numbers.
