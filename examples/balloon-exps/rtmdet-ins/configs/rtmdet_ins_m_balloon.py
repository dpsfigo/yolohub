# Official RTMDet-Ins CSPNeXt-M, fine-tuned on balloon-seg.
# Base: vendor mmdetection configs/rtmdet/rtmdet-ins_m_8xb32-300e_coco.py
# (MMDetection 3.3.0, commit cfd5d3a985b0249de009b67d04f37263e11cdf3d)
#
# Mid-size official instance-seg variant (COCO mask AP 42.1). No DCN.
# SyncBN is set to ordinary BN because this run is single-process on a Mac.
#
# Fixed schedule, not searched on val. Documented adjustments vs official
# 8xB32 300e COCO recipe, chosen in advance for this 61-image set and to
# stay comparable with experiment 30 / the teacher:
#   - long-side / pad 1024 (official RTMDet-Ins is 640); keep_ratio + pad
#   - 50 epochs (official is 300 with Mosaic/MixUp and a last-20e stage-2);
#     no Mosaic / MixUp / PipelineSwitchHook on this tiny set
#   - batch_size=2, workers=0, persistent_workers=False, pin_memory=False
#   - official AdamW, lr linearly scaled: 0.004 * 2/32 = 0.00025, wd=0.05
#     (AdamW is the official RTMDet optimizer; a short MPS dry-run is
#     required before training because AdamW previously hung on this Mac)
#   - warmup 100 iterations (LinearLR start_factor=1e-5), then
#     CosineAnnealingLR from epoch 25 to 50, eta_min=0.05 * lr
#     (official cosine is from 150 to 300 of 300e)
#   - official EMA hook kept (ExpMomentumEMA momentum=0.0002)
#   - filter / min box 1 (do not drop small balloons)
#   - test score_thr=0.001 so the custom 101-point AP sees the full ranking;
#     official ins nms iou=0.6, mask_thr_binary=0.5, max_per_img=100
#   - load official COCO RTMDet-Ins M weights; 1-class head tensors skipped

_base_ = [
    "/Users/figo/cv/yolo26-roi-balloon-exps/solov2/vendor/mmdetection/configs/rtmdet/rtmdet-ins_m_8xb32-300e_coco.py"
]

data_root = "/Users/figo/cv/datasets/balloon-seg/"
ann_root = "/Users/figo/cv/yolo26-roi-balloon-exps/solov2/annotations/"
metainfo = dict(classes=("balloon",), palette=[(220, 20, 60)])
backend_args = None

bn = dict(type="BN", requires_grad=True)
model = dict(
    backbone=dict(norm_cfg=bn),
    neck=dict(norm_cfg=bn),
    bbox_head=dict(num_classes=1, norm_cfg=bn),
    test_cfg=dict(
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.001,
        nms=dict(type="nms", iou_threshold=0.6),
        max_per_img=100,
        mask_thr_binary=0.5,
    ),
)

train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True, poly2mask=False),
    dict(type="Resize", scale=(1024, 1024), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="Pad", size=(1024, 1024), pad_val=dict(img=(114, 114, 114))),
    dict(type="PackDetInputs"),
]
test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="Resize", scale=(1024, 1024), keep_ratio=True),
    dict(type="Pad", size=(1024, 1024), pad_val=dict(img=(114, 114, 114))),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    batch_sampler=None,
    sampler=dict(type="DefaultSampler", shuffle=True),
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        metainfo=metainfo,
        ann_file=ann_root + "instances_train.json",
        data_prefix=dict(img="images/train/"),
        filter_cfg=dict(filter_empty_gt=True, min_size=1),
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="CocoDataset",
        data_root=data_root,
        metainfo=metainfo,
        ann_file=ann_root + "instances_val.json",
        data_prefix=dict(img="images/val/"),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type="CocoMetric",
    ann_file=ann_root + "instances_val.json",
    metric=["bbox", "segm"],
    format_only=False,
    backend_args=backend_args,
)
test_evaluator = val_evaluator

train_cfg = dict(
    _delete_=True, type="EpochBasedTrainLoop", max_epochs=50, val_interval=1
)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

# Official 8xB32 AdamW lr=0.004; linear scale for batch 2.
base_lr = 0.00025
optim_wrapper = dict(
    _delete_=True,
    type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=base_lr, weight_decay=0.05),
    paramwise_cfg=dict(norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True),
)
auto_scale_lr = dict(enable=False, base_batch_size=256)

param_scheduler = [
    dict(type="LinearLR", start_factor=1.0e-5, by_epoch=False, begin=0, end=100),
    dict(
        type="CosineAnnealingLR",
        eta_min=base_lr * 0.05,
        begin=25,
        end=50,
        T_max=25,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
]

# Keep official EMA; drop the 300e Mosaic stage-2 switch.
custom_hooks = [
    dict(
        type="EMAHook",
        ema_type="ExpMomentumEMA",
        momentum=0.0002,
        update_buffers=True,
        priority=49,
    ),
]

load_from = (
    "/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/pretrained/"
    "rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth"
)

default_hooks = dict(
    logger=dict(type="LoggerHook", interval=10),
    checkpoint=dict(
        type="CheckpointHook",
        interval=5,
        max_keep_ckpts=3,
        save_best="coco/segm_mAP",
        rule="greater",
    ),
    visualization=dict(type="DetVisualizationHook", draw=False),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
    dist_cfg=dict(backend="nccl"),
)

work_dir = "/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/work_dirs/rtmdet_ins_m_balloon"
log_level = "INFO"
resume = False
