# Official SOLOv2 ResNet-50 FPN (no DCN), fine-tuned on balloon-seg.
# Base: vendor/mmdetection/configs/solov2/solov2_r50_fpn_1x_coco.py
# (MMDetection 3.3.0, commit cfd5d3a985b0249de009b67d04f37263e11cdf3d)
#
# Fixed schedule, not searched on val:
#   - long-side / max-side 1024 (keep_ratio), comparable to the Mask R-CNN teacher
#   - 50 epochs (same length as the teacher; teacher best was epoch 31)
#   - batch_size=2, workers=0, persistent_workers=False (Mac)
#   - SGD lr=0.00125, momentum=0.9, weight_decay=0.0001, clip_grad max_norm=35
#     Official 1x uses lr=0.01 for batch 16; linear scale 0.01 * 2/16 = 0.00125
#   - warmup 100 iterations (LinearLR start_factor=0.001), then MultiStepLR
#     milestones [36, 44] / 50, analogous to official [8, 11] / 12
#   - no multi-scale training
#   - filter_cfg min_size=1 (do not drop small balloons; official COCO uses 32)
#   - test score_thr/filter_thr=0.001 so the custom 101-point AP sees the full
#     ranking, matching the teacher score_thresh=0.001; mask_thr=0.5, max_per_img=100
#   - load official COCO 1x R-50 FPN weights; classification head is 1 class
#     so those tensors are skipped

_base_ = [
    "/Users/figo/cv/yolo26-roi-balloon-exps/solov2/vendor/mmdetection/configs/solov2/solov2_r50_fpn_1x_coco.py"
]

data_root = "/Users/figo/cv/datasets/balloon-seg/"
ann_root = "/Users/figo/cv/yolo26-roi-balloon-exps/solov2/annotations/"
metainfo = dict(classes=("balloon",), palette=[(220, 20, 60)])

# Full SOLOv2 COCO weights already contain the backbone; do not re-init from torchvision.
model = dict(
    backbone=dict(init_cfg=None),
    mask_head=dict(num_classes=1),
    test_cfg=dict(
        nms_pre=500,
        score_thr=0.001,
        mask_thr=0.5,
        filter_thr=0.001,
        kernel="gaussian",
        sigma=2.0,
        max_per_img=100,
    ),
)

backend_args = None
train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(type="Resize", scale=(1024, 1024), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackDetInputs"),
]
test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="Resize", scale=(1024, 1024), keep_ratio=True),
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
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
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
    metric="segm",
    format_only=False,
    backend_args=backend_args,
)
test_evaluator = val_evaluator

train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=50, val_interval=1)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=100),
    dict(
        type="MultiStepLR",
        begin=0,
        end=50,
        by_epoch=True,
        milestones=[36, 44],
        gamma=0.1,
    ),
]

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=0.00125, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2),
)
auto_scale_lr = dict(enable=False, base_batch_size=16)

load_from = (
    "/Users/figo/cv/yolo26-roi-balloon-exps/solov2/pretrained/"
    "solov2_r50_fpn_1x_coco_20220512_125858-a357fa23.pth"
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

work_dir = "/Users/figo/cv/yolo26-roi-balloon-exps/solov2/work_dirs/solov2_r50_fpn_balloon"
log_level = "INFO"
resume = False
