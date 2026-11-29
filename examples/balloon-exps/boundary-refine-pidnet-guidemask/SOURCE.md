# Experiment 29 sources (CV-30)

## Unchanged from experiment 28
- Official PIDNet (XuJiacong/PIDNet), commit `4c158cf`, vendored at experiment 28 `boundary-refine-pidnet/vendor/PIDNet` (this directory may symlink to it)
- PIDNet-S: `PIDNet(m=2, n=3, planes=32, ppm_planes=96, head_planes=128, augment=True)`
- ImageNet weights: OpenMMLab conversion `pidnet-s_imagenet1k_20230306-715e6273.pth`, same key remap as experiment 28
- Boxes, 12.5% expand, 256 crops, and the 255 training npz from experiment 27

## What changed
- Added a current-instance YOLO coarse-mask guide.
- Official 3x3 stem stays 3-channel. The 1-channel 0/1 coarse mask (same value range as experiments 24/27) is encoded by `Conv2d(1,32,3,stride=2,padding=1)+BatchNorm2d`, then added to the official stem feature after the first Conv-BN-ReLU.
- BN gamma/beta start at 0, so the adapter is a zero residual at initialization and does not interrupt ImageNet pretraining.
