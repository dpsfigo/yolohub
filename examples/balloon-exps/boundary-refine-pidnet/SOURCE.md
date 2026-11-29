# Experiment 28 sources (CV-29)

## Code
- Official PIDNet (XuJiacong/PIDNet), MIT license, vendored at `vendor/PIDNet`
- Commit: `4c158cf` (2025-12-18, README download-link caution)
- Architecture used as-is: `PIDNet(m=2, n=3, planes=32, ppm_planes=96, head_planes=128, augment=True)`
- Do not confuse with a from-scratch reimplementation

## Pretrained weights
- Official ImageNet Google Drive file `1hIBp_8maRr60-B3PF0NVtaA6TYBvO4y-` (PIDNet_S_ImageNet.pth.tar) is dead (README: missing Drive account)
- Used: OpenMMLab conversion of the official ImageNet PIDNet-S checkpoint
  - URL: https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/pidnet/pidnet-s_imagenet1k_20230306-715e6273.pth
  - File: `pretrained/pidnet-s_imagenet1k_20230306-715e6273.pth`
  - mmsegmentation configs state these were "converted from the official repo"
  - Keys are remapped from mmseg ConvModule names back onto official `pidnet.py` names
  - Loaded tensors fill stem + I/P branches only (same as official `get_seg_model(imgnet_pretrained=True)`); D-branch / SPP / DFM / heads remain random
- A Zenodo record titled "ooo" hosting a file named PIDNet_S_ImageNet.pth.tar was not used

## Input
- Official PIDNet takes 3-channel RGB with ImageNet mean/std
- This experiment uses 3-channel original-image crops (no 4th coarse-mask channel) so the pretrained 3x3 stem can load
