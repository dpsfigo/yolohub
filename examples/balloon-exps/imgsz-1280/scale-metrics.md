# 尺度分层与近景质量指标

协议可复用，定义见 `scale_bins.py`。本表是新增报表，**没有改写**实验 8 的 `metrics/summary.json`、`aligned/`，也没有改旧表 mAP / 全部 GT 的 Boundary IoU 主列。

## 协议

- 验证集：Matterport balloon-seg val，13 张 / 50 实例，原图像素。
- 预测：已有 `eval-protocol/preds/`，`predict(retina_masks=True, conf=0.001, iou=0.7)`；官方 proto 640 为 `imgsz=640`，1024 / 1280 为各自的训练分辨率。
- 匹配：贪心一对一 Mask IoU ≥ 0.5；未匹配 GT 的 Boundary IoU 记 0。
- Boundary IoU：Cheng et al. CVPR 2021 Eq. 1，内边缘带，`d = max(1, round(0.02 × 图像对角线))`（每张全图，不是每个实例）。
- 尺度分层：按 **GT mask 在原图上的面积** 分箱（COCO 口径）：
  - small：面积 < 1024（32²）
  - medium：1024 ≤ 面积 ≤ 9216（96²）
  - large：面积 > 9216（96²）
  - 与实验 8 已有 large 列兼容（val 上 large = 30 / 50）。
- HD95 / ASSD：仅在匹配成功的实例上、用同一条 Boundary 像素带，单位是像素；未匹配不编造距离。HD95 取两个单方向 95 分位 Hausdorff 的较大值；ASSD 是双向最近邻距离的平均。气球集没有尺寸测量真值，这两项只描述轮廓偏差，不是测量误差。
- 近景：沿用 `crops.json` 的五张固定裁剪，报裁剪内全部 GT 的 Boundary IoU。

## 全 val，按尺度

| 方法 | 范围 | n_GT | 匹配 | 召回 | BIoU 全部 GT | BIoU 仅匹配 | HD95 仅匹配 (px) | ASSD 仅匹配 (px) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方 proto | all | 50 | 47 | 0.940 | 0.716 | 0.762 | 11.554 | 1.156 |
| 官方 proto | small | 2 | 0 | 0.000 | 0.000 | — | — | — |
| 官方 proto | medium | 18 | 17 | 0.944 | 0.691 | 0.732 | 8.830 | 0.866 |
| 官方 proto | large | 30 | 30 | 1.000 | 0.779 | 0.779 | 13.097 | 1.321 |
| 官方 proto 1024 | all | 50 | 49 | 0.980 | 0.800 | 0.816 | 6.074 | 0.656 |
| 官方 proto 1024 | small | 2 | 2 | 1.000 | 0.674 | 0.674 | 1.691 | 0.304 |
| 官方 proto 1024 | medium | 18 | 17 | 0.944 | 0.746 | 0.790 | 4.466 | 0.468 |
| 官方 proto 1024 | large | 30 | 30 | 1.000 | 0.841 | 0.841 | 7.278 | 0.785 |
| 官方 proto 1280 | all | 50 | 50 | 1.000 | 0.834 | 0.834 | 7.374 | 0.902 |
| 官方 proto 1280 | small | 2 | 2 | 1.000 | 0.761 | 0.761 | 1.500 | 0.177 |
| 官方 proto 1280 | medium | 18 | 18 | 1.000 | 0.832 | 0.832 | 4.589 | 0.379 |
| 官方 proto 1280 | large | 30 | 30 | 1.000 | 0.841 | 0.841 | 9.437 | 1.264 |

## 固定近景裁剪（全部 GT 的 Boundary IoU）

| 裁剪 | n_GT | 官方 proto | 官方 proto 1024 | 官方 proto 1280 |
| --- | ---: | ---: | ---: | ---: |
| three-balloons | 3 | 0.841 | 0.867 | 0.872 |
| right-balloon | 1 | 0.843 | 0.863 | 0.851 |
| yellow-balloon | 1 | 0.879 | 0.910 | 0.915 |
| purple-balloon | 1 | 0.881 | 0.930 | 0.950 |
| puffles-cluster | 7 | 0.663 | 0.757 | 0.722 |

日期：2026-11-27（Asia/Shanghai）。
