# 尺度分层与近景质量指标

协议可复用，定义见 `scale_bins.py`。本表是新增报表，**没有改写**实验 8 的 `metrics/summary.json`、`aligned/`，也没有改旧表 mAP / 全部 GT 的 Boundary IoU 主列。

## 协议

- 验证集：Matterport balloon-seg val，13 张 / 50 实例，原图像素。
- 预测：已有 `eval-protocol/preds/`，`predict(retina_masks=True, conf=0.001, iou=0.7)`；官方 proto 与 RoI 14/28 为 `imgsz=640`，本次官方 proto 1024 为 `imgsz=1024`。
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
| RoI joint 14/28 | all | 50 | 46 | 0.920 | 0.746 | 0.811 | 6.639 | 0.645 |
| RoI joint 14/28 | small | 2 | 0 | 0.000 | 0.000 | — | — | — |
| RoI joint 14/28 | medium | 18 | 16 | 0.889 | 0.698 | 0.786 | 6.808 | 0.696 |
| RoI joint 14/28 | large | 30 | 30 | 1.000 | 0.825 | 0.825 | 6.549 | 0.617 |
| 官方 proto 1024 | all | 50 | 49 | 0.980 | 0.800 | 0.816 | 6.074 | 0.656 |
| 官方 proto 1024 | small | 2 | 2 | 1.000 | 0.674 | 0.674 | 1.691 | 0.304 |
| 官方 proto 1024 | medium | 18 | 17 | 0.944 | 0.746 | 0.790 | 4.466 | 0.468 |
| 官方 proto 1024 | large | 30 | 30 | 1.000 | 0.841 | 0.841 | 7.278 | 0.785 |

## 固定近景裁剪（全部 GT 的 Boundary IoU）

| 裁剪 | n_GT | 官方 proto | RoI joint 14/28 | 官方 proto 1024 |
| --- | ---: | ---: | ---: | ---: |
| three-balloons | 3 | 0.841 | 0.847 | 0.867 |
| right-balloon | 1 | 0.843 | 0.819 | 0.863 |
| yellow-balloon | 1 | 0.879 | 0.813 | 0.910 |
| purple-balloon | 1 | 0.881 | 0.869 | 0.930 |
| puffles-cluster | 7 | 0.663 | 0.659 | 0.757 |

日期：2026-11-27（Asia/Shanghai）。
