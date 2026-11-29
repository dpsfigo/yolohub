# 尺度分层与近景质量指标

本表写在本次实验目录，**没有改写**实验 8 的 `metrics/summary.json`、`aligned/` 和官方 `scale-stratified.*`。

## 全 val，按尺度

| 方法 | 范围 | n_GT | 匹配 | 召回 | BIoU 全部 GT | BIoU 仅匹配 | HD95 仅匹配 (px) | ASSD 仅匹配 (px) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTMDet-Ins yolohub port | all | 50 | 49 | 0.980 | 0.884 | 0.902 | 0.701 | 0.111 |
| RTMDet-Ins yolohub port | small | 2 | 1 | 0.500 | 0.305 | 0.610 | 2.473 | 0.405 |
| RTMDet-Ins yolohub port | medium | 18 | 18 | 1.000 | 0.872 | 0.872 | 1.549 | 0.159 |
| RTMDet-Ins yolohub port | large | 30 | 30 | 1.000 | 0.931 | 0.931 | 0.133 | 0.072 |

## 固定近景裁剪（全部 GT 的 Boundary IoU）

| 裁剪 | n_GT | RTMDet-Ins yolohub port |
| --- | ---: | ---: |
| three-balloons | 3 | 0.912 |
| right-balloon | 1 | 0.901 |
| yellow-balloon | 1 | 0.915 |
| purple-balloon | 1 | 0.937 |
| puffles-cluster | 7 | 0.915 |

日期：按本次评测写入（Asia/Shanghai）。
