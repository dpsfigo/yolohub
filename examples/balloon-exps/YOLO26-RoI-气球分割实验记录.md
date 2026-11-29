# YOLO26 RoI 气球分割实验记录

这是一份按时间追加的实验日志，记录在 Matterport balloon 分割集上，围绕 YOLO26n-seg RoI 头做过的对照与改动。已经写完的章节不再改写；以后的新实验直接粘在文末，沿用同一套小标题。

- 文档整理日期：2026-11-25（Asia/Shanghai）
- 使用者：figo Yuan / 袁飞
- 训练机：家中 Mac `bogon`（Apple M5，MPS）
- 阅读建议：用 MarkText 打开。若出现公式，使用 `$...$` / `$$...$$`，不要用 `\(...\)`。

## 当前状态

推理侧平滑贴回（inference-only smooth paste）这条线已经放下。2026-11-24 00:11（Asia/Shanghai），你看过对齐后的特写后表示「看结果没啥明显提升」（t87u）。指标几乎没动，特写里 14/28、28/56 和 14/28+smooth 仍能看到台阶状棱面。本文不提议下一步实验；若再开新 run，把记录追加在文末即可。

## 仓库与代码位置（只作事实记录，本文不改任何代码或仓库）

- Fork：https://github.com/dpsfigo/yolohub.git
- PR #2 仍开放，不要合并：https://github.com/dpsfigo/yolohub/pull/2
  - 分支 `cursor/fix-yolo26-roi-mask-val-0f4f`
  - head `68d97f407ca938d127014060d0a3c2fb7f9bb614`
- 家中 Mac 上的主工作副本 `/Users/figo/cv/yolohub` 当时在分支 `cursor/yolo26-roi-pointrend`，工作区是脏的。整理本文时没有改它。

## 共用协议（后面各节默认如此，除非该次实验另行写明）

- 数据：Matterport balloon，已转成 Ultralytics YOLO 分割格式。训练时使用 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。箱内一份副本（`/workspace/yolo-small-seg-datasets/balloon-seg/`）统计为 train 61 张 / 255 个实例，val 13 张 / 50 个实例。历次 `final_eval` 日志也写的是 `Images 13`、`Instances 50`。
- **验证集很小（13 张 / 50 个实例），不要把零点几的差距读得过重。**
- 初始化权重：`/Users/figo/cv/ultralytics/yolo26n.pt`（各次脚本与日志如此；若某次从别的 checkpoint 接着训，会在该节写明）。
- 默认训练设定（官方 proto，以及后来的一次性联合训练、28/56、PointRend）：100 epoch，`freeze=None`，`optimizer=auto`（日志里落到 AdamW，`lr=0.002`，momentum=0.9），`batch=8`，`imgsz=640`，`device=mps`，`workers=0`，并开启 `PYTORCH_ENABLE_MPS_FALLBACK=1`（RoIAlign 反向在 M5 的 MPS 上不受支持，需 CPU 回退）。
- 环境（多次训练 / `final_eval` 日志一致）：Ultralytics 8.4.211，Python 3.14.4，torch 2.12.0，MPS（Apple M5）。
- 输出根目录：`/Users/figo/cv/yolohub/runs/segment/<run-name>/`。
- 指标口径：同一验证集。优先报 `best.pt` 的 `trainer.final_eval()`（或等价的 `model.val()` 末行）。`results.csv` 里的最佳 epoch 是训练过程中按 epoch 结束验证选出的，有时会和 `final_eval` 在第四位小数上略有差别，两者都给出并标明来源，不混用。
- 默认 RoI 头（`yolo26n-seg-roi.yaml`）：`[nc, 14, 128]`，即 `roi_size=14`、`mask_size=28`，class-agnostic mask，一对一框上用 BCE，推理时用 `paste_roi_masks` 贴回。28/56 与 PointRend 是单独配置 / 单独类，不改默认 yaml。

前两次 RoI 实验（stage-1 / stage-2）**不是**上面这套 100 epoch、从不冻结的一次训练：它们是 50+50、先冻检测头再联合微调，第二阶段从 stage-1 的 `last.pt` 接着训。不要和后面的 joint 14/28 当成同一次 run。

## 边缘发锯齿的判断（后续几次改动都针对这一点）

锯齿主要来自粗网格 logits 加硬阈值。默认 RoI 头先在每个框里做 $14\times 14$ 的 RoIAlign，再上采样成 $28\times 28$ 的 logits；贴回时按框的大小做双线性放大，然后在 0 处切成 0/1。大气球在 $640$ 的图上常常有一两百像素，等于把 28 个格子拉到很大一块区域，圆边就会变成一圈台阶。验证拼图再缩小一次，看起来会更明显。这和 Mask R-CNN 是同一类限制。官方 proto 则是在整图大约 $160\times 160$ 的图上重建（`mask_ratio=4`，$640/4=160$），大物体边缘通常会细一些。

后面把粗网格提到 28/56、再加轻量 PointRend，以及只改推理贴回的平滑，都没有把特写里的棱面真正做顺。

## 总表（主列一律用 `best.pt` final_eval，除非该行另有说明）

验证集均为 balloon val（13 张 / 50 实例）。表中三位小数与当时 `final_eval` 打印行一致；更长小数见各节 `results.csv`。

| 实验 | 日期（Asia/Shanghai） | 与前次的关键差别 | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | Boundary IoU（全部 GT） | 匹配数 | 用时 | 指标来源 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| RoI stage-1 | 2026-11-13 约 00:31 | 冻结检测头，只训 mask 头，50 epoch | 0.110 | 0.101 | 0.110 | 0.079 | — | — | 0.256 h（约 15 min） | PR #2 修复后对 `last.pt` 的补验证（训练结束时 `final_eval` 曾崩溃） |
| RoI stage-2 | 2026-11-13 01:55 | 从 stage-1 `last.pt` 解冻联合微调，再 50 epoch | 0.836 | 0.713 | 0.829 | 0.612 | — | — | 0.999 h（约 1 h） | `best.pt` final_eval |
| 官方 YOLO26-seg proto | 2026-11-13 12:09 | 官方 `Segment26` proto 头，100 epoch，不冻结 | 0.879 | 0.722 | 0.848 | 0.585 | 0.716 | 47/50 | 1.260 h | `best.pt` final_eval；BIoU 见实验 8 |
| RoI joint 14/28 | 2026-11-13 20:29 | 默认 14/28 RoI，一次 100 epoch，不冻结 | 0.830 | 0.721 | 0.834 | 0.632 | 0.746 | 46/50 | 0.309 h（约 18.5 min） | `best.pt` final_eval；BIoU 见实验 8 |
| RoI 28/56 | 2026-11-14 | 只把 RoI/mask 提到 28/56，其余同 joint | 0.817 | 0.694 | 0.834 | 0.561 | 0.705 | 46/50 | 0.391 h | `best.pt` final_eval；BIoU 见实验 8 |
| 轻量 PointRend（28/56） | 2026-11-15 23:00 | `Segment26RoIPR`，粗网格仍 28/56 | 0.755 | 0.628 | 0.773 | 0.519 | 0.658 | 44/50 | 0.707 h | `best.pt` final_eval（见该节来源说明）；BIoU 见实验 8 |
| 推理侧 smooth paste | 验证结束 2026-11-20 23:08 | 不重新训练，只用 joint 14/28 的 `best.pt`，贴回前对上采样 logits 做自适应高斯模糊 | 0.830 | 0.711 | 0.834 | 0.631 | 0.746 | 46/50 | 仅 val | `model.val()` 日志末行 `FINAL`（见该节来源说明）；BIoU 见实验 8 |
| RoI P2 14/28 | 2026-11-27 01:38 | 只把 P2（步长 4）加入 RoIAlign 特征来源，mask 头仍 14/28 | 0.830 | 0.693 | 0.810 | 0.594 | 0.719 | 45/50 | 0.399 h（约 24 min） | `best.pt` final_eval；BIoU 见实验 9 |
| RoI 加重头 14/28 | 2026-11-27 02:07 | 只把 mask 头从 2 个 3×3 conv 加到 4 个（更接近 Mask R-CNN），仍 14/28，仍 P3/P4/P5，不加 P2 | 0.846 | 0.701 | 0.865 | 0.690 | 0.768 | 46/50 | 0.289 h（约 17 min） | `best.pt` final_eval；BIoU 见实验 10 |
| RoI Dice+BCE 14/28 | 2026-11-27 02:36 | 只把 RoI mask 损失从 BCE 换成 Dice+BCE（权重 1.0+1.0），仍 14/28，仍 P3/P4/P5，不加 P2，不加重头 | 0.886 | 0.725 | 0.860 | 0.622 | 0.741 | 47/50 | 0.287 h（约 17 min） | `best.pt` final_eval；BIoU 见实验 11 |
| RoI better-box 14/28 | 2026-11-27 03:03 | 只用官方 proto balloon `best.pt` 里对得上的 backbone / detect 初始化默认 14/28 RoI，再按共用协议训 100 epoch；不加 P2、不加重头、仍用默认 BCE | 0.817 | 0.692 | 0.776 | 0.581 | 0.675 | 44/50 | 0.187 h（约 11 min） | `best.pt` final_eval；BIoU 见实验 12 |
| 官方 proto 320（4× P3） | 2026-11-27 03:40 | 只把官方 `Segment26` proto 从默认 2× P3（约 160×160）提高到 4× P3（约 320×320），`mask_ratio=2` 与标签对齐；不加 RoI、P2、加重头、Dice+BCE | 0.871 | 0.736 | 0.835 | 0.550 | 0.697 | 46/50 | 0.332 h（约 20 min） | 修正评测路径后对 `best.pt` 的 `model.val()`；BIoU 见实验 13 |
| 官方 proto + 数据增强 | 2026-11-27 15:20 | 只改训练增强：官方 proto 打开 Copy-Paste（`copy_paste=0.5`，`copy_paste_mode=mixup`），`scale` 从 0.5（即 [0.5, 1.5]）改为 (0.8, 2.0) 以偏向近景/大目标；不改架构，不改 val | 0.762 | 0.635 | 0.772 | 0.525 | 0.649 | 43/50 | 0.227 h（约 14 min） | `best.pt` final_eval；BIoU 见实验 14 |
| RoI MaskIoU 14/28 | 2026-11-27 16:35 | 只在默认 RoI 14/28（P3/P4/P5）上加 Mask Scoring R-CNN 式 MaskIoU 质量分支；推理用 $\mathrm{score}\times\widehat{\mathrm{IoU}}$ 重排，不改网格、不加 P2、不叠数据增强 | 0.745 | 0.642 | 0.742 | 0.556 | 0.638 | 40/50 | 0.221 h（约 13 min） | `best.pt` final_eval；BIoU 见实验 15 |
| RoI Cascade 14/28 | 2026-11-27 17:40 | 只在默认 RoI 14/28（P3/P4/P5）上加二阶段框精修：先按一阶段分类分数取 top-k，再精修框，再用精修框裁 RoI、出 mask 并贴回；不叠 MaskIoU、数据增强、P2、加重头 | 0.845 | 0.705 | 0.827 | 0.609 | 0.742 | 46/50 | 0.330 h（约 20 min） | `best.pt` final_eval；BIoU 见实验 16 |
| 官方 proto imgsz=1024 | 2026-11-27 18:55 | 只把官方默认 2× proto 的训练和推理 imgsz 从 640 提到 1024（proto 约 256），不改头结构、不改 `mask_ratio` | 0.925 | 0.776 | 0.925 | 0.724 | 0.800 | 49/50 | 0.403 h（约 24 min） | `best.pt` final_eval；BIoU 见实验 17 |
| 官方 proto imgsz=1280 | 2026-11-27 19:39 | 只把官方默认 2× proto 的训练和推理 imgsz 从 640 / 1024 提到 1280（proto 约 320），不改头结构、不改 `mask_ratio` | 0.901 | 0.790 | 0.893 | 0.700 | 0.834 | 50/50 | 0.569 h（约 34 min） | `best.pt` final_eval；BIoU 见实验 18 |
| 反向混合 A（proto 640 + RoI 14/28） | 2026-11-27 19:57 | 只改推理路由：孤立大物体走官方 proto 640，小物体或挤在一起的实例走 RoI 14/28；不新训、不改头 | 0.888 | 0.722 | 0.872 | 0.609 | 0.745 | 47/50 | 仅推理 | 自写 COCO AP（与同脚本重评的 640 / 1024 / 14/28 对照，见实验 19）；BIoU 仍是实验 8 口径 |
| 反向混合 B（proto 1024 + RoI 14/28） | 2026-11-27 19:57 | 只改推理路由：孤立大物体走官方 proto 1024（实验 17），小物体或挤在一起的实例走 RoI 14/28；不新训、不改头 | 0.863 | 0.691 | 0.863 | 0.621 | 0.791 | 49/50 | 仅推理 | 自写 COCO AP（与同脚本重评的 640 / 1024 / 14/28 对照，见实验 19）；BIoU 仍是实验 8 口径 |
| 官方 proto 1024 + 等值线 | 2026-11-27 21:57 | 只改推理解码：对实验 17 的同一份 1024 proto `best.pt`，用 marching squares 在原生 proto logits（0 水平）抽轮廓再栅格化，替代双线性放大后硬阈值；不新训 | 0.890 | 0.753 | 0.698 | 0.530 | 0.670 | 43/50 | 仅推理 | 自写 COCO AP（与同脚本重评的默认解码对照，见实验 20）；BIoU 仍是实验 8 口径 |
| RoI 14/28 + 等值线 | 2026-11-27 21:57 | 同一套等值线解码用在 RoI joint 14/28 已有权重上（原生 28×28 logits）；不新训 | 0.804 | 0.685 | 0.789 | 0.586 | 0.721 | 46/50 | 仅推理 | 自写 COCO AP（见实验 20）；BIoU 仍是实验 8 口径 |
| 官方 proto 1024 + 等值线 + Savitzky-Golay | 2026-11-27 21:57 | 只在实验 20 已抽出的等值线上做周期 Savitzky-Golay 拟合后再栅格化，不改训练、不和新的解码叠别的方案 | 0.890 | 0.753 | 0.698 | 0.528 | 0.667 | 43/50 | 仅推理 | 自写 COCO AP（见实验 21）；BIoU 仍是实验 8 口径 |
| RoI 14/28 + 等值线 + Savitzky-Golay | 2026-11-27 21:57 | 同一套 Savitzky-Golay 用在 RoI 14/28 的等值线上 | 0.804 | 0.685 | 0.789 | 0.584 | 0.722 | 46/50 | 仅推理 | 自写 COCO AP（见实验 21）；BIoU 仍是实验 8 口径 |
| 官方 proto 1024 + 边界损失 | 2026-11-27 23:12 | 只在实验 17 的官方默认 2× proto、imgsz=1024 上把 mask 损失改成官方 BCE 加 Kervadec 边界损失（权重 1.0），不改头、不改 imgsz、不加 RoI | 0.879 | 0.765 | 0.875 | 0.664 | 0.781 | 49/50 | 0.816 h（约 49 min） | `best.pt` final_eval；BIoU 见实验 22 |
| 官方 proto 1024 + Mask R-CNN 蒸馏 | 2026-11-28 07:27 | 只在实验 17 的官方默认 2× proto、imgsz=1024 上加教师 mask 蒸馏（torchvision Mask R-CNN ResNet50-FPN-V2 的 mask，对学生做 BCE），不改头、不改 imgsz、不加边界损失或 U-Net | 0.891 | 0.713 | 0.875 | 0.650 | 0.791 | 48/50 | 4.621 h（约 4 h 37 min） | `best.pt` final_eval；BIoU 见实验 23 |
| 官方 proto 1024 + 边界 ROI U-Net | 2026-11-28 08:01 | 冻结实验 17 的官方 1024 proto `best.pt`，裁粗 mask 边界附近 ROI，用小型 U-Net 细化后贴回；不新训 YOLO，不叠蒸馏、边界损失或 4× proto | 0.890 | 0.753 | 0.897 | 0.748 | 0.836 | 49/50 | U-Net 0.054 h（约 3.2 min） | 自写 COCO AP（与同脚本重评的实验 17 默认解码对照，见实验 24）；BIoU 仍是实验 8 口径 |
| 官方 proto 320（4× 评测修复后重训） | 2026-11-28 08:28 | 只把官方 `Segment26` proto 从默认 2× P3 提到 4× P3（约 320×320），imgsz 保持 640，`mask_ratio=2` 与标签对齐；在修好评测路径的 worktree 上从 `yolo26n.pt` 重训，不和提高 imgsz 叠在一起 | 0.837 | 0.715 | 0.847 | 0.598 | 0.734 | 46/50 | 0.339 h（约 20 min） | `best.pt` final_eval；BIoU 见实验 25 |
| Mask R-CNN 教师单独 | 2026-11-28 11:49 | 只做推理对照：把实验 23 已有的 torchvision Mask R-CNN ResNet50-FPN-V2 教师（第 31 轮）按与 YOLO 相同的原图协议重评，不新训 | 0.956 | 0.844 | 0.956 | 0.859 | 0.909 | 50/50 | 仅推理 | 自写 COCO AP（与同脚本重评的实验 17 默认解码、实验 24 细化对照，见实验 26a）；BIoU 仍是实验 8 口径。不要和历史 `final_eval` 混读 |
| 官方 proto 1024 框 + 教师 mask 头 | 2026-11-28 11:49 | 只做推理对照：用实验 17 已有的官方 1024 proto 框，把框原样当作 RoI 送进教师 mask 头，不跑教师检测头、不改 YOLO 框 | 0.890 | 0.753 | 0.890 | 0.813 | 0.892 | 49/50 | 仅推理 | 自写 COCO AP（见实验 26b）；框 AP 与同脚本重评的实验 17 完全相同；BIoU 仍是实验 8 口径。不要和历史 `final_eval` 混读 |
| 官方 proto 1024 框外扩 + U-Net 256 | 2026-11-28 13:02 | 冻结实验 17 的官方 1024 proto 框，从原图按框每边外扩 12.5% 裁到 256×256，用与实验 24 相同的 SmallUNet 细化后贴回；不新训 YOLO，不改框 | 0.890 | 0.753 | 0.893 | 0.761 | 0.850 | 49/50 | U-Net 0.205 h（约 12.3 min） | 自写 COCO AP（与同脚本重评的实验 17 / 24 / 26 对照，见实验 27）；BIoU 仍是实验 8 口径。不要和历史 `final_eval` 混读 |
| 官方 proto 1024 框外扩 + PIDNet-S 256 | 2026-11-28 14:11 | 冻结实验 17 的官方 1024 proto 框，复用实验 27 的原图外扩 12.5% 256×256 裁块，只把第二段换成官方 PIDNet-S（3 通道 ImageNet 预训练）；不新训 YOLO，不改框 | 0.890 | 0.753 | 0.885 | 0.790 | 0.878 | 49/50 | PIDNet-S 0.068 h（约 4.1 min） | 自写 COCO AP（与同脚本重评的实验 17 / 24 / 26 / 27 对照，见实验 28）；BIoU 仍是实验 8 口径。不要和历史 `final_eval` 混读 |
| 官方 proto 1024 框外扩 + PIDNet-S 引导 mask | 2026-11-28 15:06 | 冻结实验 17 的官方 1024 proto 框，复用实验 27/28 的原图外扩 12.5% 256×256 裁块和官方 PIDNet-S，只增加当前实例 YOLO 粗 mask 作为零初始化残差引导；不新训 YOLO，不改框，不改 stem 通道数 | 0.890 | 0.753 | 0.893 | 0.787 | 0.876 | 49/50 | PIDNet-S 0.070 h（约 4.2 min） | 自写 COCO AP（与同脚本重评的实验 17 / 24 / 26 / 27 / 28 对照，见实验 29）；BIoU 仍是实验 8 口径。不要和历史 `final_eval` 混读 |

相对 joint 14/28 的 Mask 变化（按上表三位小数，验证集很小，仅作对照）：

2026-11-27 起，总表右侧增加 Boundary IoU 列（实验 8 的协议：原图像素、`d = round(0.02 × 图像对角线)`、未匹配实例记 0）。这是追加列，**不替代** Mask mAP，也**没有改**上表已有的 Box/Mask mAP 数字。stage-1 / stage-2 未补测，记作 —。

- 官方 proto：Mask mAP50 高 0.014，Mask mAP50-95 低 0.047；Box mAP50 高 0.049，Box mAP50-95 基本持平。
- RoI 28/56：Mask mAP50 持平，Mask mAP50-95 低 0.071。
- PointRend：Mask mAP50 低 0.061，Mask mAP50-95 低 0.113；也低于 28/56。
- smooth paste：Mask 基本持平（mAP50-95 约低 0.0015，13 张图上属于噪声量级）；Box mAP50 仍是 0.830，Box mAP50-95 从 0.721 到 0.711（低 0.010）。
- RoI P2 14/28：Mask mAP50 低 0.024，Mask mAP50-95 低 0.038；Box mAP50 仍是 0.830，Box mAP50-95 低 0.028。Boundary IoU（全部 GT）0.719，低于 joint 14/28 的 0.746，与官方 proto 的 0.716 接近。
- RoI 加重头 14/28：Mask mAP50 高 0.031，Mask mAP50-95 高 0.058；Box mAP50 高 0.016，Box mAP50-95 低 0.020。Boundary IoU（全部 GT）0.768，高于 joint 14/28 的 0.746 和官方 proto 的 0.716。验证集很小，近景里 28 格棱面仍在，不要只看总表数字。
- RoI Dice+BCE 14/28：Mask mAP50 高 0.026，Mask mAP50-95 低 0.010；Box mAP50 高 0.056，Box mAP50-95 高 0.004。Boundary IoU（全部 GT）0.741，略低于 joint 14/28 的 0.746，高于官方 proto 的 0.716。验证集很小，近景里 28 格棱面仍在，puffles 簇还有漏检和粘连，不要只看总表数字。
- RoI better-box 14/28：Mask mAP50 低 0.058，Mask mAP50-95 低 0.051；Box mAP50 低 0.013，Box mAP50-95 低 0.029。Boundary IoU（全部 GT）0.675，低于 joint 14/28 的 0.746 和官方 proto 的 0.716。验证集很小。第 1 个 epoch 的 Box mAP50 已有 0.823，说明 proto 检测分支确实迁过去了，但 `best.pt` 上的框并没有超过 14/28；近景里 28 格棱面还在，不要只看总表数字。
- 官方 proto 320（4× P3）：Mask mAP50 高 0.001，Mask mAP50-95 低 0.082；Box mAP50 高 0.041，Box mAP50-95 高 0.015。Boundary IoU（全部 GT）0.697，低于 joint 14/28 的 0.746，也略低于官方 proto（ratio=4）的 0.716。验证集很小。近景大气球的边缘和官方 proto 一样圆，没有 14/28 的台阶状棱面；挤在一起的 puffles 略差。这些 Mask 数字来自修正评测路径之后对 `best.pt` 的 `model.val()`，不是训练过程里那次无效的 `final_eval`。
- 官方 proto + 数据增强：相对 joint 14/28，Mask mAP50 低 0.062，Mask mAP50-95 低 0.107；Box mAP50 低 0.068，Box mAP50-95 低 0.086。Boundary IoU（全部 GT）0.649，低于 joint 14/28 的 0.746 和官方 proto 的 0.716。验证集很小。近景大气球的边缘仍和官方 proto 一样圆，没有 14/28 的台阶状棱面，但贴合略松，全 val 匹配也更少（43/50）。不要只看总表数字。
- RoI MaskIoU 14/28：相对 joint 14/28，Mask mAP50 低 0.092，Mask mAP50-95 低 0.076；Box mAP50 低 0.085，Box mAP50-95 低 0.079。Boundary IoU（全部 GT）0.638，低于 joint 14/28 的 0.746 和官方 proto 的 0.716；匹配 40/50，少 6 个。验证集很小。近景里 28 格棱面还在，和待办里「对近看锯齿帮助可能有限」一致，不要只看总表数字。
- RoI Cascade 14/28：相对 joint 14/28，Mask mAP50 低 0.007，Mask mAP50-95 低 0.023；Box mAP50 高 0.015，Box mAP50-95 低 0.016。Boundary IoU（全部 GT）0.742，与 joint 14/28 的 0.746 接近，高于官方 proto 的 0.716；匹配同为 46/50。验证集很小。近景里 28 格棱面还在，不要只看总表数字。

---

## 实验 1. RoI stage-1（`balloon-roi-stage1`）

- **日期（Asia/Shanghai）**：2026-11-13，约 00:31 前后结束（目录与 `balloon-roi-train.log` 时间戳；`results.csv` 末行累计 922.334 秒）。
- **相对上一基线改了什么**：这是 RoI 头在 balloon 上的第一轮训练。计划是先冻结其他层、只训 mask 头 50 epoch，再联合微调 50 epoch。本轮只完成了第一阶段。
- **训练设定**（与后文 100 epoch 不冻结协议不同）：
  - 模型：`yolo26n-seg-roi.yaml`（默认 14/28），从 `yolo26n.pt` 初始化（日志：`Transferred 708/746`，随后 `Transferred 734/746`）。
  - 日志原文：「Stage 1: freeze 28 layers, train mask head only」。`args` 里 `freeze=[0..22, '23.cv2', '23.cv3', '23.dfl', '23.one2one_cv2', '23.one2one_cv3']`，即骨干、颈和检测头冻结，只训 mask 头。
  - 50 epoch，`optimizer=auto` → AdamW（`lr=0.002`，momentum=0.9），batch 8，imgsz 640，device mps，workers 0。
  - 日志：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-train.log`
- **指标**（balloon val，13 / 50）：
  - 检测头一直冻结，框指标全程几乎不变。箱内 `results.csv` 共 50 行：Box mAP50 / mAP50-95 一直是 0.10963 / 0.10083。Mask 最好在第 45 轮：mAP50 0.10991、mAP50-95 0.07908（第 50 轮 Mask 为 0.10963 / 0.07851）。训练 `seg_loss` 从约 4.90 降到约 2.75。
  - 训练结束时 `trainer.final_eval()` 崩溃：`process_mask` 仍按官方 proto 去做 `300x0 @ 300x784`（$28\times 28$ RoI logits 被当成 proto）。所以当时没有 `best.pt` 的 final_eval 数字，也还没有验证预测图。
  - PR #2 修好验证 / 推理路径后，用第一阶段 `last.pt` 重新验证不再崩溃。当时汇报为 Box 0.110 / 0.101、Mask 0.110 / 0.079，与 `results.csv` 三位小数一致。验证图上主要瓶颈是检测框：很多气球漏检，海滩那张几乎全漏；框到的地方，mask 大致能贴上。
- **可视化观察**：漏检明显，mask 质量被框卡住，不宜单独用来评价边缘。
- **结论**：只训 mask、冻结检测头，在这套已经预训练过的检测头上框过弱，mask 指标上不去。需要解冻一起微调。崩溃本身是 val/predict 走错官方 proto 路径，不是训练循环里的 epoch-end 验证（那条路径当时已经能出 Box/Mask 数字）。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-stage1/weights/best.pt`、`last.pt`
  - 箱内副本：`/workspace/balloon-roi-stage1/`（含 `results.csv`、`results_curves.png`、`val_batch0_pred.jpg`、`val_batch0_labels.jpg`）
  - 相关修复：https://github.com/dpsfigo/yolohub/pull/2 （2026-11-12 合入该分支；本文整理时仍未合并进 `main`）

## 实验 2. RoI stage-2（`balloon-roi-stage2`）

- **日期（Asia/Shanghai）**：2026-11-13 01:55 结束。
- **相对上一基线改了什么**：PR #2 修复后，从 stage-1 的 `last.pt` 开始解冻联合微调，再跑 50 epoch。不是从 `yolo26n.pt` 重新做 100 epoch。
- **训练设定**：50 epoch，其余 batch / imgsz / device / workers / optimizer=auto 与 stage-1 相同。日志：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-stage2-train.log`。日志写明 `50 epochs completed in 0.999 hours`（`results.csv` 第 50 行累计 3597.33 秒）。
- **指标**（balloon val，13 / 50）：
  - `best.pt` final_eval 打印行：`all 13 50  0.899  0.711  0.836  0.713  0.899  0.711  0.829  0.612`，即 Box 0.836 / 0.713，Mask 0.829 / 0.612。当时向你汇报的也是这组 `final_eval` 数字。
  - `results.csv` 按常见 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）选出的最佳是 **epoch 38**：Box 0.83615 / 0.71331，Mask 0.82963 / 0.61379（累计 1604.79 秒）。四舍五入成三位是 0.836 / 0.713 与 0.830 / 0.614。这与 `final_eval` 的 Mask 0.829 / 0.612 有一点点差别，应分开引用，不要混成同一组数。
  - 相对 stage-1（0.110 / 0.101 与 0.110 / 0.079）提升很大。训练损失从 epoch 1 的 box / seg / cls 约 0.749 / 2.948 / 4.959，降到 epoch 50 的约 0.510 / 1.698 / 0.639。
- **可视化观察**：大部分气球已经能框到，mask 也基本贴在气球上；仍会漏一些比较小、比较远的，比如第一张图右侧，以及晚会、摩托车那几张。后来对照官方 proto 时补充：大气球边缘仍偏锯齿，不如 proto 圆滑。
- **结论**：解冻检测头后，框和 mask 都到了可用水平。边缘问题还在，应另做对照，而不是和训练配方混在一次实验里。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-stage2/weights/best.pt`、`last.pt`（文件时间 2026-11-13 01:55）
  - 箱内副本：`/workspace/balloon-roi-stage2/`（`val_batch0_pred.jpg`、`val_batch0_labels.jpg`）

## 实验 3. 官方 YOLO26-seg proto（`balloon-proto-seg`）

- **日期（Asia/Shanghai）**：2026-11-13 12:09 结束。
- **相对上一基线改了什么**：不用 RoI 头，改用官方 `Segment26` / `yolo26-seg.yaml` proto 头，做同一数据、同一初始化、100 epoch 的对照。预算按「与 RoI 50+50 对齐」来设。官方 proto 在整图约 $160\times 160$ 上重建（`mask_ratio=4`）。
- **训练设定**（与共用协议一致，且有日志原文）：`Official YOLO26n-seg proto: 100 epochs from yolo26n.pt`。`model=yolo26n-seg.yaml`，`epochs=100`，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`），batch 8，imgsz 640，device mps，workers 0，`mask_ratio=4`，`name=balloon-proto-seg`。官方头还带 `sem_loss`（RoI 训练日志里没有这一项）。初始化日志：`Transferred 708/844`，随后 `Transferred 830/844`。用时 1.260 小时（来自当时写给你的结论文案；约 1 小时 16 分，与 12:09 的结果文件时间一致）。脚本：`/Users/figo/cv/yolohub/train_balloon_proto.py`。
- **指标**（balloon val，13 / 50）：
  - `best.pt` final_eval 日志行（本次重新核对）：`all 13 50  0.778  0.842  0.879  0.722  0.776  0.83  0.848  0.585`，即 Box 0.879 / 0.722，Mask 0.848 / 0.585。
  - 当时结论文案还引用了 `results.csv` 最佳第 63 轮：Box 0.87919 / 0.72171，Mask 0.84860 / 0.58507。本次整理时箱内没有 `results.csv` 副本，家中 Mac 也离线，未能再次打开原表；这组五位小数以当时汇报为准。
- **可视化观察**：相对 RoI stage-2，官方大气球的边缘明显更圆滑。两边都还会漏一些又小又远的气球，比如第一张图右侧。
- **结论**：在同一小验证集上，框和 Mask mAP50 是官方 proto 更高；更严的 Mask mAP50-95 当时是 RoI stage-2 更好（0.614 对 0.585，若用 stage-2 的 `final_eval` 则是 0.612 对 0.585）。差距不宜看太重。边缘观感上 proto 更占优，和 $160\times 160$ 重建 vs $28\times 28$ RoI 网格的判断一致。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt`
  - 跑目录：`/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/`
  - 箱内副本：`/workspace/balloon-proto-seg/`（`results.png`、`val_batch0_pred.jpg`；无 `results.csv`）

## 实验 4. RoI 一次性联合训练 14/28（`balloon-roi-joint`）

- **日期（Asia/Shanghai）**：2026-11-13 20:29 结束。
- **相对上一基线改了什么**：不再走 50+50 两阶段，改为和官方 proto 一样：从 `yolo26n.pt` 初始化，100 epoch、不冻结，一次训完。默认 yaml 仍是 14/28，不混进分辨率改动或 PointRend。目的是单独看「一次训练」和两阶段的差别。
- **训练设定**：共用协议。脚本 `/workspace/train_balloon_roi_joint.py`（以及当时家中的同名脚本）指定 `YOLO("yolo26n-seg-roi.yaml")`，`name="balloon-roi-joint"`，`exist_ok=True`。日志：100 epoch 用时 0.309 小时（`results.csv` 第 100 行累计 1111.25 秒，约 18.5 分钟）。
- **指标**（balloon val，13 / 50）：
  - `best.pt` final_eval 日志行（本次重新核对）：`all 13 50  0.923  0.719  0.83  0.721  0.923  0.719  0.834  0.632`，即 Box 0.830 / 0.721，Mask 0.834 / 0.632。
  - `results.csv` 最佳 epoch **92**（本次从当时拷出的全表重新算过 fitness，与汇报一致）：Box 0.83066 / 0.7217，Mask 0.83432 / 0.63239（累计 1055.87 秒）。与 `final_eval` 三位小数一致。
  - 相对官方 proto：Box mAP50 低 0.049，Mask mAP50 低 0.014，Box mAP50-95 基本持平，Mask mAP50-95 高 0.047。
  - 相对 stage-2 `final_eval`：Box mAP50 略低（0.830 vs 0.836），Box mAP50-95 略高（0.721 vs 0.713），Mask mAP50 略高（0.834 vs 0.829），Mask mAP50-95 高 0.020（0.632 vs 0.612）。验证集很小，不宜看太重。
- **可视化观察**：可用，但大气球特写仍有 28 格带来的台阶状边缘（见后文诊断，以及 28/56、smooth 的对照图）。
- **结论**：一次联合训练可以训到和两阶段同一档的指标，Mask mAP50-95 还略好于 stage-2，并高于官方 proto。后面优化边缘时，以这次 14/28 joint 作为 RoI 基线。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt`
  - 跑目录：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/`（结果文件时间 2026-11-13 20:11–20:29）
  - 箱内副本：`/workspace/balloon-roi-joint/val_batch0_pred.jpg`

## 实验 5. 单独把 RoI 提到 28/56（`balloon-roi-28`）

- **日期（Asia/Shanghai）**：2026-11-14 23:17 在 bogon 启动；日志记录 100 epoch 用时 0.391 小时。完成日是 2026-11-14。本次没有再次读到精确到分钟的结束时间戳。
- **相对上一基线改了什么**：只提高粗网格分辨率：RoIAlign $14\to 28$，mask logits $28\to 56$。其余设定与 joint 14/28 相同。默认 14/28 yaml 不改。不混进 PointRend。
- **训练设定**：共用协议。配置 `/Users/figo/cv/yolohub/yolo26n-seg-roi-28.yaml`，脚本在训练前检查 `roi_size==28` 且 `mask_size==56`，`name="balloon-roi-28"`。箱内脚本副本：`/workspace/yolohub-roi/train_balloon_roi_28.py`。
- **指标**（balloon val，13 / 50）：
  - `best.pt` final_eval 日志行（本次重新核对）：`all 13 50  0.793  0.768  0.817  0.694  0.814  0.788  0.834  0.561`，即 Box 0.817 / 0.694，Mask 0.834 / 0.561。日志同时写有 `100 epochs completed in 0.391 hours`。
  - 此前记录的 `results.csv` 最佳 epoch **92**：Box 0.81667 / 0.69398，Mask 0.83360 / 0.56120。本次箱内没有该 csv 副本，未能再次打开原表；三位小数与上面的 `final_eval` 行一致。
  - 相对 joint 14/28：Mask mAP50 持平，Mask mAP50-95 低 0.071；Box 也更低。
- **可视化观察**：特写里气球边缘略不那么锯齿，但仍未真正平滑。不要和后面 misaligned 的旧裁剪混看。
- **结论**：只加粗网格，没有把 Mask mAP50-95 做上去，特写棱面也还在。提高 28 格本身不够。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-28/weights/best.pt`
  - 跑目录：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-28/`
  - 箱内副本：`/workspace/balloon-roi-28/`（`results.png`、`val_batch0_pred.jpg`、`edge-compare/`）

## 实验 6. 在 28/56 上加轻量 PointRend（`balloon-roi-pointrend`）

- **日期（Asia/Shanghai）**：2026-11-15 23:00 结束（此前记录；本次未再次打开原日志核对结束时刻）。
- **相对上一基线改了什么**：在 28/56 粗 mask 上加轻量 PointRend，类名 `Segment26RoIPR`。保留粗网格，在不确定的边界点上用一个小 MLP 补更细的 logit，推理时再上采样到 `render_size=112` 后贴回。这不是移植 Detectron2 的整套 PointRend。默认 14/28 yaml 仍未改。代码在未推送的本地分支 `cursor/yolo26-roi-pointrend` 上。
- **训练设定**：共用协议，从 `yolo26n.pt` 初始化，100 epoch，不冻结，batch 8，在 bogon 上跑，`name="balloon-roi-pointrend"`。
- **指标**（balloon val，13 / 50；**来源说明**：下列数字与 2026-11-23 工作记录、以及此前向你汇报的结果一致。本次整理时家中 Mac 离线，箱内只有 `results.png` 和预测图，没有 `results.csv` 或训练日志，未能再次打开原文件。）：
  - `best.pt` final_eval：Box 0.755 / 0.628，Mask 0.773 / 0.519。用时 0.707 小时。
  - 记录中的 `results.csv` 最佳 epoch **95**：Box 0.75542 / 0.62794，Mask 0.77321 / 0.51815。
  - 相对 joint 14/28：Mask mAP50 低 0.061，Mask mAP50-95 低 0.113。也低于 28/56（Mask mAP50 同样低 0.061）。
- **可视化观察**：特写边缘没有更好。
- **结论**：这套轻量 PointRend 配方在 balloon 上既没有拉高 Mask mAP，也没有把特写棱面做顺。不要默认再往上叠同一路线，除非你明确要求。也不要把 Detectron2 PointRend 整套搬进来，除非另说。
- **重要路径**：
  - 跑目录（按命名惯例，本次未再列出家中文件）：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-pointrend/`
  - 代码分支：本地 `cursor/yolo26-roi-pointrend`（未推送；主工作副本当时是脏的，不要在那上面继续改）
  - 箱内副本：`/workspace/balloon-roi-pointrend/`（`results.png`、`val_batch0_pred.jpg`、`edge-compare/`）

## 实验 7. 仅推理侧的 smooth paste（`balloon-roi-smooth-paste`）

- **日期（Asia/Shanghai）**：2026-11-19 决定另开 worktree 做推理侧改动，不碰未提交的 PointRend 工作区。验证结束于 2026-11-20 23:08。2026-11-24 00:11 你确认没有明显提升（t87u），这条线放下。
- **相对上一基线改了什么**：不重新训练，不改默认 yaml，不改训练损失，也不改 `mask_logits` 的尺寸。继续用已经训好的 14/28 joint `best.pt`，只改 `paste_roi_masks`：把粗 logits 双线性上采样到框大小后、在 0 阈值之前，加一层自适应高斯模糊。
- **推理设定**：
  - 干净 worktree：`/Users/figo/cv/yolohub-smooth-paste`，分支 `cursor/yolo26-roi-smooth-paste`，基线提交 `68d97f407`（即 PR #2 的 head）。
  - 权重：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt`
  - 实现见箱内 `/workspace/roi-smooth-paste/paste_roi_masks_new.py`。默认 `smooth=0.4`；模糊核标准差为
    $$\sigma = \mathrm{smooth}\times \max\!\left(\frac{\mathrm{box}_h}{\mathrm{mask}_h},\frac{\mathrm{box}_w}{\mathrm{mask}_w}\right)$$
    即 `smooth` 乘上粗网格单元格在目标像素里的边长。代码里仅当 $\sigma\ge 0.3$ 时才模糊。`smooth=0` 回到原来的双线性贴回。
  - 这次 `model.val()` 使用 `batch=8`、`imgsz=640`、`device=mps`、`workers=0`。因此验证拼图是 $3\times 3$ 再加余张，而较早一些 14/28、28/56 的对照拼图是 $4\times 4$。旧的 4×4 拼图坐标会对错场景，**不要再引用那些错位裁剪**。
- **指标**（balloon val，13 / 50；**来源说明**：家中 Mac 离线，箱内没有 `val.log` 副本。下面的长小数来自此前记录的日志末行，本次未能再次打开 `/Users/figo/cv/roi-smooth-paste/val.log`。）：
  - `FINAL Box 0.8295906206639883 0.7111779741429451 Mask 0.8339454296978639 0.6305269861764209`
  - 写成三位：Box 0.830 / 0.711，Mask 0.834 / 0.631。
  - 相对 joint 14/28 的 `final_eval`（Box 0.830 / 0.721，Mask 0.834 / 0.632）：Mask 基本持平（mAP50-95 约低 0.0015，在 13 张图上是噪声量级）；Box mAP50 仍是 0.830；Box mAP50-95 从 0.721 降到 0.711（低 0.010）。
- **可视化观察**：只使用对齐后的特写，不要用旧的错位裁剪。
  - `/workspace/balloon-roi-smooth-paste/edge-compare/aligned-trio-three-balloons-14-28-smooth.jpg`
  - `/workspace/balloon-roi-smooth-paste/edge-compare/aligned-zoom-right-balloon-14-28-smooth.jpg`
  - 三个气球的对齐特写里，14/28、28/56、14/28+smooth 仍然都能看到台阶状棱面；smooth paste 没有明显更顺。
- **结论**：推理侧平滑贴回几乎没把边缘做顺，Mask 也基本没动。这条线放下。
- **重要路径**：
  - worktree：`/Users/figo/cv/yolohub-smooth-paste`
  - 验证输出：`/Users/figo/cv/yolohub-smooth-paste/runs/segment/balloon-roi-smooth-paste/`
  - 日志：`/Users/figo/cv/roi-smooth-paste/val.log`
  - 箱内副本：`/workspace/balloon-roi-smooth-paste/`（`val_batch0_pred.jpg`、`edge-compare/`）；补丁与验证脚本在 `/workspace/roi-smooth-paste/`

---

## 实验 8. 约定评测协议与 Boundary IoU 基线（`eval-protocol`）

- **日期（Asia/Shanghai）**：2026-11-27 00:46 前后在 bogon 上跑完五条已有权重的原图分辨率推理，并写出对齐近景图（未重新训练）。
- **相对上一基线改了什么**：这不是一次新的训练或推理侧改动，而是把待办第一项落地：固定 val 近景裁剪，补上 Cheng et al. CVPR 2021 的 Boundary IoU，并在已有五条权重上算出基线。主表仍用原来的 Mask mAP50 / mAP50-95（`best.pt` final_eval / 等价 val 口径），Boundary IoU 只作为追加列。本次没有报 trimap / 边缘带 IoU，避免和 Boundary IoU 混成一个数。
- **训练 / 推理设定**：不重训，不改默认 yaml，不改训练损失，不写 `/Users/figo/cv/yolohub/runs/`。官方 proto、RoI 14/28、RoI 28/56、smooth paste 使用已有 worktree `/Users/figo/cv/yolohub-smooth-paste`（`68d97f407`）；14/28 与 28/56 在进程内把 `paste_roi_masks` 的默认 `smooth` 改成 0，不改仓库文件；smooth paste 仍用同一 joint 14/28 的 `best.pt` 和默认 `smooth=0.4`。PointRend 只把 `/Users/figo/cv/yolohub`（`cursor/yolo26-roi-pointrend`）当读取代码，不改文件、不切分支。五条都是 `predict`：`imgsz=640`，`device=mps`，`workers=0`，`PYTORCH_ENABLE_MPS_FALLBACK=1`，`conf=0.001`，`iou=0.7`，`max_det=300`，`retina_masks=True`（在原图像素上贴回 / 解码 mask，这是看锯齿所需要的尺度）。对照图的可视化另用 `conf≥0.25`，以免低置信度框把近景打乱，数字本身仍按 val 口径的 `conf=0.001`。
- **固定近景图**（全部来自 balloon **val**，13 张 / 50 实例；**不用 train**，也不再用旧的错位 4×4 拼图裁剪）。坐标是原图像素 `xyxy`，`x1,y1` 含、`x2,y2` 不含，见 `eval-protocol/crops.json`。

  | 编号 | 文件名 | 原图尺寸 | 裁剪 xyxy | 说明 |
  | --- | --- | --- | --- | --- |
  | three-balloons | `410488422_5f8991f26e_b.jpg` | 1024×768 | `[80, 0, 1024, 320]` | 先前 aligned-trio 实际是这张 val 图的整帧 letterbox。本协议改切气球所在的上沿近景，三个气球都在框内。 |
  | right-balloon | 同上 | 1024×768 | `[576, 0, 1024, 400]` | 同一张图的右侧气球特写。先前 aligned-zoom-right-balloon 是从 640 letterbox 预测图中裁出再放到 400×400，映射回原图约为 `(576, 0, 1013, 400)`（上边还带了一小条 letterbox 填充）。这里改用干净的原图像素框，接到右边界。 |
  | yellow-balloon | `5555705118_3390d70abe_b.jpg` | 683×1024 | `[180, 0, 620, 460]` | val 上很大的黄气球，圆形轮廓清楚，适合看台阶状边缘。 |
  | purple-balloon | `24631331976_defa3bb61f_k.jpg` | 1323×2048 | `[500, 250, 1040, 880]` | val 上很大的紫气球。旧的错位拼图曾误把它标成 three-balloons；这里按原图像素重切。 |
  | puffles-cluster | `5603212091_2dfe16ea72_b.jpg` | 768×1024 | `[40, 40, 750, 820]` | val 上多只重叠的大气球，和单气球特写互补。 |

- **Boundary IoU 定义**：按 Cheng, Girshick, Dollár, Berg, Kirillov, *Boundary IoU: Improving Object-Centric Image Segmentation Evaluation*, CVPR 2021，公式 (1)：

  $$\mathrm{BoundaryIoU}(G,P)=\frac{|(G_d\cap G)\cap(P_d\cap P)|}{|(G_d\cap G)\cup(P_d\cap P)|}$$

  $G_d$、$P_d$ 是距轮廓不超过 $d$ 个像素的区域；再与原 mask 相交，只保留**内侧**边界带（论文强调：若直接对双侧带宽做 IoU，尖角会被膨胀抹掉）。$d$ 取官方默认：**图像对角线的 2%**，`d = max(1, round(0.02 * sqrt(h² + w²)))`，按**整张图**计算，不按实例框。论文在 COCO / LVIS / ADE20K 上用这个比例，是因为两位标注员的中位 Boundary IoU 能超过 0.9（COCO 上大约 15 像素）；官方代码 `bowenc0221/boundary-iou-api` 用 3×3 腐蚀迭代 $d$ 次（棋盘距离 / Chebyshev），并先做 1 像素零填充，使贴边像素也算边界。本数据集 Flickr「b」约 1024 边、$d=25$–$26$，「k」约 2048 边、$d=49$–$52$，每张图的 $d$ 写在 `eval-protocol/metrics/summary.json`。实现：`eval-protocol/boundary_iou.py`。匹配规则：Mask IoU ≥ 0.5 的一对一贪心匹配，未匹配的 GT 记 Boundary IoU = 0；主列是 50 个 GT 的平均。本次不报 trimap。
- **指标**（balloon val，13 张 / 50 实例）。下面 **Mask mAP 仍是原来的 `best.pt` final_eval / 等价 val 数字，本次没有重算、也没有改总表里的旧值**。Boundary IoU 来自本次原图分辨率推理，来源文件写在最后一列。

  | 方法 | 权重 | Mask mAP50 / mAP50-95（旧，不改） | 匹配数 | Boundary IoU（全部 GT） | Boundary IoU（仅匹配） | 大实例全部 GT（面积 > 96²，共 30 个） | 来源 |
  | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
  | 官方 proto | `balloon-proto-seg/weights/best.pt` | 0.848 / 0.585 | 47/50 | 0.7163 | 0.7621 | 0.7792 | `eval-protocol/metrics/proto.json` |
  | RoI joint 14/28（smooth=0） | `balloon-roi-joint/weights/best.pt` | 0.834 / 0.632 | 46/50 | 0.7465 | 0.8114 | 0.8251 | `eval-protocol/metrics/roi14.json` |
  | RoI 28/56（smooth=0） | `balloon-roi-28/weights/best.pt` | 0.834 / 0.561 | 46/50 | 0.7051 | 0.7664 | 0.7696 | `eval-protocol/metrics/roi28.json` |
  | 轻量 PointRend | `balloon-roi-pointrend/weights/best.pt` | 0.773 / 0.519 | 44/50 | 0.6582 | 0.7479 | 0.7456 | `eval-protocol/metrics/pointrend.json` |
  | 14/28 + smooth paste | 与 joint 14/28 同一 `best.pt`，默认 smooth=0.4 | 0.834 / 0.631 | 46/50 | 0.7463 | 0.8112 | 0.8241 | `eval-protocol/metrics/smooth.json` |

  固定近景框内、落入该裁剪的 GT 平均 Boundary IoU（未匹配记 0；与上表同一来源）：

  | 近景 | n GT | 官方 proto | RoI 14/28 | RoI 28/56 | 轻量 PointRend | 14/28+smooth |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | three-balloons | 3 | 0.841 | 0.847 | 0.849 | 0.869 | 0.844 |
  | right-balloon | 1 | 0.843 | 0.819 | 0.821 | 0.846 | 0.815 |
  | yellow-balloon | 1 | 0.879 | 0.813 | 0.834 | 0.867 | 0.814 |
  | purple-balloon | 1 | 0.881 | 0.869 | 0.903 | 0.903 | 0.866 |
  | puffles-cluster | 7 | 0.663 | 0.659 | 0.412 | 0.600 | 0.666 |

- **可视化观察**：五条方法在同一原图像素框上对齐，图在 `eval-protocol/aligned/`（绿=GT 轮廓，蓝=预测 mask/轮廓）。黄气球、右侧气球特写里，官方 proto 的轮廓更圆、更贴 GT；14/28 和 smooth paste 仍能清楚看到台阶状棱面，二者几乎没有差别；28/56 棱面略细一些，但还在；这套轻量 PointRend 也没有把棱面去掉。puffles-cluster 上 28/56 漏了部分实例（所以该框平均只有 0.412），不要把它读成「网格更细但边缘更差」的单一原因。全 val 50 个实例的平均 Boundary IoU，joint 14/28（0.7465）略高于官方 proto（0.7163），但验证集只有 13 张 / 50 实例，不宜把零点几的差距看重；而且在这几张专门用来看锯齿的大气球近景上，proto 往往更高（黄气球 0.879 对 0.813，右侧气球 0.843 对 0.819，紫气球 0.881 对 0.869）。数字和近看观感可以对着看，不要只用其中一边下结论。
- **结论**：评测协议已经约定。后面的实验按这 5 个固定裁剪出对照图，主表继续报 Mask mAP，并追加 Boundary IoU（全部 GT，未匹配记 0）。既有的「只加粗网格 / 当前这套轻量 PointRend / 推理侧 smooth paste 没有明显改观」在这套边界指标和近景图上仍然成立，不必再原样重复。下一项按待办顺序做：用 P2（步长 4）做 RoI，mask 头仍保持 14/28。
- **重要路径**：
  - 协议与脚本：`/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol/`（`crops.json`、`boundary_iou.py`、`run_eval_protocol.py`；28/56 的 yaml 只在此目录放了副本，没有改 `/Users/figo/cv/yolohub/yolo26n-seg-roi-28.yaml`）
  - 指标：`eval-protocol/metrics/*.json`、`summary.json`
  - 对齐对照图：`eval-protocol/aligned/{three-balloons,right-balloon,yellow-balloon,purple-balloon,puffles-cluster}.jpg`；单方法裁剪在 `eval-protocol/crops/`
  - 日志：`eval-protocol/logs-*.txt`
  - 权重：五条都是原来的 `best.pt`，路径见上表
  - 代码：smooth-paste worktree `/Users/figo/cv/yolohub-smooth-paste`；PointRend 只读 `/Users/figo/cv/yolohub`。本次没有改这两个检出，也没有 commit / 合并 PR #2
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（实验记录、待办、以及完整的 `eval-protocol/`）

---

## 实验 9. 用 P2（步长 4）做 RoI，mask 头仍 14/28（`balloon-roi-p2`）

- **日期（Asia/Shanghai）**：2026-11-27 01:14 前后在 bogon 上开始训练，01:38 结束 100 epoch 并完成 `best.pt` 的 `final_eval`；01:41–01:42 按实验 8 的协议补算 Boundary IoU 并写出近景对照图。
- **相对上一基线改了什么**：只改一条：给 YOLO26 RoI 路径增加 P2（stride=4）作为 RoIAlign 的特征来源，**mask 头仍是 `roi_size=14`、`mask_size=28`**。没有加重 mask 头，没有换损失，没有改贴回，没有做混合 proto。官方 `yolo26-seg.yaml` / `yolo26-seg-roi.yaml` 的颈部只有 P3/P4/P5，没有 P2。本次没有把检测头扩成 4 尺度（那会改框分支，也会让 `yolo26n.pt` 的 Detect 权重对不上），而是保持 P3/P4/P5 的框/类分支不变，额外用 backbone C2（yaml 第 2 层）与 P3 上采样后经 C3k2 融合得到 P2，只供 RoIAlign 使用。选层仍用 FPN 的标准尺度公式（以 224 像素对应 stride 16 的 P4 为基准）：更小的框可以分到 P2。为方便回滚，默认的 `yolo26-seg-roi.yaml` 没有改，新配置是单独的 `yolo26-seg-roi-p2.yaml`。
- **训练 / 推理设定**：同共用协议。从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto`（日志仍落到 AdamW，`lr=0.002`，momentum=0.9），`batch=8`，`imgsz=640`，`device=mps`，`workers=0`，`PYTORCH_ENABLE_MPS_FALLBACK=1`，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。工作副本是从 PR #2 的 `68d97f407` 新建的 worktree `/Users/figo/cv/yolohub-roi-p2`（分支 `cursor/yolo26-roi-p2`），训练输出写在该 worktree 的 `runs/segment/balloon-roi-p2/`，**没有**写进 `/Users/figo/cv/yolohub/runs/`，也没有改 `/Users/figo/cv/yolohub` 或 `/Users/figo/cv/yolohub-smooth-paste`。加载 `yolo26n.pt` 时 Detect 头仍在第 23 层，与默认 RoI yaml 相同，日志为 `Transferred 708/806 items`（新建的 P2 融合和多出来的 `roi_proj` 随机初始化）。Boundary IoU 与近景图复用 `eval-protocol/` 里已约定的 `crops.json`、`boundary_iou.py`、`run_eval_protocol.py`（扩展了 `--method p2` 和 `--compose-p2`，**没有改定义，也没有改写实验 8 的五条基线数字或 `eval-protocol/aligned/`、`metrics/summary.json`**）。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.946  0.7  0.83  0.693  0.889  0.68  0.81  0.594`，即 Box 0.830 / 0.693，Mask 0.810 / 0.594（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `p2-roi/train.log`）。日志同时写有 `100 epochs completed in 0.399 hours`。
  - `results.csv` 按常见 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）选出的最佳是 **epoch 51**：Box 0.8297 / 0.69198，Mask 0.8091 / 0.59517（累计 1034.94 秒）。与 `final_eval` 三位小数基本一致（Box 0.830 / 0.692 对 0.830 / 0.693，Mask 0.809 / 0.595 对 0.810 / 0.594），应分开引用，不要混成同一组数。
  - 相对 RoI joint 14/28 的 `final_eval`（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 持平，Box mAP50-95 低 0.028，Mask mAP50 低 0.024，Mask mAP50-95 低 0.038。Boundary IoU（全部 GT，未匹配记 0）为 0.7187，低 0.0278；匹配 45/50。
  - 相对官方 proto 的 `final_eval`（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 低 0.049，Box mAP50-95 低 0.029，Mask mAP50 低 0.038，Mask mAP50-95 高 0.009。Boundary IoU 0.7187，与 proto 的 0.7163 几乎持平。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 × 图像对角线)`，来源 `p2-roi/metrics-p2.json` / `eval-protocol/metrics/p2.json`）：匹配 45/50，全部 GT 0.7187，仅匹配 0.7985，大实例全部 GT（面积 > 96²，共 30 个，全部匹配）0.8024。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。

  近景裁剪上的 Boundary IoU（全部落入该框的 GT，未匹配记 0；来源 `p2-roi/summary.json`）：

  | 编号 | 框内 GT 数 | 官方 proto | RoI joint 14/28 | RoI P2 14/28 |
  | --- | ---: | ---: | ---: | ---: |
  | three-balloons | 3 | 0.841 | 0.847 | 0.829 |
  | right-balloon | 1 | 0.843 | 0.819 | 0.813 |
  | yellow-balloon | 1 | 0.879 | 0.813 | 0.829 |
  | purple-balloon | 1 | 0.881 | 0.869 | 0.832 |
  | puffles-cluster | 7 | 0.663 | 0.659 | 0.508 |
- **可视化观察**（固定 5 个 val 近景，图在 `p2-roi/aligned/`，从左到右是官方 proto、RoI joint 14/28、本次 P2；绿=GT 轮廓，蓝=预测 mask/轮廓，可视化 `conf≥0.25`）：黄气球、右侧气球、紫气球的特写里，P2 仍然能清楚看到 28 格带来的台阶状棱面，没有做出 proto 那种更圆、更贴 GT 的轮廓。黄气球上 P2 的 BIoU（0.829）略高于 14/28（0.813），但仍明显低于 proto（0.879），观感上棱面还在。右侧气球（0.813 对 14/28 的 0.819、proto 的 0.843）和紫气球（0.832 对 0.869 / 0.881）都没有更好。puffles-cluster 上 P2 漏了实例（该图 7 个 GT 只匹配 5 个，框平均只有 0.508；全 val 也是 45/50，比 14/28 少 1 个、比 proto 少 2 个），不要把这个数字只读成「P2 边缘更差」。
- **结论**：只把 P2 加进 RoIAlign 特征、保持 14/28 头，在这套小验证集上没有超过 joint 14/28 的 Mask mAP 或全量 Boundary IoU，近景锯齿也还在。一次只改这一条的结论是：P2 本身不够。不要和加重 mask 头、换损失混在下一次实验里。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-roi-p2/runs/segment/balloon-roi-p2/weights/best.pt`
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-roi-p2/runs/segment/balloon-roi-p2/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/p2-roi/`（`train.log`、`eval.log`、`metrics-p2.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：worktree 内 `ultralytics/cfg/models/26/yolo26-seg-roi-p2.yaml`、`train_balloon_roi_p2.py`；`Segment26RoI` 增加可选的 4 输入（backbone P2 + P3/P4/P5），3 输入路径保持原样。分支 `cursor/yolo26-roi-p2`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `p2` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `p2-roi/`）


---

## 实验 10. 加重 mask 头，更接近 Mask R-CNN 的多层卷积头（`balloon-roi-heavy-head`）

- **日期（Asia/Shanghai）**：2026-11-27 01:49 前后在 bogon 上开始训练，02:07 结束 100 epoch 并完成 `best.pt` 的 `final_eval`；02:11 按实验 8 的协议补算 Boundary IoU 并写出近景对照图。
- **相对上一基线改了什么**：只改一条：在默认 YOLO26 RoI 路径（P3/P4/P5，**不加 P2**）上，把 class-agnostic mask 头从原来的 **2 个 3×3 conv + stride-2 deconv + 1×1 logits**，加重为 **4 个 3×3 conv + 同样的 deconv 上采样 + 1×1 logits**，更接近 Mask R-CNN / Detectron2 的 `MaskRCNNConvUpsampleHead`（默认 `NUM_CONV=4`）。**`roi_size` 仍为 14，`mask_size` 仍为 28**，`mask_channels` 仍按 n 尺度从 128 做 width scale（实际 32），激活仍是现有的 `Conv`（SiLU），没有改成 ReLU，也没有把通道加宽。没有换损失，没有改贴回，没有做混合 proto，没有把 P2 叠进来。为方便回滚，默认的 `yolo26-seg-roi.yaml` 没有改；新配置是单独的 `yolo26-seg-roi-heavy-head.yaml`，用顶层键 `mask_num_convs: 4`（缺省仍为 2，默认 yaml 行为不变）。
- **训练 / 推理设定**：同共用协议。从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto`（日志仍落到 AdamW，`lr=0.002`，momentum=0.9），`batch=8`，`imgsz=640`，`device=mps`，`workers=0`，`PYTORCH_ENABLE_MPS_FALLBACK=1`，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。工作副本是从 PR #2 的 `68d97f407` 新建的 worktree `/Users/figo/cv/yolohub-roi-heavy-head`（分支 `cursor/yolo26-roi-heavy-head`），训练输出写在该 worktree 的 `runs/segment/balloon-roi-heavy-head/`，**没有**写进 `/Users/figo/cv/yolohub/runs/`，也没有改 `/Users/figo/cv/yolohub`、`/Users/figo/cv/yolohub-smooth-paste` 或 `/Users/figo/cv/yolohub-roi-p2`。Detect 头仍在第 23 层，与默认 RoI yaml 相同；训练脚本里先 `model.load` 时日志为 `Transferred 708/758 items`，进入 `train()` 并把 `nc` 改成 1 之后为 `Transferred 746/758 items`（多出来的两层 3×3 conv 随机初始化）。Boundary IoU 与近景图复用 `eval-protocol/` 里已约定的 `crops.json`、`boundary_iou.py`、`run_eval_protocol.py`（扩展了 `--method heavy` 和 `--compose-heavy`，**没有改定义，也没有改写实验 8 的五条基线数字或 `eval-protocol/aligned/`、`metrics/summary.json`，也没有改写实验 9 的 `p2-roi/` 对照**）。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.944  0.675  0.846  0.701  0.972  0.695  0.865  0.69`，即 Box 0.846 / 0.701，Mask 0.865 / 0.690（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `heavy-head/train.log`）。日志同时写有 `100 epochs completed in 0.289 hours`。
  - `results.csv` 按常见 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）选出的最佳是 **epoch 62**：Box 0.84619 / 0.70124，Mask 0.86515 / 0.69013（累计 785.11 秒）。与 `final_eval` 三位小数一致（Box 0.846 / 0.701，Mask 0.865 / 0.690），应分开引用，不要混成同一组数。
  - 相对 RoI joint 14/28 的 `final_eval`（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 高 0.016，Box mAP50-95 低 0.020，Mask mAP50 高 0.031，Mask mAP50-95 高 0.058。Boundary IoU（全部 GT，未匹配记 0）为 0.7684，高 0.0219；匹配同样是 46/50。
  - 相对官方 proto 的 `final_eval`（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 低 0.033，Box mAP50-95 低 0.021，Mask mAP50 高 0.017，Mask mAP50-95 高 0.105。Boundary IoU 0.7684，高 0.0521；匹配 46/50，比 proto 少 1 个。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 × 图像对角线)`，来源 `heavy-head/metrics-heavy.json` / `eval-protocol/metrics/heavy.json`）：匹配 46/50，全部 GT 0.7684，仅匹配 0.8352，大实例全部 GT（面积 > 96²，共 30 个，全部匹配）0.8683。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。P2 是另一条已完成并且更差的实验，不是本次主对照。

  近景裁剪上的 Boundary IoU（全部落入该框的 GT，未匹配记 0；来源 `heavy-head/summary.json`）：

  | 编号 | 框内 GT 数 | 官方 proto | RoI joint 14/28 | RoI 加重头 14/28 |
  | --- | ---: | ---: | ---: | ---: |
  | three-balloons | 3 | 0.841 | 0.847 | 0.881 |
  | right-balloon | 1 | 0.843 | 0.819 | 0.832 |
  | yellow-balloon | 1 | 0.879 | 0.813 | 0.827 |
  | purple-balloon | 1 | 0.881 | 0.869 | 0.880 |
  | puffles-cluster | 7 | 0.663 | 0.659 | 0.604 |
- **可视化观察**（固定 5 个 val 近景，图在 `heavy-head/aligned/`，从左到右是官方 proto、RoI joint 14/28、本次加重头；绿=GT 轮廓，蓝=预测 mask/轮廓，可视化 `conf≥0.25`）：黄气球、右侧气球、紫气球的特写里，加重头的数字略高于 14/28（0.827 对 0.813，0.832 对 0.819，0.880 对 0.869），紫气球几乎追上 proto 的 0.881，但观感上 **28 格带来的台阶状棱面仍在**，没有做出 proto 那种更圆、更贴 GT 的轮廓。three-balloons 上加重头的 BIoU（0.881）高于 14/28（0.847）和 proto（0.841），右边那只气球贴得更紧一些，但棱面同样能看见。puffles-cluster 上加重头漏了实例（该图 7 个 GT 只匹配 5 个，框平均只有 0.604；14/28 是 6/7，proto 是 7/7），不要把这个数字只读成「加重头边缘更差」——该图仅匹配的 Boundary IoU 是 0.8456，高于 14/28 的仅匹配 0.7683。全 val 匹配数仍是 46/50，与 14/28 相同、比 proto 少 1 个。
- **结论**：只把 mask 头加重到 4 个 3×3 conv、保持 14/28 和 P3/P4/P5，在这套小验证集上 Mask mAP 和全量 Boundary IoU 都高于 joint 14/28，Mask mAP 也高于官方 proto；Box mAP50 略升，但 Box mAP50-95 仍低于 14/28 和 proto。近看大气球时，轮廓数字有一点改善，**锯齿形棱面并没有去掉**。一次只改这一条的结论是：加深这层卷积头有助于指标，但不够解决 14/28 贴回带来的台阶。不要和换边界类损失、改框、或再叠 P2 混在下一次实验里。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-roi-heavy-head/runs/segment/balloon-roi-heavy-head/weights/best.pt`
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-roi-heavy-head/runs/segment/balloon-roi-heavy-head/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/heavy-head/`（`train.log`、`eval.log`、`metrics-heavy.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：worktree 内 `ultralytics/cfg/models/26/yolo26-seg-roi-heavy-head.yaml`、`train_balloon_roi_heavy_head.py`；`Segment26RoI` 增加可选的 `mask_num_convs`（默认 2），3 输入的 P3/P4/P5 路径保持原样。分支 `cursor/yolo26-roi-heavy-head`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `heavy` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9 的 `p2-roi/` 对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `heavy-head/`）


## 实验 11. 换边界类损失：Dice 加 BCE（`balloon-roi-dice-bce`）

- **日期（Asia/Shanghai）**：2026-11-27 02:19 前后在 bogon 上开始训练，02:36 结束 100 epoch 并完成 `best.pt` 的 `final_eval`；02:37 按实验 8 的协议补算 Boundary IoU 并写出近景对照图。
- **相对上一基线改了什么**：只改一条：在默认 YOLO26 RoI 路径上，把 mask 损失从原来的 **BCE with logits** 换成 **Dice + BCE**。架构保持原样：**P3/P4/P5（不加 P2）**，默认轻量 mask 头（2 个 3×3 conv + stride-2 deconv + 1×1 logits），`roi_size=14`，`mask_size=28`，不改贴回。没有叠加重头，也**没有**再加显式轮廓监督（那会变成两条改动）。默认的 `yolo26-seg-roi.yaml` 和 `ultralytics/cfg/default.yaml` 都没有改。开关写在损失代码里：`SegmentLoss26RoI.MASK_LOSS` 缺省仍是 `"bce"`，行为与原来相同，方便回滚；本次训练脚本在 trainer 构建 criterion 之前把它设成 `"dice_bce"`。加权是简单相加，固定权重 $1.0$ 与 $1.0$：

  $$L_{\mathrm{mask}}=1.0\cdot L_{\mathrm{BCE}}+1.0\cdot L_{\mathrm{Dice}}$$

  $L_{\mathrm{BCE}}$ 仍是对 RoI 网格上的 logits 做 `binary_cross_entropy_with_logits`，再对所有像素取平均（与原来的 RoI BCE 相同）。$L_{\mathrm{Dice}}=1-(2\sum p t+1)/(\sum p+\sum t+1)$，其中 $p=\sigma(\mathrm{logits})$，在每个实例的 $28\times 28$ 网格上求和，再对实例取平均（smooth $=1$）。实现复用同文件里已有的 `BCEDiceLoss`（原先只用于语义分支），入口在 `ultralytics/utils/loss.py` 的 `SegmentLoss26RoI._roi_loss`。得到的 $L_{\mathrm{mask}}$ 之后仍乘以原来的 `hyp.box`（日志里是 $7.5$）。选择 $1.0+1.0$ 而不是该函数缺省的 $0.5+0.5$，是为了在原来的 BCE 尺度上再加一项 Dice，而不是同时把 BCE 梯度减半。
- **训练 / 推理设定**：同共用协议。从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto`（日志仍落到 AdamW，`lr=0.002`，momentum=0.9），`batch=8`，`imgsz=640`，`device=mps`，`workers=0`，`PYTORCH_ENABLE_MPS_FALLBACK=1`，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。模型配置仍是默认的 `yolo26n-seg-roi.yaml`（日志：`Segment26RoI`，`n_conv=2`，`roi_size=14`，`mask_size=28`，`nl=3`，stride 8/16/32，约 2,541,471 参数）。工作副本是从 PR #2 的 `68d97f407` 新建的 worktree `/Users/figo/cv/yolohub-roi-dice-bce`（分支 `cursor/yolo26-roi-dice-bce`），训练输出写在该 worktree 的 `runs/segment/balloon-roi-dice-bce/`，**没有**写进 `/Users/figo/cv/yolohub/runs/`，也没有改 `/Users/figo/cv/yolohub`、`/Users/figo/cv/yolohub-smooth-paste`、`/Users/figo/cv/yolohub-roi-p2` 或 `/Users/figo/cv/yolohub-roi-heavy-head`。Detect 头仍在第 23 层；`model.load` 时日志为 `Transferred 708/746 items`，进入 `train()` 并把 `nc` 改成 1 之后为 `Transferred 734/746 items`（与默认 14/28 RoI 一致，没有多出来的卷积层）。Boundary IoU 与近景图复用 `eval-protocol/` 里已约定的 `crops.json`、`boundary_iou.py`、`run_eval_protocol.py`（扩展了 `--method dicebce` 和 `--compose-dicebce`，**没有改定义，也没有改写实验 8 的五条基线数字或 `eval-protocol/aligned/`、`metrics/summary.json`，也没有改写实验 9 的 `p2-roi/` 或实验 10 的 `heavy-head/` 对照**）。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.835  0.84  0.886  0.725  0.817  0.78  0.86  0.622`，即 Box 0.886 / 0.725，Mask 0.860 / 0.622（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `dice-bce/train.log`）。日志同时写有 `100 epochs completed in 0.287 hours`。
  - `results.csv` 按常见 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）选出的最佳是 **epoch 74**：Box 0.88566 / 0.72448，Mask 0.86028 / 0.62133（累计 856.178 秒）。与 `final_eval` 三位小数基本一致（Box 0.886 / 0.724 对 0.886 / 0.725，Mask 0.860 / 0.621 对 0.860 / 0.622），应分开引用，不要混成同一组数。
  - 相对 RoI joint 14/28 的 `final_eval`（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 高 0.056，Box mAP50-95 高 0.004，Mask mAP50 高 0.026，Mask mAP50-95 低 0.010。Boundary IoU（全部 GT，未匹配记 0）为 0.7408，低 0.0057；匹配 47/50，比 14/28 多 1 个。
  - 相对官方 proto 的 `final_eval`（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 高 0.007，Box mAP50-95 高 0.003，Mask mAP50 高 0.012，Mask mAP50-95 高 0.037。Boundary IoU 0.7408，高 0.0245；匹配同为 47/50。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重，尤其不要把 Box 0.886 略高于 proto 0.879 读成稳定优势。
  - 加重头（实验 10，Mask 0.865 / 0.690，BIoU 0.7684）是另一条已完成、且没有叠进本次的实验，不是必须超过的主基线。本次只相对默认 14/28 换损失。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `dice-bce/metrics-dicebce.json` / `eval-protocol/metrics/dicebce.json`）：匹配 47/50，全部 GT 0.7408，仅匹配 0.7881，大实例全部 GT（面积 > 96²，共 30 个，全部匹配）0.8050。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。

  近景裁剪上的 Boundary IoU（全部落入该框的 GT，未匹配记 0；来源 `dice-bce/summary.json`）：

  | 编号 | 框内 GT 数 | 官方 proto | RoI joint 14/28 | RoI Dice+BCE 14/28 |
  | --- | ---: | ---: | ---: | ---: |
  | three-balloons | 3 | 0.841 | 0.847 | 0.825 |
  | right-balloon | 1 | 0.843 | 0.819 | 0.862 |
  | yellow-balloon | 1 | 0.879 | 0.813 | 0.804 |
  | purple-balloon | 1 | 0.881 | 0.869 | 0.886 |
  | puffles-cluster | 7 | 0.663 | 0.659 | 0.489 |
- **可视化观察**（固定 5 个 val 近景，图在 `dice-bce/aligned/`，从左到右是官方 proto、RoI joint 14/28、本次 Dice+BCE；绿=GT 轮廓，蓝=预测 mask/轮廓，可视化 `conf\ge 0.25`）：黄气球上 Dice+BCE 的 BIoU 是 0.804，略低于 14/28 的 0.813，仍明显不如 proto 的 0.879，**28 格台阶状棱面还在**。右侧气球的数字反而最好（0.862，对 14/28 的 0.819 和 proto 的 0.843），但特写里左侧和顶部仍能看到棱面，并没有变成 proto 那种更圆的轮廓。紫气球数字 0.886，略高于 proto 的 0.881 和 14/28 的 0.869，观感同样是更贴一点，棱面还在。three-balloons 上 Dice+BCE 是 0.825，低于 14/28 的 0.847，左侧气球左上角缺了一块。puffles-cluster 明显变差（0.489 对 14/28 的 0.659 和 proto 的 0.663）：该图 7 个 GT 只匹配 5 个（与整页 val 日志一致），还有互相涂到对方身上的粘连/色块，不能只把它读成「边缘差一点」。全 val 匹配数是 47/50，与 proto 相同、比 14/28 多 1 个，主要损失集中在这一簇。
- **结论**：只把默认 14/28 RoI 的 mask 损失从 BCE 换成 Dice+BCE（$1.0+1.0$，不加轮廓监督），在这套小验证集上 Mask mAP50 和 Box mAP 高于 joint 14/28，Mask mAP50-95 略低，全量 Boundary IoU 也略低。近看大气球时，个别裁剪（右侧、紫色）数字更好，但 **14/28 贴回带来的台阶状棱面没有去掉**；puffles 这种挤在一起的目标还出现漏检和粘连。一次只改这一条的结论是：Dice+BCE 本身不够解决近景锯齿。不要和加重头、P2、或下一步改框混在下一次实验里。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-roi-dice-bce/runs/segment/balloon-roi-dice-bce/weights/best.pt`
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-roi-dice-bce/runs/segment/balloon-roi-dice-bce/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/dice-bce/`（`train.log`、`eval.log`、`metrics-dicebce.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：`train_balloon_roi_dice_bce.py`；损失开关在 `ultralytics/utils/loss.py` 的 `SegmentLoss26RoI`（`MASK_LOSS` / `BCE_WEIGHT` / `DICE_WEIGHT`）。分支 `cursor/yolo26-roi-dice-bce`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `dicebce` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9 的 `p2-roi/`、实验 10 的 `heavy-head/` 对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `dice-bce/`）



## 实验 12. 针对 RoI 路径把框做好：用官方 proto 的 detect 权重初始化（`balloon-roi-better-box`）

- **日期（Asia/Shanghai）**：2026-11-27 02:50 前后在 bogon 上做权重对照并开始训练。第一次启动因评测回调写在了 `on_pretrain_routine_start`（此时 trainer 还没有 `model`）而立刻退出，权重迁移本身已经成功。改到 `on_pretrain_routine_end` 后于 02:51 重跑，03:03 结束 100 epoch 并完成 `best.pt` 的 `final_eval`；03:04 按实验 8 的协议补算 Boundary IoU 并写出近景对照图。
- **相对上一基线改了什么**：只改一条：默认 YOLO26 RoI 14/28 不再从 `yolo26n.pt` 冷启动，而是用官方 proto 的 balloon `best.pt`（`/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt`）里能对上的 **backbone + detect（框分支和分类分支）** 做初始化，然后按共用协议再联合训练 100 epoch。架构保持原样：**P3/P4/P5（不加 P2）**，默认轻量 mask 头（2 个 3×3 conv + stride-2 deconv + 1×1 logits），`roi_size=14`，`mask_size=28`，默认 BCE mask 损失，不改贴回。没有叠加重头或 Dice+BCE，也不是推理时用 proto 的 mask 拼 RoI 细节，更不是 Cascade。默认的 `yolo26-seg-roi.yaml` 没有改，迁移和训练写在单独的 `train_balloon_roi_better_box.py`。

  对照时发现：官方 proto 的 balloon 权重虽然是 `nc=1`，分类头隐层宽度仍是 COCO 的 80（只有最后一层 1×1 是 1 类）。若把 RoI 直接建成 `nc=1`，隐层会收成 64，检测头对不上。因此先按默认 yaml 建成 `nc=80`（隐层 80），只把 `cv3` / `one2one_cv3` 的最后一层改成 1 类，再按名字和形状拷贝所有 backbone（第 0–22 层）和 detect 张量。日志：成功转移 **708 / 746** 个目标张量（backbone_neck 468、detect_box 84、detect_cls 156，检测分支全部到齐）；跳过源模型独有的 136 个 proto mask 张量（`cv4` / `one2one_cv4` / `proto`）；RoI 独有的 38 个 `roi_proj` / `mask_head` 张量保持随机初始化。没有形状对不上的检测层，因此没有改用 box-first 日程。进入 `train()` 后，trainer 按数据 `nc=1` 重建再 `load`，日志为 `Transferred 746/746 items`；回调确认分类头仍是隐层 80、输出 1，参数量 2,571,167，`MASK_LOSS=bce`。yaml 摘要里打印的 2,541,471 是 load 之前按收窄隐层统计的数字，不是实际开训时的模型。
- **训练 / 推理设定**：同共用协议。100 epoch，`freeze=None`，`optimizer=auto`（日志仍落到 AdamW，`lr=0.002`，momentum=0.9），`batch=8`，`imgsz=640`，`device=mps`，`workers=0`，`PYTORCH_ENABLE_MPS_FALLBACK=1`，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。模型配置仍是默认的 `yolo26n-seg-roi.yaml`（日志：`Segment26RoI`，`n_conv=2`，`roi_size=14`，`mask_size=28`，`nl=3`，stride 8/16/32）。工作副本是从 PR #2 的 `68d97f407` 新建的 worktree `/Users/figo/cv/yolohub-roi-better-box`（分支 `cursor/yolo26-roi-better-box`），训练输出写在该 worktree 的 `runs/segment/balloon-roi-better-box/`，**没有**写进 `/Users/figo/cv/yolohub/runs/`，也没有改 `/Users/figo/cv/yolohub`、`/Users/figo/cv/yolohub-smooth-paste`、`/Users/figo/cv/yolohub-roi-p2`、`/Users/figo/cv/yolohub-roi-heavy-head` 或 `/Users/figo/cv/yolohub-roi-dice-bce`。初始化权重另存为 `better-box/init-from-proto.pt`，转移清单在 `better-box/transfer-log.json`。Boundary IoU 与近景图复用 `eval-protocol/` 里已约定的 `crops.json`、`boundary_iou.py`、`run_eval_protocol.py`（扩展了 `--method betterbox` 和 `--compose-betterbox`，**没有改定义，也没有改写实验 8 的五条基线数字或 `eval-protocol/aligned/`、`metrics/summary.json`，也没有改写实验 9 的 `p2-roi/`、实验 10 的 `heavy-head/` 或实验 11 的 `dice-bce/` 对照**）。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.82  0.72  0.817  0.692  0.826  0.72  0.776  0.581`，即 Box 0.817 / 0.692，Mask 0.776 / 0.581（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `better-box/train.log`）。日志同时写有 `100 epochs completed in 0.187 hours`。
  - `results.csv` 按常见 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）选出的最佳是 **epoch 64**：Box 0.81722 / 0.69498，Mask 0.77604 / 0.58364（累计 446.926 秒）。与 `final_eval` 三位小数相比，Box mAP50-95 是 0.695 对 0.692，Mask mAP50-95 是 0.584 对 0.581，应分开引用，不要混成同一组数。
  - 相对 RoI joint 14/28 的 `final_eval`（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 低 0.013，Box mAP50-95 低 0.029，Mask mAP50 低 0.058，Mask mAP50-95 低 0.051。Boundary IoU（全部 GT，未匹配记 0）为 0.6746，低 0.0719；匹配 44/50，比 14/28 少 2 个。
  - 相对官方 proto 的 `final_eval`（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 低 0.062，Box mAP50-95 低 0.030，Mask mAP50 低 0.072，Mask mAP50-95 低 0.004。Boundary IoU 0.6746，低 0.0417；匹配少 3 个。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重。
  - 一个需要写明的过程事实：第 1 个 epoch 结束时 Box 已是 0.823 / 0.631，Mask 还是 0（mask 头仍接近随机），说明 proto 的检测分支确实迁过来了。全程 Box mAP50 最高出现在 epoch 7（0.832），但那时 Mask 仍是 0，Box mAP50-95 只有 0.597，fitness 不会选它。最终入选的 `best.pt` 并没有把框做到超过 14/28。另外，实验 11 的 Dice+BCE 在同一套很小的验证集上 Box 已到 0.886 / 0.725，所以不要再假设默认 14/28 的框一定系统性差于 proto。Dice+BCE / 加重头 / P2 都没有叠进本次，也不是必须超过的主基线。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `better-box/metrics-betterbox.json` / `eval-protocol/metrics/betterbox.json`）：匹配 44/50，全部 GT 0.6746，仅匹配 0.7666，大实例全部 GT（面积 > 96²，共 30 个，全部匹配）0.7827。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。

  近景裁剪上的 Boundary IoU（全部落入该框的 GT，未匹配记 0；来源 `better-box/summary.json`）：

  | 编号 | 框内 GT 数 | 官方 proto | RoI joint 14/28 | RoI better-box 14/28 |
  | --- | ---: | ---: | ---: | ---: |
  | three-balloons | 3 | 0.841 | 0.847 | 0.843 |
  | right-balloon | 1 | 0.843 | 0.819 | 0.830 |
  | yellow-balloon | 1 | 0.879 | 0.813 | 0.803 |
  | purple-balloon | 1 | 0.881 | 0.869 | 0.880 |
  | puffles-cluster | 7 | 0.663 | 0.659 | 0.533 |
- **可视化观察**（固定 5 个 val 近景，图在 `better-box/aligned/`，从左到右是官方 proto、RoI joint 14/28、本次 better-box；绿=GT 轮廓，蓝=预测 mask/轮廓，可视化 $conf\ge 0.25$）：黄气球上 better-box 的 BIoU 是 0.803，略低于 14/28 的 0.813，仍明显不如 proto 的 0.879，**28 格台阶状棱面还在**，右侧和底部同样能看到棱面。右侧气球数字 0.830，介于 proto 的 0.843 和 14/28 的 0.819 之间，左侧和顶部的棱面没有去掉，并没有变成 proto 那种更圆的轮廓。紫气球数字 0.880，接近 proto 的 0.881、高于 14/28 的 0.869，但左右两侧仍是 14/28 那种切面，不是更圆。three-balloons 上三者几乎持平（0.843 对 14/28 的 0.847 和 proto 的 0.841），三个气球的贴回边缘同样是折线。puffles-cluster 明显变差（0.533 对 14/28 的 0.659 和 proto 的 0.663）：该图 7 个 GT 只匹配 6 个，右上黄色气球有一块涂到旁边的色块，左下 Puffles 气球底部缺了一块，不能把它读成「框好了、边缘就好了」。全 val 匹配数是 44/50，比 14/28 少 2 个、比 proto 少 3 个。总体上看，框并没有在 `best.pt` 上变得更好，贴回边缘也没有跟着变顺。
- **结论**：只用官方 proto balloon 权重里对得上的 backbone / detect 初始化默认 14/28 RoI，再按共用协议联合训练 100 epoch（不加 P2、不加重头、不换 Dice+BCE），在这套小验证集上 **没有**把 RoI 路径自己的框做到超过 joint 14/28，Mask mAP 和全量 Boundary IoU 也都更低。第 1 个 epoch 的 Box 已经不差，说明迁移是成功的，但和随机初始化的 mask 头一起再训 100 epoch 之后，入选的 `best.pt` 并没有保住或放大这个优势。近看大气球时，**14/28 贴回带来的台阶状棱面没有去掉**；挤在一起的 puffles 还更差。一次只改这一条的结论是：从 proto 迁检测权重本身不够解决近景锯齿，也不能保证最终框更好。不要和 P2、加重头、Dice+BCE 混在下一次实验里。验证集只有 13 张 / 50 实例，不要把这些差距读得过重。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-roi-better-box/runs/segment/balloon-roi-better-box/weights/best.pt`
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-roi-better-box/runs/segment/balloon-roi-better-box/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/better-box/`（`train.log`、`eval.log`、`transfer-log.json`、`init-from-proto.pt`、`metrics-betterbox.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：`train_balloon_roi_better_box.py`（默认 yaml 未改）。分支 `cursor/yolo26-roi-better-box`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `betterbox` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9 的 `p2-roi/`、实验 10 的 `heavy-head/`、实验 11 的 `dice-bce/` 对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `better-box/`）

## 实验 13. 只提高官方 proto 分辨率：4× P3，约 320×320（`balloon-proto-hires`）

- **日期（Asia/Shanghai）**：2026-11-27 03:20 在 bogon 上从 PR #2 的 `68d97f407` 新建 worktree 并开始训练，03:40 结束 100 epoch（用时 0.332 小时，约 20 分钟）。随后发现训练过程中的 Mask mAP 接近 0，是评测路径把原型图分辨率写死成 `imgsz/4` 所致，不是模型没学到 mask。修正该路径后，于 03:44 对 `best.pt` / `last.pt` 重跑 `model.val()`，03:45 按实验 8 的协议补算 Boundary IoU 并写出近景对照图。
- **相对上一基线改了什么**：待办「混合方案：官方 proto 出大轮廓、RoI 补细节；或只提高 proto 分辨率」里，**本次只做后一种**，没有做 proto+RoI 混合拼细节。只把官方 `Segment26` / `Proto26` 的原型图分辨率提高一档，不加 RoI、P2、加重头、Dice+BCE，也不用 better-box 的权重。
  - 真正控制预测分辨率的旋钮不是训练参数 `mask_ratio`。`default.yaml` 写得很清楚：`mask_ratio` 只是训练标签的下采样比，「does not change predicted mask resolution」。默认 4 和约 $160\times 160$ 对得上，只是因为官方 `Proto26` 在 P3（步长 8，imgsz=640 时为 $80\times 80$）上做 2× `ConvTranspose2d`，输出正好是 $160\times 160$，同时标签被下采样到 $640/4=160$。
  - 本次把 `Proto26` 的上采样从 2× 换成 4×（`ConvTranspose2d(k=4, s=4)`），P3 $80\times 80$ 变成 $320\times 320$。默认 `yolo26-seg.yaml` 没有改，另写 `yolo26n-seg-proto-hires.yaml`，头模块换成 `Segment26HiRes`。
  - 同时把 `mask_ratio` 设为 2，让训练 GT 也是 $320\times 320$。若只改 `mask_ratio`、不改上采样，网络仍输出 160，损失里还会把 proto 双线性拉到 320，预测分辨率并没有提高；若只改上采样、`mask_ratio` 仍是 4，损失会把 320 的 proto 再降回 160，等于白做。
- **训练设定**：与实验 3（官方 proto）对齐。模型是官方 `Segment26` proto 路径的高分辨率变体（不是 RoI），从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`），batch 8，imgsz 640，device mps，workers 0，`PYTORCH_ENABLE_MPS_FALLBACK=1`，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。输出写到本 worktree 的 `runs/segment/balloon-proto-hires/`，没有写进 `/Users/figo/cv/yolohub/runs/`。320 分辨率下 batch 8 峰值显存约 10.8G，没有降 batch，也没有改 imgsz。加载权重时 `Transferred 708/844`，改 nc 后 `Transferred 830/844`；4× 上采样层形状对不上预训练的 2× 核，这一层是随机初始化。脚本：`train_balloon_proto_hires.py`。
- **指标**（balloon val，13 张 / 50 实例）：
  - 训练过程里打印的 Mask mAP 接近 0（`best.pt` 当时的 `final_eval` 是 Box 0.878 / 0.742，Mask $2.38\times 10^{-5}$ / $4.76\times 10^{-6}$），**这组 Mask 数字作废**。原因是官方 `val.py` 用 `4 * proto` 反推输入尺寸、GT 按 `imgsz//4` 对齐，这只对默认 160 的 proto 成立；320 的 proto 在矩形 letterbox（例如 448×640）上会对错位置。`best.pt` 是在 Mask 项几乎为 0 时按框为主的 fitness 选出来的。
  - 修正评测路径后（按 P3 上采样倍数取 2 或 4，不再写死 4），对同一批权重重跑 `model.val()`（`batch=8`、`imgsz=640`、`device=mps`、`workers=0`）。来源：`proto-hires/final_eval_fixed.log` 中 `FINAL hires-best` / `FINAL hires-last` 行。
    - `best.pt`：`Box 0.870734 / 0.735679`，`Mask 0.834953 / 0.549535`，写成三位是 Box 0.871 / 0.736，Mask 0.835 / 0.550。
    - `last.pt`（仅作对照，不是主列）：Box 0.871 / 0.717，Mask 0.847 / 0.557。Mask 略好于入选的 `best.pt`，与「入选时 Mask 项无效」一致。
  - 同一套修正代码对官方 proto（`mask_ratio=4`，160×160）做了 sanity 重评：Box 0.881 / 0.721，Mask 0.851 / 0.581，和实验 3 记录的 0.879 / 0.722、0.848 / 0.585 差约 0.002–0.004。**总表里官方 proto 的旧数字没有改。**
  - 相对官方 proto 的记录值（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：`best.pt` 的 Box mAP50 低 0.008，Box mAP50-95 高 0.014，Mask mAP50 低 0.013，Mask mAP50-95 低 0.035。Boundary IoU 0.6970，低 0.0193；匹配 46/50，少 1 个。
  - 相对 RoI joint 14/28（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 高 0.041，Box mAP50-95 高 0.015，Mask mAP50 高 0.001，Mask mAP50-95 低 0.082。Boundary IoU 低 0.0495；匹配数相同。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `proto-hires/metrics-protohires.json` / `eval-protocol/metrics/protohires.json`，权重是 `best.pt`）：匹配 46/50，全部 GT 0.6970，仅匹配 0.7576，大实例全部 GT（面积 > 96²，共 30 个，全部匹配）0.7780。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。近景裁剪上：黄气球 0.889（官方 proto 0.879，14/28 0.813），右侧气球 0.876（0.843 / 0.819），紫气球 0.913（0.881 / 0.869），三个气球 0.861（0.841 / 0.847），puffles 簇 0.635（0.663 / 0.659）。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，对齐官方 proto（ratio=4）和 RoI joint 14/28。图在 `proto-hires/aligned/`。
  - 黄气球、右侧气球、紫气球这些近景大目标上，320 proto 的边缘和官方 160 proto 一样圆，没有 14/28 贴回的台阶状棱面；蓝线往往更贴绿线，这三张的 Boundary IoU 也略高于官方 proto。
  - puffles 簇上 320 proto 没有明显更顺，局部还有粘连和缺口，这张的 Boundary IoU 略低于官方 proto（0.635 对 0.663）。
- **结论**：只把官方 proto 分辨率从约 160 提到约 320，近看大气球时边缘仍然圆，没有把 14/28 那种台阶加回来，也没有明显比默认 160 proto 更锯齿。全 val 上的 Mask mAP 和全部 GT 的 Boundary IoU 并没有超过官方 proto；挤在一起的小目标还略差。验证集只有 13 张 / 50 实例，加上 `best.pt` 是在 Mask 项无效时按框选的，不要把总表差距读得过重。一次只改这一条的结论是：提高官方 proto 分辨率能保住「大气球更圆」的观感，但单靠提一档分辨率，还不能在这套小验证集上稳定超过默认 proto。本次没有做 proto+RoI 混合，也不要把 P2、加重头、Dice+BCE、better-box 叠进下一次。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-proto-hires/runs/segment/balloon-proto-hires/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-proto-hires/runs/segment/balloon-proto-hires/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/proto-hires/`（`train.log`、`final_eval_fixed.log`、`eval.log`、`metrics-protohires.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：`yolo26n-seg-proto-hires.yaml`、`train_balloon_proto_hires.py`（默认 `yolo26-seg.yaml` 未改）。为了让 320 proto 的 Mask mAP 能按官方同一口径算出来，还在本 worktree 里把 `val.py` / `process_mask_native` 的写死倍数 4 改成按上采样倍数推断。分支 `cursor/yolo26-proto-hires`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `protohires` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9–12 的对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `proto-hires/`）

## 实验 14. 补数据和增强：Copy-Paste 与偏向近景/大目标的 scale（`balloon-data-aug`）

- **日期（Asia/Shanghai）**：2026-11-27 15:06 在 bogon 上从 PR #2 的 `68d97f407` 新建 worktree 并开始训练，15:20 结束 100 epoch（用时 0.227 小时，约 14 分钟）。15:24 按实验 8 的协议补算 Boundary IoU 并写出近景对照图。
- **相对上一基线改了什么**：待办「补数据和增强（Copy-Paste，更多近景、大目标）」这一项。**只改训练增强，不改模型结构，也不改验证集。** 对照基线是实验 3 的官方 YOLO26-seg proto（`yolo26n-seg.yaml` / `Segment26`，约 $160\times 160$ 原型图），不是 RoI 头。没有加 P2、不加重头、不换 Dice+BCE、不用 better-box 权重、不用 320 proto，也没有做 proto+RoI 混合。
  - 官方 proto 那次（`balloon-proto-seg/args.yaml`）已经开了 mosaic=1.0、`close_mosaic=10`、HSV、左右翻转和 `scale=0.5`（即在 $[0.5, 1.5]$ 上均匀采样），但 `copy_paste=0.0`，`copy_paste_mode=flip`，`mixup=0.0`。
  - 本次把 Ultralytics 已有的 Copy-Paste 打开：`copy_paste=0.5`，`copy_paste_mode=mixup`（从另一张训练图粘贴实例，即 Ghiasi et al. 那类跨图 Copy-Paste；`p=0.5` 既是触发概率，也是在 IoA$<0.30$ 的可用实例里粘贴的比例）。
  - 近景/大目标没有另做离线裁剪，也没有从网上抓新照片。用的是官方已支持的 `scale` 元组：从 `0.5` 改为 `(0.8, 2.0)`，也就是把随机仿射缩放从 $[0.5, 1.5]$ 改成更偏向放大的 $[0.8, 2.0]$。`RandomPerspective` 在缩放到 `imgsz=640` 时等价于随机近景裁剪。其余增强保持原样（mosaic=1.0，`close_mosaic=10`，mixup=0.0 等）。验证集仍是原来的 13 张 / 50 实例，未增强、未替换、未混入新图。训练集仍是原来的 61 张 Matterport balloon 图，只在训练时做上述在线增强。
- **训练 / 推理设定**：同共用协议，并与实验 3 对齐。模型是官方 `yolo26n-seg.yaml` / `Segment26`，从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`），batch 8，imgsz 640，device mps，workers 0，`PYTORCH_ENABLE_MPS_FALLBACK=1`，`mask_ratio=4`，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。输出写到本 worktree 的 `runs/segment/balloon-data-aug/`，没有写进 `/Users/figo/cv/yolohub/runs/`。加载后确认头仍是 `Segment26` / `Proto26`，2× 上采样，原型图 $160\times 160$。脚本：`train_balloon_data_aug.py`。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.917  0.68  0.762  0.635  0.917  0.68  0.772  0.525`，即 Box 0.762 / 0.635，Mask 0.772 / 0.525（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `data-aug/train.log`）。日志同时写有 `100 epochs completed in 0.227 hours`。训练过程中的 Mask mAP 正常（没有出现实验 13 那种接近 0 的情况）；本次是默认 160 proto，评测路径没有把原型图写死成错误分辨率，因此没有另做修正后重评。
  - `results.csv` 按常见 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）选出的最佳是 **epoch 82**：Box 0.76260 / 0.63502，Mask 0.77196 / 0.52677（累计 667.920 秒）。与 `final_eval` 三位小数相比，Mask mAP50-95 是 0.527 对 0.525，应分开引用，不要混成同一组数。
  - 相对官方 proto 的 `final_eval`（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 低 0.117，Box mAP50-95 低 0.087，Mask mAP50 低 0.076，Mask mAP50-95 低 0.060。Boundary IoU（全部 GT，未匹配记 0）为 0.6494，低 0.0669；匹配 43/50，比官方 proto 少 4 个。
  - 相对 RoI joint 14/28 的 `final_eval`（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 低 0.068，Box mAP50-95 低 0.086，Mask mAP50 低 0.062，Mask mAP50-95 低 0.107。Boundary IoU 0.6494，低 0.0971；匹配少 3 个。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重。
  - 本次 Boundary IoU（同一协议，原图像素、$d = \mathrm{round}(0.02 \times \text{图像对角线})$，来源 `data-aug/metrics-dataaug.json` / `eval-protocol/metrics/dataaug.json`，权重是 `best.pt`）：匹配 43/50，全部 GT 0.6494，仅匹配 0.7552，大实例全部 GT（面积 $> 96^2$，共 30 个，全部匹配）0.7782。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。近景裁剪上：黄气球 0.847（官方 proto 0.879，14/28 0.813），右侧气球 0.819（0.843 / 0.819），紫气球 0.865（0.881 / 0.869），三个气球 0.839（0.841 / 0.847），puffles 簇 0.627（0.663 / 0.659）。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，左为官方 160 proto，中为 RoI joint 14/28，右为本次 data-aug proto。图在 `data-aug/aligned/`。
  - 黄气球、右侧气球、紫气球这些近景大目标上，本次增强后的官方 proto 边缘仍然圆，没有 14/28 贴回的台阶状棱面。黄气球的蓝线比官方 proto 略松（0.847 对 0.879），但仍明显比 14/28 更圆；右侧气球数字与 14/28 相同（0.819），观感却仍是圆边，只是轮廓比官方 proto（0.843）略往里收。
  - 三个气球那张也是圆边，和官方 proto 接近（0.839 对 0.841）。puffles 簇上边缘仍大体是圆的，没有 14/28 那种棱面，但贴合和完整性不如官方 proto（0.627 对 0.663），和全 val 匹配从 47 降到 43 的方向一致。
- **结论**：只在官方 proto 上打开跨图 Copy-Paste，并把 scale 改成更偏向近景/大目标，近看大气球时边缘仍然圆，没有引入 14/28 那种台阶。但全 val 上的框、Mask mAP 和全部 GT 的 Boundary IoU 都明显低于默认官方 proto，也低于 14/28；匹配更少，近景数字也没有超过默认 160 proto。验证集只有 13 张 / 50 实例，不要把总表差距读得过重。一次只改这一条的结论是：这套 Copy-Paste + 偏向放大的 scale 配方，单独还不能在这套小验证集上超过默认 proto，也对不了 14/28 近景锯齿（本次本来就没有改 RoI 头）。没有把这项和 P2、加重头、Dice+BCE、better-box 或 320 proto 叠在一起。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-data-aug/runs/segment/balloon-data-aug/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-data-aug/runs/segment/balloon-data-aug/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/data-aug/`（`train.log`、`eval.log`、`metrics-dataaug.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：`train_balloon_data_aug.py`（默认 `yolo26-seg.yaml` 未改，只改训练参数）。分支 `cursor/yolo26-data-aug`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `dataaug` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9–13 的对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `data-aug/`）

## 实验 15. MaskIoU 质量分支：默认 RoI 14/28 上加 Mask Scoring R-CNN 式打分（`balloon-roi-maskiou`）

- **日期（Asia/Shanghai）**：2026-11-27 16:14 起在 bogon 上从 PR #2 的 `68d97f407` 新建 worktree 并实现分支。第一次启动因误用了后来 P2 worktree 才有的 `_det_features` 接口，在建图时立刻失败，已改回 68d97f407 默认 RoI 的接口，没有留下半截训练。16:22 重新开始 100 epoch，16:35 结束（用时 0.221 小时，约 13 分钟）。16:42 按实验 8 的协议补算 Boundary IoU 并写出近景对照图。进程 50496 是这次成功的训练，中途没有重启或重开第二份训练。
- **相对上一基线改了什么**：待办「MaskIoU 质量分支（主要用于排序和指标，对近看锯齿帮助可能有限）」这一项。**只加质量分支，不改 mask 网格，也不叠前面的改动。** 对照基线是实验 4 的默认 RoI joint 14/28，同时对照实验 3 的官方 proto。没有加 P2、不加重头、不换 Dice+BCE、不用 better-box 或 data-aug 的权重，网格仍是 14/28，仍用 P3/P4/P5。
  - 新头 `Segment26RoIMaskIoU` 继承默认 `Segment26RoI`。mask 头仍是两个 3×3 卷积加 2× 上采样，输出 $28\times 28$ logits。另外加了一个小的 MaskIoU 头：把 RoI 特征（$14\times 14$）和预测 mask（先 sigmoid，再池化到 $14\times 14$）拼接，经过两个 3×3 卷积、全局平均池化和一层全连接，输出 $[0,1]$ 的预测 IoU。这遵循 Mask Scoring R-CNN（Huang et al., CVPR 2019）的思路。
  - 训练时，mask 仍只用原来的 BCE。MaskIoU 目标是二值化后的预测 mask（阈值 0.5）与同一 GT 裁剪的实际 IoU，损失是 L2（MSE），增益 1.0，不乘 `hyp.box`。送入 MaskIoU 头的特征与预测 mask 都 `detach`，因此这项损失只训质量分支，不回头改 mask 像素或 FPN 投影。该项只加在有 `roi_feats` 的一对一分支上。
  - 推理时，YOLO26 仍是 NMS-free / 一对一：检测头先按分类分数做 top-$k$（`max_det=300`）并得到 mask logits，然后质量分支给出 $\widehat{\mathrm{IoU}}$，把框的分数改成 $\mathrm{score}'=\mathrm{score_{cls}}\times\widehat{\mathrm{IoU}}$，再按新分数降序重排。端到端路径上的后处理只按置信度过滤、不再做 IoU NMS，因此重排会影响随后的 `max_det` 截断、可视化顺序，以及用这些分数计算的 mAP，也就会影响 `best.pt` 的选择。**它不改变贴回的 mask 像素本身。** 评测和近景图仍按实验 8：`retina_masks=True`，指标用 `conf=0.001`，近景可视化用 $\mathrm{conf}\ge 0.25$。
- **训练 / 推理设定**：同共用协议，并与实验 4 对齐。模型是 `yolo26n-seg-roi-maskiou.yaml` / `Segment26RoIMaskIoU`，从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`），batch 8，imgsz 640，device mps，workers 0，`PYTORCH_ENABLE_MPS_FALLBACK=1`，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。增强与官方 / joint 默认相同（`copy_paste=0.0`，`scale=0.5`）。输出写到本 worktree 的 `runs/segment/balloon-roi-maskiou/`，没有写进 `/Users/figo/cv/yolohub/runs/`。加载权重时 `Transferred 708/760`，改 nc 后 `Transferred 748/760`；MaskIoU 头是新建的，对不上预训练层。脚本：`train_balloon_roi_maskiou.py`。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.989  0.54  0.745  0.642  0.805  0.62  0.742  0.556`，即 Box 0.745 / 0.642，Mask 0.742 / 0.556（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `maskiou/train.log`）。日志同时写有 `100 epochs completed in 0.221 hours`。训练过程中的 Mask mAP 正常，没有出现实验 13 那种接近 0 的情况，因此没有另做修正后重评。
  - `results.csv` 按常见 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）选出的最佳是 **epoch 91**：Box 0.74460 / 0.64233，Mask 0.74211 / 0.55565（累计 738.786 秒）。与 `final_eval` 三位小数一致（Mask mAP50-95 0.556 对 0.55565），两者仍分开引用。
  - 相对 RoI joint 14/28 的 `final_eval`（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 低 0.085，Box mAP50-95 低 0.079，Mask mAP50 低 0.092，Mask mAP50-95 低 0.076。Boundary IoU（全部 GT，未匹配记 0）为 0.6384，低 0.1081；匹配 40/50，比 14/28 少 6 个。`final_eval` 里框的 Recall 是 0.54、Precision 是 0.989，比 14/28 更偏「检得少、更准」，和匹配数下降一致。
  - 相对官方 proto 的 `final_eval`（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 低 0.134，Box mAP50-95 低 0.080，Mask mAP50 低 0.106，Mask mAP50-95 低 0.029。Boundary IoU 0.6384，低 0.0779；匹配少 7 个。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重。
  - 本次 Boundary IoU（同一协议，原图像素、$d = \mathrm{round}(0.02 \times \text{图像对角线})$，来源 `maskiou/metrics-maskiou.json` / `eval-protocol/metrics/maskiou.json`，权重是 `best.pt`）：匹配 40/50，全部 GT 0.6384，仅匹配 0.7980，大实例全部 GT（面积 $> 96^2$，共 30 个，匹配 28 个）0.7669。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。近景裁剪上：黄气球 0.835（官方 proto 0.879，14/28 0.813），右侧气球 0.841（0.843 / 0.819），紫气球 0.870（0.881 / 0.869），三个气球 0.860（0.841 / 0.847），puffles 簇 0.576（0.663 / 0.659）。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，左为官方 160 proto，中为 RoI joint 14/28，右为本次 MaskIoU。图在 `maskiou/aligned/`。
  - 黄气球、右侧气球、紫气球这些近景大目标上，本次仍然是 14/28 贴回的台阶状棱面，并没有变成官方 proto 那种圆边。黄气球和右侧气球的 Boundary IoU 略高于 14/28（0.835 对 0.813，0.841 对 0.819），但仍低于或接近官方 proto（0.879、0.843）；紫气球与 14/28 几乎一样（0.870 对 0.869）。三个气球那张数字还略好（0.860 对 0.847 / 0.841），观感仍是棱面。
  - puffles 簇上棱面还在，贴合和完整性更差（0.576 对 proto 0.663、14/28 0.659），和全 val 匹配从 46 降到 40 的方向一致。
- **结论**：在默认 RoI 14/28 上加 MaskIoU 质量分支，可以把预测 mask 质量融进一对一分数并用于排序，从而影响 mAP 和 `best.pt` 的选择，但**不改变近景贴回的台阶**。全 val 上的框、Mask mAP 和全部 GT 的 Boundary IoU 都低于 joint 14/28 和官方 proto，主要是匹配更少、召回更低。近景大气球的棱面还在，个别裁剪数字略好于 14/28，也去不掉锯齿。验证集只有 13 张 / 50 实例，不要把总表差距读得过重。一次只改这一条的结论，和待办里的预判一致：这一支主要用于排序和指标，对近看锯齿帮助有限；单独加上去，还不能在这套小验证集上超过默认 14/28。没有把这项和数据增强、P2、加重头、Dice+BCE、better-box 或 320 proto 叠在一起。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-maskiou/runs/segment/balloon-roi-maskiou/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-maskiou/runs/segment/balloon-roi-maskiou/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/maskiou/`（`train.log`、`eval.log`、`metrics-maskiou.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：`yolo26-seg-roi-maskiou.yaml`、`train_balloon_roi_maskiou.py`（默认 `yolo26-seg-roi.yaml` 未改）。分支 `cursor/yolo26-roi-maskiou`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `maskiou` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9–14 的对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `maskiou/`）


## 实验 16. Cascade：先精修框再出 mask（`balloon-roi-cascade`）

- **日期（Asia/Shanghai）**：2026-11-27 17:40（训练结束；评测与近景约 17:47）
- **相对上一基线改了什么**：在默认 `Segment26RoI`（P3/P4/P5，`roi_size=14`，`mask_size=28`，轻量两层 3×3 mask 头，BCE，从 `yolo26n.pt` 初始化）上，只加一个二阶段框精修头。一阶段仍是 YOLO26 的 NMS-free 一对一头：先按一阶段分类分数取 top-k，再用一阶段框做 RoIAlign（复用已有 P3/P4/P5 投影与同样的 FPN 层选择规则），由一个小 refine 头预测 Fast R-CNN 式偏移 $(t_x, t_y, t_w, t_h)$，得到精修框。训练时 mask 的 BCE 用精修后的框来裁 GT、预测并计算；推理时上报的框和 `paste_roi_masks` 贴回都用精修框。refine 头最后一层零初始化，训练开始时精修框约等于一阶段框。没有叠 MaskIoU、实验 14 的 Copy-Paste / 大 scale、P2、加重头、Dice+BCE、proto detect 初始化、28/56 或 PointRend。实现走 PR #2 原始 RoI API（`Detect.forward`、`self.stride.tolist()`），没有调用 P2 worktree 才有的 `_det_features` / `p2_fuse`。
- **关于「放在框有改善之后」的保留**：待办原注是把 Cascade 放在框有改善之后再做。按你的要求仍把这一项做完，但必须写清：实验 12（better-box，用官方 proto 的 detect 权重初始化默认 14/28 RoI）并没有把框做更好（`best.pt` final_eval 的 Box 为 0.817 / 0.692，低于默认 RoI 14/28 的 0.830 / 0.721）。本次是独立对照，不依赖一条「更好的框」基线。本次自己的 Box 相对 joint 14/28 也是喜忧参半（mAP50 高 0.015，mAP50-95 低 0.016），并不能当成已经先把框做更好了。
- **训练 / 推理设定**：同共用协议。100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`，momentum=0.9），**实际 batch 为 8**（成功那次 `args.yaml` 写 `batch: 8`，进度条为 `8/8`），imgsz 640，device mps，`PYTORCH_ENABLE_MPS_FALLBACK=1`，workers 0，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`，从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化。训练时 TAL 分配和一阶段 box / cls / L1 不变；refine 头只对 TAL 正样本做 RoIAlign，并用 CIoU 监督精修框（gain 与 box 项相同）；mask 损失在精修框上计算，精修框对此项 detach，不让 mask 损失去推框。推理保持 NMS-free：top-k 仍用一阶段分类分数，然后精修、再出 mask。没有移植 Detectron2。
- **第一次启动**：先做了干跑 infer（`(1, 300, 6)` 框、`(1, 300, 28, 28)` mask，有限值）和 train-mode forward，通过后再开训。第一次启动时，refine 对每张图全部约 8400 个一对一锚点做 RoIAlign。日志出现 `WARNING ⚠️ MPS out of memory with batch=8. Reducing to batch=4 and retrying (1/3)`，随后卡在进度 `0/8`（约 3 分钟，采样栈停在 MPS `nonzero` / `waitUntilCompleted`）。该次没有写出可用权重。修复为只对 TAL 正样本精修后，删除不完整 run，清洁重跑。成功那次**没有**再降 batch，自始至终是 batch=8。第一次卡住的日志保存在 `cascade/train.first-hang.log`。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.835  0.74  0.845  0.705  0.842  0.74  0.827  0.609`，即 Box 0.845 / 0.705，Mask 0.827 / 0.609（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `cascade/train.log`）。日志同时写有 `100 epochs completed in 0.330 hours`。训练过程中的 Mask mAP 从约第 11 轮起恢复正常，没有出现实验 13 那种接近 0 的情况，因此没有另做修正后重评。
  - `results.csv` 按 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）最佳为第 87 轮：Box 0.844 / 0.703，Mask 0.820 / 0.608。与 `final_eval` 接近但不相同，主表只用 `final_eval`。
  - 相对官方 proto（Box 0.879 / 0.722，Mask 0.848 / 0.585）：Box mAP50 低 0.034，Box mAP50-95 低 0.017；Mask mAP50 低 0.021，Mask mAP50-95 高 0.024。
  - 相对 RoI joint 14/28（Box 0.830 / 0.721，Mask 0.834 / 0.632）：Box mAP50 高 0.015，Box mAP50-95 低 0.016；Mask mAP50 低 0.007，Mask mAP50-95 低 0.023。
  - Boundary IoU（实验 8 口径，Cheng et al. CVPR 2021，全部 50 个 GT，未匹配记 0）：全部 GT 0.7416（表内三位小数 0.742），匹配 46/50，仅匹配 0.8061，大物体（30 个 GT，全部匹配）0.8290。相对 joint 14/28 的全部 GT 0.7465、匹配 46/50，略低约 0.005；高于官方 proto 的 0.7163（47/50）。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），左为官方 160 proto，中为 RoI joint 14/28，右为本次 Cascade。图在 `cascade/aligned/`。裁剪内全部 GT 的 Boundary IoU：yellow 0.855（proto 0.879 / 14/28 0.813），right 0.851（0.843 / 0.819），purple 0.912（0.881 / 0.869），three-balloons 0.882（0.841 / 0.847），puffles 0.555（0.663 / 0.659）。近看大气球时，Cascade 仍然是 14/28 的台阶状棱面，没有变成官方 proto 那样圆的轮廓；若干单球裁剪的数字好于默认 14/28，个别甚至高于 proto，但棱面还在。挤在一起的 puffles 明显更差，右下角有更乱的重叠/漏贴。
- **结论**：在默认 RoI 14/28 上先精修框、再用精修框出 mask 并贴回，可以在部分大气球近景上把贴合做得稍好一点，但**去不掉 28 格贴回带来的台阶状棱面**。全 val 上 Mask mAP50-95 和全部 GT 的 Boundary IoU 都没有超过 joint 14/28，框也不是全面更好；挤在一起的实例还更差。这是一次独立对照：实验 12 没有提供更好的框基线，本次也没有先把框做稳再叠别的改动。一次只改这一条，还不能当成解决近景锯齿的办法。验证集只有 13 张 / 50 实例，不要把总表差距读得过重。没有把这项和 MaskIoU、数据增强、P2、加重头、Dice+BCE、better-box 或 320 proto 叠在一起。没有接着开 imgsz、反向混合或等值线解码。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-roi-cascade/runs/segment/balloon-roi-cascade/weights/best.pt`
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-roi-cascade/runs/segment/balloon-roi-cascade/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/cascade/`（`train.log`、`train.first-hang.log`、`eval.log`、`metrics-cascade.json`、`summary.json`、`aligned/`、`crops/`）
  - 配置与代码：`yolo26-seg-roi-cascade.yaml`、`train_balloon_roi_cascade.py`（默认 `yolo26-seg-roi.yaml` 未改）。分支 `cursor/yolo26-roi-cascade`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `cascade` 方法；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9–15 的对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `cascade/`）

## 评测与标注检查（2026-11-27）

这不是一次新的训练实验，没有新的实验编号，也**没有改**实验 8 的 `eval-protocol/aligned/`、`eval-protocol/metrics/summary.json`（该文件仍是 2026-11-27 00:51 Asia/Shanghai 的原件），没有改总表里已有的 Box / Mask mAP。本轮只补标注检查、把大物体/近景质量写成可复用指标，并核对 `retina_masks` 与 proto 评测倍数。日期均为 Asia/Shanghai。

### 1. 训练集标注边缘

- **范围**：Matterport balloon-seg **训练集**，61 张 / 255 个实例。只检查已有多边形的边缘质量，没有穷尽「图里还有没有漏标的气球」，也**没有改写任何 label 文件**。
- **产物**：`label-audit/audit_train_labels.py`，`inventory.json`，全图叠加 `overlays/` 与缩小版 `overlays-sm/`，大实例裁剪 `large-crops/`（164 张），总览 `sheets/`，抽查接触页 `review/`。书面结论另见 `label-audit/结论.md`。
- **尺度分箱**（与下文评测协议相同，COCO 口径、原图 GT mask 面积）：small 9（< 32²）、medium 82、large 164。
- **自动旗标**（启发式，不是自动判定「坏标注」）：92 个实例、25 张图被打了至少一旗。计数：`low_compactness` 59（仅 large 且紧致度 < 0.70）、`low_convexity` 45（仅 large 且凸度 < 0.92）、`touches_border` 37、`tiny_instance` 9（即全部 small）、`large_but_coarse_polygon` 6（large 且顶点 < 16）、`self_intersects` 3、`empty_mask` 0、`very_few_vertices` 0（最少 8 个顶点）。凸度偶有略大于 1，是栅格化误差，不是反向 mask。
- **目视结论**：
  - 整体可用。近景大气球（如 `2385899600`、`126700562`、`2685563244`、`3646097131`、`12288446656`、`17156759330`）轮廓跟得上，没有大面积错位、空 mask 或系统性翻转移位。
  - 真正影响近景/边缘指标的，是 **GT 本身是折线近似**。即使得分没被打成 `large_but_coarse` 的大气球，常用 28–48 个顶点，放大后仍能看到棱面。自动旗标偏严（只抓顶点 < 16 的 6 例，多出现在挤在一起或贴边的实例，如 `4955354786` #3 / #6 / #18、`351678851` #0 / #3、`120853323` #15）。
  - `touches_border` 37 例多数是物体被裁出画幅，多边形贴着图像边界走，不是标错。`low_compactness` / `low_convexity` 很多来自遮挡、手持、气球簇的真实凹陷，不能当成坏标注清掉。
  - `self_intersects` 3 例里，`15717689633` #4 和 `5253122239` #2 是多边形中段重复顶点造成的假阳性；`120853323` #4 是约 10 px 的回描尖刺，局部退化，不是大范围交叉。
  - 9 个 tiny 实例面积都 < 1024，边缘质量无法认真评价。
- **要不要先修标注再训**：不必。不建议在这套数据上自动重写多边形，也不必为了边缘折线先停后续训练。但解释近景 Boundary IoU、HD95 时，要把 GT 折线棱面当成上限和干扰：模型若预测更圆的轮廓，可能被折线 GT 扣分。若以后有工业量测或更严的边缘指标，再单独加密大气球顶点。

### 2. 大物体 / 近景质量指标

- **协议**（可复用）：`eval-protocol/scale_bins.py`，`eval-protocol/run_scale_metrics.py`。报表：`eval-protocol/metrics/scale-stratified.json`、`scale-stratified.md`。
- **口径**：balloon-seg val，13 张 / 50 实例，原图像素。预测用已有 `eval-protocol/preds/`（`predict(retina_masks=True, conf=0.001, iou=0.7, imgsz=640)`），本轮只在 CPU 上算指标，没有重新推理，也没有动 MPS。匹配仍是贪心一对一 Mask IoU ≥ 0.5，未匹配 GT 的 Boundary IoU 记 0。Boundary IoU 仍是 Cheng et al. CVPR 2021 Eq. 1，内边缘带，`d = max(1, round(0.02 × 图像对角线))`（按全图，不按实例）。尺度分箱按 **GT mask 原图面积**：small < 1024，medium 1024–9216，large > 9216；与实验 8 的 large 列兼容（val 上 large = 30 / 50）。HD95 / ASSD 只在匹配成功的实例上、用同一条 Boundary 像素带，单位是像素；未匹配不编造距离。HD95 是两个单方向 95 分位 Hausdorff 的较大值，ASSD 是双向最近邻距离的平均。本集没有尺寸测量真值，这两项只描述轮廓偏差。近景沿用 `crops.json` 五张固定裁剪，报裁剪内全部 GT 的 Boundary IoU。本轮对照方法：官方 proto、RoI joint 14/28、RoI 加重头 14/28（与实验 8 主对照一致；没有为这次重跑 9–16 的预测）。
- **val 实例规模**：small 2、medium 18、large 30。验证集仍然很小，small 只有 2 个，不能当正式结论用，只一并汇报。

全 val 按尺度（四舍五入到 3 位）：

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
| RoI 加重头 14/28 | all | 50 | 46 | 0.920 | 0.768 | 0.835 | 3.912 | 0.453 |
| RoI 加重头 14/28 | small | 2 | 1 | 0.500 | 0.280 | 0.560 | 4.147 | 0.663 |
| RoI 加重头 14/28 | medium | 18 | 15 | 0.833 | 0.656 | 0.787 | 7.063 | 0.837 |
| RoI 加重头 14/28 | large | 30 | 30 | 1.000 | 0.868 | 0.868 | 2.329 | 0.254 |

固定近景裁剪（裁剪内全部 GT 的 Boundary IoU）：

| 裁剪 | n_GT | 官方 proto | RoI joint 14/28 | RoI 加重头 14/28 |
| --- | ---: | ---: | ---: | ---: |
| three-balloons | 3 | 0.841 | 0.847 | 0.881 |
| right-balloon | 1 | 0.843 | 0.819 | 0.832 |
| yellow-balloon | 1 | 0.879 | 0.813 | 0.827 |
| purple-balloon | 1 | 0.881 | 0.869 | 0.880 |
| puffles-cluster | 7 | 0.663 | 0.659 | 0.604 |

- **读数**：三种方法在 30 个 large 实例上都是 30/30 匹配。large 上加重头的 Boundary IoU（0.868）和 HD95（2.33 px）明显好于 joint 14/28（0.825，6.55 px）和官方 proto（0.779，13.10 px）。这与实验 8、10 的全 val 排序一致，但验证集很小，不能外推。固定近景并不单向倒向加重头：`three-balloons` 上加重头最高，但 `right-balloon`、`yellow-balloon` 上官方 proto 更高（与「大气球近景上 proto 更圆」的旧观察一致），`puffles-cluster` 上加重头反而最低。解释这些近景数字时，要连同上节的 GT 折线棱面一起看。
- 全 val 的「全部 GT Boundary IoU」与实验 8 主表同一口径（proto 0.716、roi14 0.746、heavy 0.768），说明这次是在旧预测上加了分层和距离，没有另算一套主列。

### 3. `retina_masks` 与 proto 评测倍数

先核对再改代码。改动只放在隔离 worktree `/Users/figo/cv/yolohub-eval-retina`（detached `68d97f407`），**没有改** `/Users/figo/cv/yolohub`、`yolohub-proto-hires`、`yolohub-imgsz-1024` 或其它已有 worktree，没有 commit / push。

**现有实验实际用了什么**（查了官方 proto、joint 14/28、28/56、加重头、Dice+BCE、better-box、P2、proto-hires、数据增强、MaskIoU、Cascade 的 `args.yaml`）：

- 训练过程中的 val 和结束时的 `trainer.final_eval()`：全部是 `retina_masks: false`。`final_eval` 只改了 `plots` / `compile`，沿用训练 args，不会单独打开它。
- 更关键的是，PR #2 头 `68d97f407` 的 `SegmentationValidator` **根本不读** `retina_masks`。`init_metrics` 只在 `save_json` / `save_txt` / `tile` 时才走 `process_mask_native`，否则用 `process_mask`。因此即使有人把训练 args 改成 True，当时的 val / final_eval 也不会变成高分辨率 mask。
- 非 native 的 proto 路径把倍数写死为 4：`imgsz = [4 * x for x in proto.shape[2:]]`，GT 则 `s // 4`。RoI 的 `_postprocess_roi` 同样写死 `ratio = 4`，把 mask 贴到 `imgsz/4` 的画布上，再和同样下采样的 GT 比。也就是说，**已发表的 Mask mAP（final_eval）是在 letterbox 输入的 1/4 分辨率上比的**（imgsz=640 时即 160×160），不是原图像素。
- 对**官方 2×P3 proto**，结构上 proto 正好是 letterbox 的 1/4（P3 stride 8，再 2× 得到 stride 4），所以 `imgsz/4` 与实际倍数重合；官方 proto 在 imgsz=640 或 1024（1024 时 proto 约 256，仍等于 1024/4）时，这个写死碰巧是对的。实验 13 把 proto 提到 4× / 约 320（`mask_ratio=2`，proto 为 imgsz/2）时就会错：代码仍按 4 倍还原输入尺寸，bbox 缩放到错误的 proto 网格。这与当时「训练期评测写死 `imgsz/4`，不宜当作盖棺结论」的记录一致。`process_mask_native` 里 letterbox 补边也写死了 `4 * mh`，官方 proto 同样碰巧正确，其它倍数必须传入真实 `imgsz`。
- **近景对照 / 实验 8 的 Boundary IoU**：`eval-protocol/run_eval_protocol.py` 已用 `model.predict(..., retina_masks=True, imgsz=640)`，mask 在**原图像素**上。脚本自己也写了：已有 Mask mAP 来自默认 `imgsz/4` 的 final_eval，不能覆盖；Boundary IoU 才是原图分辨率。所以主表 mAP 和近景/BIoU **本来就不是同一分辨率**，这次只是把这一点写清楚。RoI 的 `predict` 在 `retina_masks=True` 时把 RoI mask 贴到原图，这条路径不经过 proto 的 `×4` 假设，官方 proto 的近景预测则走 `process_mask_native`（旧代码对官方 proto 仍碰巧正确）。

**隔离 worktree 里改了什么**（`/Users/figo/cv/yolohub-eval-retina`）：

- `val.py`：`retina_masks=True` 时与 `save_json` 一样走 `process_mask_native`，在 **letterbox 输入分辨率**（不是原图、也不是 imgsz/4）上比 mask；按头里 Proto 上采样 stride 或 `proto_downsample` 推断实际倍数（2×P3 → 4，4×P3 → 2），用 `ratio * proto_hw` 还原 letterbox 尺寸，GT 下采样跟实际 proto 网格走，不再写死 `//4`。
- `ops.process_mask_native`：增加可选 `imgsz=`，默认仍按官方 proto 的 4×，其它倍数必须传入 letterbox 尺寸。
- `predict.py`：`retina_masks=True` 时把 `imgsz=img.shape[2:]` 传进去，避免以后 4× proto 的近景预测再踩 letterbox 假设。
- 该 worktree 的 `default.yaml` 把 `retina_masks` 默认改为 `True`，方便以后在这棵树上做 val / final_eval。已有实验的 `args.yaml` 没有改。
- CPU 单测：`tests/test_eval_retina.py`，8 项通过（不占 MPS），覆盖倍数推断、`retina_masks` 是否被 val 采纳、GT 网格跟 proto 走、以及 letterbox 时 4× proto 必须传真实 `imgsz`。

**没有做的 GPU 项**：本轮后半段 bogon 上已有官方 proto `imgsz=1024` 训练（`train_balloon_proto_imgsz1024.py`）占用 MPS，按要求没有杀进程，也没有用修复后的 worktree 重跑 `final_eval` / `model.val(retina_masks=True)`。因此总表 Mask mAP 仍是旧口径（imgsz/4）。以后要对比高分辨率 val，应在训练空档用 `/Users/figo/cv/yolohub-eval-retina`，显式传入 `retina_masks=True`，并在表里另行注明，不要覆盖实验 8 的 `summary.json`。


## 实验 17. 官方 proto 训练与推理都用 imgsz=1024（`balloon-proto-imgsz-1024`）

- **日期（Asia/Shanghai）**：2026-11-27 18:30 在 bogon 上从 PR #2 的 `68d97f407` 新建隔离 worktree 并开始训练，18:55 结束 100 epoch（用时 0.403 小时，约 24 分钟）。随后对 `best.pt` 按 `retina_masks=True`、imgsz=1024 重跑 `model.val()`，并按实验 8 口径补算 Boundary IoU、写出五张对齐近景。
- **相对上一基线改了什么**：待办第 2 节优先项。只把官方 YOLO26-seg proto（默认 2× 上采样，不是 RoI，也不是实验 13 的 4× proto）的训练和推理输入从 640 提到 1024。头结构仍是 `Segment26` / `Proto26`，P3（步长 8，1024 时为 $128\times 128$）再做 2× `ConvTranspose2d`，原型图约 $256\times 256$。`mask_ratio` 保持官方默认 4，训练标签为 $1024/4=256$，与实际 proto 对齐。没有叠 Copy-Paste / 大 scale、P2、加重头、Dice+BCE、MaskIoU、Cascade、better-box、PointRend，也没有改 `mask_ratio` 或再做 4× proto。
- **训练 / 推理设定**：与实验 3（官方 proto）对齐，只改 imgsz。从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`，momentum=0.9），**实际 batch 为 8**（先试 8，峰值显存约 13.4G，没有 OOM，也没有降 batch），imgsz 1024，device mps，`PYTORCH_ENABLE_MPS_FALLBACK=1`，workers 0，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。输出写到本 worktree 的 `runs/segment/balloon-proto-imgsz-1024/`，没有写进 `/Users/figo/cv/yolohub/runs/`。开训前干跑 infer：加载前后 proto 均为 `(1, 32, 256, 256)`，上采样核为 2×，预训练 2× 层对得上（先 `Transferred 708/844`，改 nc 后 `Transferred 830/844`）。脚本：`train_balloon_proto_imgsz1024.py`。
- **评测口径**：本 worktree 移植了实验 13 的评测路径修正：`val.py` / `process_mask_native` 按 P3 上采样倍数取实际 proto 尺寸，而不是写死 `imgsz/4`。对默认 2× 来说这个倍数恰好等于 4（1024 时 proto 为 256），但仍按实际倍数取值。主表用训练结束时对 `best.pt` 的 `trainer.final_eval()`。训练过程中的 val 仍是共用协议里的 `retina_masks=false`；另外用同一权重、`imgsz=1024`、`batch=8`、`device=mps`、`workers=0` 重跑了 `model.val(retina_masks=True)`，数字几乎相同，见下。Boundary IoU 与近景推理一律 `retina_masks=True`、`imgsz=1024`。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.873  0.88  0.925  0.776  0.9  0.9  0.925  0.724`，即 Box 0.925 / 0.776，Mask 0.925 / 0.724（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `imgsz-1024/train.log`）。日志同时写有 `100 epochs completed in 0.403 hours`。训练过程中的 Mask mAP 正常，没有出现实验 13 那种接近 0 的情况。
  - 同一权重再跑 `model.val()`（`imgsz=1024`，`retina_masks=True` 与 `False` 得到同一组数）：Box $0.924800$ / $0.776381$，Mask $0.924745$ / $0.726334$，写成三位是 Box 0.925 / 0.776，Mask 0.925 / 0.726。与 `trainer.final_eval()` 在 Box 上一致，Mask mAP50-95 高约 0.002。主表仍用训练结束时的 `final_eval`（0.724），以便和前几次实验同一口径；这组重评写在 `imgsz-1024/final_eval.log`。
  - `results.csv` 按 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）最佳为第 95 轮：Box 0.926 / 0.781，Mask 0.926 / 0.719。与 `final_eval` 接近但不相同，主表只用 `final_eval`。
  - 相对官方 proto 640（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 高 0.046，Box mAP50-95 高 0.054；Mask mAP50 高 0.077，Mask mAP50-95 高 0.139。Boundary IoU 0.7999（表内三位小数 0.800），高 0.0836；匹配 49/50，多 2 个。
  - 相对 RoI joint 14/28（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 高 0.095，Box mAP50-95 高 0.055；Mask mAP50 高 0.091，Mask mAP50-95 高 0.092。Boundary IoU 高 0.0534；匹配多 3 个。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重，但这组方向在 mAP、Boundary IoU、匹配数和近景上是一致的。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `imgsz-1024/metrics-imgsz1024.json` / `eval-protocol/metrics/imgsz1024.json`，权重是 `best.pt`，`predict(imgsz=1024, retina_masks=True)`）：匹配 49/50，全部 GT 0.7999，仅匹配 0.8162，大实例全部 GT（面积 > 96²，共 30 个，全部匹配）0.8406。对照用的 proto / 14/28 数字与实验 8 完全相同（0.7163 / 0.7465），没有重算或改写旧值。近景裁剪上：黄气球 0.910（官方 proto 0.879，14/28 0.813），右侧气球 0.863（0.843 / 0.819），紫气球 0.930（0.881 / 0.869），三个气球 0.867（0.841 / 0.847），puffles 簇 0.757（0.663 / 0.659）。
  - 尺度分层（CV-18 协议，GT mask 原图像素面积；写在 `imgsz-1024/scale-metrics.json`，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）本次 2/2 匹配、全部 GT BIoU 0.674（640 proto 与 14/28 都是 0/2）；medium（18 个）17/18 匹配、全部 GT BIoU 0.746（proto 0.691，14/28 0.698）；large（30 个）30/30 匹配、0.841（proto 0.779，14/28 0.825）。仅匹配的 HD95 为 6.074 px（proto 11.554，14/28 6.639），ASSD 为 0.656 px（proto 1.156，14/28 0.645）。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），左为官方 640 proto，中为 RoI joint 14/28，右为本次 proto 1024。图在 `imgsz-1024/aligned/`。近看大气球时，1024 proto 仍然是官方 proto 那种圆边，没有 14/28 贴回的台阶状棱面；蓝线往往比 640 proto 更贴绿线，五张裁剪的 Boundary IoU 也都更高。puffles 簇上 640 proto 和 14/28 都有更明显的缺口或棱面，1024 proto 贴合更好（0.757 对 0.663 / 0.659），局部重叠处仍有一些粘连，但整体比两个基线都清楚。
- **结论**：只把官方默认 2× proto 的训练和推理分辨率从 640 提到 1024，就能在这套小验证集上同时抬高 Mask mAP、全部 GT 的 Boundary IoU 和近景贴合，并且保住「大气球更圆」的观感，没有把 14/28 那种台阶加回来。它也超过了默认 RoI 14/28 的 Mask mAP50-95（0.724 对 0.632）和全部 GT Boundary IoU（0.800 对 0.746）。验证集只有 13 张 / 50 实例，不要把总表差距读成已经稳定解决了分割边缘问题。一次只改了 imgsz 这一条；没有改 `mask_ratio`，也没有自动接着做 1280、反向混合或等值线解码。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/imgsz-1024/`（`train.log`、`final_eval.log`、`eval.log`、`metrics-imgsz1024.json`、`summary.json`、`scale-metrics.json`、`aligned/`、`crops/`）
  - 配置与代码：`train_balloon_proto_imgsz1024.py`（默认 `yolo26n-seg.yaml` / `Segment26` 未改架构）。为避免再写死 `imgsz/4`，本 worktree 移植了实验 13 的 `val.py` / `process_mask_native` 按实际上采样倍数取值的修正。分支 `cursor/yolo26-proto-imgsz-1024`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `imgsz1024` 方法（该方法的 `predict` 使用 `imgsz=1024`，其它方法仍是 640）；实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；实验 9–16 的对照未改写
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `imgsz-1024/`）


## 实验 18. 官方 proto 训练与推理都用 imgsz=1280（`balloon-proto-imgsz-1280`）

- **日期（Asia/Shanghai）**：2026-11-27 19:04 在 bogon 上从 PR #2 的 `68d97f407` 新建隔离 worktree 并开始训练，19:39 结束 100 epoch（用时 0.569 小时，约 34 分钟）。随后对 `best.pt` 按 `retina_masks=True`、imgsz=1280 另跑 `model.val()`，并按实验 8 口径补算 Boundary IoU、写出 640 / 1024 / 1280 三列对齐近景。
- **相对上一基线改了什么**：待办第 2 节在实验 17（`imgsz=1024`）之后的下一档。只把官方 YOLO26-seg proto（默认 2× 上采样，不是 RoI，也不是实验 13 的 4× proto）的训练和推理输入提到 1280。头结构仍是 `Segment26` / `Proto26`，P3（步长 8，1280 时为 $160\times 160$）再做 2× `ConvTranspose2d`，原型图约 $320\times 320$。`mask_ratio` 保持官方默认 4，训练标签为 $1280/4=320$，与实际 proto 对齐。没有叠 Copy-Paste / 大 scale、P2、加重头、Dice+BCE、MaskIoU、Cascade、better-box、PointRend，也没有改 `mask_ratio`。
- **训练 / 推理设定**：与实验 3、实验 17 对齐，只改 imgsz。从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`，momentum=0.9），**实际 batch 为 8**（先试 8；峰值显存约 18.8G，高于 1024 时的 13.4G，但没有 OOM，也没有降 batch），imgsz 1280，device mps，`PYTORCH_ENABLE_MPS_FALLBACK=1`，workers 0，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。输出写到本 worktree 的 `runs/segment/balloon-proto-imgsz-1280/`，没有写进 `/Users/figo/cv/yolohub/runs/`，也没有改 `yolohub-imgsz-1024` 或 `yolohub-eval-retina`。开训前干跑 infer：加载前后 proto 均为 `(1, 32, 320, 320)`，上采样核为 2×，预训练 2× 层对得上（先 `Transferred 708/844`，改 nc 后 `Transferred 830/844`）。脚本：`train_balloon_proto_imgsz1280.py`。
- **评测口径**：本 worktree 同样移植了实验 13 的评测路径修正：按 P3 上采样倍数取实际 proto 尺寸，而不是写死 `imgsz/4`。对默认 2× 来说这个倍数恰好等于 4（1280 时 proto 为 320），但仍按实际倍数取值。主表用训练结束时对 `best.pt` 的 `trainer.final_eval()`。训练过程中的 val 仍是共用协议里的 `retina_masks=false`。另外用同一权重、`imgsz=1280`、`batch=8` 重跑了 `model.val(retina_masks=True)`，数字接近但不并入主列。Boundary IoU 与近景推理一律 `retina_masks=True`、`imgsz=1280`。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.883  0.84  0.901  0.79  0.951  0.777  0.893  0.7`，即 Box 0.901 / 0.790，Mask 0.893 / 0.700（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `imgsz-1280/train.log`）。日志同时写有 `100 epochs completed in 0.569 hours`。训练过程中的 Mask mAP 正常，没有出现实验 13 那种接近 0 的情况。
  - 同一权重再跑 `model.val()`（`imgsz=1280`，`retina_masks=True` 与 `False` 得到同一组数）：Box $0.900581$ / $0.787302$，Mask $0.893239$ / $0.698220$，写成三位是 Box 0.901 / 0.787，Mask 0.893 / 0.698。与 `trainer.final_eval()` 接近，Mask mAP50-95 低约 0.002。主表仍用训练结束时的 `final_eval`（0.700），这组重评写在 `imgsz-1280/final_eval.log`，不和主列混用。
  - `results.csv` 按 Ultralytics fitness 最佳为第 65 轮：Box 0.907 / 0.782，Mask 0.910 / 0.707。与 `final_eval` 有差距，主表只用 `final_eval`。
  - 相对官方 proto 640（Box 0.879 / 0.722，Mask 0.848 / 0.585；BIoU 0.7163，47/50）：Box mAP50 高 0.022，Box mAP50-95 高 0.068；Mask mAP50 高 0.045，Mask mAP50-95 高 0.115。Boundary IoU 0.8344（表内三位小数 0.834），高 0.1181；匹配 50/50，多 3 个。
  - 相对官方 proto 1024（实验 17 `final_eval`：Box 0.925 / 0.776，Mask 0.925 / 0.724；BIoU 0.7999，49/50）：Box mAP50 低 0.024，Box mAP50-95 高 0.014；Mask mAP50 低 0.032，Mask mAP50-95 低 0.024。Boundary IoU 高 0.0345；匹配 50/50，多 1 个。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重。
  - 相对 RoI joint 14/28（Box 0.830 / 0.721，Mask 0.834 / 0.632；BIoU 0.7465，46/50）：Box mAP50 高 0.071，Box mAP50-95 高 0.069；Mask mAP50 高 0.059，Mask mAP50-95 高 0.068。Boundary IoU 高 0.0879；匹配多 4 个。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `imgsz-1280/metrics-imgsz1280.json`，权重是 `best.pt`，`predict(imgsz=1280, retina_masks=True)`）：匹配 50/50，全部 GT 0.8344，仅匹配同为 0.8344，大实例全部 GT（30 个，全部匹配）0.8409。对照用的 proto 640 / proto 1024 数字与实验 8、实验 17 完全相同（0.7163 / 0.7999），没有重算或改写旧值。近景裁剪上：黄气球 0.915（640 为 0.879，1024 为 0.910），右侧气球 0.851（0.843 / 0.863），紫气球 0.950（0.881 / 0.930），三个气球 0.872（0.841 / 0.867），puffles 簇 0.722（0.663 / 0.757）。
  - 尺度分层（CV-18 协议，写在 `imgsz-1280/scale-metrics.json`，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）2/2 匹配、全部 GT BIoU 0.761（1024 为 0.674，640 为 0）；medium（18 个）18/18 匹配、0.832（1024 为 17/18、0.746）；large（30 个）30/30 匹配、0.841，与 1024 的 0.841 基本持平。仅匹配的 HD95 为 7.374 px（1024 为 6.074，640 为 11.554），ASSD 为 0.902 px（1024 为 0.656，640 为 1.156）；大实例上 1280 的 HD95 / ASSD（9.437 / 1.264）比 1024（7.278 / 0.785）差。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），左为官方 640 proto，中为实验 17 的 1024 proto，右为本次 1280 proto。图在 `imgsz-1280/aligned/`。近看大气球时，1280 仍然是官方 proto 的圆边，没有 RoI 台阶。黄气球、紫气球、三个气球的贴合略好于或接近 1024；右侧气球（0.851 对 0.863）和 puffles 簇（0.722 对 0.757）不如 1024，puffles 上 1280 出现更明显的局部缺口和粘连。整体仍明显好于 640 proto。
- **结论**：把官方默认 2× proto 从 1024 再提到 1280，在这套小验证集上**不是全面更好**。它相对 640 仍然明显提升，并且第一次把 50 个 GT 全部匹配上，全部 GT 的 Boundary IoU（0.834）也高于 1024（0.800）；但主表 Mask mAP50-95（0.700）和 Box mAP50（0.901）都低于实验 17 的 0.724 / 0.925，近景也是有好有坏，挤在一起的 puffles 还更差一些。大实例的 Boundary IoU 与 1024 基本持平。验证集只有 13 张 / 50 实例，不要把总表差距读成已经找到最优输入尺寸。一次只改了 imgsz 这一条；没有改 `mask_ratio`，也没有自动接着做反向混合或等值线解码。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-imgsz-1280/runs/segment/balloon-proto-imgsz-1280/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-imgsz-1280/runs/segment/balloon-proto-imgsz-1280/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/imgsz-1280/`（`train.log`、`final_eval.log`、`eval.log`、`metrics-imgsz1280.json`、`summary.json`、`scale-metrics.json`、`aligned/`、`crops/`）
  - 配置与代码：`train_balloon_proto_imgsz1280.py`（默认 `yolo26n-seg.yaml` / `Segment26` 未改架构）。本 worktree 同样移植了实验 13 的按实际上采样倍数取值的评测修正。分支 `cursor/yolo26-proto-imgsz-1280`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**
  - 评测协议：`eval-protocol/run_eval_protocol.py` 增加了 `imgsz1280` 方法（该方法的 `predict` 使用 `imgsz=1280`）；近景对照是 640 / 1024 / 1280 分辨率序列，不改实验 8 的五方法对齐图和 `metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也不改实验 9–17 的对照。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办、`eval-protocol/`，以及完整的 `imgsz-1280/`）


## 实验 19. 反向混合：大物体走官方 proto，小物体或拥挤实例走 RoI 14/28（推理路由）

- **目的**：一次只改路由。大且相对孤立的物体用官方 proto 的完整框和 mask（近景更圆），小物体或挤在一起的实例改用 RoI joint 14/28 的完整框和 mask。不要做「proto 出大轮廓、RoI 再改大气球边缘」那种在大气球上反了的混合。优先用已有权重做推理期融合，没有训新的联合模型。做完即停，没有自动开等值线、轮廓损失或 1280 重训。
- **两个变体（分开报，不混成一组数）**：
  - **A**：孤立大物体用官方 proto **640**（`/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt`），小/拥挤用 RoI 14/28。对照已有 640 proto 与 14/28。
  - **B**（更实用的组合）：孤立大物体用官方 proto **1024**（实验 17，`/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`），小/拥挤仍用 RoI 14/28。对照实验 17 的 1024 proto 与 14/28。
  - RoI 14/28 权重已核实仍在：`/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt`（2026-11-13 20:29）。只读这些权重，没有改 `/Users/figo/cv/yolohub` 或其它已有 worktree，也没有 commit / push / 合并 PR #2。
- **路由规则**（写进 `hybrid/run_hybrid.py`，阈值如下）：
  - 尺度：用预测框映射回原图后的面积。面积 $> 9216$（$96^2$，与 CV-18 / 实验 8 的 COCO large 阈值一致）视为 large，否则走 RoI。匹配到两个模型时，面积用 proto 框；只有 RoI 时用 RoI 框。注意：这里用的是**预测框面积**，分层报表里的 small/medium/large 仍按 **GT mask 面积** 分箱。
  - 拥挤：只在 $\mathrm{conf}\ge 0.25$ 的实例之间判断（与近景可视化阈值相同，避免 0.001 的碎片把大气球判挤）。若与另一实例框 IoU $\ge 0.1$，或中心距离 $< 1.05\times$ 两者短边均值，则视为相邻；再取连通分量，分量大小 $\ge 2$ 的全部走 RoI（即使面积是 large）。中心距离比原建议的「短边均值」放宽了 5%，是为了让 puffles 里差一点就越界的相邻大气球稳定地算进同一簇。
  - 对齐与融合：两模型检测按框 IoU $0.5$ 贪婪匹配，剩余再按 $0.3$ 补配。每个目标只选其中一个模型的**完整**框和 mask，不用 RoI 去改写大气球 proto 的边缘。模型各自沿用原来的 imgsz（640 或 1024）和 `retina_masks=True`。$\mathrm{conf}\ge 0.001$ 的低分框保留给 PR 曲线，但若与已保留实例框 IoU $\ge 0.5$ 则丢掉以免重复计数。
  - **同一物体合并只按框 IoU $\ge 0.5$，不用包含比。** 初版曾用「交集 / 较小框面积 $\ge 0.5$」合并，会把叠在松散大框里的真正邻近气球删掉，匹配数掉到 43–44/50。修掉包含比之后按 IoU 去重，匹配数回到与对应 proto 相同的 47/50（A）和 49/50（B）。下面的数字都是修复后的。
- **评测口径**：两模型融合不能走 `trainer.final_eval()`。主表 AP 用自写的 COCO 101 点插值（IoU $0.5{:}0.95$ 共 10 档，指派算法与 Ultralytics `match_predictions` 非 scipy 路径相同），在原图分辨率的框和 `retina_masks=True` 二值 mask 上计算。预测直接复用实验 8 / 17 已有的 `eval-protocol/preds/{proto,roi14,imgsz1024}`（`predict(conf=0.001, iou=0.7, retina_masks=True)`，各模型用自己的 imgsz）。同一脚本也重评了 640 proto、1024 proto 和 14/28，**只拿这组同一口径的数和混合比**；不要把混合的 AP 去和历史 `final_eval` 或 `results.csv` 混成一列。这套自写 AP 与官方 `final_eval` 并不逐位相同（例如 1024 的 Mask mAP50-95 这里是 0.695，实验 17 的 `final_eval` 是 0.724），所以差值只在本节内部比。Boundary IoU 仍是实验 8 口径（全部 GT，未匹配记 0，贪婪 Mask IoU $\ge 0.5$），基线 BIoU 与实验 8 / 17 完全一致（640：0.7163，14/28：0.7465，1024：0.7999）。
- **同一口径下的对照（自写 COCO AP / 实验 8 BIoU）**：
  - 官方 proto 640：Box 0.873 / 0.723，Mask 0.873 / 0.570，BIoU 0.7163，47/50
  - 官方 proto 1024：Box 0.890 / 0.753，Mask 0.893 / 0.695，BIoU 0.7999，49/50
  - RoI joint 14/28：Box 0.804 / 0.685，Mask 0.804 / 0.597，BIoU 0.7465，46/50
- **变体 A 结果**（proto 640 + RoI 14/28）：Box 0.888 / 0.722，Mask 0.872 / 0.609，全部 GT BIoU 0.7445（表内 0.745），47/50。高置信实例 47 个：proto 15、RoI 32；其中孤立 large 走 proto 7 个，拥挤 large 走 RoI 23 个，小/中走 RoI 7 个。相对同口径 640 proto：Box mAP50 高 0.015，Box mAP50-95 基本持平（$-0.001$），Mask mAP50 基本持平（$-0.001$），Mask mAP50-95 高 0.039，BIoU 高 0.0282，匹配数同为 47/50。相对 14/28：Box / Mask 都更高（Mask mAP50-95 高 0.012），BIoU 低 0.0020，匹配多 1 个。相对 1024 仍全面不如。
- **变体 B 结果**（proto 1024 + RoI 14/28）：Box 0.863 / 0.691，Mask 0.863 / 0.621，全部 GT BIoU 0.7908（表内 0.791），49/50。高置信实例 46 个：proto 16、RoI 30；孤立 large 走 proto 10 个，拥挤 large 走 RoI 22 个，小/中走 RoI 7 个。相对同口径 1024 proto：Box 低 0.027 / 0.062，Mask 低 0.030 / 0.074，BIoU 低 0.0091，匹配数同为 49/50。相对 14/28：Box 高 0.059 / 0.006，Mask 高 0.059 / 0.024，BIoU 高 0.0443，匹配多 3 个。相对 640 proto：Mask mAP50-95 高 0.051，BIoU 高 0.0745，匹配多 2 个，但 Box 和 Mask mAP50 略低。
- **近景**（复用 `eval-protocol/crops.json`，未改实验 8 的 `aligned/` 与 `metrics/summary.json`）：
  - 主图是 1024 / 14/28 / 混合 B，在 `hybrid/aligned/`。变体 A 另有标明的 640 / 14/28 / 混合 A，在 `hybrid/aligned-A/`。
  - **黄气球、紫气球、右侧气球**：A/B 都判成孤立 large，完整采用对应 proto，BIoU 分别与 640 proto（0.879、0.881、0.843）或 1024 proto（0.910、0.930、0.863）相同；近看仍是官方 proto 的圆边，没有把 RoI 棱面写到大气球上。
  - **三个气球**：左右两个因中心距离规则被判拥挤，改走 RoI（能看到台阶），最右侧仍是孤立 proto。混合 B 的 BIoU 0.862，略低于纯 1024 的 0.867，高于 14/28 的 0.847；混合 A 为 0.855（640 为 0.841，14/28 为 0.847）。
  - **puffles**：簇里的大气球走 RoI，14/28 漏掉的那只小/边侧气球由 proto 补上。混合 B 的 BIoU 0.773，高于 1024 的 0.757 和 14/28 的 0.659；混合 A 为 0.752，也明显高于 640 的 0.663 和 14/28 的 0.659。近看簇内仍是 RoI 棱面，但 1024 proto 在重叠处的破洞/串色少了一些，整体更干净。
- **尺度分层**（只写在 `hybrid/scale-metrics.md`，不覆盖官方 `scale-stratified.json/.md`）：
  - 混合 A：small 0/2；medium 17/18、全部 GT BIoU 0.698（与 14/28 的 0.698 持平，略高于 640 的 0.691）；large 30/30、BIoU 0.822（高于 640 的 0.779，略低于 14/28 的 0.825 和 1024 的 0.841）。全部匹配 HD95 / ASSD 为 7.564 / 0.770，好于 640 的 11.554 / 1.156，差于 14/28 的 6.639 / 0.645。
  - 混合 B：small 1/2、BIoU 0.368（1024 是 2/2、0.674）；medium **18/18**、全部 GT BIoU 0.775（高于 1024 的 17/18、0.746 和 14/28 的 16/18、0.698）；large 30/30、BIoU 0.829（低于 1024 的 0.841，略高于 14/28 的 0.825）。全部匹配 HD95 / ASSD 为 7.219 / 0.731，差于纯 1024 的 6.074 / 0.656。
- **结论**：路由方向是对的：孤立大气球（黄、紫、右侧）完整保留了官方 proto 的圆边，没有在大气球上反混；puffles 这种挤在一起的簇改走 RoI 后，近景 BIoU 高于任一单模型，medium 分箱在 B 上还第一次 18/18 全匹配。但主表并没有超过更强的那一侧：A 相对 640 proto 在 Mask mAP50-95 和全部 GT BIoU 上有提升，却几乎打平 14/28 的 BIoU，更远落后于 1024；B 保住了 1024 的 49/50 和孤立大气球质量，puffles / medium 也更好，可是主表 Box / Mask mAP 和全部 GT BIoU（0.791）都低于纯 1024（0.800），三个气球里相邻的两只还因为中心距离规则被切成 RoI 棱面。验证集只有 13 张 / 50 实例，不要把这些差距读成已经找到最优路由。这次只改了推理路由，没有新训，也没有自动接着做等值线或「大框更密网格」。
- **重要路径**：
  - 脚本与结果：`/Users/figo/cv/yolo26-roi-balloon-exps/hybrid/`（`run_hybrid.py`、`eval.log`、`summary.json`、`metrics-*.json`、`routing.json`、`scale-metrics.json/.md`、`preds/hybridA|hybridB/`、`aligned/`、`aligned-A/`、`crops/`、`crops-A/`）
  - 权重：上文三条 `best.pt`；预测复用 `eval-protocol/preds/{proto,roi14,imgsz1024}`
  - 评测协议：没有改 `eval-protocol/run_eval_protocol.py`，没有改实验 8 的五方法对齐图和 `metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改官方 `scale-stratified.*`
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `hybrid/`）


## 实验 20. 推理期等值线解码：marching squares 替代双线性放大再硬阈值

- **目的**：只改推理解码，不新训，也不和训练改动、实验 19 的混合路由、imgsz=1280、`mask_ratio`、4× proto、MaskIoU 或 Cascade 叠在一起。用 marching squares 在**原生分辨率 logits** 的 0 水平上抽轮廓，再栅格化回原图，替代「先双线性放大再硬阈值」。主对照是实验 17 的官方 YOLO26-seg proto、`imgsz=1024` 的同一份 `best.pt`。同一套解码也用在 RoI joint 14/28 已有权重上（棱面主要来自 28×28 logits + 双线性贴回 + 硬阈值，这条路径很有参考价值），并把官方 proto 640 作为附加基线重评。
- **设定**：
  - 权重已按记录核对，只读、未改任何 worktree：1024 proto 为 `/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`；RoI 14/28 仍在 `/Users/figo/cv/yolohub/runs/segment/balloon-roi-joint/weights/best.pt`；640 proto 为 `/Users/figo/cv/yolohub/runs/segment/balloon-proto-seg/weights/best.pt`。代码从隔离的 1024 worktree 只读导入（`68d97f407` 加上原先的评测路径修正），用进程内 hook 截取 `process_mask_native` / `paste_roi_masks` 的原生 logits，**没有改** `/Users/figo/cv/yolohub`、`yolohub-imgsz-1024` 或其它 worktree，没有新建 worktree，也没有 commit / push / 合并 PR #2。
  - 等值线：`skimage.measure.find_contours`（0.26.0），`fully_connected=low`，水平为 logits 的 0（与官方 `torch.gt(..., 0)` 一致）。先在 logit 图外圈垫一圈强负值，让贴边的连通域闭合。proto 在 letterbox 后的原生 proto 网格上抽线（约 `imgsz/4`，矩形推理时按实际输入形状），再映射回原图像素；RoI 在原生 28×28 logits 上抽线，按 `paste_roi_masks` 的取整框、`align_corners=False` 方式映射到原图。栅格化时正面积轮廓填前景、负面积轮廓打洞，最后裁到检测框。低分检测与官方路径一样：空 mask 的框会被丢掉，等值线只对留下来的同一组框解码。
  - 各模型用自己的 imgsz（1024 或 640）、`retina_masks=True`、`conf=0.001`、`iou=0.7`、`device=mps`、`workers=0`。
- **评测口径**：自定义解码不能走 `trainer.final_eval()`。主表 AP 用自写的 COCO 101 点插值（IoU $0.5{:}0.95$ 共 10 档，指派与 Ultralytics `match_predictions` 非 scipy 路径相同），在同一轮 `predict` 里同时给出默认解码和等值线，**只和这组同一口径比**，不要和历史 `final_eval` 混列。这套自写 AP 与官方 `final_eval` 并不逐位相同（1024 默认 Mask mAP50-95 这里是 0.695，实验 17 的 `final_eval` 是 0.724）。Boundary IoU 仍是实验 8 口径；三条默认解码的 BIoU 与原表完全一致（640：0.7163，1024：0.7999，14/28：0.7465）。
- **同一口径下的默认解码对照**：
  - 官方 proto 1024：Box 0.890 / 0.753，Mask 0.893 / 0.695，BIoU 0.7999，49/50
  - RoI joint 14/28：Box 0.804 / 0.685，Mask 0.804 / 0.597，BIoU 0.7465，46/50
  - 官方 proto 640：Box 0.873 / 0.723，Mask 0.873 / 0.570，BIoU 0.7163，47/50
- **等值线结果**：
  - 1024 proto + 等值线：Box 0.890 / 0.753（框未改），Mask 0.698 / 0.530，全部 GT BIoU 0.6705（表内 0.670），43/50。相对同权重默认解码：Mask mAP50 低 0.195，Mask mAP50-95 低 0.165，BIoU 低 0.1294，匹配少 6 个。没有超过纯 1024 默认解码，也低于 14/28 默认解码的 BIoU。
  - RoI 14/28 + 等值线：Box 0.804 / 0.685，Mask 0.789 / 0.586，BIoU 0.7213（表内 0.721），46/50。匹配数不变，但 Mask mAP50-95 低 0.012，BIoU 低 0.0252。
  - 640 proto + 等值线（附加）：Mask 0.669 / 0.451，BIoU 0.6093，42/50，同样低于同权重默认解码（0.570 / 0.7163 / 47/50）。
- **近景**（复用 `eval-protocol/crops.json`，未改实验 8 的 `aligned/` 与 `metrics/summary.json`）：
  - 主图是 1024 默认 / 14/28 默认 / 1024+等值线，在 `iso-contour/aligned/`。RoI+等值线另存在 `iso-contour/aligned-roi-iso/`。
  - 1024 + 等值线：黄 0.861（默认 0.910）、右侧 0.835（0.863）、紫 0.877（0.930）、三个气球 0.850（0.867）、puffles 0.717（0.757）。大气球仍大致是圆的，和默认解码的 mask IoU 可达 0.98，中心几乎重合（约 1 个像素），不是整体平移错误；但轮廓变成更明显的折线弦，贴合一律略差。
  - RoI + 等值线：黄 0.694（默认 0.813）、右侧 0.776（0.819）、紫 0.815（0.869）、三个气球 0.806（0.847）、puffles 0.615（0.659）。黄气球上默认 14/28 的台阶变成更粗的多边形切面，缺口更大，BIoU 掉得最明显。这符合方法本身：在 28×28 上抽折线再填，比「把双线性场放大到原图再 0 阈值」更粗，并没有把棱面修顺，反而更偏。
- **尺度分层**（只写在 `iso-contour/scale-metrics.md`）：1024 等值线的损失主要在 medium（17/18 → 12/18，全部 GT BIoU 0.746 → 0.488），有若干中等实例的最佳 Mask IoU 掉到 0.5 以下；large 30/30 → 29/30，BIoU 0.841 → 0.779。small 仍是 2/2，不能当正式结论。RoI 等值线的匹配数不变，但 large BIoU 从 0.825 降到 0.787。
- **结论**：在这套验证集上，用 marching squares 在原生 logits 上抽等值线再栅格化，**没有在主表 Mask mAP、全部 GT BIoU 或近景上超过同权重的默认解码，更没有打过纯 1024 proto 的默认解码**。对官方 proto，它和默认解码在大气球上很接近，但折线化让边界略偏，并丢掉了部分中等实例；对 RoI 14/28，它把台阶变成更粗的多边形，黄气球等近景明显更差。验证集只有 13 张 / 50 实例，不要过读零点几的差距，但方向是一致的。本次只改了解码这一条。

## 实验 21. 在已抽出的等值线上做 Savitzky-Golay 轮廓拟合

- **目的**：在实验 20 已经抽出的同一组 0 水平等值线上，单独做轮廓拟合，再栅格化。不重新抽线，不新训，不和训练改动或其他方案叠在一起。必须看 Boundary IoU 和近景偏差，不能只看轮廓是否更顺。本次选 **周期 Savitzky-Golay**（`scipy.signal.savgol_filter`，`mode=wrap`），不用 B-spline。参数事先固定、没有在本 val 上搜索：多项式阶数 3；窗长为奇数，约为轮廓点数的 8%，再截到 $[5, 21]$，点数不够则不做拟合。
- **结果**（同一口径，框与实验 20 相同）：
  - 1024 proto + 等值线 + SG：Mask 0.698 / 0.528，全部 GT BIoU 0.6668（表内 0.667），43/50。相对不加拟合的等值线，Mask mAP50-95 低 0.001，BIoU 低 0.0037，匹配数不变。相对 1024 默认解码仍然明显更差。
  - RoI 14/28 + 等值线 + SG：Mask 0.789 / 0.584，BIoU 0.7217（表内 0.722），46/50。相对不加拟合的等值线，BIoU 只高 0.0004，Mask mAP50-95 还略低 0.001；相对 14/28 默认解码仍低约 0.025。
  - 640 proto + 等值线 + SG（附加）：BIoU 0.6043，42/50，同样略低于不加拟合的 0.6093。
- **近景**（自己的对齐图，不改实验 8）：`iso-contour/smooth/aligned/` 为 1024 默认 / 1024 等值线 / 1024 等值线+SG；RoI 版本在 `iso-contour/smooth/aligned-roi/`。1024 黄气球 0.865（等值线 0.861，默认 0.910），右侧 0.838（0.835 / 0.863），紫 0.878（0.877 / 0.930），三个气球 0.847（0.850 / 0.867），puffles 0.718（0.717 / 0.757）。RoI 黄气球 0.696（等值线 0.694，默认 0.813），多边形看起来略圆一点，但仍明显切在 GT 内侧，没有回到默认解码的贴合。
- **尺度**：1024 的 medium 仍是 12/18，large BIoU 0.778，相对纯等值线没有实质改善。
- **结论**：Savitzky-Golay 在已抽出的等值线上**没有把边缘做得更准**。个别近景 BIoU 有 0.003 左右的起伏，看起来也许略顺，但全部 GT 的 Boundary IoU 和 Mask mAP 没有超过不加拟合的等值线，更远低于同权重的默认解码。拟合后的轮廓相对 GT 仍然更偏。本次只改了这一条拟合，没有自动开第 5 节的轮廓损失、蒸馏或 320 proto 重训。
- **重要路径**（实验 20 与 21 共用）：
  - 脚本与结果：`/Users/figo/cv/yolo26-roi-balloon-exps/iso-contour/`（`run_iso_contour.py`、`eval.log`、`summary.json`、`metrics-*.json`、`scale-metrics.json/.md`、`preds/`、`aligned/`、`aligned-roi-iso/`、`smooth/aligned/`、`smooth/aligned-roi/`）
  - 评测协议：没有改实验 8 的五方法对齐图和 `metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改官方 `scale-stratified.*`
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/iso-contour/` 以及更新后的实验记录与待办


## 实验 22. 官方 proto imgsz=1024 加 Kervadec 边界损失（`balloon-proto-boundary-1024`）

- **日期（Asia/Shanghai）**：2026-11-27 22:23:08 在 bogon 上从 PR #2 的 `68d97f407` 新建隔离 worktree 并开始训练，23:12 结束 100 epoch（日志：`100 epochs completed in 0.816 hours`，约 49 分钟）。随后对 `best.pt` 按 `retina_masks=True` / `False`、imgsz=1024 重跑 `model.val()`，并按实验 8 口径补算 Boundary IoU、写出五张对齐近景。
- **相对上一基线改了什么**：待办第 5 节第一项。对照是实验 17 的纯官方 1024 proto（默认 2× `Segment26` / `Proto26`，训练和推理 imgsz=1024，proto 约 256）。**只改损失**：在官方 box 裁剪、按框面积归一化的 BCE-with-logits 上，加上 Kervadec et al.（MIDL 2019）边界损失，混合为 $L = L_{\mathrm{BCE}} + 1.0\cdot L_{\mathrm{BD}}$。$L_{\mathrm{BD}}$ 用 GT 的符号距离函数 $\varphi$（物体内为负、外为正、除以 $\max(H,W)$ 归一化到 $O(1)$），在与 BCE 相同的裁剪区域上取 $\mathrm{mean}(\varphi\cdot(\mathrm{sigmoid}(\mathrm{pred})-\mathrm{gt}))$。减去 $\mathrm{gt}$ 后，完美预测时该项为 0，且对 $\{0,1\}$ 目标非负；对预测的梯度与原文的 $\mathrm{mean}(\varphi\cdot s)$ 相同。没有用 Dice+BCE（那是实验 11 在 RoI 14/28 上做过的），也没有把这项损失只加在 28 格 RoI 上。头结构、`mask_ratio`、imgsz、初始化都与实验 17 相同。
- **训练 / 推理设定**：与实验 17 对齐，只改损失。从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`，momentum=0.9），**实际 batch 为 8**（干跑后保持 8，训练中峰值显存约 13.4G，与实验 17 相当，没有 OOM，也没有降 batch），imgsz 1024，device mps，`PYTORCH_ENABLE_MPS_FALLBACK=1`，workers 0，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。输出写到本 worktree 的 `runs/segment/balloon-proto-boundary-1024/`，没有写进 `/Users/figo/cv/yolohub/runs/`。开训前干跑：加载前后 proto 均为 `(1, 32, 256, 256)`，上采样核为 2×；CPU / MPS 上合成 mask 的 $L_{\mathrm{BCE}}+L_{\mathrm{BD}}$ 有限且可反传。脚本：`train_balloon_proto_boundary.py`。
- **评测口径**：本 worktree 同样移植了实验 13 的评测路径修正（`val.py` / `process_mask_native` 按实际上采样倍数取值，不写死 `imgsz/4`）。主表用训练结束时对 `best.pt` 的 `trainer.final_eval()`。另外用同一权重、`imgsz=1024`、`batch=8`、`device=mps`、`workers=0` 重跑了 `model.val(retina_masks=True)` 与 `False`，两组得到同一组数，见下。Boundary IoU 与近景推理一律 `retina_masks=True`、`imgsz=1024`。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`，也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件）。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.94  0.74  0.879  0.765  0.94  0.74  0.875  0.664`，即 Box 0.879 / 0.765，Mask 0.875 / 0.664（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `boundary-loss/train.log` / `final_eval.log`）。日志同时写有 `100 epochs completed in 0.816 hours`。
  - 同一权重再跑 `model.val()`（`imgsz=1024`，`retina_masks=True` 与 `False` 得到同一组数）：Box $0.876658$ / $0.760757$，Mask $0.871458$ / $0.664447$，写成三位是 Box 0.877 / 0.761，Mask 0.871 / 0.664。与 `final_eval` 在 Mask mAP50-95 上一致（0.664），Box / Mask mAP50 略低约 0.002–0.004。主表仍用训练结束时的 `final_eval`，以便和前几次实验同一口径；这组重评写在 `boundary-loss/val.log`。
  - `results.csv` 按 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）最佳为第 94 轮：Box 0.879 / 0.762，Mask 0.875 / 0.663。与 `final_eval` 接近，主表只用 `final_eval`。
  - 相对实验 17 的纯 1024 proto（Box 0.925 / 0.776，Mask 0.925 / 0.724；BIoU 0.7999，49/50）：Box mAP50 低 0.046，Box mAP50-95 低 0.011；Mask mAP50 低 0.050，Mask mAP50-95 低 0.060。全部 GT 的 Boundary IoU 0.7811（表内三位小数 0.781），低 0.0188；匹配仍是 49/50。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重，但主表 Mask mAP 和全部 GT BIoU 的方向是一致地没有超过纯 1024。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `boundary-loss/metrics-boundary.json`，权重是 `best.pt`，`predict(imgsz=1024, retina_masks=True)`）：匹配 49/50，全部 GT 0.7811，仅匹配 0.7970，大实例全部 GT（面积 > 96²，共 30 个，匹配 29/30）0.7987。对照用的 640 proto / 1024 proto 数字与实验 8 / 实验 17 的全部 GT BIoU 一致（0.7163 / 0.7999），没有改写旧值。近景裁剪上（本次 `boundary-loss/scale-metrics.json`；1024 对照引用实验 17 已写过的数）：黄气球 0.902（官方 proto 0.879，1024 proto 0.910），右侧气球 0.875（0.843 / 0.863），紫气球 0.934（0.881 / 0.930），三个气球 0.870（0.841 / 0.867），puffles 簇 0.785（0.663 / 0.757）。右侧、紫、三个气球和 puffles 略高于纯 1024，黄气球略低。
  - 尺度分层（CV-18 协议，GT mask 原图像素面积；写在 `boundary-loss/scale-metrics.json`，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）本次 2/2 匹配、全部 GT BIoU 0.656（1024 proto 0.674）；medium（18 个）18/18 匹配、全部 GT BIoU 0.766（1024 proto 17/18、0.746）；large（30 个）29/30 匹配、0.799（1024 proto 30/30、0.841）。仅匹配的 HD95 为 8.508 px（1024 proto 6.074），ASSD 为 0.907 px（1024 proto 0.656）。也就是说，中等实例的匹配略好，但大实例少匹配 1 个，轮廓距离也更差。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），左为官方 640 proto，中为实验 17 的 1024 proto，右为本次边界损失。图在 `boundary-loss/aligned/`。近看大气球时，本次仍然是官方 proto 那种圆边，没有 14/28 贴回的台阶状棱面；和纯 1024 比，右侧和 puffles 的蓝线有时更贴一点，黄气球没有更贴。整体看，加上边界损失并没有在主指标上把边缘做得比纯 1024 更准。
- **结论**：在已经把官方默认 2× proto 的训练和推理分辨率提到 1024 的设置上，再加一项 Kervadec 边界损失，**没有超过实验 17 的纯 1024 proto**。主表 Mask mAP50-95（0.664 对 0.724）和全部 GT 的 Boundary IoU（0.781 对 0.800）都更低，大实例还少匹配 1 个。部分近景 BIoU 有小幅升高（右侧、puffles），但验证集只有 13 张 / 50 实例，不能据此认为边缘已经更好。一次只改了损失这一条；没有叠蒸馏、U-Net 细化或 4× proto 重训。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-boundary-loss/runs/segment/balloon-proto-boundary-1024/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolohub-boundary-loss/runs/segment/balloon-proto-boundary-1024/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/boundary-loss/`（`train.log`、`final_eval.log`、`val.log`、`metrics-boundary.json`、`summary.json`、`scale-metrics.json`、`aligned/`、`crops/`）
  - 配置与代码：`train_balloon_proto_boundary.py`（默认 `yolo26n-seg.yaml` / `Segment26` 未改架构）。损失开关在 `ultralytics/utils/loss.py` 的 `SegmentLoss26.USE_BOUNDARY_LOSS`。分支 `cursor/yolo26-proto-boundary-loss`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**。没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
  - 评测协议：用 `eval-protocol/eval_experiment.py` 写入本次目录；`eval-protocol/preds/boundary/` 与 `metrics/boundary.json` 是本次新方法自己的文件。实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `boundary-loss/`）

## 实验 23. 官方 proto imgsz=1024 加 Mask R-CNN 教师 mask 蒸馏（`balloon-proto-mask-distill-1024`）

- **日期（Asia/Shanghai）**：2026-11-27 23:37:49 在 bogon 上开始训教师（torchvision Mask R-CNN ResNet50-FPN-V2），2026-11-28 02:44 结束 50 epoch（日志：`TEACHER TRAINING COMPLETE  best_val_mask_iou=0.8948  elapsed=3.103h`）。随后在 02:49:38 启动学生；第一次拉起（pid 10385）因回调只看 `trainer.criterion`（该版本不设此项）没挂上蒸馏，已停掉并把日志存为 `mask-distill/student-train.log.no-teacher-hook`。修好脚本、把教师挂到 `model.criterion` 里 E2ELoss 的 one2many / one2one `SegmentLoss26` 后，02:49:38 起训的 pid 11184 日志两次写出 `attached teacher to SegmentLoss26` 和 `distill term active`。学生 100 epoch 于 07:26–07:27 结束（日志：`100 epochs completed in 4.621 hours`，约 4 小时 37 分钟），并对 `best.pt` 做了 `trainer.final_eval()`。随后对同一权重按 `retina_masks=True` / `False`、imgsz=1024 重跑 `model.val()`，并按实验 8 口径补算 Boundary IoU、写出五张对齐近景。
- **相对上一基线改了什么**：待办第 5 节第二项。对照是实验 17 的纯官方 1024 proto（默认 2× `Segment26` / `Proto26`，训练和推理 imgsz=1024，proto 约 256）。**只加蒸馏**：在官方 box 裁剪、按框面积归一化的 BCE 之外，用冻结的 Mask R-CNN 教师在当前增强后的 batch 图上出 mask（以保持 mosaic 一致），按 Mask IoU ≥ 0.5 与 GT 匹配后，对学生 proto mask 再加一项权重 1.0 的 BCE。没有叠 Kervadec 边界损失（那是实验 22），也没有加 U-Net 细化或把 proto 提到 4×。头结构、`mask_ratio`、imgsz、初始化都与实验 17 相同。
- **训练 / 推理设定**：教师和学生分开训，同一时间只占一个 MPS 作业。教师因 MPS 上先用 AdamW 挂在 `addcdiv_`、再用 SGD 在第一批日志前也挂（两次都没有写出权重，日志留在 `teacher/train.log.mps-adamw-hung` 和 `teacher/train.log.mps-sgd-hung`），改到 CPU、SGD（lr=0.005，momentum=0.9，weight_decay=$10^{-4}$）、batch=2、50 epoch、长边 1024，从 COCO 预训练的 `maskrcnn_resnet50_fpn_v2` 微调两类（背景 + balloon）。教师 `best.pt` 对应第 31 轮，`val_mask_iou=0.8948`（第 50 轮 val 为 0.8767，仍保留 epoch 31 的 best）。学生从 `/Users/figo/cv/ultralytics/yolo26n.pt` 初始化，100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`，momentum=0.9），**实际 batch 为 8**，imgsz 1024，device mps，教师在训练中放在 CPU，以免和学生抢 MPS 显存，`PYTORCH_ENABLE_MPS_FALLBACK=1`，workers 0，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`。输出写到本 worktree 的 `runs/segment/balloon-proto-mask-distill-1024/`，没有写进 `/Users/figo/cv/yolohub/runs/`。开训前协议与实验 17 对齐：官方 2× proto，加载前后 proto 为 `(1, 32, 256, 256)`。脚本：`train_maskrcnn_teacher.py`、`train_balloon_proto_distill.py`。
- **评测口径**：本 worktree 同样移植了实验 13 的评测路径修正（`val.py` / `process_mask_native` 按实际上采样倍数取值，不写死 `imgsz/4`）。主表用训练结束时对 `best.pt` 的 `trainer.final_eval()`。另外用同一权重、`imgsz=1024`、`batch=8`、`device=mps`、`workers=0` 重跑了 `model.val(retina_masks=True)` 与 `False`，两组得到同一组数，见下。Boundary IoU 与近景推理一律 `retina_masks=True`、`imgsz=1024`。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`，也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件）。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.93  0.793  0.891  0.713  0.93  0.793  0.875  0.65`，即 Box 0.891 / 0.713，Mask 0.875 / 0.650（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `mask-distill/train.log` / `final_eval.log`）。日志同时写有 `100 epochs completed in 4.621 hours`。
  - 同一权重再跑 `model.val()`（`imgsz=1024`，`retina_masks=True` 与 `False` 得到同一组数）：Box $0.889312$ / $0.713866$，Mask $0.874122$ / $0.650199$，写成三位是 Box 0.889 / 0.714，Mask 0.874 / 0.650。与 `final_eval` 在 Mask mAP50-95 上一致（0.650），Box / Mask mAP50 略低约 0.002。主表仍用训练结束时的 `final_eval`，以便和前几次实验同一口径；这组重评写在 `mask-distill/val.log`。
  - `results.csv` 按 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）最佳为第 66 轮：Box 0.891 / 0.715，Mask 0.875 / 0.652。与 `final_eval` 接近，主表只用 `final_eval`。
  - 相对实验 17 的纯 1024 proto（Box 0.925 / 0.776，Mask 0.925 / 0.724；BIoU 0.7999，49/50）：Box mAP50 低 0.034，Box mAP50-95 低 0.063；Mask mAP50 低 0.050，Mask mAP50-95 低 0.074。全部 GT 的 Boundary IoU 0.7914（表内三位小数 0.791），低 0.0085；匹配 48/50，比纯 1024 少 1 个。验证集只有 13 张 / 50 实例，不宜把零点几的差距看重，但主表 Mask mAP 和全部 GT BIoU 的方向是一致地没有超过纯 1024。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `mask-distill/metrics-distill.json`，权重是 `best.pt`，`predict(imgsz=1024, retina_masks=True)`）：匹配 48/50，全部 GT 0.7914，仅匹配 0.8243，大实例全部 GT（面积 > 96²，共 30 个，匹配 30/30）0.8385。对照用的 640 proto / 1024 proto 数字与实验 8 / 实验 17 的全部 GT BIoU 一致（0.7163 / 0.7999），没有改写旧值。近景裁剪上（本次 `mask-distill/scale-metrics.json`；1024 对照引用实验 17 已写过的数）：黄气球 0.908（官方 proto 0.879，1024 proto 0.910），右侧气球 0.880（0.843 / 0.863），紫气球 0.920（0.881 / 0.930），三个气球 0.875（0.841 / 0.867），puffles 簇 0.763（0.676 / 0.760）。右侧、三个气球和 puffles 略高于纯 1024，黄气球和紫气球略低。
  - 尺度分层（CV-18 协议，GT mask 原图像素面积；写在 `mask-distill/scale-metrics.json`，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）本次 1/2 匹配、全部 GT BIoU 0.267（1024 proto 2/2、0.674）；medium（18 个）17/18 匹配、全部 GT BIoU 0.771（1024 proto 17/18、0.746）；large（30 个）30/30 匹配、0.839（1024 proto 30/30、0.841）。仅匹配的 HD95 为 7.084 px（1024 proto 6.074），ASSD 为 0.741 px（1024 proto 0.656）。也就是说，中等实例的全部 GT BIoU 略高，但小实例少匹配 1 个且 BIoU 明显更差，大实例轮廓距离也略差。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），左为官方 640 proto，中为实验 17 的 1024 proto，右为本次 Mask R-CNN 蒸馏。图在 `mask-distill/aligned/`。近看大气球时，本次仍然是官方 proto 那种圆边，没有 14/28 贴回的台阶状棱面；和纯 1024 比，右侧和三个气球的蓝线有时更贴一点，黄气球和紫气球没有更贴。整体看，加上教师 mask 蒸馏并没有在主指标上把边缘做得比纯 1024 更准。
- **结论**：在已经把官方默认 2× proto 的训练和推理分辨率提到 1024 的设置上，再加一项 Mask R-CNN 教师 mask 蒸馏，**没有超过实验 17 的纯 1024 proto**。主表 Mask mAP50-95（0.650 对 0.724）和全部 GT 的 Boundary IoU（0.791 对 0.800）都更低，还少匹配 1 个小实例。部分近景 BIoU 有小幅升高（右侧、三个气球、puffles），但验证集只有 13 张 / 50 实例，不能据此认为边缘已经更好。一次只改了蒸馏这一条；没有叠边界损失、U-Net 细化或 4× proto 重训。
- **重要路径**：
  - 教师权重：`/Users/figo/cv/yolo26-roi-balloon-exps/mask-distill/teacher/best.pt`（以及同目录 `last.pt`、`metrics.json`、`train.log`）
  - 学生权重：`/Users/figo/cv/yolohub-mask-distill/runs/segment/balloon-proto-mask-distill-1024/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：学生跑在 `/Users/figo/cv/yolohub-mask-distill/runs/segment/balloon-proto-mask-distill-1024/`（`results.csv`、`args.yaml`）；拷贝与评测在 `/Users/figo/cv/yolo26-roi-balloon-exps/mask-distill/`（`train.log`、`final_eval.log`、`val.log`、`metrics-distill.json`、`scale-metrics.json`、`aligned/`、`crops/`）
  - 配置与代码：教师脚本 `mask-distill/train_maskrcnn_teacher.py`。学生脚本 `train_balloon_proto_distill.py`（默认 `yolo26n-seg.yaml` / `Segment26` 未改架构）。蒸馏开关在 `ultralytics/utils/loss.py` 的 `SegmentLoss26.USE_DISTILL`。分支 `cursor/yolo26-proto-mask-distill`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**。没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
  - 评测协议：用 `eval-protocol/eval_experiment.py` 写入本次目录；`eval-protocol/preds/distill/` 与 `metrics/distill.json` 是本次新方法自己的文件。实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `mask-distill/`，另有 `eval-protocol/metrics/distill.json` 与 `preds/distill/`）

## 实验 24. 官方 proto 1024 + 边界 ROI U-Net 细化

- **日期（Asia/Shanghai）**：2026-11-28 07:54:13 在 bogon 上从实验 17 冻结的官方 1024 proto `best.pt` 抽取训练裁剪，07:55:32 抽完，共 255 个 128×128 的 RGB + 粗 mask + GT。随即在 MPS 上训 `SmallUNet`（4 通道，1,948,577 参数），100 epoch，07:59:00 结束（日志：`UNET TRAINING COMPLETE  best_loss=0.0559  elapsed=0.054h`，约 3.2 分钟）。随后对 val 做第一段 YOLO 预测并细化边缘，08:01:05 评测写完。
- **相对上一基线改了什么**：待办第 5 节第三项。对照是实验 17 的纯官方 1024 proto（默认 2× `Segment26` / `Proto26`，训练和推理 imgsz=1024，proto 约 256）。**只加第二阶段细化**：冻结第一段 YOLO（实验 17 的 `best.pt`，没有误用实验 23 的蒸馏学生权重），按粗 mask 的边界带（膨胀 xor 腐蚀，band=16，再 pad=8）裁 128×128 四通道（RGB + 粗 mask）ROI，用小型 3 层 U-Net 预测该裁剪上的 mask，再贴回原图。没有重训 YOLO，没有叠 Kervadec 边界损失（实验 22）、Mask R-CNN 蒸馏（实验 23），也没有把 proto 提到 4×。
- **训练 / 推理设定**：第一段权重 `/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`，代码来自 worktree `/Users/figo/cv/yolohub-imgsz-1024`（只加载，未改该 worktree，也未改 `/Users/figo/cv/yolohub` 或其他已有 worktree）。抽取在训练集上做 `predict(imgsz=1024, retina_masks=True, conf=0.25, iou=0.7, workers=0)`，按 Mask IoU ≥ 0.5 与 GT 匹配后保存 YOLO 粗 mask；未匹配的 GT 用其下采样再上采样作为合成粗 mask，以便细化网络也能见到它们。U-Net 为 `boundary-refine/unet.py` 里的 `SmallUNet`（`in_ch=4`，`base=32`，约 1.95M 参数），损失是 BCE-with-logits + Dice，AdamW（`lr=10^{-3}`，`weight_decay=10^{-4}`），batch=8，100 epoch，device=mps，`PYTORCH_ENABLE_MPS_FALLBACK=1`，workers 0。按训练损失存 `best.pt`（没有单独的 crop 验证集）；best 落在第 100 轮，`loss=0.0559`，与 `last.pt` 相同。脚本默认就是 MPS；这次小网络在 MPS 上用 AdamW 正常结束，没有出现 Mask R-CNN 教师那种挂起。评测时第一段 `predict(conf=0.001, iou=0.7, retina_masks=True, imgsz=1024)`，对每个预测 mask 做边界 ROI 细化后贴回。脚本：`boundary-refine/train_boundary_refine.py`（`--stage extract` → `train` → `eval`）。
- **评测口径**：无法对「冻结 YOLO + 第二段 U-Net」做 `trainer.final_eval()`。主表 Box / Mask mAP 用与实验 19 / 20 / 21 相同的自写 101 点 COCO AP（原图像素、IoU 0.5:0.95 共 10 档、Ultralytics 非 scipy 匹配），并用同一脚本重评已有的 `eval-protocol/preds/imgsz1024`，得到与实验 19 / 20 完全一致的基线：Box 0.890 / 0.753，Mask 0.893 / 0.695。**不要把这组 AP 和历史 `trainer.final_eval`（实验 17 的 Box 0.925 / 0.776、Mask 0.925 / 0.724）混在同一口径里比较。** Boundary IoU 与近景仍是实验 8 口径（原图像素、`d = round(0.02 \times 图像对角线)`、未匹配记 0），可与历史 BIoU 直接对照。评测脚本里 `load_crops()` 返回的是带 `crops` 键的字典，近景打印改用该列表和 `crop['id']`，与实验 8 的 `crops.json` 一致，没有改协议本身。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`，也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件）。
- **指标**（balloon val，13 张 / 50 实例）：
  - 自写 COCO AP（来源 `boundary-refine/metrics-ap.json`；框来自冻结的第一段，mask 为细化后的结果）：Box 0.890 / 0.753，Mask 0.897 / 0.748。同脚本重评实验 17 默认解码（已有 `eval-protocol/preds/imgsz1024`，591 个预测，与实验 19 / 20 基线逐位相符）：Box 0.890 / 0.753，Mask 0.893 / 0.695。框 AP 完全相同（第一段框没有改）。Mask mAP50 高 0.003，Mask mAP50-95 高 0.053（0.748 对 0.695）。
  - 相对实验 17 的历史 `final_eval`（Box 0.925 / 0.776，Mask 0.925 / 0.724）不能直接比 AP。Boundary IoU 则是同一口径：本次全部 GT 0.8357（表内三位小数 0.836），对纯 1024 的 0.7999 高 0.0358；匹配 49/50，与纯 1024 相同。仅匹配 BIoU 0.8527（纯 1024 为 0.8162）。来源 `boundary-refine/metrics-refine.json`，第一段权重是实验 17 的 `best.pt`，`predict(imgsz=1024, retina_masks=True)` 后再细化。对照用的 640 proto / 1024 proto 数字与实验 8 / 实验 17 的全部 GT BIoU 一致（0.7163 / 0.7999），没有改写旧值。
  - 近景裁剪上（本次 `boundary-refine/scale-metrics.json`；1024 对照引用实验 17 已写过的数）：三个气球 0.870（官方 proto 0.841，1024 proto 0.867），右侧气球 0.878（0.843 / 0.863），黄气球 0.903（0.879 / 0.910），紫气球 0.936（0.881 / 0.930），puffles 簇 0.832（0.676 / 0.760）。黄气球略低于纯 1024，其余四张都更高，puffles 簇升高最多（+0.072）。
  - 尺度分层（CV-18 协议，GT mask 原图像素面积；写在 `boundary-refine/scale-metrics.json`，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）本次 2/2 匹配、全部 GT BIoU 0.650（1024 proto 2/2、0.674）；medium（18 个）17/18 匹配、全部 GT BIoU 0.779（1024 proto 17/18、0.746）；large（30 个）30/30 匹配、0.882（1024 proto 30/30、0.841）。仅匹配的 HD95 为 3.620 px（1024 proto 6.074），ASSD 为 0.402 px（1024 proto 0.656）。也就是说，中、大实例的全部 GT BIoU 和轮廓距离都更好，仅有的 2 个小实例 BIoU 略差。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），左为官方 640 proto，中为实验 17 的 1024 proto，右为本次 YOLO + 边界 ROI U-Net。图在 `boundary-refine/aligned/`。近看大气球时，本次仍然是官方 proto 那种圆边，没有 14/28 贴回的台阶状棱面；和纯 1024 比，puffles 簇的蓝线明显更贴，右侧和紫气球也略更贴，黄气球没有更贴。整体看，第二段细化主要补的是边界局部，没有改框、也没有把第一段漏检补回来（匹配数仍是 49/50）。
- **结论**：在冻结实验 17 纯 1024 proto 的第一段上，再加边界 ROI 小型 U-Net 细化，**同口径的全部 GT Boundary IoU 和同脚本 Mask mAP50-95 都超过了纯 1024 默认解码**。BIoU 从 0.800 到 0.836，同脚本 Mask mAP50-95 从 0.695 到 0.748；匹配数仍是 49/50。近景里 puffles 簇提升最大（0.760 → 0.832），黄气球略降（0.910 → 0.903），小实例（仅 2 个）BIoU 略差。验证集只有 13 张 / 50 实例，不宜把零点几的近景差看重，但 BIoU、Mask mAP50-95、中/大实例和最难的 puffles 近景方向是一致的。一次只改了 U-Net 细化这一条；没有叠蒸馏、边界损失或 4× proto 重训。第一段 YOLO 的历史 `final_eval` 数字不变，也不能用那组数代表细化后的 Mask mAP。
- **重要路径**：
  - 第一段权重（只读，实验 17）：`/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`
  - 细化网络权重：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine/`（`extract.log`、`train.log`、`eval.log`、`metrics-refine.json`、`metrics-ap.json`、`scale-metrics.json`、`aligned/`、`crops/`、`preds/`）
  - 配置与代码：`boundary-refine/train_boundary_refine.py`、`boundary-refine/unet.py`、`boundary-refine/score_coco_ap.py`。没有改任何 yolohub worktree，**未 commit，未 push，未合并 PR #2**。
  - 评测协议：BIoU / 近景 / 尺度分层写入本次目录；`eval-protocol/preds/refine/` 与 `metrics/refine.json` 是本次新方法自己的文件。实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `boundary-refine/`，另有 `eval-protocol/metrics/refine.json` 与 `preds/refine/`）

## 实验 25. 修好评测路径后，用 4× / 约 320 proto、imgsz=640 重训（`balloon-proto-4x-evalfix`）

- **日期（Asia/Shanghai）**：2026-11-28 08:07:29 在 bogon 上确认没有其他 YOLO/MPS 训练后，于隔离 worktree `/Users/figo/cv/yolohub-proto-4x-evalfix` 启动 `train_balloon_proto_4x_evalfix.py`。开训前脚本核过：`val.py` / `process_mask_native` 已按实际上采样倍数取值（不再写死 `imgsz/4`），加载前后 proto 形状均为 `(1, 32, 320, 320)`，头为 `Segment26HiRes`，上采样为 4× `ConvTranspose2d`。100 epoch 于 08:28:23 结束（日志：`100 epochs completed in 0.339 hours`，约 20 分钟），并对 `best.pt` 做了 `trainer.final_eval()`。随后按实验 8 口径、`imgsz=640`、`retina_masks=True` 补算 Boundary IoU，写出五张对齐近景和尺度分层。没有覆盖实验 13 的 `proto-hires/` 原件。
- **相对上一基线改了什么**：待办第 5 节第四项，也是「先修好训练期评测，再单独训一次 320 proto」。对照有两条：实验 13 旧的 4× / 约 320 proto（当时训练期评测把原型图写死成 `imgsz/4`，后来用修好的路径对同一 `best.pt` 再评过：Box 0.871 / 0.736，Mask 0.835 / 0.550，BIoU 0.6970，46/50）；以及实验 17 的纯官方 1024 proto（`final_eval` Box 0.925 / 0.776，Mask 0.925 / 0.724，BIoU 0.7999，49/50）。**只做这件事**：在已移植评测修复的新 worktree 里，用与实验 13 相同的 4× proto、imgsz=640、`mask_ratio=2`，从 `/Users/figo/cv/ultralytics/yolo26n.pt` 重新训 100 epoch。没有把 imgsz 提到 1024 或 1280，没有叠 RoI、P2、加重头、边界损失、蒸馏或 U-Net，也没有单独再改 `mask_ratio`。
- **训练 / 推理设定**：worktree `/Users/figo/cv/yolohub-proto-4x-evalfix`，配置 `yolo26n-seg-proto-hires.yaml`（头为 `Segment26HiRes`）。100 epoch，`freeze=None`，`optimizer=auto` → AdamW（`lr=0.002`，momentum=0.9），**实际 batch 为 8**，imgsz 640，device mps，`PYTORCH_ENABLE_MPS_FALLBACK=1`，workers 0，数据 `/Users/figo/cv/datasets/balloon-seg/balloon-seg.yaml`，`mask_ratio=2`（与 4× proto 标签对齐，这是实验 13 原协议的一部分，不是单独改 `mask_ratio`）。输出写到本 worktree 的 `runs/segment/balloon-proto-4x-evalfix/`，没有写进 `/Users/figo/cv/yolohub/runs/`。没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
- **评测口径**：本 worktree 带有实验 13 的评测路径修正（`val.py` / `process_mask_native` 按实际上采样倍数取值，不写死 `imgsz/4`）。主表用训练结束时对 `best.pt` 的 `trainer.final_eval()`。Boundary IoU 与近景推理一律 `predict(imgsz=640, retina_masks=True)`。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`，也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件），更没有改写实验 13 的 `proto-hires/` 原件。
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval 日志行：`all 13 50  0.921  0.72  0.837  0.715  0.864  0.765  0.847  0.598`，即 Box 0.837 / 0.715，Mask 0.847 / 0.598（来源：训练结束时对 `best.pt` 的 `trainer.final_eval()`，见 `proto-4x-evalfix/train.log`）。日志同时写有 `100 epochs completed in 0.339 hours`。
  - `results.csv` 按 Ultralytics fitness（Box/Mask 的 $0.1\cdot\mathrm{mAP50}+0.9\cdot\mathrm{mAP50\text{-}95}$ 再平均）最佳为第 84 轮：Box 0.838 / 0.716，Mask 0.848 / 0.597。与 `final_eval` 非常接近，主表只用 `final_eval`。
  - 相对实验 13 旧的 320 proto（已校正再评：Box 0.871 / 0.736，Mask 0.835 / 0.550；BIoU 0.6970，46/50）：Box mAP50 低 0.034，Box mAP50-95 低 0.021；Mask mAP50 高 0.012，Mask mAP50-95 高 0.048。全部 GT 的 Boundary IoU 0.7345（表内三位小数 0.734），高 0.0375；匹配仍是 46/50。也就是说，修好评测后再训，Mask mAP50-95 和全部 GT BIoU 都超过了实验 13 那次旧权重，但框 AP 略低。
  - 相对实验 17 的纯 1024 proto（Box 0.925 / 0.776，Mask 0.925 / 0.724；BIoU 0.7999，49/50）：Box mAP50 低 0.088，Box mAP50-95 低 0.061；Mask mAP50 低 0.078，Mask mAP50-95 低 0.126。全部 GT 的 Boundary IoU 低 0.0654；匹配 46/50，比纯 1024 少 3 个（2 个 small 仍未匹配，medium 少 1 个）。验证集只有 13 张 / 50 实例，但主表 Mask mAP 和全部 GT BIoU 都明显没有超过纯 1024。
  - 本次 Boundary IoU（同一协议，原图像素、`d = round(0.02 \times 图像对角线)`，来源 `proto-4x-evalfix/metrics-4xevalfix.json`，权重是 `best.pt`，`predict(imgsz=640, retina_masks=True)`）：匹配 46/50，全部 GT 0.7345，仅匹配 0.7983，大实例全部 GT（面积 > 96²，共 30 个，匹配 30/30）0.8236。对照用的 640 proto / 旧 320 proto / 1024 proto 数字与实验 8 / 实验 13 / 实验 17 的全部 GT BIoU 一致（0.7163 / 0.6970 / 0.7999），没有改写旧值。近景裁剪上（本次 `proto-4x-evalfix/scale-metrics.json`）：三个气球 0.871（官方 proto 0.841，旧 320 proto 0.861，1024 proto 0.867），右侧气球 0.879（0.843 / 0.876 / 0.863），黄气球 0.918（0.879 / 0.889 / 0.910），紫气球 0.931（0.881 / 0.913 / 0.930），puffles 簇 0.706（0.676 / 0.638 / 0.760）。孤立大气球的近景都略高于或接近纯 1024，也全部高于实验 13；puffles 簇高于实验 13（0.638 → 0.706），但仍低于纯 1024（0.760）。
  - 尺度分层（CV-18 协议，GT mask 原图像素面积；写在 `proto-4x-evalfix/scale-metrics.json`，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）本次 0/2 匹配、全部 GT BIoU 0.000（旧 320 proto 同样 0/2、0.000；1024 proto 2/2、0.674）；medium（18 个）16/18 匹配、全部 GT BIoU 0.667（旧 320 proto 16/18、0.639；1024 proto 17/18、0.746）；large（30 个）30/30 匹配、0.824（旧 320 proto 30/30、0.778；1024 proto 30/30、0.841）。仅匹配的 HD95 为 7.975 px（旧 320 proto 11.768，1024 proto 6.074），ASSD 为 0.880 px（旧 320 proto 1.208，1024 proto 0.656）。中、大实例的轮廓距离比实验 13 更好，但仍差于纯 1024；小实例仍然全部漏检。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），从左到右为官方 640 proto、实验 13 旧 320 proto、实验 17 的 1024 proto、本次 4× 评测修复后重训。图在 `proto-4x-evalfix/aligned/`。近看大气球时，本次仍然是官方 proto 那种圆边，没有 14/28 贴回的台阶状棱面；和实验 13 比，四张孤立/近景大气球都略更贴，puffles 也更好一些。和纯 1024 比，孤立大气球的蓝线接近甚至略更贴，但 puffles 簇没有追上。整体看，修好评测后再训，把实验 13 那次 4× proto 的边缘做得更准了一些，但全 val 上仍打不过把输入提到 1024 的默认 2× proto。
- **结论**：在修好训练期评测路径之后，单独用 4× / 约 320 proto、imgsz=640 重训，**Mask mAP50-95 和全部 GT Boundary IoU 都超过了实验 13 的旧 320 proto 权重**（0.598 对 0.550，0.734 对 0.697），说明实验 13 不宜当作对「提高 proto 分辨率」的盖棺结论。但这次仍然 **没有超过实验 17 的纯 1024 proto**（Mask mAP50-95 0.598 对 0.724，BIoU 0.734 对 0.800，匹配 46/50 对 49/50）。验证集只有 13 张 / 50 实例，不宜把近景里零点几的差看重；孤立大气球的近景已经接近甚至略高于 1024，真正拉开的是小/中实例召回和 puffles 这类拥挤场景。一次只改了「修好评测后重训 320 proto」这一条，没有和提高 imgsz 叠在一起。
- **重要路径**：
  - 权重：`/Users/figo/cv/yolohub-proto-4x-evalfix/runs/segment/balloon-proto-4x-evalfix/weights/best.pt`（以及同目录 `last.pt`）；拷贝在 `/Users/figo/cv/yolo26-roi-balloon-exps/proto-4x-evalfix/weights/`
  - 跑目录 / 日志：训练写在 `/Users/figo/cv/yolohub-proto-4x-evalfix/runs/segment/balloon-proto-4x-evalfix/`（`results.csv`、`args.yaml`）；评测与记录拷贝在 `/Users/figo/cv/yolo26-roi-balloon-exps/proto-4x-evalfix/`（`train.log`、`eval.log`、`metrics-4xevalfix.json`、`scale-metrics.json`、`aligned/`、`preds/`）
  - 配置与代码：脚本 `train_balloon_proto_4x_evalfix.py`，配置 `yolo26n-seg-proto-hires.yaml`（`Segment26HiRes`）。评测修复在本 worktree 的 `ultralytics/models/yolo/segment/val.py` 与 `ultralytics/utils/ops.py`。分支 `cursor/yolo26-proto-4x-evalfix`，基线提交 `68d97f407`，**未 commit，未 push，未合并 PR #2**。没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
  - 评测协议：用 `eval-protocol/eval_experiment.py` 写入本次目录（`--imgsz 640`）；`eval-protocol/preds/4xevalfix/` 与 `metrics/4xevalfix.json` 是本次新方法自己的文件。实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。实验 13 的 `proto-hires/` 原件未改。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `proto-4x-evalfix/`，另有 `eval-protocol/metrics/4xevalfix.json` 与 `preds/4xevalfix/`）


## 实验 26. Mask R-CNN 教师同口径评测，以及 YOLO 框接教师 mask 头（只推理）

- **日期（Asia/Shanghai）**：2026-11-28 11:48:15 在 bogon 上确认没有其他 YOLO / MPS 训练后，用实验目录脚本 `yolo-box-maskrcnn/run_eval.py` 开始对照。教师始终走 CPU。11:48:44 推理写完（日志：`elapsed_sec=25.537`，约 26 秒），11:49:18 评测与自写 COCO AP 写完。没有新训，没有改任何 yolohub worktree。
- **相对上一基线改了什么**：这是把现成 Mask R-CNN 教师集成进 YOLO 看效果的推理对照，不是一次新的训练实验。对照有两条，写在同一节里：
  - **26a 教师单独**：实验 23 已经训好的 torchvision Mask R-CNN ResNet50-FPN-V2（`best.pt`，第 31 轮，当时训练期 `val_mask_iou=0.8948`）。那个 0.8948 是在长边不超过 1024 的缩放图上、分数阈值 0.5 的平均 Mask IoU，**不能当作同口径指标**，必须按与 YOLO 相同的原图像素协议重评。
  - **26b YOLO 框 + 教师 mask 头**：用实验 17 官方 proto imgsz=1024 的已有预测框（`eval-protocol/preds/imgsz1024`，当时 `predict(imgsz=1024, retina_masks=True, conf=0.001, iou=0.7)`，共 591 个预测），对每张图只走教师的 backbone + FPN，把这些框当作 RoI 送进 `mask_roi_pool` / mask 头，出精细掩膜后再映回原图。**没有跑教师的 RPN 或检测头去修框**；YOLO 的框和置信度按原数组写回，经核对与 `imgsz1024` 逐位相同，自写 Box AP 也与实验 17 / 24 的同脚本基线完全一致。一次只改了 mask 这一条。
  没有叠实验 24 的 U-Net、没有开 4× proto @1024、没有迁 Detectron2 PointRend，也没有单独改 `mask_ratio` 或「大框更密网格」。
- **训练 / 推理设定**：教师权重 `/Users/figo/cv/yolo26-roi-balloon-exps/mask-distill/teacher/best.pt`（只读）。加载方式与 `mask-distill/train_maskrcnn_teacher.py` 的 `build_teacher()` 相同，`strict=True` 载入第 31 轮权重。预处理与训练一致：RGB `to_tensor`（0–1），先把长边限制到 $1024$，再走模型自带的 GeneralizedRCNNTransform（`min_size=800`，`max_size=1333`），最后把框和 mask 按尺度映回原图。教师推理固定 `device=cpu`（此前在 MPS 上用 AdamW / SGD 两次挂起，这次不走 MPS）。26a 把教师检测头的 `score_thresh` 降到 $0.001$，以便 101 点 COCO AP 不因默认 $0.05$ 丢掉低分预测；NMS 仍用 torchvision 默认 $0.5$，$100$ 个检测上限。26b 的框来自已有 `imgsz1024` 预测，不再重新跑 YOLO `predict`，以免框出现数值差；591 个框里有 22 个在长边缩到 1024 之后宽或高不足 1 像素，mask 头对它们写出空掩膜，但框和置信度仍保留在预测列表里，所以框 AP 不变。脚本写在 `yolo-box-maskrcnn/`，没有改 `yolohub`、`yolohub-imgsz-1024`、`yolohub-mask-distill` 或其他已有 worktree。
- **评测口径**：无法对 Mask R-CNN 教师或「冻结 YOLO 框 + 教师 mask 头」做 `trainer.final_eval()`。主表 Box / Mask mAP 用与实验 19 / 20 / 24 相同的自写 101 点 COCO AP（原图像素、IoU $0.5:0.95$ 共 10 档、Ultralytics 非 scipy 匹配），并用同一脚本重评已有的 `eval-protocol/preds/imgsz1024` 和 `preds/refine`，得到与实验 19 / 20 / 24 完全一致的基线：纯 1024 为 Box $0.890$ / $0.753$、Mask $0.893$ / $0.695$；U-Net 细化为 Box $0.890$ / $0.753$、Mask $0.897$ / $0.748$。**不要把这组 AP 和历史 `trainer.final_eval`（实验 17 的 Box $0.925$ / $0.776$、Mask $0.925$ / $0.724$）混在同一口径里比较。** Boundary IoU 与近景仍是实验 8 口径（原图像素、$d = \mathrm{round}(0.02 \times 图像对角线)$、Mask IoU $\ge 0.5$ 一对一贪心匹配、未匹配记 0），可与历史 BIoU 直接对照。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件）。
- **指标**（balloon val，13 张 / 50 实例）：
  - 自写 COCO AP（来源 `yolo-box-maskrcnn/metrics-ap.json`）：
    - 26a 教师单独：Box $0.956$ / $0.844$，Mask $0.956$ / $0.859$（146 个预测）。相对同脚本重评的纯 1024：Box mAP50 高 $0.065$，Box mAP50-95 高 $0.091$，Mask mAP50 高 $0.062$，Mask mAP50-95 高 $0.164$（$0.859$ 对 $0.695$）。相对实验 24 的 U-Net 细化，Mask mAP50 高 $0.059$，Mask mAP50-95 高 $0.111$。
    - 26b YOLO 框 + 教师 mask：Box $0.890$ / $0.753$，Mask $0.890$ / $0.813$（591 个预测）。框 AP 与纯 1024 逐位相同（框和置信度没有改）。相对纯 1024：Mask mAP50 低 $0.003$，Mask mAP50-95 高 $0.119$（$0.813$ 对 $0.695$）。相对实验 24：Mask mAP50 低 $0.006$，Mask mAP50-95 高 $0.065$（$0.813$ 对 $0.748$）。
  - Boundary IoU（来源 `yolo-box-maskrcnn/metrics-biou.json` 与 `scale-metrics.json`）：教师单独全部 GT $0.9086$（表内三位小数 $0.909$），匹配 $50/50$；相对纯 1024 的 $0.7999$（$49/50$）高 $0.1087$，相对实验 24 的 $0.8357$（$49/50$）高 $0.0729$，而且补上了纯 1024 漏掉的那 1 个中等实例。YOLO 框 + 教师 mask 全部 GT $0.8917$（表内 $0.892$），匹配 $49/50$；相对纯 1024 高 $0.0918$，相对实验 24 高 $0.0560$。未匹配的仍是纯 1024 / 实验 24 同一张图 `14898532020_ba6199dd22_k` 上同一个中等实例（GT 面积 $6548$）：这是第一段 YOLO 框的召回问题，教师单独可以框到，26b 不修框所以也补不回来。仅匹配时，教师 BIoU $0.9086$（HD95 $0.981$ px，ASSD $0.113$ px），26b 为 $0.9099$（HD95 $1.231$ px，ASSD $0.127$ px），都明显低于纯 1024 的 $6.074$ / $0.656$ 和实验 24 的 $3.620$ / $0.402$。
  - 近景裁剪（本次 `yolo-box-maskrcnn/scale-metrics.json`；1024 / 细化对照与实验 17 / 24 已写过的数一致）：三个气球教师 $0.904$、YOLO 框+教师 $0.903$（1024 proto $0.867$，U-Net $0.870$）；右侧气球 $0.865$ / $0.868$（$0.863$ / $0.878$）；黄气球 $0.913$ / $0.911$（$0.910$ / $0.903$）；紫气球 $0.948$ / $0.943$（$0.930$ / $0.936$）；puffles 簇 $0.910$ / $0.905$（$0.760$ / $0.832$）。puffles 升高最多；右侧气球上教师和 26b 只略高于纯 1024，仍低于实验 24 的 U-Net。
  - 尺度分层（CV-18 协议，GT mask 原图像素面积；写在 `yolo-box-maskrcnn/scale-metrics.json`，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：
    - 教师单独：small（2 个）$2/2$、全部 GT BIoU $0.759$（1024 proto $2/2$、$0.674$；U-Net $2/2$、$0.650$）；medium（18 个）$18/18$、$0.882$（1024 与 U-Net 都是 $17/18$，分别为 $0.746$ / $0.779$）；large（30 个）$30/30$、$0.934$（$0.841$ / $0.882$）。
    - YOLO 框 + 教师 mask：small $2/2$、$0.834$；medium $17/18$、$0.835$；large $30/30$、$0.930$。中、大实例和全部 GT 的方向与教师一致，只是 medium 仍少匹配 1 个。small 只有 2 个实例，不宜单独当成结论。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪（`eval-protocol/crops.json`），从左到右是官方 1024 proto、YOLO + 边界 ROI U-Net、Mask R-CNN 教师、YOLO 框 + 教师 mask。图在 `yolo-box-maskrcnn/aligned/`。近看大气球时，四条都是圆边，没有 14/28 那种台阶状棱面；黄气球和右侧气球的差别很小，教师和 26b 没有明显把圆边改坏。puffles 簇上差别最大：纯 1024 和 U-Net 在挤在一起的边界上仍有粘连或缺口，教师和 26b 的蓝线更贴，彼此也很接近。也就是说，第二段只要用教师的 mask 头，就能把大部分边缘优势迁到 YOLO 框上；26b 没有把第一段漏掉的那个中等实例补回来。
- **结论**：按与 YOLO 相同的原图协议重评之后，**Mask R-CNN 教师单独确实明显好于实验 17 的纯 1024 proto，也好于实验 24 的 YOLO + U-Net 细化**。同脚本 Mask mAP50-95 从纯 1024 的 $0.695$、细化的 $0.748$ 到教师的 $0.859$，全部 GT BIoU 从 $0.800$ / $0.836$ 到 $0.909$，匹配从 $49/50$ 到 $50/50$，最难的 puffles 近景从 $0.760$ / $0.832$ 到 $0.910$。把教师集到 YOLO 里、且只换 mask、不修框时，**26b 同样在全部 GT BIoU 和 Mask mAP50-95 上超过了纯 1024 和 U-Net 细化**（BIoU $0.892$，Mask mAP50-95 $0.813$），框 AP 保持不变，匹配数仍是 $49/50$；Mask mAP50 略低于这两条基线（$0.890$ 对 $0.893$ / $0.897$）。教师多出来的那 1 个匹配来自它自己的检测头，不会在「不修框」的集成里自动出现。验证集只有 13 张 / 50 实例，不宜把零点几的近景差看重，但 BIoU、Mask mAP50-95、中/大实例和 puffles 的方向是一致的。本次只做了这一次推理对照，没有开下一个训练实验。
- **重要路径**：
  - 教师权重（只读，实验 23）：`/Users/figo/cv/yolo26-roi-balloon-exps/mask-distill/teacher/best.pt`
  - 第一段 YOLO 框（只读，实验 17 已有预测）：`/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol/preds/imgsz1024`；对应权重 `/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`
  - 跑目录 / 日志：`/Users/figo/cv/yolo26-roi-balloon-exps/yolo-box-maskrcnn/`（`run_eval.py`、`score_coco_ap.py`、`eval.log`、`infer-meta.json`、`metrics-ap.json`、`metrics-biou.json`、`scale-metrics.json`、`aligned/`、`preds/`）
  - 配置与代码：新脚本只写在本次实验目录，教师训练脚本只读、未改。**未 commit，未 push，未合并 PR #2**，也没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
  - 评测协议：BIoU / 近景 / 尺度分层写入本次目录；`eval-protocol/preds/maskrcnn-teacher/`、`preds/yolo-box-maskrcnn/` 与 `metrics/maskrcnn-teacher.json`、`metrics/yolo-box-maskrcnn.json` 是本次新方法自己的文件。实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `yolo-box-maskrcnn/`，另有上述新的 `eval-protocol` 预测与指标文件）


## 实验 27. 官方 proto 1024 框外扩后裁 256，用实验 24 的 SmallUNet 细化（`boundary-refine-256`，任务键 CV-28）

- **日期（Asia/Shanghai）**：2026-11-28 12:49:04 在 bogon 上确认没有其他 YOLO / MPS 训练后，开始从训练集抽取原图裁块；12:49:13 抽完，共 255 个 256×256 的 RGB + 粗 mask + GT（与实验 24 的裁块数相同，全部来自原图像素，跳过 0 个）。随即在 MPS 上训同一份 `SmallUNet`（4 通道，1,948,577 参数），100 epoch，13:01:40 结束（日志：`UNET TRAINING COMPLETE  best_loss=0.0578  elapsed=0.205h`，约 12.3 分钟）。随后用已有的实验 17 val 预测做细化，没有重新 `predict`。13:01:55 开始评测，13:02:29 写出 BIoU 与近景，13:02:42 自写 COCO AP 写完。
- **相对上一基线改了什么**：这是对实验 24（128×128 边界带 ROI）的一次独立对照，**只改裁块**：冻结实验 17 的官方 1024 proto 框，从**原图**（不是网络 letterbox 到 1024 之后的张量）按 YOLO 框每边外扩框宽/高的 $12.5\%$（落在事先约定的 $10\%$–$15\%$ 区间中点，没有在 val 上搜索），再把该窗口 resize 到 $256\times 256$。U-Net 仍是实验 24 的 `SmallUNet`（全卷积，没有写死 128，源文件与 `boundary-refine/unet.py` 字节一致），仍是 4 通道输入（RGB + 粗 mask），训练配方尽量相同：BCE-with-logits + Dice、AdamW（$\mathrm{lr}=10^{-3}$，$\mathrm{weight\_decay}=10^{-4}$）、batch=8、100 epoch、device=mps、`PYTORCH_ENABLE_MPS_FALLBACK=1`、workers 0。没有重训 YOLO，没有跑教师，没有叠 4× proto、单独 `mask_ratio` 或更密网格。
- **训练 / 推理设定**：第一段权重仍是 `/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`（只读，未改该 worktree）。训练集抽取与实验 24 一样，只在 train 上 `predict(imgsz=1024, retina_masks=True, conf=0.25, iou=0.7)` 得到框和粗 mask，按 Mask IoU $\ge 0.5$ 与 GT 匹配后，用**匹配到的 YOLO 框**外扩裁块；未匹配的 GT 仍用下采样再上采样的合成粗 mask，外扩则改用该 GT 的紧框。评测**不再跑 YOLO predict**：直接读取已有 `eval-protocol/preds/imgsz1024` 的 591 个框和粗 mask（`imgsz=1024`，`retina_masks=True`，`conf=0.001`，`iou=0.7`），在原图上按同一规则外扩、细化、贴回。框和置信度按原数组写回，经核对与 `imgsz1024` 逐位相同。591 个框里有 35 个外扩后退化（宽或高不足 4 像素等），对它们保留 YOLO 粗 mask，但框仍留在列表里。按训练损失存 `best.pt`，best 落在第 100 轮，`loss=0.0578`，与 `last.pt` 相同（实验 24 的 best 也在第 100 轮，当时是 $0.0559$）。脚本：`boundary-refine-256/train_boundary_refine_256.py`。没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
- **评测口径**：无法对「冻结 YOLO + 第二段 U-Net」做 `trainer.final_eval()`。主表 Box / Mask mAP 用与实验 19 / 20 / 24 / 26 相同的自写 101 点 COCO AP（原图像素、IoU $0.5:0.95$ 共 10 档、Ultralytics 非 scipy 匹配），并用同一脚本重评已有的 `imgsz1024`、`refine`、`maskrcnn-teacher`、`yolo-box-maskrcnn`，与实验 17 / 24 / 26 已记录的同脚本数字逐位相符。**不要把这组 AP 和历史 `trainer.final_eval`（实验 17 的 Box $0.925$ / $0.776$、Mask $0.925$ / $0.724$）混在同一口径里比较。** Boundary IoU 与近景仍是实验 8 口径。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件），更没有改写实验 24 / 26 的原件。
- **指标**（balloon val，13 张 / 50 实例）：
  - 自写 COCO AP（来源 `boundary-refine-256/metrics-ap.json`；框来自冻结的第一段，mask 为 256 细化后的结果）：Box $0.890$ / $0.753$，Mask $0.893$ / $0.761$。同脚本重评实验 17 默认解码：Box $0.890$ / $0.753$，Mask $0.893$ / $0.695$。框 AP 完全相同。Mask mAP50 与纯 1024 相同（同脚本都是 $0.8934255028$），Mask mAP50-95 高 $0.066$（$0.761$ 对 $0.695$）。相对实验 24 的 128 细化（Mask $0.897$ / $0.748$）：Mask mAP50 低 $0.004$，Mask mAP50-95 高 $0.013$（$0.761$ 对 $0.748$）。相对实验 26b（Mask $0.890$ / $0.813$）：Mask mAP50 高 $0.003$，Mask mAP50-95 低 $0.053$。相对实验 26a 教师单独（Mask $0.956$ / $0.859$）仍明显更低。
  - Boundary IoU：本次全部 GT $0.8504$（表内 $0.850$），匹配 $49/50$。相对纯 1024 的 $0.7999$ 高 $0.0505$，相对实验 24 的 $0.8357$ 高 $0.0147$，相对实验 26b 的 $0.8917$ 低 $0.0413$，相对教师的 $0.9086$（$50/50$）低 $0.0582$。未匹配的仍是纯 1024 / 实验 24 / 26b 同一个中等实例，256 细化不能补框。仅匹配 BIoU $0.8677$，HD95 $4.112$ px，ASSD $0.366$ px（纯 1024 为 $6.074$ / $0.656$，实验 24 为 $3.620$ / $0.402$，26b 为 $1.231$ / $0.127$）。也就是说 ASSD 略好于实验 24，但 HD95 略差，主要是 medium 上有更大的距离离群。
  - 近景裁剪（本次 `boundary-refine-256/scale-metrics.json`；对照与实验 17 / 24 / 26 已写过的数一致）：三个气球 $0.900$（1024 $0.867$，U-Net 128 $0.870$，教师 $0.904$，26b $0.903$）；右侧气球 $0.890$（$0.863$ / $0.878$ / $0.865$ / $0.868$）；黄气球 $0.928$（$0.910$ / $0.903$ / $0.913$ / $0.911$）；紫气球 $0.931$（$0.930$ / $0.936$ / $0.948$ / $0.943$）；puffles 簇 $0.869$（$0.760$ / $0.832$ / $0.910$ / $0.905$）。黄气球和右侧气球是五条里最高的，甚至高于教师；puffles 高于实验 24，但仍低于 26b / 教师；紫气球略低于实验 24，和纯 1024 接近。
  - 尺度分层（CV-18 协议，写在本次目录，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）$2/2$、全部 GT BIoU $0.681$（1024 $0.674$，实验 24 $0.650$，26b $0.834$）；medium（18 个）$17/18$、$0.780$（1024 $0.746$，实验 24 $0.779$，26b $0.835$）；large（30 个）$30/30$、$0.904$（1024 $0.841$，实验 24 $0.882$，26b $0.930$）。提升主要在大实例；medium 的全部 GT BIoU 只略高于实验 24，但仅匹配 HD95 从实验 24 的 $3.903$ 升到 $6.990$，说明少数中等实例的轮廓距离变差了。small 仍只有 2 个，不宜单独当结论。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，从左到右是官方 1024 proto、实验 24 的 U-Net 128、Mask R-CNN 教师、YOLO 框 + 教师 mask、本次 YOLO 框外扩 + U-Net 256。图在 `boundary-refine-256/aligned/`。近看大气球时，五条都是圆边，没有 14/28 的台阶；黄气球和右侧气球上，256 的蓝线在底部结点和外侧边缘看起来最贴。puffles 簇上，256 比纯 1024 和 128 更干净，粘连更少，但接触缝上仍不如教师和 26b 贴。和实验 24 一样，这一段只修已有框里的 mask，没有把那 1 个漏检补回来。
- **结论**：把实验 24 的裁块从边界带 128 改成「原图上 YOLO 框外扩 $12.5\%$ 再裁 256」之后，**同口径全部 GT Boundary IoU 和 Mask mAP50-95 超过了实验 24**（BIoU $0.850$ 对 $0.836$，Mask mAP50-95 $0.761$ 对 $0.748$），也继续高于纯 1024 默认解码（$0.800$ / $0.695$）；匹配数仍是 $49/50$。但 Mask mAP50 没有超过实验 24（$0.893$ 对 $0.897$），与纯 1024 的 Mask mAP50 完全相同。相对实验 26b 和教师，整体仍有明显差距，尤其是 Mask mAP50-95、全部 GT BIoU 和 puffles（$0.869$ 对 $0.905$ / $0.910$）；另一方面，孤立近景大气球（黄、右侧）这次反而高于教师。验证集只有 13 张 / 50 实例，不宜把单张近景看重，但「大实例和全体 BIoU 比 128 更好、拥挤场景仍落后于教师 mask 头」这一方向是清楚的。本次只改了这一条裁块设定，没有开下一个实验。
- **重要路径**：
  - 第一段权重（只读，实验 17）：`/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`
  - 第一段 val 框（只读，已有预测）：`/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol/preds/imgsz1024`
  - 细化网络权重：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-256/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-256/`（`extract.log`、`train.log`、`eval.log`、`ap.log`、`metrics-ap.json`、`metrics-refine.json`、`scale-metrics.json`、`aligned/`、`crops/`、`preds/`）
  - 配置与代码：`boundary-refine-256/train_boundary_refine_256.py`、`boundary-refine-256/score_coco_ap.py`、`boundary-refine-256/unet.py`（与实验 24 的 `unet.py` 相同）。没有改任何 yolohub worktree，**未 commit，未 push，未合并 PR #2**，也没有覆盖实验 24 / 26 的原件。
  - 评测协议：BIoU / 近景 / 尺度分层写入本次目录；`eval-protocol/preds/refine256/` 与 `metrics/refine256.json` 是本次新方法自己的文件。实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `boundary-refine-256/`，另有上述新的 `eval-protocol` 预测与指标文件）

## 实验 28. 官方 proto 1024 框与实验 27 的 256 裁块，第二段换成 PIDNet-S（`boundary-refine-pidnet`，任务键 CV-29）

- **日期（Asia/Shanghai）**：2026-11-28 14:05:35 在 bogon 上确认没有其他 YOLO / MPS 训练后，开始用实验 27 已有的 255 个训练裁块在 MPS 上训官方 PIDNet-S，没有重新抽取、也没有在 val 上重新 `predict`。14:09:42 结束（日志：`PIDNET TRAINING COMPLETE  best_loss=0.2838  elapsed=0.068h`，约 4.1 分钟）。随后用已有的实验 17 val 预测做细化。14:09:54 开始评测，14:10:37 写出 BIoU 与近景，14:11:14 自写 COCO AP 写完。
- **相对上一基线改了什么**：这是对实验 27 的一次独立对照，**只改第二段网络**。框、外扩、原图 256 裁块、贴回和评测协议全部与实验 27 相同：冻结实验 17 的官方 1024 proto 框，从原图按 YOLO 框每边外扩框宽/高的 $12.5\%$（没有在 val 上搜索），resize 到 $256\times 256$。第二段由实验 27 的 `SmallUNet`（4 通道 RGB+粗 mask）换成官方 PIDNet-S（CVPR 2023，XuJiacong/PIDNet，commit `4c158cf`）：`PIDNet(m=2, n=3, planes=32, ppm_planes=96, head_planes=128, augment=True)`，约 7.72M 参数，**3 通道 RGB + ImageNet 均值/方差**，没有拼第四通道粗 mask，以免打断预训练 stem。官方 Google Drive 上的 ImageNet 权重链接已失效，本次使用 OpenMMLab 从官方仓库转换的 ImageNet 权重 `pidnet-s_imagenet1k_20230306-715e6273.pth`，把 mmseg ConvModule 键名映射回官方 `pidnet.py`，成功加载 302/479 个张量（stem + I/P 分支，6,456,274 参数）；D 分支、SPP、DFM 和分割头保持随机初始化，与官方 `get_seg_model(imgnet_pretrained=True)` 一致。没有重训 YOLO，没有跑教师，没有做 RK3588 / NPU，也没有自动开下一轮。
- **训练 / 推理设定**：训练裁块直接复用 `boundary-refine-256/crops/` 的 255 个 npz（只读，只取 RGB 与 GT；粗 mask 不进网络）。损失按官方 FullModel 的结构：语义 CE（aux_p $\times 0.4$ + main $\times 1.0$）+ 官方 `BondaryLoss`（加权 BCE，系数 20）+ 边界像素语义损失（`sigmoid(bd)>0.8` 处对 main 做 CE，其余 ignore 255）。与官方 Cityscapes 配方的差异：没用 OHEM（官方 `OHEMTHRES=0.9`、`OHEMKEEP=131072`），优化器也不是 SGD $\mathrm{lr}=0.01$，而是尽量靠近实验 27 的 AdamW（$\mathrm{lr}=10^{-3}$，$\mathrm{weight\_decay}=10^{-4}$）、batch=8、100 epoch、device=mps、`PYTORCH_ENABLE_MPS_FALLBACK=1`、workers 0。按训练损失存 `best.pt`，best 落在第 99 轮，`loss=0.2838`。评测**不再跑 YOLO predict**：直接读取已有 `eval-protocol/preds/imgsz1024` 的 591 个框和粗 mask（`imgsz=1024`，`retina_masks=True`，`conf=0.001`，`iou=0.7`），在原图上按实验 27 同一规则外扩、用 PIDNet 主头 argmax 细化、贴回。框和置信度按原数组写回，经核对与 `imgsz1024` 逐位相同（Box AP 也逐位相同）。591 个框里有 35 个外扩后退化，对它们保留 YOLO 粗 mask，但框仍留在列表里（与实验 27 相同，556 个被细化）。脚本：`boundary-refine-pidnet/train_pidnet_refine.py`。没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
- **评测口径**：无法对「冻结 YOLO + 第二段 PIDNet」做 `trainer.final_eval()`。主表 Box / Mask mAP 用与实验 19 / 20 / 24 / 26 / 27 相同的自写 101 点 COCO AP（原图像素、IoU $0.5:0.95$ 共 10 档、Ultralytics 非 scipy 匹配），并用同一脚本重评已有的 `imgsz1024`、`refine`、`maskrcnn-teacher`、`yolo-box-maskrcnn`、`refine256`，与实验 17 / 24 / 26 / 27 已记录的同脚本数字逐位相符。**不要把这组 AP 和历史 `trainer.final_eval`（实验 17 的 Box $0.925$ / $0.776$、Mask $0.925$ / $0.724$）混在同一口径里比较。** Boundary IoU 与近景仍是实验 8 口径。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件），更没有改写实验 24 / 26 / 27 的原件。
- **指标**（balloon val，13 张 / 50 实例）：
  - 自写 COCO AP（来源 `boundary-refine-pidnet/metrics-ap.json`；框来自冻结的第一段，mask 为 PIDNet 细化后的结果）：Box $0.890$ / $0.753$，Mask $0.885$ / $0.790$。同脚本重评实验 17 默认解码：Box $0.890$ / $0.753$，Mask $0.893$ / $0.695$。框 AP 完全相同（$0.8904487478$ / $0.7526132468$）。相对实验 27 的 U-Net 256（Mask $0.893$ / $0.761$）：Mask mAP50 低 $0.008$（$0.8851231691$ 对 $0.8934255028$），Mask mAP50-95 高 $0.030$（$0.7903984304$ 对 $0.7607835299$）。相对实验 24 的 128 细化（Mask $0.897$ / $0.748$）：Mask mAP50 低 $0.012$，Mask mAP50-95 高 $0.042$。相对实验 26b（Mask $0.890$ / $0.813$）：Mask mAP50 低 $0.005$，Mask mAP50-95 低 $0.023$。相对实验 26a 教师单独（Mask $0.956$ / $0.859$）仍明显更低。
  - Boundary IoU：本次全部 GT $0.87805$（表内 $0.878$），匹配 $49/50$。相对纯 1024 的 $0.7999$ 高 $0.0781$，相对实验 24 的 $0.8357$ 高 $0.0424$，相对实验 27 的 $0.8504$ 高 $0.0277$，相对实验 26b 的 $0.8917$ 低 $0.0136$，相对教师的 $0.9086$（$50/50$）低 $0.0305$。未匹配的仍是纯 1024 / 实验 24 / 26 / 27 同一个中等实例，PIDNet 细化不能补框。仅匹配 BIoU $0.8960$，HD95 $3.061$ px，ASSD $0.349$ px（实验 27 为 $4.112$ / $0.366$，实验 24 为 $3.620$ / $0.402$，26b 为 $1.231$ / $0.127$）。也就是说轮廓距离整体好于两个 U-Net，但仍明显差于教师 mask 头。
  - 近景裁剪（本次 `boundary-refine-pidnet/scale-metrics.json`；对照与实验 17 / 24 / 26 / 27 已写过的数一致）：三个气球 $0.922$（1024 $0.867$，U-Net 128 $0.870$，U-Net 256 $0.900$，教师 $0.904$，26b $0.903$）；右侧气球 $0.899$（$0.863$ / $0.878$ / $0.890$ / $0.865$ / $0.868$）；黄气球 $0.911$（$0.910$ / $0.903$ / $0.928$ / $0.913$ / $0.911$）；紫气球 $0.921$（$0.930$ / $0.936$ / $0.931$ / $0.948$ / $0.943$）；puffles 簇 $0.885$（$0.760$ / $0.832$ / $0.869$ / $0.910$ / $0.905$）。三个气球和右侧气球是五条里最高的，甚至高于教师；puffles 高于实验 27，但仍低于 26b / 教师；黄气球接近教师、低于实验 27；紫气球略低于实验 27 和纯 1024。
  - 尺度分层（CV-18 协议，写在本次目录，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）$2/2$、全部 GT BIoU $0.807$（1024 $0.674$，实验 24 $0.650$，实验 27 $0.681$，26b $0.834$）；medium（18 个）$17/18$、$0.816$（1024 $0.746$，实验 24 $0.779$，实验 27 $0.780$，26b $0.835$）；large（30 个）$30/30$、$0.920$（1024 $0.841$，实验 24 $0.882$，实验 27 $0.904$，26b $0.930$）。三个尺度相对实验 27 都有提升；medium 仅匹配 HD95 从实验 27 的 $6.990$ 降到 $4.381$，仍高于实验 24 的 $3.903$ 和 26b 的 $2.230$。small 仍只有 2 个，不宜单独当结论。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，从左到右是官方 1024 proto、实验 24 的 U-Net 128、实验 27 的 U-Net 256、Mask R-CNN 教师、YOLO 框 + 教师 mask、本次 YOLO 框外扩 + PIDNet-S。图在 `boundary-refine-pidnet/aligned/`。近看大气球时，各条都是圆边，没有 14/28 的台阶；三个气球和右侧气球上，PIDNet 的边缘看起来最贴。puffles 簇上，PIDNet 比两个 U-Net 更干净，但接触缝仍不如教师和 26b。和实验 24 / 27 一样，这一段只修已有框里的 mask，没有把那 1 个漏检补回来。
- **结论**：在实验 27 完全相同的框和 256 裁块上，只把第二段换成官方 PIDNet-S 之后，**同口径全部 GT Boundary IoU 和 Mask mAP50-95 超过了实验 27**（BIoU $0.878$ 对 $0.850$，Mask mAP50-95 $0.790$ 对 $0.761$），也继续高于实验 24 和纯 1024 默认解码；匹配数仍是 $49/50$。但 Mask mAP50 没有超过实验 27（$0.885$ 对 $0.893$），甚至略低于纯 1024 的 $0.893$。相对实验 26b 和教师，整体仍有差距：全部 GT BIoU 还差 $0.014$ / $0.031$，Mask mAP50-95 还差 $0.023$ / $0.069$，puffles 是 $0.885$ 对 $0.905$ / $0.910$。另一方面，孤立近景（三个气球、右侧气球）和 small 档这次高于或接近教师。验证集只有 13 张 / 50 实例，不宜把单张近景看重，但「换更强的边界分支网络能再抬全体 BIoU 和 mAP50-95，却仍补不了 YOLO 漏框，也尚未追上教师 mask 头在拥挤簇上的表现」这一方向是清楚的。本次只改了这一条第二段网络，按用户要求先总结，没有自动开下一轮。
- **重要路径**：
  - 第一段权重（只读，实验 17）：`/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`
  - 第一段 val 框（只读，已有预测）：`/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol/preds/imgsz1024`
  - 训练裁块（只读，实验 27）：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-256/crops/`（255 个 npz）
  - 细化网络权重：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-pidnet/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-pidnet/`（`SOURCE.md`、`train.log`、`eval.log`、`ap.log`、`train-metrics.json`、`metrics-ap.json`、`metrics-refine.json`、`scale-metrics.json`、`aligned/`、`preds/`、`vendor/PIDNet/`、`pretrained/`）
  - 配置与代码：`boundary-refine-pidnet/train_pidnet_refine.py`、`boundary-refine-pidnet/score_coco_ap.py`、官方实现 `vendor/PIDNet`（commit `4c158cf`）。预训练权重：`pretrained/pidnet-s_imagenet1k_20230306-715e6273.pth`（OpenMMLab 转换自官方 ImageNet 权重）。没有改任何 yolohub worktree，**未 commit，未 push，未合并 PR #2**，也没有覆盖实验 24 / 26 / 27 的原件。
  - 评测协议：BIoU / 近景 / 尺度分层写入本次目录；`eval-protocol/preds/refine-pidnet/` 与 `metrics/refine-pidnet.json` 是本次新方法自己的文件。实验 8 的五方法对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `boundary-refine-pidnet/`，另有上述新的 `eval-protocol` 预测与指标文件）

## 实验 29. 官方 PIDNet-S 加上当前实例 YOLO 粗 mask 引导（`boundary-refine-pidnet-guidemask`，任务键 CV-30）

- **日期（Asia/Shanghai）**：2026-11-28 15:00:56 在 bogon 上确认没有其他 YOLO / MPS 训练后，开始用实验 27 已有的 255 个训练裁块（已含 0/1 粗 mask）在 MPS 上训带引导支路的官方 PIDNet-S，没有重新抽取、也没有在 val 上重新 `predict`。15:05:10 结束（日志：`PIDNET TRAINING COMPLETE  best_loss=0.2872  elapsed=0.070h`，约 4.2 分钟）。随后用已有的实验 17 val 预测做细化。15:06:37 自写 COCO AP 写完。
- **相对上一基线改了什么**：这是对实验 28 的一次独立对照，**只增加当前实例的 YOLO 粗 mask 作为引导**。框、外扩、原图 256 裁块、官方 PIDNet-S（XuJiacong/PIDNet commit `4c158cf`）、ImageNet 预训练加载方式和训练配方全部与实验 28 相同。假设是：实验 28 只吃 3 通道 RGB，拥挤裁块里常有多个气球，网络可能分不清当前实例，这可能是 puffles（$0.885$ vs 26b $0.905$）和 HD95（$3.061$ vs 26b $1.231$）仍落后教师头的原因之一。官方 3×3 stem **仍是 3 通道**，没有改成 4 通道重训。引导方式预先固定、没有在 val 上搜索：对当前框对应的 1 通道粗 mask（值域 0/1，与实验 24/27 的 npz 一致，同一外扩与 256 resize）做 $3\times 3$、stride 2 的卷积（32 通道，无 bias）再加 BN，在官方 stem 第一个 Conv-BN-ReLU 之后与 32 通道特征相加。BN 的 $\gamma$、$\beta$ 初始化为 0，因此训练起步时引导支路是零残差，eval 初始化时对 logits 的改变为 0（dry-run 已核对）。引导支路 352 个参数。没有换 PIDNet-M/L，没有改裁块尺寸，没有重训 YOLO，没有做 RK3588 / NPU，也没有自动开下一轮。
- **训练 / 推理设定**：训练裁块直接复用 `boundary-refine-256/crops/` 的 255 个 npz（只读，RGB + 粗 mask + GT）。损失与优化器与实验 28 相同：语义 CE（aux_p $\times 0.4$ + main $\times 1.0$）+ 官方 `BondaryLoss`（加权 BCE，系数 20）+ 边界像素语义损失；AdamW（$\mathrm{lr}=10^{-3}$，$\mathrm{weight\_decay}=10^{-4}$）、batch=8、100 epoch、device=mps、`PYTORCH_ENABLE_MPS_FALLBACK=1`、workers 0。按训练损失存 `best.pt`，best 落在第 98 轮，`loss=0.2872`。ImageNet 权重加载仍是 302/479 个张量、6,456,274 参数，unused=0、mismatch=0。评测**不再跑 YOLO predict**：直接读取已有 `eval-protocol/preds/imgsz1024` 的 591 个框和粗 mask，在原图上按实验 27/28 同一规则外扩，把对齐后的粗 mask 与 RGB 一起送进引导 PIDNet，主头 argmax 后贴回。框和置信度按原数组写回，经核对与 `imgsz1024` 逐位相同。591 个框里仍有 35 个外扩后退化，保留 YOLO 粗 mask（556 个被细化）。脚本：`boundary-refine-pidnet-guidemask/train_pidnet_guide.py`。vendor 与预训练权重通过符号链接指向实验 28 目录，没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree。
- **评测口径**：无法对「冻结 YOLO + 第二段 PIDNet」做 `trainer.final_eval()`。主表 Box / Mask mAP 用与实验 19 / 20 / 24 / 26 / 27 / 28 相同的自写 101 点 COCO AP（原图像素、IoU $0.5:0.95$ 共 10 档、Ultralytics 非 scipy 匹配），并用同一脚本重评已有的 `imgsz1024`、`refine`、`maskrcnn-teacher`、`yolo-box-maskrcnn`、`refine256`、`refine-pidnet`，与实验 17 / 24 / 26 / 27 / 28 已记录的同脚本数字逐位相符。**不要把这组 AP 和历史 `trainer.final_eval` 混在同一口径里比较。** Boundary IoU 与近景仍是实验 8 口径。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件），更没有改写实验 24 / 26 / 27 / 28 的原件。
- **指标**（balloon val，13 张 / 50 实例）：
  - 自写 COCO AP（来源 `boundary-refine-pidnet-guidemask/metrics-ap.json`）：Box $0.890$ / $0.753$，Mask $0.893$ / $0.787$。框 AP 与纯 1024 / 实验 28 完全相同（$0.8904487478$ / $0.7526132468$）。相对实验 28（Mask $0.885$ / $0.790$）：Mask mAP50 高 $0.008$（$0.8934255028$，与纯 1024 / 实验 27 的 Mask mAP50 相同），Mask mAP50-95 低 $0.004$（$0.7866989587$ 对 $0.7903984304$）。相对实验 26b（Mask $0.890$ / $0.813$）：Mask mAP50 高 $0.003$，Mask mAP50-95 低 $0.027$。相对教师单独（Mask $0.956$ / $0.859$）仍明显更低。
  - Boundary IoU：本次全部 GT $0.87587$（表内 $0.876$），匹配 $49/50$。相对实验 28 的 $0.87805$ 低 $0.0022$，相对实验 27 的 $0.8504$ 仍高 $0.0255$，相对实验 26b 的 $0.8917$ 低 $0.0158$，相对教师的 $0.9086$（$50/50$）低 $0.0327$。未匹配的仍是同一个中等实例，引导也不能补框。仅匹配 BIoU $0.8937$，**HD95 $2.324$ px，ASSD $0.236$ px**（实验 28 为 $3.061$ / $0.349$，26b 为 $1.231$ / $0.127$，教师为 $0.981$ / $0.113$）。也就是说，这次专门盯的轮廓距离相对实验 28 有明显改善（HD95 降 $0.737$，ASSD 降 $0.113$），但仍大约是 26b 的两倍。
  - 近景裁剪（本次 `boundary-refine-pidnet-guidemask/scale-metrics.json`；对照与已记录数一致）：三个气球 $0.925$（实验 28 $0.922$，26b $0.903$，教师 $0.904$）；右侧气球 $0.914$（$0.899$ / $0.868$ / $0.865$）；黄气球 $0.910$（$0.911$ / $0.911$ / $0.913$）；紫气球 $0.942$（$0.921$ / $0.943$ / $0.948$）；puffles 簇 $0.893$（$0.885$ / $0.905$ / $0.910$）。puffles、三个气球、右侧气球和紫气球都高于实验 28；紫气球已接近 26b；puffles 相对 28 高了 $0.008$，与 26b 的差距从 $0.020$ 收到 $0.013$，仍未追上。黄气球与实验 28 基本持平、略低。
  - 尺度分层（写在本次目录，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）$2/2$、全部 GT BIoU $0.743$（实验 28 为 $0.807$，样本量太小不宜单独当结论）；medium（18 个）$17/18$、$0.823$（实验 28 $0.816$，26b $0.835$），仅匹配 HD95 从实验 28 的 $4.381$ 降到 $2.097$，甚至略低于 26b 的 $2.230$；large（30 个）$30/30$、$0.917$（实验 28 $0.920$，26b $0.930$）。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，对齐图在 `boundary-refine-pidnet-guidemask/aligned/`，列里包括实验 28 的 RGB PIDNet 和本次引导 PIDNet。puffles 接触缝比实验 28 略干净，但仍不如教师 / 26b。紫气球和右侧气球的边缘更贴。和前面几轮两阶段一样，这一段只修已有框里的 mask，没有把那 1 个漏检补回来。
- **结论**：在实验 28 完全相同的框、裁块和 PIDNet-S 上，只加当前实例粗 mask 引导之后，**没有在全部 GT BIoU 或 Mask mAP50-95 上超过实验 28**（BIoU $0.876$ 对 $0.878$，Mask mAP50-95 $0.787$ 对 $0.790$），但 **Mask mAP50 回到了 $0.893$**，而且本次专门关心的 **puffles 和轮廓距离都有改善**：puffles $0.893$ 对 $0.885$，HD95 $2.324$ 对 $3.061$，ASSD $0.236$ 对 $0.349$。相对 26b / 教师，全体 BIoU 仍差 $0.016$ / $0.033$，puffles 仍差 $0.013$ / $0.017$，HD95 仍大约是 26b 的两倍（$2.324$ 对 $1.231$）。这说明「当前实例粗 mask 引导」对拥挤和轮廓离群是有用的，但不是追上教师 mask 头的全部原因；漏框和部分接触缝仍然在。验证集只有 13 张 / 50 实例。本次只改了这一条引导，按用户要求只报告，没有自动开下一轮。
- **重要路径**：
  - 第一段权重（只读，实验 17）：`/Users/figo/cv/yolohub-imgsz-1024/runs/segment/balloon-proto-imgsz-1024/weights/best.pt`
  - 第一段 val 框（只读，已有预测）：`/Users/figo/cv/yolo26-roi-balloon-exps/eval-protocol/preds/imgsz1024`
  - 训练裁块（只读，实验 27）：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-256/crops/`（255 个 npz，含粗 mask）
  - 细化网络权重：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-pidnet-guidemask/weights/best.pt`（以及同目录 `last.pt`）
  - 跑目录 / 日志：`/Users/figo/cv/yolo26-roi-balloon-exps/boundary-refine-pidnet-guidemask/`（`SOURCE.md`、`train.log`、`eval.log`、`ap.log`、`train-metrics.json`、`metrics-ap.json`、`metrics-refine.json`、`scale-metrics.json`、`aligned/`、`preds/`）
  - 配置与代码：`boundary-refine-pidnet-guidemask/train_pidnet_guide.py`、`score_coco_ap.py`。官方实现与 ImageNet 权重通过符号链接指向 `boundary-refine-pidnet/vendor` 与 `pretrained/`（commit `4c158cf`，同一份 OpenMMLab ImageNet 转换）。没有改任何 yolohub worktree，**未 commit，未 push，未合并 PR #2**，也没有覆盖实验 24 / 26 / 27 / 28 的原件。
  - 评测协议：BIoU / 近景 / 尺度分层写入本次目录；`eval-protocol/preds/refine-pidnet-guidemask/` 与 `metrics/refine-pidnet-guidemask.json` 是本次新方法自己的文件。实验 8 的对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `boundary-refine-pidnet-guidemask/`，另有上述新的 `eval-protocol` 预测与指标文件）

## 实验 30. 官方 SOLOv2 ResNet-50 FPN（无 DCN）在 balloon-seg 上微调（`solov2`，任务键 CV-31）

- **日期（Asia/Shanghai）**：2026-11-28 17:43:59 在 bogon 上确认没有其他 YOLO / MPS 训练后，用隔离 conda 环境 `solov2`（未改 `yolo` 环境）开始微调官方 SOLOv2 R-50 FPN。18:14:29 结束（日志：`SOLOV2 TRAINING COMPLETE  elapsed=0.508h  device=mps`，约 30.5 分钟）。随后用同一套自写 101 点 COCO AP / BIoU 协议评测 best checkpoint。这是**独立的实例分割基线**，对标实验 26a 的教师单独，**不是**第二段裁块细化，也**不是**「YOLO 框 + SOLOv2 mask 头」的混合。
- **相对上一基线改了什么**：按用户「试试 solov2」单独开一轮。选用 OpenMMLab MMDetection 3.x 的官方实现（`configs/solov2/solov2_r50_fpn_1x_coco.py`），因为可在这台没有 CUDA 的 Mac 上跑、且配置是 ResNet-50 FPN、**无 DCN**。没有用 WXinlong/SOLO 的旧 mmdet v1 代码，也没有用 AdelaiDet。没有把 SOLOv2 接到 YOLO 框上。微调设定预先固定、没有在 val 上搜超参：输入长边 1024（`Resize(scale=(1024, 1024), keep_ratio=True)`，与教师 `max_side=1024` 对齐）、50 epoch（与教师相同长度；教师 best 在第 31 轮）、batch=2、workers=0、SGD $\mathrm{lr}=0.00125$（官方 1x 在 batch 16 时为 0.01，按线性规则 $0.01\times 2/16$）、momentum 0.9、weight_decay 0.0001、clip_grad max_norm=35、100 iter 线性 warmup 后 MultiStepLR 在第 36 / 44 轮衰减（对应官方 12 epoch 的 [8, 11]）。没有多尺度训练。`filter_cfg.min_size=1`，以免丢掉小气球（官方 COCO 配置是 32）。测试阈预先设为 score_thr / filter_thr $=0.001$（与教师 `score_thresh=0.001` 一样，让 101 点 AP 看到完整排序），mask_thr=0.5，max_per_img=100。从官方 COCO 1x 权重微调，1 类分类头形状不匹配的 `mask_head.conv_cls` 被跳过，其余张量（含 mask feature head）都加载成功。
- **实现与环境**：
  - 仓库：https://github.com/open-mmlab/mmdetection ，vendored 于 `solov2/vendor/mmdetection`，commit `cfd5d3a985b0249de009b67d04f37263e11cdf3d`（`cfd5d3a`，2024-02-05 +0800），包版本 mmdet 3.3.0。
  - 官方权重（链接可用，未用非官方镜像）：https://download.openmmlab.com/mmdetection/v2.0/solov2/solov2_r50_fpn_1x_coco/solov2_r50_fpn_1x_coco_20220512_125858-a357fa23.pth ，SHA-256 `a357fa231fdc664fb78662fb31469a6d15bd6ac644a3efbb069e2cb21bd89073`。
  - 隔离 conda 环境 `/opt/miniconda3/envs/solov2`：Python 3.11.18、torch 2.15.0、torchvision 0.29.2、mmengine 0.10.7、**mmcv-lite 2.1.0**（mmdet 3.3.0 要求 `mmcv>=2.0.0rc4,<2.2.0`）。没有把 mmdet / mmcv 装进 `yolo` 环境。这台 Mac 没有编译版 `mmcv._ext`；官方 SOLOv2 R-50（无 DCN）的 Matrix NMS 是纯 PyTorch，非 CUDA 设备上 FocalLoss 走官方 `py_sigmoid_focal_loss`，运行时不需要编译算子。用 `cpu_mmcv_stub.py` 只解决 `register_all_modules()` 导入其他模型时对 `mmcv.ops` 的依赖。
  - balloon-seg 的 YOLO-seg 多边形已转换成 COCO JSON（train 61 / 255，val 13 / 50），写在 `solov2/annotations/`。
- **训练 / 推理设定**：device 默认本应是 CPU（教师曾在 MPS 上挂过两次）。CPU dry-run（1 次官方 `train_step` + 1 次 `val_step`）3.3s + 0.8s 完成；随后短 MPS dry-run（`PYTORCH_ENABLE_MPS_FALLBACK=1`）2.6s + 0.6s 也稳定完成，未挂起，因此 50 epoch 微调走 MPS + SGD（不是之前会在 `addcdiv_` 挂住的 AdamW）。best 按训练过程中每次 val 的 mmdet `coco/segm_mAP` 存盘（只是 checkpointing，不是在 val 上搜超参）。best 落在**第 6 轮**（mmdet 自己的 segm mAP $0.746$，iter 186），之后到第 50 轮该官方指标回落到 $0.715$。**下面主表数字全部来自自写 101 点协议，不要和 mmdet `CocoMetric` 混用，也不要和历史 `trainer.final_eval` 混用。** 评测用 `weights/best_state.pth`（从 mmengine 完整 ckpt 抽出的纯 `state_dict`；torch 2.15 默认 `weights_only=True`，无法直接加载带 `HistoryBuffer` 的训练 ckpt）。
- **评测口径**：主表 Box / Mask mAP 用与实验 19 / 20 / 24 / 26 / 27 / 28 / 29 相同的自写 101 点 COCO AP（原图像素、IoU $0.5:0.95$ 共 10 档、Ultralytics 非 scipy 匹配），并用同一脚本重评已有的 `imgsz1024`、`refine-pidnet`、`yolo-box-maskrcnn`、`maskrcnn-teacher`，与实验 17 / 28 / 26 已记录的同脚本数字逐位相符。SOLOv2 是无框方法；本次推理时 mmdet 的 `pred_instances.bboxes` 全是 0，Box AP 按预测 mask 的轴对齐外接框重算（Mask AP / BIoU / 近景不受影响，Mask 数字在改框前后逐位相同）。Boundary IoU 与近景仍是实验 8 口径。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件），更没有改写实验 24 / 26 / 27 / 28 / 29 的原件。
- **指标**（balloon val，13 张 / 50 实例）：
  - 自写 COCO AP（来源 `solov2/metrics-ap.json`）：Box $0.844$ / $0.660$（精确值 $0.8435515941$ / $0.6600279540$），Mask $0.881$ / $0.745$（精确值 $0.8805845041$ / $0.7451800298$）。$n_{\mathrm{pred}}=1300$（13 张 $\times$ 官方 `max_per_img=100$，因为 score 门限降到了 $0.001$，会留下大量低分预测；教师单独是 146）。相对官方 proto 1024（Mask $0.893$ / $0.695$）：Mask mAP50 低 $0.013$，Mask mAP50-95 **高** $0.050$。相对实验 28 PIDNet-S（Mask $0.885$ / $0.790$）：Mask mAP50 低 $0.004$，Mask mAP50-95 低 $0.045$。相对实验 26b（Mask $0.890$ / $0.813$）：Mask mAP50 低 $0.010$，Mask mAP50-95 低 $0.068$。相对教师单独（Mask $0.956$ / $0.859$）明显更低。
  - Boundary IoU：本次全部 GT $0.84112$（表内 $0.841$），匹配 **$48/50$**（两阶段方法和纯 1024 是 $49/50$，教师是 $50/50$）。相对纯 1024 的 $0.7999$ 高 $0.041$，相对实验 24 的 $0.8357$ 略高，相对实验 27 的 $0.8504$ 低 $0.009$，相对实验 28 的 $0.87805$ 低 $0.037$，相对 26b 的 $0.8917$ 低 $0.051$，相对教师的 $0.9086$ 低 $0.067$。未匹配的不是那个纯 1024 / 两阶段都漏掉的中等实例（`14898532020_ba6199dd22_k` 本次是 $9/9$，SOLOv2 把它检出来了），而是：`4838031651_3e7b5ea5c7_b` GT index 1、面积 193（small），以及 `8053085540_a72bd21a64_k` GT index 4、面积 4704（medium）。仅匹配 BIoU $0.8762$，**HD95 $4.985$ px，ASSD $0.815$ px**（实验 28 为 $3.061$ / $0.349$，26b 为 $1.231$ / $0.127$，教师为 $0.981$ / $0.113$，纯 1024 为 $6.074$ / $0.656$）。轮廓距离优于纯 1024，但仍明显差于教师 / 26b，也差于 PIDNet-S。
  - 近景裁剪（本次 `solov2/scale-metrics.json`；对照与已记录数一致）：三个气球 $0.924$（实验 28 $0.922$，26b $0.903$，教师 $0.904$）；右侧气球 $0.885$（$0.899$ / $0.868$ / $0.865$）；黄气球 $0.907$（$0.911$ / $0.911$ / $0.913$）；紫气球 $0.945$（$0.921$ / $0.943$ / $0.948$）；puffles 簇 $0.917$（$0.885$ / $0.905$ / $0.910$）。**三个气球和 puffles 都高于教师 / 26b / 实验 28**；紫气球接近教师；右侧气球不如实验 28，但好于 26b / 教师；黄气球略低于对照。
  - 尺度分层（写在本次目录，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）$1/2$、全部 GT BIoU $0.321$（样本量太小）；medium（18 个）$17/18$、$0.755$，仅匹配 HD95 $10.704$（离群较大）；large（30 个）$30/30$、$0.928$（实验 28 $0.920$，26b $0.930$，教师更高）。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，对齐图在 `solov2/aligned/`，列依次是官方 proto 1024、实验 28 PIDNet-S、YOLO 框 + 教师 mask、教师单独、本次 SOLOv2。puffles 接触缝看起来甚至比教师更干净，但全 val 上多漏了 1 个小目标和 1 个中等目标，而且低分预测很多（每张最多 100 个）。标注仍是多边形折线，边缘指标有上限。验证集只有 13 张 / 50 实例。
- **结论**：官方 SOLOv2 R-50 FPN 在同一套数据上可以从 COCO 权重短微调跑起来，作为独立检测/分割基线，**Mask mAP50-95（$0.745$）和全部 GT BIoU（$0.841$）都明显优于官方 proto 1024（$0.695$ / $0.800$）**，近景里 puffles 和三个气球甚至好于教师 / 26b。但它**没有追上教师单独或 YOLO 框 + 教师 mask**（Mask mAP50-95 差 $0.114$ / $0.068$，BIoU 差 $0.067$ / $0.051$，HD95 仍大约是 26b 的四倍），也没有在全体 BIoU 或 Mask mAP50-95 上超过实验 28 的 PIDNet-S 细化。匹配是 $48/50$，比两阶段路径还少 1 个。加上 $n_{\mathrm{pred}}=1300$ 的低分残留，说明它还不能替代教师这条线。按用户要求只做这一轮 SOLOv2，评测和记录写完后没有自动开 PointRend、单独 `mask_ratio`、更密网格、4× proto@1024、补框或 RK3588。
- **重要路径**：
  - 官方预训练权重：`/Users/figo/cv/yolo26-roi-balloon-exps/solov2/pretrained/solov2_r50_fpn_1x_coco_20220512_125858-a357fa23.pth`
  - 微调 best（第 6 轮）：`/Users/figo/cv/yolo26-roi-balloon-exps/solov2/weights/best.pth`（完整 mmengine ckpt）和 `weights/best_state.pth`（纯 state_dict，评测实际加载这个）
  - 跑目录 / 日志：`/Users/figo/cv/yolo26-roi-balloon-exps/solov2/`（`SOURCE.md`、`train.log`、`eval.log`、`metrics-ap.json`、`scale-metrics.json`、`aligned/`、`preds/`、`configs/solov2_r50_fpn_balloon.py`）
  - 配置与代码：`solov2/train_solov2.py`、`eval_solov2.py`、`convert_balloon_to_coco.py`、`score_coco_ap.py`、`cpu_mmcv_stub.py`。没有改 `/Users/figo/cv/yolohub` 或其他已有 worktree，**未 commit，未 push，未合并 PR #2**。
  - 评测协议：BIoU / 近景 / 尺度分层写入本次目录；`eval-protocol/preds/solov2/` 与 `metrics/solov2.json` 是本次新方法自己的文件。实验 8 的对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及完整的 `solov2/` 跑目录和上述新的 `eval-protocol` 预测与指标文件）

## 实验 31. 官方 RTMDet-Ins CSPNeXt-M 在 balloon-seg 上微调（`rtmdet-ins`，任务键 CV-32）

- **日期（Asia/Shanghai）**：2026-11-28 18:28:31 在 bogon 上确认没有其他 YOLO / MPS 训练后，复用实验 30 的隔离 conda 环境 `solov2` 和同一份 MMDetection 3.3.0 checkout，开始微调官方 RTMDet-Ins CSPNeXt-M。18:59:33 结束（日志：`RTMDET-INS TRAINING COMPLETE  elapsed=0.517h  device=mps`，约 31.0 分钟）。随后用同一套自写 101 点 COCO AP / BIoU 协议评测 best checkpoint。这是**独立的实例分割基线**，对标实验 26a 的教师单独和实验 30 的 SOLOv2，**不是**第二段裁块细化，也**不是**和 YOLO 框的混合。
- **相对上一基线改了什么**：按用户「实现 SOLOv2 之后……试一下 RTMDet-Ins」单独开一轮。选用官方中等规格 `configs/rtmdet/rtmdet-ins_m_8xb32-300e_coco.py`（CSPNeXt-M，无 DCN；官方 COCO box AP 48.8 / mask AP 42.1）。微调设定预先固定、没有在 val 上搜超参。相对官方 8×B32、300 epoch、640 输入、Mosaic/MixUp 的 COCO 配方，针对这 61 张小集、并与实验 30 / 教师对齐，事先做了这些调整：输入改为长边 1024 并 pad 到 1024×1024（官方是 640）；50 epoch；没有 Mosaic / MixUp / 最后 20 轮的 `PipelineSwitchHook`；batch=2、workers=0；官方 AdamW，预先固定 $\mathrm{lr}=0.00025$（按官方单卡 batch 32 做线性缩放：$0.004\times 2/32$；若按官方总 batch 256 计则应为 $3.125\times 10^{-5}$，本次没有用后者，也没有在 val 上改学习率），weight_decay=0.05；100 iter 线性 warmup 后从第 25 轮到第 50 轮 CosineAnnealingLR（$\eta_{\min}=0.05\times\mathrm{lr}$，对应官方 150–300 / 300）；保留官方 EMA（`ExpMomentumEMA`，momentum 0.0002）；SyncBN 改成普通 BN（单进程 Mac）。测试阈预先设为 score_thr $=0.001$，NMS IoU 0.6，mask_thr_binary=0.5，max_per_img=100。数据直接复用实验 30 已转换的 COCO JSON。
- **实现与环境**：
  - 仓库：https://github.com/open-mmlab/mmdetection ，与实验 30 同一份 vendored checkout：`solov2/vendor/mmdetection`，commit `cfd5d3a985b0249de009b67d04f37263e11cdf3d`（`cfd5d3a`），包版本 mmdet 3.3.0。没有改 `yolo` 环境。
  - 官方权重（链接可用，未用非官方镜像）：https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet-ins_m_8xb32-300e_coco/rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth ，SHA-256 `6eba602e5fb98ee993cffb1724bd6d51d2e86a69f261147f405e5582ad0098c1`。
  - 模型约 27.5M 参数。`cpu_mmcv_stub.py` 在 mmcv-lite 下用 `torchvision.ops.batched_nms` 提供 RTMDet-Ins 推理需要的 NMS（SOLOv2 用的是纯 PyTorch Matrix NMS，不走这条路径）。keep 索引会转到 CPU `LongTensor`，因为 mmengine 的 `InstanceData` 类型检查不接受 MPS 张量。
- **训练 / 推理设定**：CPU dry-run（1 次官方 `train_step` + 1 次 `val_step`）4.4s + 1.0s 完成。随后短 MPS dry-run（官方 AdamW + `PYTORCH_ENABLE_MPS_FALLBACK=1`）1.2s + 0.2s 也稳定完成、未挂起（教师之前挂住的是另一套栈上的 AdamW）。因此 50 epoch 微调走 MPS + 官方 AdamW。best 按训练过程中每次 val 的 mmdet `coco/segm_mAP` 存盘。best 落在**第 12 轮**（mmdet 自己的 segm mAP $0.557$，iter 372）；第 50 轮该官方指标是 $0.528$。**下面主表数字全部来自自写 101 点协议，不要和 mmdet `CocoMetric` 混用，也不要和历史 `trainer.final_eval` 混用。** 评测加载 `weights/best_state.pth`（从带 EMA / `HistoryBuffer` 的 mmengine ckpt 抽出的纯 `state_dict`；保存时 EMA hook 会把平均权重写进 `state_dict`）。推理时个别图的 mask 会比原图宽少 1 个像素（官方 `_bbox_mask_post_process` 里 `ceil(scale)` 再裁），评测脚本按右侧补零对齐，没有改网络。
- **评测口径**：主表 Box / Mask mAP 用与实验 19 / 20 / 24 / 26–30 相同的自写 101 点 COCO AP，并用同一脚本重评已有的 `imgsz1024`、`refine-pidnet`、`yolo-box-maskrcnn`、`maskrcnn-teacher`、`solov2`，与已记录的同脚本数字逐位相符。RTMDet-Ins 本身有框，Box AP 用模型输出的框。Boundary IoU 与近景仍是实验 8 口径。没有改写实验 8 的 `eval-protocol/aligned/`、`metrics/summary.json`（仍是 2026-11-27 00:51 的原件），也没有改写官方 `scale-stratified.*`（仍是 2026-11-27 18:28:50 的原件），更没有改写实验 24 / 26–30 的原件。
- **指标**（balloon val，13 张 / 50 实例）：
  - 自写 COCO AP（来源 `rtmdet-ins/metrics-ap.json`）：Box $0.897$ / $0.736$（精确值 $0.8971056339$ / $0.7358585271$），Mask $0.897$ / $0.817$（精确值 $0.8971056339$ / $0.8174387563$）。$n_{\mathrm{pred}}=1300$（13 张 $\times$ `max_per_img=100`，score 门限 0.001，和实验 30 一样会留下低分预测）。相对实验 30 SOLOv2（Mask $0.881$ / $0.745$，Box $0.844$ / $0.660$）：Mask mAP50 高 $0.016$，Mask mAP50-95 高 $0.072$，Box 也全面更高。相对实验 28 PIDNet-S（Mask $0.885$ / $0.790$）：Mask mAP50 高 $0.012$，Mask mAP50-95 高 $0.027$。相对实验 26b（Mask $0.890$ / $0.813$）：Mask mAP50 高 $0.007$，Mask mAP50-95 高 $0.004$。相对官方 proto 1024（Mask $0.893$ / $0.695$）：Mask mAP50 略高，mAP50-95 高 $0.123$。相对教师单独（Mask $0.956$ / $0.859$，Box $0.956$ / $0.844$）仍有明显差距，尤其是 Box mAP50-95（$0.736$ 对 $0.844$）。
  - Boundary IoU：本次全部 GT $0.88435$（表内 $0.884$），匹配 **$49/50$**（与纯 1024 / 两阶段相同，好于 SOLOv2 的 $48/50$，教师仍是 $50/50$）。相对 SOLOv2 的 $0.841$ 高 $0.043$，相对实验 28 的 $0.87805$ 高 $0.006$，相对 26b 的 $0.8917$ 低 $0.007$，相对教师的 $0.9086$ 低 $0.024$，相对纯 1024 的 $0.7999$ 高 $0.084$。未匹配的是 `4838031651_3e7b5ea5c7_b` GT index 2、面积 103（small）。那个纯 1024 / 两阶段常漏的中等实例（`14898532020_ba6199dd22_k`）本次是 $9/9$。仅匹配 BIoU $0.9024$，**HD95 $0.698$ px，ASSD $0.110$ px**（实验 30 为 $4.985$ / $0.815$，实验 28 为 $3.061$ / $0.349$，26b 为 $1.231$ / $0.127$，教师为 $0.981$ / $0.113$）。也就是说，在已经匹配上的实例上，本次轮廓距离甚至略优于教师 / 26b；全部 GT BIoU 仍略低于它们，主要是因为还漏了 1 个很小的目标。
  - 近景裁剪（本次 `rtmdet-ins/scale-metrics.json`；对照与已记录数一致）：三个气球 $0.912$（SOLOv2 $0.924$，实验 28 $0.922$，26b $0.903$，教师 $0.904$）；右侧气球 $0.901$（$0.885$ / $0.899$ / $0.868$ / $0.865$）；黄气球 $0.915$（$0.907$ / $0.911$ / $0.911$ / $0.913$）；紫气球 $0.937$（$0.945$ / $0.921$ / $0.943$ / $0.948$）；puffles 簇 $0.915$（$0.917$ / $0.885$ / $0.905$ / $0.910$）。右侧气球和黄气球高于列出的对照；puffles 明显高于实验 28，与 SOLOv2 / 教师接近；三个气球和紫气球略低于 SOLOv2 / 教师。
  - 尺度分层（写在本次目录，**没有改写** `eval-protocol/metrics/scale-stratified.json`）：small（2 个）$1/2$、全部 GT BIoU $0.305$；medium（18 个）$18/18$、$0.872$，仅匹配 HD95 $1.540$；large（30 个）$30/30$、$0.931$，仅匹配 HD95 $0.133$。
- **可视化观察**：只使用实验 8 约定的 5 个固定裁剪，对齐图在 `rtmdet-ins/aligned/`，列依次是官方 proto 1024、实验 28 PIDNet-S、教师单独、SOLOv2、本次 RTMDet-Ins。puffles 接触缝接近 SOLOv2 / 教师，明显好于纯 1024。标注仍是多边形折线，边缘指标有上限。验证集只有 13 张 / 50 实例。和实验 30 一样，$n_{\mathrm{pred}}=1300$ 说明低分门限留下了很多多余预测。
- **结论**：官方 RTMDet-Ins CSPNeXt-M 在同一套数据和同口径评测上，**明显超过实验 30 的 SOLOv2**（Mask $0.897/0.817$ 对 $0.881/0.745$，BIoU $0.884$ 对 $0.841$，匹配 $49/50$ 对 $48/50$，HD95 $0.698$ 对 $4.985$），也超过了纯 1024 和实验 28 的 PIDNet-S 细化（尤其是 Mask mAP50-95 和全部 GT BIoU）。相对 26b，Mask AP 略高（$0.897/0.817$ 对 $0.890/0.813$），全部 GT BIoU 略低（$0.884$ 对 $0.892$）。相对教师单独仍有缺口（Mask mAP50-95 差 $0.041$，BIoU 差 $0.024$，而且教师是 $50/50$），但在已匹配实例的 HD95 / ASSD 上这次甚至略好。它还不能完整替代教师，不过作为官方 one-stage 实例分割基线，已经是目前除教师及其 mask 头之外最接近的一条线。按用户要求只做这一轮 RTMDet-Ins，评测和记录写完后没有自动开下一轮，也没有开 PointRend、单独 `mask_ratio`、更密网格、4× proto@1024、补框或 RK3588。
- **重要路径**：
  - 官方预训练权重：`/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/pretrained/rtmdet-ins_m_8xb32-300e_coco_20221123_001039-6eba602e.pth`
  - 微调 best（第 12 轮）：`/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/weights/best.pth` 和评测用的 `weights/best_state.pth`
  - 跑目录 / 日志：`/Users/figo/cv/yolo26-roi-balloon-exps/rtmdet-ins/`（`SOURCE.md`、`train.log`、`eval.log`、`metrics-ap.json`、`scale-metrics.json`、`aligned/`、`preds/`、`configs/rtmdet_ins_m_balloon.py`）
  - 配置与代码：`rtmdet-ins/train_rtmdet_ins.py`、`eval_rtmdet_ins.py`、`score_coco_ap.py`、`cpu_mmcv_stub.py`。复用实验 30 的 COCO 标注和同一份 mmdet checkout。没有改 `/Users/figo/cv/yolohub`，**未 commit，未 push，未合并 PR #2**。
  - 评测协议：BIoU / 近景 / 尺度分层写入本次目录；`eval-protocol/preds/rtmdet-ins/` 与 `metrics/rtmdet-ins.json` 是本次新方法自己的文件。实验 8 的对齐图和 `metrics/summary.json` 仍是 2026-11-27 00:51 的原件；官方 `scale-stratified.*` 仍是 2026-11-27 18:28:50 的原件。
  - 箱内副本：`/workspace/yolo26-roi-balloon-exps/`（更新后的实验记录、待办，以及 `rtmdet-ins/` 跑目录和上述新的 `eval-protocol` 预测与指标文件）

## 后续如何追加

不要改写上面已经写完的章节。新实验从下一个序号接着写，标题和字段与前面保持一致，便于以后对照。若该次完全沿用「共用协议」，设定栏写「同共用协议」并只记差异即可。指标必须写明数据集、split 和来源（`best.pt` final_eval，或 `results.csv` 的哪一轮）。验证集仍然只有 13 张 / 50 个实例，解释差距时要带上这句话。

把下面这块复制到文末再填：

```markdown
## 实验 N. {名称}（{run-name}）

- **日期（Asia/Shanghai）**：
- **相对上一基线改了什么**：
- **训练 / 推理设定**：
- **指标**（balloon val，13 张 / 50 实例）：
  - `best.pt` final_eval：Box mAP50 … / mAP50-95 …，Mask mAP50 … / mAP50-95 …（来源：…）
  - `results.csv` 最佳 epoch …：Box … / …，Mask … / …（来源：…）
  - 相对哪一次基线、差多少：
- **可视化观察**（尤其特写边缘；写清用了哪几张图）：
- **结论**：
- **重要路径**：
  - 权重：
  - 跑目录 / 日志：
  - 分支 / 提交 / worktree（如有）：
  - 箱内副本（如有）：
```

同时在文首「总表」里加一行，主列仍用 `best.pt` final_eval（或该次实验实际采用的、并在表里注明的口径），不要和 `results.csv` 混成同一组数。
