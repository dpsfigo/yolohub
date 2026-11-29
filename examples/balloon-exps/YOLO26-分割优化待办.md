# YOLO26 分割优化待办

基于气球实验、已有对照，以及 2026-11-27 补充的边缘优化方案。已经做过且没有明显提升的，不再原样重复。新实验一次只改一条，结果追加到 [YOLO26-RoI-气球分割实验记录](YOLO26-RoI-气球分割实验记录.md)。验证集只有 13 张图，主表用 `best.pt` 的最终评估（`final_eval`），并保留固定近景对照和 Boundary IoU。

核心原则：边缘平滑不等于边缘准确。不能只看轮廓是否更顺，要以 Boundary IoU、近景对照（以及以后若有的边界距离、测量误差）为准。

## 不再原样重复

- [x] 官方 proto 对照
- [x] RoI 14/28 联合训练
- [x] RoI 28/56（全局提高网格，指标没有更好，棱面还在）
- [x] 当前这套轻量 PointRend
- [x] 推理侧高斯模糊贴回
- [x] 整理实验记录
- [x] 约定评测：固定近景对照，补 Boundary IoU（实验 8）
- [x] RoI 路径加 P2（实验 9，没有好于 14/28，棱面还在）
- [x] 加重 mask 头（实验 10，指标目前是 RoI 里最好的，近景棱面还在；后续若还改 RoI，可把它当作新的 RoI 基线，但不要和分辨率实验叠在一起）
- [x] Dice 加 BCE（实验 11，没去掉棱面）
- [x] 用 proto 检测权重初始化 RoI（实验 12，框和边缘都没有更好）
- [x] 只把官方 proto 提到 4× / 约 320（实验 13，大气球仍然圆，但全 val 没有超过默认 160；训练期评测曾写死 `imgsz/4`，不宜当作对「提高 proto 分辨率」的盖棺结论）

## 建议按这个顺序做

### 1. 先收尾已排队的三项，并补牢评测

- [x] 补数据和增强（Copy-Paste，更多近景、大目标）。见实验记录「实验 14」。本次只改训练增强：官方 proto 基线打开 `copy_paste=0.5`（`copy_paste_mode=mixup`），`scale` 从 0.5（即 [0.5, 1.5]）改为 (0.8, 2.0) 以偏向近景/大目标；不改架构，不改 val。worktree `/Users/figo/cv/yolohub-data-aug`，结果在 `data-aug/`。
- [x] 检查训练集标注边缘质量，尤其近景和大气球；标注本身不顺的话，先修标注再训。见实验记录「评测与标注检查」第 1 节和 `label-audit/结论.md`。结论：训练集多边形整体可用，不必先改写标签再训；近景/大气球的 GT 是折线近似，会干扰边缘指标。没有自动改 label。
- [x] 把大物体、近景质量做成正式指标：沿用固定近景图，并按实例尺度分层报 Boundary IoU。可选再加 HD95、ASSD。气球集目前没有尺寸测量真值，测量误差等有工业量测数据再加。协议见 `eval-protocol/scale_bins.py`、`run_scale_metrics.py`，报表 `eval-protocol/metrics/scale-stratified.md`。本轮在已有 `preds/` 上于 CPU 计算，没有改实验 8 的 `metrics/summary.json`。
- [x] 确认训练中的 val、最终评测和近景对比都用 `retina_masks=True`，并且 proto 评测按实际上采样倍数取值，避免再出现实验 13 那种把原型图写死成 `imgsz/4` 的问题。核对：已有训练的 val / `final_eval` 均为 `retina_masks: false`，且旧 `val.py` 不读该标志，非 native 路径把倍数写死为 4；近景对照脚本已经用 `predict(retina_masks=True)`。修复在隔离 worktree `/Users/figo/cv/yolohub-eval-retina`（CPU 单测 8 项通过）。因 bogon 上已有 official proto `imgsz=1024` 训练占用 MPS，没有用修复代码重跑 final_eval，总表 Mask mAP 仍是旧口径。
- [x] MaskIoU 质量分支（主要用于排序和指标，对近看锯齿帮助可能有限）。见实验记录「实验 15」。本次在默认 RoI 14/28（P3/P4/P5）上加 Mask Scoring R-CNN 式 MaskIoU 分支；训练用 L2 回归预测 mask 与 GT 的 IoU（gain 1.0），推理时 `score = score_cls * pred_mask_iou` 后重排。不叠数据增强、P2、加重头、Dice+BCE。worktree `/Users/figo/cv/yolohub-maskiou`，结果在 `maskiou/`。
- [x] Cascade：先精修框再出 mask。见实验记录「实验 16」。待办原注「放在框有改善之后」；实验 12（better-box）并没有把框做更好（Box 0.817/0.692，低于默认 RoI 14/28 的 0.830/0.721），本次仍是独立对照。在默认 RoI 14/28 上加二阶段精修，训练和推理的 mask 都用精修框。worktree `/Users/figo/cv/yolohub-roi-cascade`，结果在 `cascade/`。

### 2. 提高有效分辨率（优先，不改头结构）

- [x] 提高输入分辨率，训练和推理一致。已优先试 `imgsz=1024`（实验 17），随后又试了 `imgsz=1280`（实验 18）。1024：worktree `/Users/figo/cv/yolohub-imgsz-1024`，结果在 `imgsz-1024/`。1280：worktree `/Users/figo/cv/yolohub-imgsz-1280`，结果在 `imgsz-1280/`。1280 相对 640 仍明显更好，全部 GT 的 Boundary IoU 和匹配数也高于 1024，但主表 Mask mAP50-95（0.700）没有超过实验 17 的 0.724。没有自动接着做反向混合或等值线。不要只把低分辨率图放大来代替真实细节。
- [ ] 不要单独改 `mask_ratio` 来「提高分辨率」：它只下调训练标签，不改变预测尺寸。提高 `imgsz` 时，先让标签和 proto 对齐（默认约 `imgsz/4`）；只有确认预测已经变密、标签明显过粗时，再单独试 `mask_ratio=2`。

### 3. 按物体大小给分辨率

- [x] 反向混合：大物体走官方 proto，小物体或挤在一起的实例走 RoI。见实验记录「实验 19」。只做推理路由、不新训。变体 A 用 proto 640 + RoI 14/28，变体 B 用实验 17 的 proto 1024 + RoI 14/28。孤立大气球（黄/紫/右侧）完整保留了 proto 圆边，没有在大气球上反混；puffles 的近景 BIoU 高于单模型。主表上 A 相对 640 proto 有提升但打不平 1024；B 的 Mask mAP 和全部 GT BIoU 没有超过纯 1024。结果在 `hybrid/`。没有勾「大框更密网格」，也没有自动开等值线。
- [ ] 或者：大框用更密的 mask 网格，小框仍用 14/28。不要再全局提到 28/56。

### 4. 推理解码（单独对照）

- [x] 从 logits 抽等值线（如 marching squares），替代双线性放大再硬阈值。见实验记录「实验 20」。只做推理解码、不新训。主对照是实验 17 的 1024 proto 同一份 `best.pt`，并在 RoI 14/28 和 640 proto 上附加了同一套解码。等值线没有在 Mask mAP、全部 GT BIoU 或近景上超过同权重默认解码，也没有打过纯 1024 默认解码。结果在 `iso-contour/`。
- [x] 随后可单独试 B-spline 或 Savitzky-Golay 轮廓拟合，必须看 Boundary IoU 和近景偏差，不能只看是否更顺。见实验记录「实验 21」。在实验 20 的等值线上单独做了周期 Savitzky-Golay（阶数 3，窗长约 8% 点数、上限 21），没有用 B-spline。拟合没有把边缘做得更准，全部 GT BIoU 没有超过不加拟合的等值线，更低于默认解码。没有自动开第 5 节。

### 5. 损失与更重的细化

- [x] 显式轮廓或边界损失（Boundary / Hausdorff / Contour 选一种）。不要重复已做的 Dice+BCE；单独加在 28 格上多半去不掉棱面，最好跟第 2、3 节的分辨率改动一起看。见实验记录「实验 22」：在实验 17 的官方 proto imgsz=1024 上加了 Kervadec（MIDL 2019）边界损失（$L=L_{\mathrm{BCE}}+1.0\cdot L_{\mathrm{BD}}$），没有用 Dice+BCE，也没有只加在 28 格 RoI 上。主表 Mask mAP50-95 0.664、全部 GT BIoU 0.781，没有超过纯 1024 proto（0.724 / 0.800）。worktree `/Users/figo/cv/yolohub-boundary-loss`，结果在 `boundary-loss/`。后面三项（蒸馏 / U-Net 细化 / 修好评测后的 4× proto）只准备了代码，未在本次开训。
- [x] 若分辨率和混合仍不够，用 Mask R-CNN（或同类）的 mask 做蒸馏。见实验记录「实验 23」：在实验 17 的官方 proto imgsz=1024 上加了冻结 Mask R-CNN（ResNet50-FPN-V2）教师 mask 蒸馏（对学生 proto 做 BCE，权重 1.0），没有叠边界损失、U-Net 或 4× proto。教师在 CPU 上用 SGD 训 50 epoch，`best` 的 val_mask_iou=0.8948（第 31 轮）；学生在 MPS 上 100 epoch，教师推理放 CPU。主表 Mask mAP50-95 0.650、全部 GT BIoU 0.791，匹配 48/50，没有超过纯 1024 proto（0.724 / 0.800，49/50）。worktree `/Users/figo/cv/yolohub-mask-distill`，结果在 `mask-distill/`。
- [x] 再不够则走两阶段：YOLO 出框和初始 mask，裁边界附近 ROI，用小型 U-Net 或细化网络补边缘。见实验记录「实验 24」：冻结实验 17 的官方 proto imgsz=1024 `best.pt`，裁粗 mask 边界附近 128×128 四通道 ROI，用小型 U-Net（约 1.95M 参数，BCE+Dice，MPS 上 100 epoch）细化后贴回，没有重训 YOLO，也没有叠蒸馏、边界损失或 4× proto。同口径全部 GT BIoU 0.836（纯 1024 为 0.800），匹配 49/50；同脚本 Mask mAP50-95 0.748（同脚本重评纯 1024 默认解码为 0.695）。近景里 puffles 簇从 0.760 升到 0.832，黄气球略降。结果在 `boundary-refine/`。无法对这条流水线做 `trainer.final_eval()`，主表 AP 是与实验 19/20 相同的自写 COCO AP，不要和历史 `final_eval` 混比。
- [x] 若仍要再试 320 proto：先修好训练期评测，再单独训一次，不要和提高 `imgsz` 叠在一起。见实验记录「实验 25」：在隔离 worktree `/Users/figo/cv/yolohub-proto-4x-evalfix` 上，用修好的 `val.py` / `process_mask_native`（不再写死 `imgsz/4`）从 `yolo26n.pt` 重训 4× / 约 320 proto，imgsz 保持 640，`mask_ratio=2` 与标签对齐，没有把输入提到 1024。主表 `best.pt` final_eval 为 Box 0.837 / 0.715，Mask 0.847 / 0.598；全部 GT BIoU 0.734，匹配 46/50。相对实验 13 旧 320 proto（校正再评 Mask 0.550、BIoU 0.697）有提升，但仍低于实验 17 的纯 1024 proto（Mask 0.724、BIoU 0.800，49/50）。结果在 `proto-4x-evalfix/`。
- [x] 把现成 Mask R-CNN 教师接到 YOLO 上看效果：只做推理对照。教师单独按同一套原图协议重评；再用实验 17 的 YOLO 框接教师 mask 头（不跑教师检测头、不新训）。见实验记录「实验 26」。没有自动开 4×@1024、加强 U-Net、Detectron2 PointRend、单独 `mask_ratio` 或「大框更密网格」。
- [x] 仍用实验 17 的 YOLO imgsz=1024 框，从原图按框外扩约 10%–15% 后裁到 256，用实验 24 的 SmallUNet 细化（任务键 CV-28）。见实验记录「实验 27」。没有自动开单独 `mask_ratio`、更密网格、4× proto@1024、补框或 PointRend。
- [x] 仍用实验 27 的 YOLO 框和原图外扩 12.5% 的 256 裁块，只把第二段换成官方 PIDNet-S（任务键 CV-29）。见实验记录「实验 28」。没有自动开下一轮，也没有开单独 `mask_ratio`、更密网格、4× proto@1024、补框或 PointRend。
- [x] 仍用实验 28 的框、256 裁块和官方 PIDNet-S，只增加当前实例 YOLO 粗 mask 作为零初始化残差引导（任务键 CV-30）。见实验记录「实验 29」。没有自动开下一轮，也没有开补框、更大裁块、4× proto 或换更大网络。
- [x] 在同一套 balloon-seg 和同口径评测上，把官方 SOLOv2 ResNet-50 FPN（无 DCN）当作独立实例分割基线微调并评测（类似实验 26a 教师单独，不是第二段细化，也不是 YOLO 框接 SOLOv2）。见实验记录「实验 30」。没有自动开 PointRend、单独 `mask_ratio`、更密网格、4× proto@1024、补框或 RK3588。
- [x] 在同一套 balloon-seg 和同口径评测上，把官方 RTMDet-Ins CSPNeXt-M 当作独立实例分割基线微调并评测（类似实验 26a / 实验 30，不是第二段细化）。见实验记录「实验 31」。没有自动开下一轮，也没有开 PointRend、单独 `mask_ratio`、更密网格、4× proto@1024、补框或 RK3588。

## 先不做

- 完整迁入 Detectron2 的 PointRend
- 把 CRF、双边滤波、高斯模糊贴回、形态学平滑当主方案（看起来会更顺，但不代表更准；高斯模糊已经试过）
- 单独再调 `mask_ratio`，或在评测未修正时再跑一次 4× proto
- 把 RoI 路径的 P2、全局 28/56、当前轻量 PointRend、proto 检测权重初始化再原样做一遍
- RK3588 等端侧部署验证：等分割方案在数据和指标上稳定后再做，不插入当前这轮对照
