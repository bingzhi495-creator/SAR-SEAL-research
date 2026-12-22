# HRSID 舰船实例分割的公开实现与边界实验

2026-12-23 核查。本轮优先对照 **DACF-Net 的跨层融合与后处理**，其次检验 **固定候选框后的边界修正**。下文数字来自作者论文或仓库，均未在本轮复现。AP 以百分制列出，框 AP、单阈值 AP、近岸或离岸子集 AP 均不能代替全量 mask AP。

## 同任务的公开实现

[HRSID 数据源](https://github.com/chaozhong2010/HRSID)同时提供 JPG 和 PNG。本项目沿用 [RSI4EO 全监督名单与协议](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/tasks/hrsid-full)，使用 800×800 JPG，训练 3,090 图，按场景留出 552 图验证，官方测试 1,962 图。主指标为 COCO segm AP，IoU 从 0.50 到 0.95，步长 0.05，每图最多 100 条。项目历史上已使用该测试集，重复情况见[本地划分说明](../sar_design_20261222/SCOPE.md)。夜间探索仅以验证结果选型。

| 方法与入口 | HRSID 实例掩膜成绩 | 可核实的条件与比较限制 |
|---|---|---|
| [RSI4EO 全监督训练](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/train/hrsid-full) | [模型卡](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/README_zh.md)给出原系统 **68.68**、发布权重 **68.51** | 采用上述划分。七个 Cascade Mask R-CNN、三个框提示 U-Net 和像素校正器。训练中还利用检测器输出构造困难样本。比较时单列多模型、切片和预训练成本。 |
| [DACF-Net 论文表 1](https://doi.org/10.1080/17538947.2026.2696657) · [官方代码](https://github.com/yang199809/DACF-Net) | 默认 **60.2**，仅换 Soft-NMS **60.8**，仅换 EdgeNeXt-B **62.6**，两项同开 **63.3**。相应框 AP 为 70.9、71.9、72.3、73.2 | 作者按原始 13∶7 划分，测试含近岸 369、离岸 1,593 图。800 输入，12 轮。[EdgeNeXt-B 配置](https://raw.githubusercontent.com/yang199809/DACF-Net/main/configs/dacf_net/hrsid/dacf_edgenext_base.py)默认普通 NMS，验证和测试均指向 test2017.json。移植时需改用项目验证名单。未核实各变体的逐图输出。 |
| [DiffSARShipInst 论文](https://doi.org/10.1016/j.isprsjprs.2025.02.030) · [官方代码](https://github.com/XiaowoXuSAR/DiffSARShipInst) | HRSID **离岸 70.9、近岸 42.6**。全量 AP 未核实，不能按图数加权还原 | [训练配置](https://raw.githubusercontent.com/XiaowoXuSAR/DiffSARShipInst/main/configs/DiffSARShipInst-HRSID-train.yaml)用 500 个候选，[测试配置](https://raw.githubusercontent.com/XiaowoXuSAR/DiffSARShipInst/main/configs/DiffSARShipInst-HRSID-test.yaml)用 1,000 个候选、一步采样。数据使用 COCO 训练和验证别名，未核实其与本地逐图名单一致。 |
| [LFG-Net 官方 HRSID 表](https://github.com/Evarray/LFG-Net#performance-on-hrsid) | 常规 **59.7**，星号版 **63.9**。对应 AP75 为 72.3、76.8 | 12 轮。[数据配置](https://raw.githubusercontent.com/Evarray/LFG-Net/master/configs/_base_/datasets/coco_instance.py)读取原 train2017、test2017。[R50 掩膜头](https://raw.githubusercontent.com/Evarray/LFG-Net/master/configs/lfgnet/LFG-Net_r50_1x_coco.py)设 128 栅格和 700 维 DCT。未核实星号版完整配方。 |

[GCIE-Net](https://www.mdpi.com/2072-4292/18/15/2512)报告 HRSID AP 63.9，本次未核实其官方实现。[RELACT 仓库](https://github.com/aokseen/RELACT#public-statement)声明尚未完整开放代码。本次将这两项保留为文献线索。[MSDFF-Net](https://github.com/SZZ-SXM/MSDFF-Net)针对任意方向框检测，排除出实例掩膜比较。

## 三个可迁移的边界方案

下表只列各自官方仓库的 COCO 实例分割 R50-FPN、1× 配置普通 mask AP。不同实现的基线和训练设置存在差异，不能据此预测 SAR 增益。

| 方法 | 原任务证据 | 对本轮的启发 |
|---|---|---|
| [PointRend](https://github.com/facebookresearch/detectron2/tree/main/projects/PointRend) | COCO 验证 36.2。[选点代码](https://raw.githubusercontent.com/facebookresearch/detectron2/main/projects/PointRend/point_rend/point_features.py)训练混合不确定点与随机点，推理逐级挑选不确定点 | 固定每实例采样量，对比随机、低置信、低置信加双栅格分歧，检验船首船尾修正是否改善 AP90。 |
| [RefineMask](https://github.com/zhanggang001/RefineMask) | COCO val2017 37.3。[推理代码](https://raw.githubusercontent.com/zhanggang001/RefineMask/master/mmdet/models/roi_heads/refine_roi_head.py)将上一级结果写回非边界区 | 在原图坐标限定修正带，比较全图修正和窄带修正。短边很小的船可能整船落入带内，应按短边分层检查。 |
| [BMask R-CNN](https://github.com/hustvl/BMaskR-CNN) | 仓库 COCO 验证 36.6。[边界头](https://raw.githubusercontent.com/hustvl/BMaskR-CNN/master/projects/BMaskR-CNN/bmaskrcnn/mask_head.py)从掩膜生成拉普拉斯边缘，以 BCE 和 Dice 监督，双向交换特征 | 对比等容量卷积分支、仅边缘辅助损失、边缘回注。原有整数顶点填充场表示整船，不能直接当作边缘标签。 |

## 本轮可检验的假设

1. [DACF-Net 颈部源码](https://raw.githubusercontent.com/yang199809/DACF-Net/main/mmdet/models/necks/msagfpn.py)在通道对齐后、FPN 自顶向下相加前，融合 C4、C5 并调制 C2、C3。MSFFM 并联 9×9、3×3、1×5、5×1 深度卷积。可让高层语义调节自有局部强度旁路，分别对照普通相加、等容量卷积、方向卷积和门控。保持 NMS 一致，另做固定预测的 Soft-NMS 对照。
2. [DiffSARShipInst 实例头](https://raw.githubusercontent.com/XiaowoXuSAR/DiffSARShipInst/main/diffsarshipinst/detector.py)在去重后按实例参数分组卷积生成掩膜。可先固定框与排序，比较共享卷积和框条件动态卷积，单独检验定位扰动下的轮廓鲁棒性。该实验只覆盖条件头，无法归因于扩散去噪。
3. 优先做同框、同排序、同算力的窄带修正。记录全流程 mask AP、AP75、AP90、AP95、显存与时延，按场景前缀做配对区间。再单独放开排序。短预算或单种子的结果只用于筛选，冻结方案后再核验历史测试。

检索采用公开网页、作者仓库及论文页面，以 `HRSID "SAR ship instance segmentation" github`、`"DiffSARShipInst" HRSID`、`"DACF-Net" "Soft-NMS"` 为主，按方法名与 DOI 合并重复记录。检索引擎未提供稳定总命中数，本文为定向核查，未覆盖全部论文。作者报告、代码设置和建议实验分开列出。
