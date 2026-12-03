# NORA 训练预算与外部方法的可比性核对

2026-12-03（北京时间）。核对对象为聚焦 SAR 的船舶实例分割论文 NORA，附记 12 月 3 日 SAR→RD 船舶搜索工作稿。以下为实验记录与代表性原文的对照。本次没有新增训练或实验成绩。

## 训练量

| 系统 | 已核实训练设置 | 对照范围 |
| --- | --- | --- |
| NORA 的 RF-DETR 与 D-FINE-seg-S 前端 | HRSID 的预训练微调都锁定 E24，即每次 24 轮、17,640 次优化器更新、70,560 次图像访问（2,937 张 FIT 图，加每轮补采）。RF-DETR 按名义 100 轮余弦调度运行至 E24，D-FINE 按名义 55 轮 OneCycle 运行至 E24。 | 两载体访问预算相同，模型、训练参数与增强有差异。已完成 E24，充分收敛及更长预算的效用仍待检验。[RF-DETR 记录](../RFDETR_COMMON5203_DEV705_FROZEN_ACTUAL_20261122.md) · [D-FINE 记录](../DFINE_SEG_EXTERNAL_BASELINE_FIT1_20261112.md) |
| NORA 的 ROH | 冻结载体。标量 ROH 每次拟合 200 次 AdamW，每步 64 对像元。双参考 ROH 每次拟合 1,000 次 AdamW，每步 64 个候选，拟合来自 447 张图的 848 个正预算候选。 | F/L/I 使用同一套标量头预测，等分和可变分配使用同一套双参考头预测。训练量相同，比较固定增删数量或总量下的写回规则。[补充材料 S1–S3](boundary_refinement_supplement.pdf) |
| 本项目适配 PointRend | 与标量 ROH 同用冻结 RF-DETR、HRSID FIT109、200 次 AdamW，训练信号分别为每步 196 个二值掩膜采样点和 64 对分数覆盖率像元。 | 步数和训练图来源匹配。在共享候选、可编辑点与逐侧增删数量下评价排名。参数量、特征、目标和计算量分别按实现报告。[适配及评估](../INSTANCE_RSDD_POINTREND_TRANSFER_ACTUAL_20261122.md) |
| SRNet 原文（2023） | 36 轮端到端训练。 | 本项目另有共同 24 轮复现，仅量化该预算下的载体。[原文 §4.2](https://www.mdpi.com/2072-4292/15/5/1324) |
| DACF-Net（2026） | 12 轮 AdamW。HRSID、PSeg-SSDD 输入分别 800、512，批量 2、4。 | 增强后处理版原报 HRSID／PSeg-SSDD mask AP 63.3／65.7。[原文 §4.2 及结果表](https://www.tandfonline.com/doi/full/10.1080/17538947.2026.2696657?af=R) |
| GCIE-Net（2026） | DEIM-D-FINE 路线，300 轮，AdamW，批量 8，未使用 HGNetv2 预训练权重。 | 原报 HRSID／PSeg-SSDD mask AP 63.9／69.7。[原文 §4.1.2、表 3–4](https://www.mdpi.com/2072-4292/18/15/2512) |
| ARANet（2026） | 原文 §IV-B 报告从头训练 600 轮，SGD，批量 16。 | HRSID／PSeg-SSDD 表 IV 的 mask AP 60.6／67.4。[IEEE 发表页](https://doi.org/10.1109/JSTARS.2026.3720719) · [同一论文全文 §IV-B 和表 IV](https://www.researchgate.net/publication/411814256_ARANet_A_Unified_Representation_Alignment_Framework_for_SAR_Ship_Instance_Segmentation) |
| RSI4EO HRSID full（2026 预印本） | 多个 Cascade Mask R-CNN、U-Net 精修器及像素修正器。发行训练说明的合计为 14.9 个 GB200 GPU 小时。 | HRSID 原报 68.68 mask AP，权重释出后项目方复跑 68.51。采用其任务配方的训练子集、预训练、集成和测试处理。[预印本](https://arxiv.org/html/2610.18845) · [项目代码及权重入口](https://github.com/Yokoya-Lab-UTokyo/RSI4EO) · [训练说明](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/train/hrsid-full) |
| YOLO-Argus（2026） | SGD，批量 32，早停耐心 30 轮。可核文本未给实际完成轮数。 | “30 轮”是早停设定。[原文 §4.2](https://www.aimspress.com/article/doi/10.3934/math.2026923?viewType=HTML) |

轮数、优化步数、每步的样本量、训练输入与初始化共同决定比较口径。24 轮接近部分 12–36 轮的配方，显著短于上述 300–600 轮端到端配方。200/1,000 步是冻结前端后的增量训练成本。该数值只描述写回模块，不包含前端训练与预训练。

## 哪些结果可以支持比较

- **等训练预算的载体比较。** 在 PSeg-SSDD 同 FIT741、DEV187 和相同 E24 图像访问预算下，原生 RF-DETR 为 67.708 mask AP，SRNet 本地复现为 60.540（将其置信门槛放至 0.001 后为 61.134）。SRNet 的作者完整配方与这个 24 轮版本不同，对照包含各架构、初始化和实现的整体差异。这项结果建立 E24 载体选择依据，NORA 的独立增量由冻结后比较给出。[共同 E24 实测](../SRNET_SSDD_FIT741_BASELINE_NATIVE_PATH_20261111.md)
- **等增删量的位置选择。** HRSID DEV705 中独立选点相对距离优先配对，D-FINE +0.811 mask AP，两次 RF-DETR 拟合为 +0.906/+0.838。Instance-RSDD 的同一 74 图历史保留集，独立选点相对限距重配为 RF-DETR +0.479 AP、D-FINE +0.344 AP，两者连续 IoU 配对区间在零以上。一像元和二像元 Boundary IoU 的进一步收益仍未确定。PSeg-SSDD 的对应 +0.021 AP 低于预设 +0.30 AP 门槛。[主张与实测](../TGRS_MANUSCRIPT_EVIDENCE_20261123.md)
- **同训练步数的外部精修适配。** Instance-RSDD Gaofen-3 在同端点、同增删数下，ROH 排名对适配 PointRend 排名 +0.312 mask AP、+0.250 连续 IoU［0.163, 0.338］。允许 PointRend 按其完整 RoI 回贴时，PointRend 为 61.831 AP，ROH 的完整两环支持为 61.631 AP。后者的可写范围与计数不同。74 图同端点、同增删数且取消 Phoenix 原面积门控的对照里，Phoenix AP 高于 ROH 0.308 点，连续 IoU 差仍不确定。[适配 PointRend](../INSTANCE_RSDD_POINTREND_TRANSFER_ACTUAL_20261122.md) · [补充材料 S4](boundary_refinement_supplement.pdf)
- **固定总量下的配比。** 在同一批 SSDD 图像的两种标注下，三次拟合均值提高 +2.299/+1.751 AP。冻结迁移至 SAR-SSP 后 AP 降 0.139 点。[重复拟合](../code/SPSD_PSEG_REPEAT_VARIABLE_SIGNED_BUDGET_SEEDS5298_5299_20261126/ACTUAL.md) · [冻结迁移](../code/SAR_SSP_DFINE_BCE5297_VARIABLE_SIGN_TRANSFER_20261126/ACTUAL.md)
- **与 2026 年端到端论文的绝对 AP。** NORA 的 RF-DETR 路线在 1,962 张 HRSID 官方测试图的历史回顾评估中，原生 54.433、自然量精修 55.454 mask AP。这个数字低于上述几篇论文原报的 HRSID 数字。前端训练图、选型暴露、输入、初始化与后处理尚未统一。现阶段可以写入论文的优势是冻结前端上的低增量成本和特定受控对照的改善。要检验放到更强载体上的收益，应锁定同一强检查点、相同测试集合与掩膜评估，对比原生输出、等预算参考精修和加入 NORA 的输出。RSI4EO 的公开配方和训练权重提供了一项可核验的强前端候选，做正式对照前须核查影像编号、拟合暴露、像素对齐和原版推理预算。[官方划分历史结果](../HRSID_OFFICIAL_FROZEN_REFINEMENT_ACTUAL_20261122.md) · [补充材料 S4](boundary_refinement_supplement.pdf)

## 另一路 SAR→RD 的口径

12 月 3 日工作稿的物理相干确认分数使用原生复数回波计算和冻结的早期阈值校准，训练轮数不适用。弱背景 CNN 是另一项受控实验。三种训练方式每个种子 120 次 AdamW 更新，批量 32，三次初始化配对。训练图来自较早日期的聚焦 SAR，直接评价较晚日期的原生 RD。回顾对齐至 80% 裁片召回，未登记海窗报警 169→82。未登记海窗缺乏穷尽标注，计数表述为报警。整景同检 132 艘时，新级联额外报警 389、原系统 370。物理相干分数在 615 个共同可测候选的锁定点同检 98 艘，额外报警 153 对经典融合 202。整体 AP 为 0.627，OS-CFAR 为 0.666。[等预算训练与原生 RD 评价](../sar_rd_goal_20261201/native_rd_empty_training/RESULT_ZH.md) · [整景与等召回结果](../sar_rd_goal_20261201/SAR_TO_RD_MODEL_ZH.md) · [英文工作稿](../sar_rd_goal_20261201/paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md)

FM-DETR 在反演重建距压 RCShip-1.0 做端到端框检测，训练上限 100 轮，原报框 AP50 为 90.14%。其输入、监督和指标均不同，尚无与本项目原生 RD 的统一排名。两条路线的相同预算证据和外部原报分开保存。[FM-DETR 原文](https://doi.org/10.3390/rs18213669) · [相邻先例核验](../sar_rd_goal_20261201/paper_native_rd_comparison_20261203/PRIOR_COMPARATORS_ZH.md)