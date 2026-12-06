# 原生 RD 船检训练预算与论文对照

本轮按用户要求再次核对公开训练长度，继续执行同链 ESA 的 300 等效轮主表与 500 等效轮延长档。复现外部基线保留作者的长度、初始化、有效批量、预热、最佳检查点规则。内部同档比较需同时共享独立训练对象、实际更新和选点规则。现有同数据预算曲线的历史冻结结果在 300、500 轮均为 136／165 艘及 538 次计费额外。此次新增固定门、方位几何及正式确认以外的盲扫不拟合模型，登记为零更新。 [作者配方复核](PEER_TRAINING_BUDGET_ZH.md) · [四档历史对照](west_rd_training_length_profile/RESULT_ZH.md) · [固定门迁移](west_baltic_range_gate_transfer/RESULT_ZH.md)

2026 年 12 月 5 日核对公开论文实验设置、作者配置及项目匿名回执。训练主表在项目的 Sentinel-1 原生斜距 × 方位多普勒数据上用 **300 等效轮**。最直接的同链星载参照是 ESA OpenSAR Insight 的距压慢时间蒸馏学生。作者发布的权重标明 300 轮，固定配置为 AdamW、余弦学习率、有效批量 16、640 像素、早停耐心 30。公开学生权重实际记录止于 103 轮，八项验证指标唯一匹配第 73 轮。新增 103 等效轮用以对齐实跑时长，300／500 等效轮分别作为完整上限比较和延长核验。实际成功更新数待核。 [逐轮记录](esa_opensar_student_training_trace/RESULT_ZH.md)机载实测 RD 的 Loran 等 Faster R-CNN 用 60 轮，保留为输入坐标直接相符的外部先例。 [ESA 固定模型卡](https://huggingface.co/opensar-insight/vessel-detection-model/resolve/d585f64625f03d7240f554a78eaec1f462139e65/README.md) · [作者配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/config.yaml#L33-L95) · [Loran 等 §III](https://elib.dlr.de/189078/1/Ship_Detection_Based_on_Faster_R-CNN_Using_Range-Compressed_Airborne_Radar_Data.pdf#page=2)

| 近期作者资料 | 训练配方与使用范围 |
| --- | --- |
| SARES-DEIM v2，2026 年 10 月 | 在官方切分上，聚焦 SAR 的自复现 YOLO／DETR 可兼容对照采用 300 轮、批量 8 和 640×640。另做冻结源域权重的跨数据集测试。用于论文中同一检测配方的比较参照。[实验 §IV](https://arxiv.org/html/2604.04127v2#S4) |
| FIHL-Net，2026 年 11 月 | SSDD 300 轮、HRSID 500 轮，批量 4。支持 500 等效轮作为较长敏感性档。[实验 §3.2](https://www.mdpi.com/1424-8220/26/23/7529#sec3dot2-sensors-26-07529) |
| FM-DETR，2026 年 10 月 | 预测输入为斜距 × 方位慢时间的逆处理距压图。13,689 个训练切片，至多 100 轮，有效批量 32，预训练骨干，StepLR 及 15 轮早停。归入相邻成像阶段的独立作者配方。[数据 §2.1 与训练 §2.6](https://www.mdpi.com/2072-4292/18/21/3669) |
| SeaMamba，2026 年 9 月 | 聚焦图上的 SeaMamba 与 YOLOv8n 均跑 100 轮、批量 16，HRSID 按母景分折。可作为 Mamba 短档参照。[原文 §4.1](https://www.mdpi.com/2079-9292/15/18/4213#sec4dot1) |
| LG-RSD、S-DINO，2026 年 | LG-RSD 为 12 轮、有效批量 16。S-DINO 与原 DINO 共用 36 轮，另一些检测器用 50 或 150 轮。不同架构的公开配方差异较大。[LG-RSD](https://doi.org/10.1038/s41598-026-49935-9) · [S-DINO §4.1](https://www.mdpi.com/2072-4292/18/18/3110#sec4dot1) |
| CAPR-Net，2026 年 12 月 | 出版方摘要介绍 HRSID 实验与对照效果。当前公开正文与实际训练轮数尚未核实。[出版方记录](https://signalprocessingsociety.org/publications-resources/ieee-signal-processing-letters/2026/12/capr-net-clutter-aware-polyphase-and-receptive-field-routing-sar-ship-detection) |

外部基线复现时保留作者公开数据、初始化、阶段和停训规则。内部配对实验在每个预算档共享按母采集划分的数据、拟合对象、批量、随机初始化、采样顺序、优化器、学习率与阈值选取规则。记录训练样本总数、处理样本槽位、实际参数更新、末轮与选中检查点、训练设备及时间。固定批量的本项目训练按 `ceil(目标轮数 × 独立拟合候选数 / 批量)` 得到更新数。平衡有放回采样下，等效轮表示总样本曝光比例，各对象出现次数可能不同。单独报告聚焦教师预训练、RD 学生训练和推理耗时。论文要称优于其他方法，需在相同 RD 数据和评估规则下重跑对应基线。

| 已实测项目训练 | 300 等效轮，每臂每种子 | 500 等效轮，每臂每种子 | 经核验的结果范围 |
| --- | ---: | ---: | --- |
| 原生 RD 小 CNN 与 SAR 蒸馏 | 1,713 更新，41,112 样本槽位 | 2,855 更新，68,520 样本槽位 | 137 个完整拟合对象、批量 24，母采集折外按折实际规模换算。四次历史留出是已定位对象窗。[实训](native_rd_distillation_length/RESULT_ZH.md) |
| 固定配方原生 RD 整域排序头 | 2,088 更新，50,112 样本槽位 | 3,480 更新，83,520 样本槽位 | 167 对象、批量 24。两档冻结高召同为 136／165 艘、538 次计费额外。实际延至 42,800 步的最好同锁点为 136／165、534 次。[轮数档](west_rd_training_length_profile/RESULT_ZH.md) · [步数档](west_rd_update_count_anchor/RESULT_ZH.md) |
| 沿实测脉冲的 Mamba 与同输入卷积 | 300 更新，61,200 样本槽位 | 500 更新，102,000 样本槽位 | 204 对象、全批训练。原序 Mamba 在历史事后同检 132 艘时由 651 降为 496 次计费额外，原检测器为 370 次。[完整对照](west_mamba_500_extension/RESULT_ZH.md) |

原候选双半窗配对使用同一 164 个训练对象：主档 2,050 步／49,200 槽位，延长档 3,417 步／82,008 槽位。两档三臂均在高召和严格口径选择保留原排序。[主档](west_original_halfwindow_rerank/RESULT_ZH.md) · [延长档](west_original_halfwindow_rerank_500/RESULT_ZH.md)

500 等效轮仅用来检验主结论是否受训练长度左右。较短档 100 等效轮用于收敛诊断及与架构文献的配方核查。已完成的训练仍属于公开资料上的历史开发证据。正式独立过境的联合查准、召回与面积误报预算保留未评分。对齐训练长度的首个新对照以同一斜距坐标上的 SAR→RD 特征蒸馏为对象。 [运行前协议](native_rd_range_feature_distillation/PROTOCOL_ZH.md) · [更完整的作者预算表](PEER_TRAINING_BUDGET_ZH.md)

## 蒸馏预热和训练记录

内部论文主档完整训练 300 等效轮。500 等效轮用同一配对种子从各自相同初值重跑，并按完整长度重建余弦日程。向后选择中途检查点时，使用预先规定的开发验证与工作点规则，登记选中检查点的实际更新。正式独立整域只能评估已锁定配置。各外部方法另报告作者配方及已知训练阶段。用相同重复次数复现其设定时，同时记录参考来源、有效批量、每步取样、不同训练对象、母采集和硬件耗时。实际更新数缺作者日志时只给出假设明确的名义估计。

本项目在 300 轮主档用同一配对数据尝试前 30 等效轮逐步增加蒸馏权重。历史窗同检 96 艘的明确非船由 23 增至 28，同址学生的冻结船／明确非船由 118／37 变为 119／37。固定护带为 12 个明确非船及冻结 116／32。主比较保留固定蒸馏损失权重，新预热记录为日程敏感性。对象窗结果及原生整域结果分别评分。 [预热实测](native_rd_distillation_warmup/RESULT_ZH.md) · [同期文献的训练阶段和预算](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)
