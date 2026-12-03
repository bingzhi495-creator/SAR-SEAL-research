# 公开海事 SAR 和 RD 船检的训练预算口径

截至 2026 年 12 月 4 日，后续原生斜距 × 方位多普勒学生以 **300 等效轮为主档，500 等效轮为延长档**。100 轮用于较短训练和聚焦 SAR 的 SeaMamba 参照。外部方法若有可复现的官方实现和配方，先用其原输入、原数据划分和原日程核对；论文的机制对照再在相同 RD 数据、候选、初始化来源、批量、实际更新数和评估规则下进行。三种子与预锁工作点沿用已有项目口径。已拟合外部权重的训练轮数、公开配置的名义轮数和实测优化器更新分别记录。

| 研究 | 输入与训练 | 可用证据 |
| --- | --- | --- |
| Loran 等 Faster R-CNN | 机载 X 波段实测斜距 × 方位多普勒，60 轮 | 与项目的输入两轴最接近。使用另一平台和孔径，见 §III。[作者全文](https://elib.dlr.de/189078/1/Ship_Detection_Based_on_Faster_R-CNN_Using_Range-Compressed_Airborne_Radar_Data.pdf#page=2) |
| ESA OpenSAR Insight | Sentinel‑1 距压慢时间，YOLO26n-Pose 特征蒸馏学生 300 轮。公开配置为 640 像素、名义批量 16、AdamW 和余弦 | 作为项目主预算的最近同链参照。按 405 条训练清单、每轮保留尾批且跑满，名义 7,800 次更新；实际更新及停止日志未核实。[发布权重说明](https://huggingface.co/opensar-insight/vessel-detection-model/blob/d585f64625f03d7240f554a78eaec1f462139e65/README.md) · [固定配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/config.yaml#L34-L75) · [步数核算](west_rd_update_count_anchor/RESULT_ZH.md) |
| FM-DETR，2026 年 10 月 | 13,689 个距压训练切片、有效批量 32、最多 100 轮、验证早停耐心 15 | 公开配方按保留尾批且跑满估算 42,800 次更新，实际末轮未核实。[原文](https://www.mdpi.com/2072-4292/18/21/3669) |
| 谭向东等，2026 年《雷达学报》 | 实测 Sentinel‑1 VV/VH 距压复数剖面，单剖面 1,024 个距离单元。表 2 为 500 轮、批量 32、Adam 与余弦 | 模型按距离单元作决策；分阶段训练的逐阶段轮数和实际更新未核实。[原文 §§4.1–4.2及表 2](https://radars.ac.cn/cn/article/pdf/preview/10.12000/JR25185.pdf#page=13) |
| FIHL-Net，2026 年 11 月 28 日 | 聚焦 SAR，SSDD 300 轮、HRSID 500 轮，640×640、批量 4、AdamW | 取 500 为延长档；图像检测指标与实测 RD 整域工作点分别报告。[原文 §3.2](https://www.mdpi.com/1424-8220/26/23/7529#sec3dot2-sensors-26-07529) |
| SeaMamba，2026 | 聚焦 SAR，SSDD／HRSID 100 轮、640×640、批量 16、SGD，按折比较 | 取 100 轮为时序架构的较短预算。公开论文中的视觉扫描与本项目沿真实脉冲扫描的输入不同。[原文 §4.1](https://www.mdpi.com/2079-9292/15/18/4213#sec4dot1) |

更近的聚焦 SAR 研究也在跟踪。11 月 30 日接收的 PASE-Det 当前仅有发布方摘要。IEEE 12 月 CAPR-Net 公开页面给出 HRSID 实验和性能，尚未获得训练长度。两条记录都不用于推断轮数。[PASE-Det 发布页](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1942026/abstract) · [IEEE CAPR-Net 发布页](https://signalprocessingsociety.org/index.php/publications-resources/ieee-signal-processing-letters/2026/12/capr-net-clutter-aware-polyphase-and-receptive-field-routing-sar-ship-detection)

项目对比的 300 轮按全程样本槽位和独立拟合对象数定义。137 个对象、每批 24 的学生完整拟合为 1,713 次更新，167 个对象和同样批量的整域排序头为 2,088 次更新，204 个候选全批训练的脉冲 Mamba 为 300 次更新。平衡有放回抽样时，等效轮数不意味着逐对象实际出现次数一致。拟合、校准、推理和全流程时间单列，分别记录硬件、训练分辨率及预训练来源。

已执行的 CNN 和蒸馏证据见 [原生 RD 蒸馏 300／500 轮](native_rd_distillation_length/RESULT_ZH.md)、[300 轮同预算学习率对照](native_rd_distillation_schedule/RESULT_ZH.md)、[整域分段训练](west_rd_training_length_profile/RESULT_ZH.md) 和 [7,800／42,800 步诊断](west_rd_update_count_anchor/RESULT_ZH.md)。历史回放用于解释现象；独立过境须另行给出锁定后的联合查准、召回、已验证面积和计费误报。
