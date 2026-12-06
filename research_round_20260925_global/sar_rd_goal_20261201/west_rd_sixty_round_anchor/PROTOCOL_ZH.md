# 与实测 RD Faster R-CNN 的 60 轮对照

Loran 等直接在机载 X 波段实测斜距 × 方位多普勒上检测，作者报告 60 轮。把 **60 等效曝光轮**加到现有星载原生 RD 的 100／200／300／500 轮画像，检验三条相同整域排序头在最直接的 RD 输入先例预算下的工作点。模型继续使用既有 337 参数头、167 个已知对象与批量 24，预定每臂每种子 418 次更新和 10,032 个样本槽位。沿用 300 等效轮共有抽样序列前缀，三个种子各自从同初始化起跑，并跑完 60 等效轮内的 AdamW 余弦调度。 [Loran 原文 §III](https://elib.dlr.de/189078/1/Ship_Detection_Based_on_Faster_R-CNN_Using_Range-Compressed_Airborne_Radar_Data.pdf#page=2) · [原训练画像](../west_rd_training_length_profile/PROTOCOL_ZH.md)

沿用原拟合空间块、七月校准、冻结工作点和西非两个历史开发过境。重复 prior 第 100 轮的母景分组、支持和未改分基线。报告高召、严格点及预先约定的固定幅度 0.5 排序诊断。该实验只对齐本体系在相近输入公开先例下的轮数，不涉及外部 Faster R-CNN 的模型或数据复现。正式独立确认未评分。仅保存匿名聚合和配方回执。
