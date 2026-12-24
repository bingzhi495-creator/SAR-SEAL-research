# 外部比较与证据来源

本说明对应 external.tex 五张表，文献键见 external_refs.tex。表内 AP 均为实例掩膜 AP，百分制。正文中写作的数值差尽可能用未舍入的聚合记录先求差，才按显示位数取舍。实验沿用已完成、可复核的固定预测或训练记录，没有在撰写比较章节时新训练模型。

## HRSID 同图复评

- 历史四个 MMDetection 检查点的参数和指标来自 [replay.json](../sar_compare_20261223/results/replay.json)，配置差异见 [BASELINES.md](../sar_compare_20261223/BASELINES.md)。四组保留旧版 80 类头，只使用原索引 0 的船舶类别，Mask R-CNN、PointRend、DCN 版分别来自第 50 轮，InstaBoost 版第 48 轮。无法确认历史验证集与官方测试集完全分离。
- SOLO、YOLACT 的 HRSID 文件名和图号已映射，指标取 [archive.json](../sar_compare_20261223/results/archive.json)。没有原始训练全过程的证明。YOLACT 导出的空掩膜保留评分。CAT 两行取 [cat.json](../sar_compare_20261223/results/cat.json)，与 [CAT 作者仓库](https://github.com/yeliudev/CATNet)标识的 6× 配方相符。作者表报告的普通版 57.6、增强版 59.6 与同图复评值不相同，故正文采用本地逐图复评。
- GCBANet 的来源为[论文](https://doi.org/10.3390/rs14092165)和[作者存档入口](https://github.com/TianwenZhang0825/GCBANet)，核对了 [gcba.json](../sar_rebuild_20261223/results/gcba.json) 与[档案身份检验](../sar_rebuild_20261223/SAR_MODELS.md)。掩膜评估并非本地重新训练。DFSS 及多尺度 OS-CFAR（A0）采用[同一公开实现](https://github.com/sezginercelik/DFSS/tree/9faf4726f751b16ac85de7497e9d1703a7a7fde0)，同图结果来自 [dfss.json](../sar_rebuild_20261223/results/dfss.json)。A0 是方法内对照，完整 DFSS 为无需神经网络训练的传统算法，训练开发子集曾用于选取部分参数。
- 本文方案分别取 [half_trim 三组汇总](../sar_light_20261224/results/summary.json) 和 [pair 三组汇总](../sar_priority_20261224/balance/results/summary.json)。两种组合各自固定主路，仅更换大船检测和分割权重。

## 从像素恢复实例

[六套语义模型](../sar_rebuild_20261223/results/local_sar.json) 和 [错误统计](../sar_rebuild_20261223/results/errors_sar.json) 对应 UNet++、散射门控、边界、门控加边界、SBRF 无描述子及完整 SBRF，顺序以正文为准。六行属于本地同系列研究。自下而上指从像素概率聚合连通域这一实例形成流程，不把原始 UNet++ 定义为实例模型。采用 [UNet++ 论文](https://arxiv.org/abs/1807.10165)说明基础网络思想。语义 Dice 使用未截断的完整前景，实例 AP 和虚警、漏警使用前 100 个区域。两种分母不同，详见 [LOCAL_SAR.md](../sar_rebuild_20261223/LOCAL_SAR.md)。

## 公开参照范围

[作者仓库的 HRSID 表](https://github.com/Evarray/LFG-Net#performance-on-hrsid)中逐项核对了 10 组成绩与参数，含 Cascade Mask R-CNN、HTC 和 SCNet。官方说明为 12 轮、初始学习率 0.0025，速度设备为 Quadro RTX 6000。使用 [MMDetection 模型目录](https://mmdetection.readthedocs.io/en/latest/model_zoo.html) 及已有实现核对通用算法公开性，未宣称拿到了同版权重。
[DACF-Net 论文](https://doi.org/10.1080/17538947.2026.2696657)摘要和正文表 1 对应的结果分析段落可分别核对双剑号配置的 HRSID AP 63.3、AP75 76.3、小中大目标 AP 62.7、68.9、40.9，与[本地既有项目记录](../sar_compare_20261223/results/reported.json)相符。AP50 和同版参数未核实，表中留空。LFG-Net 星号版与 DACF-Net 双剑号版均没有本地同一权重的 HRSID 推理，不能用后续 PSeg-SSDD 复训的图像说明这两个增强版本。

## 本域微调

- 公开 [LFG-Net 实现](https://github.com/Evarray/LFG-Net)与 [DACF-Net 实现](https://github.com/yang199809/DACF-Net)均有本地训练记录。版本、适配与学习率日程见 [LFG-Net 复训](../sar_hull_20261224/alternative/LFG.md) 和 [DACF-Net 复训](../sar_hull_20261224/baselines/DACF.md)。数值采用 [lfg.json](../sar_hull_20261224/results/lfg.json)、[dacf.json](../sar_hull_20261224/results/dacf.json)、[弱对比首组](../sar_hull_20261224/results/ssdd_test.json)。DACF-Net 实际种子 9201 见训练回执，区别于配置文件默认值。
- 常规采样单主路与 CAT 的三组时限对照采用 [PSeg-SSDD](../sar_repeat_20261223/results/bench_ssdd.json)、[Instance-RSDD 公开](../sar_repeat_20261223/results/bench_rsdd.json)、[采集景隔离](../sar_repeat_20261223/results/bench_scene.json)。匹配对象是本机折算训练秒数。未匹配骨干来源、预训练总预算、数值精度及样本覆盖率。完整遍历附加试验及其不确定性见[训练与统计说明](../sar_repeat_20261223/README.md)。三组均值的适用范围限于这些训练条件。
