# OpenSAR Insight 真实 RD 入场核查

2026-12-01 · 公开原站固定版本 e90a0c0465cfb8484b4f356ef968d976054f453a

- 以 HTTP Range 读取训练、验证距压归档的各 8,388,608 bytes。保留每个归档前三个完整复数数组及其公开 XML。训练 ID 为 1778、1779、1781（2020-04-07），验证 ID 为 2024、2025、2027（2020-05-03），两组来自不同采集。六个数组均为 finite complex64、512 个距离列、632–663 个慢时间行。
- 对各数组做 128 行 Hann 窗、64 行步长和单位化慢时间 FFT，得到 50 张 128×512 的真实局部 RD，最大相对能量误差 4.37×10⁻¹⁶。保持频率轴 cycles/pulse、距离轴本地列索引，因未核准 PRF 和 rescaled 距离标定。此处不声明物理分辨率。
- 六个 XML 都没有发布者船舶标注。裁片可用于输入核查和无标签试验，未知区域不能作独立已确认的背景。公开 XML 全量只作流式字段统计，满足 Is_Vessel=True、Confidence=HIGH、存在 BoundingBox_RC_Local 的至少一船裁片为训练 388/2671、验证 33/311。前缀没有命中这些正例。初步正例获取目标是训练 275、395 和验证 569、3639。作者 RC 转换从聚焦框生成慢时间与距离支持，RC 框不能作为多普勒频率或独立检测真值。
- 训练与验证的 RC 归档分别 10,395,354,466、1,393,837,268 bytes，SLC 等混合 patches 归档分别 3,709,705,598、519,571,798 bytes。四个归档均支持 HTTP Range，尾部均没有 Zstd Seekable Footer。在没有作者压缩索引或独立文件发布时，依据 patch ID 任意跳读的位置未得到证实。本轮未下载完整归档。
- 真实船舶弱监督更新步数为 0，独立定位和虚警分母待核验。可先获取预先指定的高置信正例，用慢时间标注和同距离候选比较软弱监督，并以独立采集分组。需要独立核验目标与杂波后方可计算全搜索域精度。

[公开数据卡](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset) · [距压脚本说明](https://github.com/ESA-PhiLab/OpenSARInsight/tree/main/backend/dataset_generation_scripts/l0_to_range_compressed) · [作者坐标转换说明](https://github.com/ESA-PhiLab/OpenSARInsight/tree/main/backend/dataset_generation_scripts/SLC_to_FullRaw)
