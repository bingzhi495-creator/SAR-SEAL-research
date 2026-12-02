# 公共补偿相位历史的小窗口实测

除 C 波段 Sentinel‑1 外，核查商业卫星开放的 X 波段补偿相位历史 CPHD。该数据保留逐脉冲复数，但已经应用参考点、硬件和平台补偿。转换所得坐标是**相对参考点的斜距差和慢时间频率**，与 Sentinel‑1 原始脉冲的绝对斜距不自动等价。优先从官方公开目录锁定有同次聚焦产品的民用港区旧采集。用 PVP 时间、采样坐标和通道参数验证，而不是以聚焦幅度的二维变换替代实测。

第一次仅从固定结构决定的完整 64 脉冲段读取原始信号，试验限于 CPHD 1.0/1.1 无额外信号压缩的 FX 通道。按逐脉冲样本原点、间隔和真实带宽取共有频率网格；保留每行的 `AmpSF` 幅度与 `SGN` 相位极性。频率变换的离散时延索引乘光速/2 即单程斜距差。若每个脉冲的绝对起始频率不同，校正至共同频率起点，保持各脉冲相位可比。慢时间沿实测发射时刻，等间隔时使用 FFT，明显不等间隔使用含真实时标的有限和。分别检查字节范围、直接和、功率总量和轴。复数数据、轨道数组和个例船位仅保留本地。遇到 TOA、未知压缩、无有效频率重叠或无法可靠解码时单独记录，避免把空窗口当成失配。

只有对上同次聚焦产品和独立历史民用船舶参考后，才可进入局部检测评价。几何校验关注精确观测足迹和正负对照。该阶段的数值一致性不构成整海精度或旧 C 波段模型迁移结论。[CPHD 标准与参考实现](https://sarkit.readthedocs.io/en/stable/reference/cphd.html) · [FX 与 TOA 定义](https://sarpy.readthedocs.io/en/stable/io/phase_history/cphd1_elements/global.html) · [Capella 官方档案](https://capella-open-data.s3.us-west-2.amazonaws.com/index.html) · [Umbra 公开产品说明](https://docs.canopy.umbra.space/docs/delivered-product-types)
