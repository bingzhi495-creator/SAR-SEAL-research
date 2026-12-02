# X 波段公开复数采集能否提供同次 RD 和聚焦 SAR

**可以实际读到另一种实测源。** 2024 年 12 月 21 日，Umbra-08 在萨凡纳民用港区发布同一次 VV 观测的补偿相位历史 CPHD、聚焦复数 SICD 和地理校正 GEC。CPHD 为 1.1.0、FX、相位符号 −1。完整 CPHD 约 27.30 GB，本次仅读了 31.90 MB 指定字节。64 个连续实测脉冲、每脉冲原始 61,875 个频率样本，共有频带约 822.43 MHz。变成 **64×18,905** 个功率值后，差分斜距格距 0.182 m，慢时间频率格距 113.59 Hz。快轴的直接复数和相对差 2.68×10⁻¹¹，能量差约 1.1×10⁻¹⁵。慢时间使用实际脉冲时刻计算复数和。[原作者 CPHD](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Savannah%2C%20Georgia%2C%20United%20States/7019cb54-9e03-45ea-84b9-266eccbc7aeb/2024-12-21-15-56-18_UMBRA-08/2024-12-21-15-56-18_UMBRA-08_CPHD.cphd) · [物理数值与阵列形状](savannah_signal.json) · [Umbra 开放档案及许可](https://registry.opendata.aws/umbra-open-data/)

该差分 RD 掩膜依据每脉冲发收位置和参考点重建，与同次 GEC 在 24 m 平面格比较。43,264 个共同静态地理位置上，正确方向的地面 RD 功率与聚焦强度的 Spearman 相关为 **0.435**，反号和移四分之一频率循环分别为 **0.135** 和 **0.009**。在美国人口普查局两县 Area Water 同时确认为水面的 6,388 个四子点一致格上，三者为 **0.460、0.255、0.130**。扣掉当地海面亮度与波动后，6,164 个可计算背景的格上三者为 **0.136、0.026、−0.002**。共同信息在水面分层后依然可测，较大的原强度相关也包含背景结构。[原作者 GEC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Savannah%2C%20Georgia%2C%20United%20States/7019cb54-9e03-45ea-84b9-266eccbc7aeb/2024-12-21-15-56-18_UMBRA-08/2024-12-21-15-56-18_UMBRA-08_GEC.tif) · [同一参考平面诊断](savannah_plane.json) · [水面分层](savannah_water.json)

按共同背景环在 **3.54767 km²** 的已锁定水域比较。以原短窗真实中点 UTC 15:56:23.556384 为准，前后各 30 秒的独立历史 AIS 夹持为零，前后各 60 秒有两条，报告跨度分别 61 秒和 84 秒。局部对比至少 4 时，RD 报警零次，聚焦报警 15 次，均未在 120 m 内命中。两种表示的前 5 和前 20 个报警也均为 0/2。改为前后各 120 秒，有三个可配参考，固定前 20 时两种表示均为 1/3。时间条件与分母共同报告，留出整海查准率和真实误报。[检测锁定规则](PLANE_PROTOCOL_ZH.md) · [实际报警计数](savannah_water.json) · [两种时钟与匹配复核](../public_xband_phase_history/association.json)

这 64 个脉冲只覆盖 7.8 秒观测中的约 8.7 毫秒。用相同的源文件从固定五个时间位置抽取五个独立 64 矢量窗，实际中心相隔合计 3.796 秒。将同一组整体和水面格的线性功率按水面中位数归一后求平均。相对新的单中窗，水面原强度相关由 **0.447 升至 0.598**，局部对比相关由 **0.148 升至 0.218**。两种真实 RD 在前 5、前 20 或固定阈值均为 0/2；在同一个前 20 的短孔径相干累加对照中，中窗与五窗平均分别在 120 m 命中 **2/2 和 1/2**。四条时间容差与两个成像源的点许可范围由独立公开资料限制，不能由两例确认稳定的身份迁移。输出差分斜距坐标相对厂商参考点，数据及标定与 C 波段不同。[多窗登记](MULTI_PROBE_ZH.md) · [五窗相同格数](savannah_multiview.json) · [五窗水面诊断](savannah_mean_of_five.json) · [独立多窗评价](../public_xband_phase_history/multi_association.json)

2026 年 10 月发布的另一批 Sentinel‑1C/D **65 件未压缩 Level‑0** 也包括船舶和近岸场景，作者正文示范了英吉利海峡及孟加拉近海。该批数据发布在 Copernicus Data Space 的 S3 认证目录，在本研究现用的匿名流程下尚未读到复数像元。萨凡纳的小窗口已经有官方匿名实际字节和同次 GEC，可复算上面的物理关系。[Sentinel‑1C/D 作者论文和访问条件](https://doi.org/10.3390/rs18213682)

**归属** Umbra Synthetic Aperture Radar (SAR) Open Data，2026-12-02 访问，CC BY 4.0。样本和变换属于原发布数据的测量诊断。SAR-derived data © 2024 Umbra Lab, Inc.。
