# X 波段公开复数采集能否提供同次 RD 和聚焦 SAR

**可以实际读到另一种实测源。** 2024 年 12 月 21 日，Umbra-08 在萨凡纳民用港区发布同一次 VV 观测的补偿相位历史 CPHD、聚焦复数 SICD 和地理校正 GEC。CPHD 为 1.1.0、FX、相位符号 −1。完整 CPHD 约 27.30 GB，本次仅读了 31.90 MB 指定字节。64 个连续实测脉冲、每脉冲原始 61,875 个频率样本，共有频带约 822.43 MHz。变成 **64×18,905** 个功率值后，差分斜距格距 0.182 m，慢时间频率格距 113.59 Hz。快轴的直接复数和相对差 2.68×10⁻¹¹，能量差约 1.1×10⁻¹⁵。慢时间使用实际脉冲时刻计算复数和。[原作者 CPHD](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Savannah%2C%20Georgia%2C%20United%20States/7019cb54-9e03-45ea-84b9-266eccbc7aeb/2024-12-21-15-56-18_UMBRA-08/2024-12-21-15-56-18_UMBRA-08_CPHD.cphd) · [物理数值与阵列形状](savannah_signal.json) · [Umbra 开放档案及许可](https://registry.opendata.aws/umbra-open-data/)

该差分 RD 掩膜依据每脉冲发收位置和参考点重建，与同次 GEC 在 24 m 平面格比较。43,264 个共同静态地理位置上，正确方向的地面 RD 功率与聚焦强度的 Spearman 相关为 **0.435**，反号和移四分之一频率循环分别为 **0.135** 和 **0.009**。在美国人口普查局两县 Area Water 同时确认为水面的 6,388 个四子点一致格上，三者为 **0.460、0.255、0.130**。扣掉当地海面亮度与波动后，6,164 个可计算背景的格上三者为 **0.136、0.026、−0.002**。共同信息在水面分层后依然可测，较大的原强度相关也包含背景结构。[原作者 GEC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Savannah%2C%20Georgia%2C%20United%20States/7019cb54-9e03-45ea-84b9-266eccbc7aeb/2024-12-21-15-56-18_UMBRA-08/2024-12-21-15-56-18_UMBRA-08_GEC.tif) · [同一参考平面诊断](savannah_plane.json) · [水面分层](savannah_water.json)

按共同背景环在 **3.55 km²** 的平面水体上锁定原生 RD 与同期聚焦的局部报警。局部对比至少 4 时，RD 输出 0，聚焦输出 15。两组均另保留前 5 和前 20 个位置供历史相符性诊断。64 脉冲只覆盖该次 7.8 秒观测中的很短一段，整幅高分辨聚焦成果使用了更长孔径；这个比较包含孔径、波段和处理链因素。输出差分坐标是相对厂商参考点，不能直接把 C 波段 RD 的绝对斜距阈值和网络权重搬用。公开材料保留数据入口、源码和聚合表。[检测锁定规则](PLANE_PROTOCOL_ZH.md) · [实际报警计数](savannah_water.json)

2026 年 10 月发布的另一批 Sentinel‑1C/D **65 件未压缩 Level‑0** 也包括船舶和近岸场景，作者正文示范了英吉利海峡及孟加拉近海。该批数据发布在 Copernicus Data Space 的 S3 认证目录，在本研究现用的匿名流程下尚未读到复数像元。萨凡纳的小窗口已经有官方匿名实际字节和同次 GEC，可复算上面的物理关系。[Sentinel‑1C/D 作者论文和访问条件](https://doi.org/10.3390/rs18213682)

**归属** Umbra Synthetic Aperture Radar (SAR) Open Data，2026-12-02 访问，CC BY 4.0。样本和变换属于原发布数据的测量诊断。SAR-derived data © 2024 Umbra Lab, Inc.。
