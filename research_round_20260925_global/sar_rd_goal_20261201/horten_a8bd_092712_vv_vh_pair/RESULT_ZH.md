# A8BD 第三次过境的双极化原生数据入场

沿用 2026 年 12 月 5 日 A8BD / IW3 / 092712 已经登记的 VH 主窗（实际偏移 682–713）和尾窗（1298–1329），两个窗的时钟边界见预登记。不新增选窗、不查询 AIS 或目标标签。前次普通聚合回执证实有两条独立的渡轮参照，只作记录来源。对应一次过境中的两个实验窗共享同一对参照。 [本次预登记](PROTOCOL_ZH.md) · [以前的参照和适用范围](../horten_a8bd_092712_geometry/RESULT_ZH.md)

公开 NBS 原生测量中，主窗 **32／32**、尾窗 **32／32** VV 与 VH 是确切同脉冲。两路注释时钟差均为 **0 µs**，原始粗细时钟、发射 PRI、采集批次、IW3、回波类型、距离采样、发射 chirp 和波束设置逐包一致。接收通道为 VV 0、VH 1，范围中无缺帧。 [NBS 官方公开档案](https://nbstds.met.no/thredds/catalog/nbsArchive/S1C/2026/12/05/IW/catalog.xml) · [预检回执](preflight.json) · [实读回执](pairs.json)

| 窗口 | 真实同脉冲数 | 新 VV 科学字节 | 重读 VH 科学字节 |
|---|---:|---:|---:|
| 预登记主窗 | 32 | 528,536 | 426,088 |
| 原尾窗 | 32 | 500,708 | 421,372 |
| 合计 | 64 | 1,029,244 | 847,460 |

共实读 **1,876,704 B、128 个原生回波包**。两组 VH 的 SHA-256 与先前公开结果一致。真实 FDBAQ 12 批量、单包解码完全相同。四路短窗各有 32×19,692 个有限复采样，距压后为 32×17,188。原生采样率为 46.9184028 MHz，匹配参考 2,505 点；显式内积复核相对误差不超过 1.45×10⁻¹⁶。公开较大片段出现超时后，通过同四字节域的 64,000 B 子段复读完成。 [源包协议](https://sentiwiki.copernicus.eu/__attachments/1673968/S1CD-IF-ASD-IF01-0005-Sentinel-1C-1D-SAR-Space-Packet-Protocol-Data-Unit-2.0.pdf?inst-v=1d5d1a47-ceec-4a48-8345-fc161fc5e777#page=20)

本轮核验双极化信号及共几何可用性。未计算新的盲扫、船位局部功率、检测分数或误报，各极化阵列只留在计算内存。新增独立海域为 **0 km²**。复算命令 `python -B -X utf8 study.py replay.json --decode --preflight replay_preflight.json`，完整数值复核使用 sentinel1decoder 1.1.1。

