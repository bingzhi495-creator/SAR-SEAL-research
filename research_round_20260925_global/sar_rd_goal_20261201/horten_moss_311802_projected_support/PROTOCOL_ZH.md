# Horten–Moss 311802 原始距离支撑与独立渡轮投影

固定读取 0C85 公开 ZIP 中已核验的 IW1 VH 32 包。使用首至末包真实时钟，从 ASF/S3 公开的同名 Sentinel‑1D 还原轨道读取 WGS84 ECEF 位置和速度，另从同次公开 SLC 注记验证其轨道和名义距离。将三个独立渡轮的短时 AIS 插值通过原活动回调输入，地球椭球高度先按零计算，另报 ±25 m 高程假设。以两程光程计算几何斜距。只核对时钟、坐标、距离支持，全程不读峰值来选择任何时刻或目标。 [公开原始输入](../horten_moss_311802_native_transform/RESULT_ZH.md) · [精确 AIS 参照](../horten_moss_iw311802_position_interface/RESULT_ZH.md) · [公开轨道](https://registry.opendata.aws/s1-orbits/)

原始接收窗的名义起点按 rank×PRI+SWST。另加 S1C/D PDU 抑制时延 320/(8×37.53472224 MHz)，投影距离计算同时报告该项为零的敏感性。采样率按原实际 64.345 MHz。从原 512 格中央核验窗及全部完整参考脉冲可卷积窗分别算是否可容纳每个投影。只计算三船的聚合计数及分位，不写坐标、身份和逐对象格点。对传播时刻，按包头为 Rx 的时钟扣 rank×PRI+SWST 推算发射，再用固定点迭代通过 Tx 位置、接收时刻再传播关系求两程光程；另测试包头为 PRI 基点的 Tx 替代。时间公式由官方 IPC/Bistatic 定义约束。仪器实际校准未取得时用名义时延和 ±200 m 明示诊断裕量；即使通过，SAR 成像有效性仍需精确天线驻留和实际船体观测。 [C/D 包定义](https://sentiwiki.copernicus.eu/__attachments/1673968/S1CD-IF-ASD-IF01-0005-Sentinel-1C-1D-SAR-Space-Packet-Protocol-Data-Unit-2.0.pdf#page=38) · [Level‑1 时钟](https://sentinels.copernicus.eu/documents/247904/1877131/Sentinel-1-Level-1-Detailed-Algorithm-Definition#page=148)

若原 512 格覆盖为零且全原始窗有可用支持，则运行原 32 包全斜距匹配滤波并生成动态涵盖每个投影的 ±128 格分数窗，仅统计复数支撑格数量和几何内外，不做散射归属、目标筛选或宣布检出。分开报告独立参照和真实搜索边界。无全水域独立查全，正式海面保持待评分。 [既有距离几何校验](../celtic_82c1_georeferenced_rd/RESULT_ZH.md)
