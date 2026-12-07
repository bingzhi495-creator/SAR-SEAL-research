# A8BD 与 IW3 burst 092712 的原生和聚焦同源核验

2026-12-05 的 Sentinel-1C A8BD 是独立于翌日 Sentinel-1D 311802 的第二次过境。挪威国家地面段 4283 的公开 ZIP 支持部分读取。SAFE manifest 的 Level-0 来源唯一指向 A8BD。实际读取 IW3 VH XML 中 092712 位于第 7 个 burst，绝对 ID 为 22856452。SLC 零多普勒行起点为 17:01:44.225930 UTC，该 burst 的原始感知起点标注为 17:01:45.372392 UTC。复用此前已核的 32 个同子波束原生回波包，窗口为 17:01:46.142357–46.160744 UTC，原 421,372 B 回波本轮重读 0 B。 [NBS 同次目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1C/2026/12/05/IW/catalog.xml) · [此前原生读数](../horten_moss_exact_native_focus_access/RESULT_ZH.md)

CDSE 4283 VV 与 VH 的官方结束时间同为 17:01:46.271659 UTC。ASF CMR 两极化概念的结束时间均为 17:01:48.488615 UTC，晚 2.216956 s。两个目录范围都包含此前 32 包。实读包头确认原生 IW3 回波首末为 **17:01:45.372399–46.208199 UTC**，连续时间计数覆盖 **1,410** 个脉冲，实测首末间平均间隔约 593.19 μs，与官方生产注释相符。探测邻包验证了回波类型和子波束边界。另一个子波束可共享近似 PRI，单靠时钟间隔会把相邻子波束误并。 [CDSE Burst API](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts) · [ASF 092712 VH 概念](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4441008527-ASF)

回放 Kystverket 原公开接口的 1,786 条定时轨迹点，复核两条渡轮参照。两者均投影在精确配对的聚焦 VH burst 有效样本内。原短窗的 32 个脉冲在两种时标原点下均有至少 200 m 的有效斜距余量，但预计共同方位角扫偏约 −0.692° 至 −0.639°，两个参照在两档稳健波束覆盖下均为 0/32。扩大至真实回波的 1,410 个已知接收时刻，共同覆盖有 48 个连续 −3 dB 脉冲和 111 个连续 −6 dB 脉冲，共有 17 和 80 个可容纳完整 32 脉冲窗的起点。覆盖交集包含两套发射时标、两个斜距原点、三个 WGS84 高度（−25、0、25 m）及方位轴 ±0.05° 扰动。两条轨迹仅为已知正例参照。正式可评分水域为 0 km²。 [原独立航迹核验](../horten_moss_kystverket_position_join/RESULT_ZH.md)

本次实读 30 个原生包头共 2,040 B，原生注释 1,347,788 B，聚焦 VH 注释 933,985 B，以及 manifest 指定的 AUX_INS 和 AUX_CAL 共 1,464,092 B。原生复数样本与聚焦复数像元均为 0 新字节。匹配滤波后的 17,188 个有效原生列为依据包头和参考脉冲长度推算，原生采样频率 46.9184028 MHz，斜距步长 3.19483 m。聚焦文件注释采样率为 64.3452381 MHz，后续需分别使用原生与聚焦列索引。方位阈值是基于同次生产标注轨道、几何多普勒和 CAL 权值的覆盖估算。两个参照的相邻轨迹点间隔为 6–10 秒，原官方 burst 时间内均无直接报位，且局地交叉留点误差不能作为定位精度界。 [Sentinel-1C/D 包协议](https://sentiwiki.copernicus.eu/__attachments/1673968/S1CD-IF-ASD-IF01-0005-Sentinel-1C-1D-SAR-Space-Packet-Protocol-Data-Unit-2.0.pdf#page=32)

