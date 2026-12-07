# A8BD 092712 的 200 m 固定盲扫水域

与 194F 使用同一研究矩形、Kartverket N50 水面和 EPSG:25832 200 m 对齐格心。此次按 A8BD 的 ASF 092712 VV/VH 独立目录足迹求交，两份 N50 实读内容摘要和既有固定水面一致。名义水面为 **29.633823 km²**。实际取得双极化公开包索引及四段短窗邻域注释，均与已实读的 64 对同步回波回执一致。4283 SAFE manifest 指向 A8BD，独立重读的聚焦 VH XML 摘要一致，原轨道、波束、两斜距原点和两套发射时标可复用。 [ASF VV](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4441008447-ASF) · [ASF VH](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4441008527-ASF) · [真实双极化配对](../horten_a8bd_092712_vv_vh_pair/pairs.json)

| 几何范围 | 合格格心 | 网格与水面交面积 | 完整湿格面积 |
|---|---:|---:|---:|
| 两窗共同距离及对照覆盖 | 750 | 28.789142 km² | 24.48 km² |
| 其中主窗稳健 −3 dB | 100 | 3.820136 km² | 3.44 km² |

共同覆盖要求 32 主窗及 32 尾窗、两斜距原点和两发射时标在 WGS84 的 −25、0、+25 m 高度下均容纳固定局部距离对照。保留每端 145 个距离格以覆盖 ±128 格的最远对照、局部 ±16 格及线性插值，并核对旧口径的 200 m 距离边缘保护。稳健主瓣为共同范围内的子集，要求固定主窗的全部 32 脉冲满足两种时标及三高度、±0.05° 方位轴扰动下的 −3 dB 条件。固定的尾窗不额外加主瓣筛选，以保证两种比较使用完全相同的空间中心。

本次未读取科研波形、AIS 或船位标签。正式独立评分水域为 0 km²。主尾窗的具体时间沿用既有预登记，空间域不使用已知船位。候选格心及几何上下文可在内存由 `prepare()` 获得，返回 `rows, domains, context`。复算 `python -B -X utf8 study.py replay.json` 只输出匿名面积、各格计数和排序摘要。 [几何回执](results.json) · [此前 194F 对照口径](../horten_dec07_194f_140336_blind_water/PROTOCOL_ZH.md)

