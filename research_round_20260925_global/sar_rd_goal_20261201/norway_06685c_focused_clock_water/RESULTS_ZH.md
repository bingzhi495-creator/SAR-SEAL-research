# 挪威 06685C 独立过境的 ASF 时钟覆盖复验

2024-03-11，Sentinel‑1A 06685C、IW1 VH、第 30 与 33 组。既有挪威海域原生 RD 对照在 641.6043 km² 的开发范围内已取得 4 条 Kystverket 同期广播参照。本次读取匿名汇总验证其数量，未输入船位坐标、训练信息或历史检测分数。本次海图规则和网格与既有搜索区域不同，4 条参照在新网格中的归属保留未知。[独立挪威广播汇总](../norway_beam_window_gate/results.json) · [挪威原生回波覆盖](../norway_rd_search/RESULT_ZH.md) · [Kystverket 观测来源](https://www.kystverket.no/en/sea-transport-and-ports/ais/access-to-ais-data/)

两组原始完整数组均为 1,409×23,684，已有逐块实读和 85 个步长为 16 的 64 脉冲变换核验。此次两组分别实读固定第 720–783 行的全部 16 个距离分块，每个 64×20,313 RD 矩阵有 1,300,032 个有限非零复数格。直接距压误差与 Parseval 检查均通过。完整包头的起始时刻与 ASF 精确感测时刻分别相差 −11.25 和 −1.73 μs。官方列示的聚焦中点分别为 15:43:45.354604 和 15:43:48.111105 UTC。[第 30 组精确 ASF 条目](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2893285837-ASF) · [第 33 组精确 ASF 条目](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2893286673-ASF) · [公有原生数据入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20240311t154317-20240311t154350-052936-06685c.zarr)

## 两种网格分辨率的结果

按 ASF 聚焦中点和正向扫描，在各格的四角、发射与接收腿、两种发射时序及 EGM96 ±5 m 的三种海面高度下核定 64 脉冲窗。窗口始终来自原先已实读的 85 个起点。全部相交海图像元须低于 LAT 1 m。使用实际生产匹配滤波时延、98 样点及 50 m 范围守卫。两份 GRD 生产清单与归档一致，0C98 绑定本组母片，7FEE 绑定同条带相邻重叠母片。两件精确历史 AUX_INS/校准 ZIP 均按官方 MD5 实读验证。公开下行姿态经精轨和 Earth orientation 投影，两个新窗口均通过 64/64 个机械轴正向右视检查。[EMODnet 海图高程](https://emodnet.ec.europa.eu/en/bathymetry) · [实际 AUX_INS](https://sar-mpc.eu/download/2828035c-792f-4ded-be74-a4caecb63169/) · [实际 AUX_CAL](https://sar-mpc.eu/download/55282da1-679d-4ecf-aeef-d06b024451cf/) · [ESA 精轨](https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2024/03/S1A_OPER_AUX_POEORB_OPOD_20240331T070738_V20240310T225942_20240312T005942.EOF.zip)

| EPSG:3035 水面条件 | 500 m 两突发并集 km² | 250 m 两突发并集 km² |
| --- | ---: | ---: |
| 海图、实测斜距、静态相位 | 764.75 | 907.00 |
| ASF 中点标称 −3 与 −6 dB | 764.75 | 907.00 |
| ASF 中点 −3 dB、共同 ±0.05° 轴偏 | 0 | 0 |
| ASF 中点 −6 dB、共同 ±0.05° 轴偏 | **386.75** | **904.875** |
| 保持同窗，地址时钟 −6 dB、共同 ±0.05° | 0 | 2.0625 |
| 保持同窗，两种正向时钟都通过上述约束 | 0 | 0 |
| 保持同窗，ASF 中点反向 −6 dB、共同 ±0.05° | 14.25 | 21.8125 |
| 保持同窗，以首聚焦行作零点，标称 −6 dB | 0 | 0 |

ASF 共同轴偏 −6 dB 条件在 500 米网格保留 1,547 格，两突发共同 17.0 km²。在 250 米网格保留 14,478 格，两突发共同 88.9375 km²。粗格包含更宽的沿轨角度且要求四角同时通过，从而显著减少近边界的合格格数。所有合格距压格的最小静态模型相干功率约 0.872。两组均处在同一次过境，各自的角度比较和面积不可视作独立统计重复。

按波罗的海实测频谱偏好的 ASF 中点安排每格窗口，挪威传递试验给出非零的条件覆盖。地址时钟在相同固定窗下差异明显，两种时钟的共同面积为零。这个结果约束探测器使用短窗的物理范围，绝对电气查表和全场真实船只仍待核验。4 条历史 AIS 也不能构成当时整景的船舶分母，未计算正式召回、精度和误报量。

完整一次成功执行收到 18,988,512 B 公有数据，其中实读原始压缩波形 6,136,387 B。原始下载对象只在内存使用。通过同层的 baltic_5996_whole_water_steering、swansea_iw2_absolute_steering、swansea_iw2_water_support 公共代码和既有数值库复算，运行 python -B measure.py。
