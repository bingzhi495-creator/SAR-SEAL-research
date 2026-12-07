# 194F 的第三次独立过境与原生回波入场

2026-12-07 Sentinel-1C datatake 015545 的 NBS 59B9 聚焦 SAFE manifest 唯一指向原始母景 194F。实际从聚焦 ZIP 读取 IW3 VH 注释 933,224 B，可确认 140335 和 140336 的绝对 burst ID 分别为 22904075 和 22904076。两次名义 VV/VH 覆盖均包含两个港口的五个既有固定码头参照。只对其中 sensing 起点较早的 140335 执行预先固定的原生读取。 [NBS 官方目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1C/2026/12/07/IW/catalog.xml) · [配对与读包协议](PROTOCOL_ZH.md)

从公开 194F ZIP 用单个 HTTP 206 实读 **412,904 B**，通过同一 IW3 VH 原始测量成员的注释、真实包头、边界包实际子波束和连续 PRI 编号，共得到 **32** 个完整原生回波包。实际全扫频 1,410 个脉冲，接收首末为 **05:31:02.319954–03.155754 UTC**。固定 32 脉冲为 **05:31:02.728661–02.747047 UTC**，以首包为零位的偏移 689–720。验证的原生 PRI 为 593.184 µs。原生斜距采样约 3.195 m，每脉冲预计含 19,688 个复采样。本步骤只验证原始测量和包结构，没有解码或读取聚焦像元。 [匿名读包回执](results.json)

Entur 的当天归档索引返回 108 个记录，按事前固定的时间段取近时 5 个航次的 373 条实际事件版本。Kystverket 独立读取 2,273 条公开 AIS 顶点。两个 burst 分别各有两次真实到离跨越，均只有同一条匿名轨迹满足到离泊位/时钟、完整夹逼及双极化覆盖三项条件。此轨迹两侧观测相距 10 秒，两个短 burst 内均无实报点。另一航次未在这套规则下唯一关联。两次 burst 合计只准入一条已知正例轨迹。 [Entur 实时记录文档](https://developer.entur.org/pages-realtime-intro/) · [Kystverket 官方查询](https://kystdatahuset.kystverket.no/ws/swagger/index.html)

CDSE 与 ASF CMR 的两次精确开始时间一致。140335 的 CDSE 结束时间为 05:31:03.224551 UTC，CMR 的较广结束时间为 05:31:05.454668 UTC。两种时间窗均包含已证实的原始 140335 回波。保留 CDSE Burst 名称中的目录平台显示差异，卫星与母景血统取自实际读取的 S1C 59B9 manifest，再与官方时间、burst ID 对齐。 [CDSE Burst API](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts) · [ASF CMR 概念](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4442994330-ASF)

逐一投影独立轨迹至同母景的 VH 有效样本掩膜，140335 为 **0／9**，140336 为 **9／9**。九次检查涵盖该 burst 起点、中点和末点，以及 WGS84 上 −25、0、25 m 三个高度假设。已读的 140335 窗在两种斜距原点下 32／32 通过 200 m 斜距余量，但两个稳健方位阈值都为 **0／32**，相对预计方位轴偏差为 +0.652° 至 +0.685°。在整个实证接收扫频上，模型给出 68 个连续 −3 dB 支撑脉冲和 130 个连续 −6 dB 支撑脉冲。可据此登记新的范围复验，现阶段仅用于判定技术入场和原固定窗覆盖缺失。140336 没有读取原生回波；本次也未读取任何聚焦像元。 [独立几何与波束辅助回执](geometry.json)

回放命令为 `python -B -X utf8 study.py replay.json` 和 `python -B -X utf8 geometry.py geometry.replay.json`，依赖 requests、NumPy、SciPy、pyproj 和 shapely。几何复验以目录内原实读回执作为输入，其中绝对时间统一按 UTC 报告。正式独立可评分水域仍为 0 km²。

