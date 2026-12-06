# Fishers Island 航空船舶调查与 Sentinel‑1 原始数据准入

2026-12-07 完成公开资料复核。2017 年 7 月 30 日有两次 Sentinel‑1 IW Level‑0 目录过境与调查发生于同一当地日，目录多边形覆盖公开调查边界。船舶位置表只有日期，所核两个档案入口的匿名范围请求均未读到数据。此次新增可评分面积 **0 km²**、可评分采集 **0 次**。

## 调查参考范围

The Nature Conservancy 与合作方在 2017 年进行了七次绕岛航空调查。连续照片有重叠，绕岛航程平均约 27 分钟。团队人工定位调查范围内与海水接触的可见船，记录动力艇、帆船、划桨小艇及无法判定类型的船，也区分航行和停泊状态。预定义范围以离岛约一英里、深度约 40 英尺为界，含部分边界内较深区域。后续飞越可补充位置，同一艘船可能对应多个位置。这个设计提供与 AIS 独立的可见船记录，逐帧可视范围和检出完整性仍需原航片核验。 [调查报告](https://www.conservationgateway.org/ConservationByGeography/NorthAmerica/UnitedStates/edc/Documents/ED_FISMFinalReport.pdf#page=9) · [定位与统计方法](https://www.conservationgateway.org/ConservationByGeography/NorthAmerica/UnitedStates/edc/Documents/ED_FISMFinalReport.pdf#page=10)

实际匿名查询返回两片调查范围，投影到 EPSG:5070 后面积 **30.469625 km²**。船舶位置层去几何查询两页共 **1,551 行**，涵盖报告列出的全部七天。其中 7 月 30 日有 **434 个位置、429 个不同的船舶调查编号**，编号只在当日计去重。全部 1,551 行的日期时间字段均为 00:00:00 UTC，公开层没有附件能力。照片字段可见日期及顺序编号，未提供可核对的航片曝光 UTC。公开表由此可用于日级分层，无法证明航行船在过境瞬时的位置。 [调查范围 129](https://services1.arcgis.com/4TXrdeWh0RyCqPgB/ArcGIS/rest/services/FISM/FeatureServer/129) · [船舶位置 223](https://services1.arcgis.com/4TXrdeWh0RyCqPgB/ArcGIS/rest/services/FISM/FeatureServer/223) · [聚合回执](receipt.json)

## 原始数据实际查询

以发布调查范围外接矩形查询 CDSE 目录，按美国东部夏令时计算当地日期，并用真实发布多边形重新做面积交。整个调查季有 **17** 条 IW Level‑0 目录产品与调查范围正面积相交。七个调查日中仅 7 月 30 日有命中，当日 **3** 条切片的目录多边形各自覆盖调查范围的 **100%**。

| 当地日 | UTC 目录起止 | 当地起始 EDT | 母采集组 |
|---|---|---|---|
| 2017-07-30 | 10:48:09.355–10:48:41.754 | 06:48 | S1B / 00BD05 |
| 2017-07-30 | 10:48:34.355–10:49:03.162 | 06:48 | S1B / 00BD05 |
| 2017-07-30 | 22:42:43.466–22:43:15.866 | 18:42 | S1A / 01DA78 |

前两条切片属于同一母采集。ASF CMR 对三个产品均返回精确 RAW 元数据。对每个产品实际请求 `Range: bytes=0-31`，CDSE 下载入口均应答 HTTP 401。ASF 的档案链接均先应答 HTTP 307 至档案主机，再返回 HTTP 302 至 Earthdata 登录。累计成功读取 **0 字节档案载荷**，未解码原始波形，目录面不能代替有效原生波形支撑。 [CDSE 产品文档](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1) · [ASF 数据访问](https://asf.alaska.edu/data-sets/sar-data-sets/sentinel-1/) · [网络回执](receipt.json)

重新评估需先获得 7 月 30 日带曝光 UTC 的航片或带时间的原始飞行记录、逐帧可视范围，以及相应 IW Level‑0 的合法可读副本。先在过境附近限定共同时空支持，再审核该范围中可计入的船与报警。当前证据支持指定日期和范围的档案定位，不用于计算查准率、召回率或每面积误报。

复算在本目录运行 `python -B probe.py`，依赖 `requests`、`shapely`、`pyproj`。脚本有网络读取上限，逐船属性和范围多边形只使用于内存，输出为匿名聚合及上游查询响应校验值。未写入档案或原始标注。
