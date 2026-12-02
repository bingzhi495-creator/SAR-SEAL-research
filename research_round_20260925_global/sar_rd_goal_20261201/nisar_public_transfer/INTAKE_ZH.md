# NISAR 民用海域原始回波配对资料核验

2026 年 12 月 3 日查核官方目录、产品规范和历史 AIS 文件响应头。NISAR 的 L 波段 RRSD 保存经校正和对齐的实测雷达脉冲，RSLC 是同次采集形成的聚焦复数图像。可从 RRSD 构造斜距 × 方位多普勒中间图，再与 RSLC 按可观测海域对照。RSLC 的产品名含 Range Doppler，其数据仍是聚焦图像。2026 年 7 月发布的暂定版首次包含 RRSD，首批可用观测始于 6 月 17 日，发布日期为 7 月 20 日。11 月 6 日发布的验证版覆盖从 10 月 21 日开始的常规采集。[NASA ASF 数据产品说明](https://nisar-docs.asf.alaska.edu/products-overview/) · [官方发布时间线](https://nisar-docs.asf.alaska.edu/availability-overview/)

## 目录配对

| 公开民用海域 | 查询时段（UTC） | 成熟度 | 配对过境 | 去版本重复后聚焦帧 |
|---|---|---|---:|---:|
| 休斯敦—加尔维斯顿 | 6 月 17–30 日 | 暂定版 | 5 | 7 |
| 路易斯安那沿海 | 6 月 17–30 日 | 暂定版 | 6 | 8 |
| 丹麦海峡 | 10 月 23 日–12 月 1 日 | 验证版 | 21 | 34 |
| 丹麦西部近海 | 10 月 23 日–12 月 1 日 | 验证版 | 14 | 17 |

不同区域同一次过境可能重合，区域计数各自报告。目录配对要求 RRSD 与 RSLC 的采集周期、轨道号、升降轨方向一致，时间交集非空，两个官方覆盖多边形在同一粗检索框内有面积交集。休斯敦检出的 11 条 RSLC 记录含版本重复，去除产品名最后的版本字段后有 7 帧。目录交集尚未计入雷达有效采样、完整孔径、极化、实际海面掩膜及可评船数。[NASA CMR 官方目录](https://cmr.earthdata.nasa.gov/search/site/collections/directory/ASF/gov.nasa.eosdis)

| 首批候选 | RRSD / RSLC 官方目录 | 主 HDF5 大小（十进制 GB） | 共同标称时段（UTC） |
|---|---|---:|---|
| 休斯敦—加尔维斯顿，2026-06-18 | [G4239627571-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4239627571-ASF) / [G4274497819-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4274497819-ASF) | 27.51 / 25.56 | 11:43:31–11:44:05.999 |
| 路易斯安那，2026-06-18 | [G4239555311-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4239555311-ASF) / [G4239911140-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4239911140-ASF) | 21.70 / 25.56 | 00:37:27–00:38:01.646 |
| 路易斯安那短帧，2026-06-20 | [G4241017414-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4241017414-ASF) / [G4243807046-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4243807046-ASF) | 6.93 / 15.99 | 00:54:05–00:54:25.646 |
| 丹麦西部短帧，2026-10-23 | [G4403991710-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4403991710-ASF) / [G4409802646-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4409802646-ASF) | 2.76 / 5.60 | 18:56:44–18:56:56.774 |
| 丹麦海峡整帧，2026-10-28 | [G4404107733-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4404107733-ASF) / [G4408039841-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4408039841-ASF) | 34.51 / 14.99 | 18:48:10–18:48:46.999 |

按官方地理多边形，10 月 23 日丹麦短帧的共同覆盖约占西部粗框的 41.0%，10 月 28 日丹麦整帧约占海峡粗框的 99.8%。两者分属不同测试海区。这里使用经纬度多边形面积比例，含陆域及可能无可评信号的边缘。

## 船舶与固定设施参考

- **美国海域。** NOAA 公共日文件索引实查覆盖 2026 年 1 月 1 日至 6 月 30 日。6 月 18、20、21 日的压缩文件 HEAD 响应均为 HTTP 200，大小分别为 254、273、267 MB。AIS 公开广播采样间隔为 1 分钟。BSEE 设施在线登记有结构类别及安装、移除日期，可用于筛选过境当日设施。用于空间预筛的政府 GIS 图层位置为近似值，应回到登记记录核查关联设施。两类外部参考均须和实际有效海面重新求交。[NOAA AIS 元数据及获取入口](https://www.fisheries.noaa.gov/inport/item/80362) · [BSEE 设施登记](https://www.data.bsee.gov/Platform/PlatformStructures/Default.aspx) · [BSEE 字段定义](https://www.data.bsee.gov/Platform/PlatformStructures/FieldDefinitions.aspx) · [BSEE 空间图层适用范围](https://www.data.bsee.gov/Mapping/Files/platform_meta.html)
- **丹麦海域。** 官方历史 AIS 的 10 月 23 日、28 日文件 HEAD 响应均为 HTTP 200，大小分别为 610、661 MB。丹麦能源署风机主登记提供海上分类、单机位置、并网和注销信息。单机登记可提供独立固定物参考，变更可能追溯补录。可用已公开的 2023 年点图层辅助查核观测前已登记的风机。[丹麦官方历史 AIS](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/) · [丹麦风机主登记](https://ens.dk/analyser-og-statistik/data-oversigt-over-energisektoren) · [官方历史 GIS 入口](https://ens.dk/analyser-og-statistik/download-gis-filer)

AIS 匹配提供已知船位置。小船、未广播船和接收中断可能造成缺测，待判报警需独立判读或保留未知。固定设施位置与报警邻近也只提供核查线索，邻近船舶和设施的像点需分开审阅。当前目录核验未验证有效覆盖内船舶和设施数量，未生成检测分数，也未开启 Sentinel-1 的正式确认集。

## 复查与获取

1. 请求 NASA CMR 的 `/search/granules.umm_json`，用 `short_name`、`bounding_box`、`temporal` 和 `page_size=100` 检索。美国使用 `NISAR_L0B_RRSD_PROVISIONAL_V1`（`C2853089814-ASF`）和 `NISAR_L1_RSLC_PROVISIONAL_V1`（`C2853145197-ASF`）。丹麦使用 `NISAR_L0B_RRSD_V1`（`C3622265756-ASF`）和 `NISAR_L1_RSLC_V1`（`C3622236985-ASF`）。检索终点分别使用 `2026-07-01T00:00:00Z` 与 `2026-12-02T00:00:00Z`。粗框由西、南、东、北组成，休斯敦 `-95.12,28.95,-94.46,29.84`，路易斯安那 `-91.50,28.42,-89.50,29.43`，丹麦海峡 `10.25,55.00,11.60,55.65`，丹麦西部 `7.10,55.25,8.10,56.05`。这些是区域查询范围。
2. 用 `GranuleUR` 中的周期、轨道、方向分组，以 `TemporalExtent.RangeDateTime` 和 `SpatialExtent.HorizontalSpatialDomain.Geometry.GPolygons` 检查共同覆盖。文件大小来自 `DataGranule.ArchiveAndDistributionInformation.SizeInBytes`，取主 HDF5。上述 granule 链接可直接复查单个条目。
3. 目录可匿名查询，雷达文件须通过免费的 NASA Earthdata 登录。ASF 提供基于 HTTP 的 HDF5 流式子集方式，公开教程以聚焦后产品为例。RRSD 复数回波子集的实际可读性与空间开销待验证。最小丹麦候选整文件约 8.36 GB，加当日 AIS 约 8.98 GB。该候选只有约 12.8 秒共同目录时段，适合先验证数据读取与坐标配对。取样窗、独立标注和跨波段结果应单列报告。[ASF 官方访问说明](https://nisar-docs.asf.alaska.edu/access-overview/) · [ASF HDF5 流式取样说明](https://nisar-docs.asf.alaska.edu/gdal/)

本轮仅读取公开目录和来源页面，并检查 AIS 链接响应头。雷达及 AIS 文件均未下载。