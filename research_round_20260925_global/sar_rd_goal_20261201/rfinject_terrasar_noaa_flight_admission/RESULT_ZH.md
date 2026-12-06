# TerraSAR‑X 地质灾害目录与 NOAA 航摄影像的时空复核

在 145 个 RFInject Sentinel‑1 IW Level‑0 母景上，DLR TerraSAR‑X `SUPERSITES` 的 145 次联合时空查询全部成功，返回候选 0。NOAA NGS 的 27 个同期公开事件和预航摄目录中，167 个目录名可解析到飞行日。12 对通过宽日期筛查，涉及 5 个雷达母景与 5 个 NOAA 事件，均与官方公布的事件地理外框完全分离。两条路径均未增加可独立判读的海面面积或船舶参考。本轮未进行正式工程评分。[RFInject 普通开放目录](https://huggingface.co/datasets/RFInject/v1) · [DLR 集合说明](https://f.geoservice.dlr.de/web/datasets/tsx_supersites) · [NOAA 开放航摄登记](https://registry.opendata.aws/noaa-eri/)

## TerraSAR‑X

逐景使用母产品名义面外框，取母产品采集 UTC 起止两端各延展 180 秒。真实 `SUPERSITES` 产品的联合时空阳性控制返回同一项，1990 年负向控制返回零。DLR 返回的 `numberMatched` 可为 `null`，逐页回执以 `numberReturned`、50 条限额及续页链接检查。另用 NASA CMR 检查涉及 TerraSAR‑X、COSMO‑SkyMed 与 RCM 的 10 个可发现集合，集合级元数据可见，试取 granule 时都是 HTTP 200 和 `CMR-Hits=0`，仅说明该访问入口没有匿名项级结果。DLR 的 `SUPERSITES` 是定向科学采集档，具有专用使用许可。该结果只覆盖已经检索的公开元数据与 RFInject 母景，其他获取渠道和所有商业档案仍未穷尽。[DLR 公共项级目录](https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/SUPERSITES/items?f=json) · [DLR 数据使用条款](https://geoservice.dlr.de/resources/licenses/supersites/TSX-TDX_GEO-Supersite_UserLicense.pdf)

## NOAA 航摄

用飞行目录日 UTC 00:00 至次日 12:00 覆盖美国及加勒比本地日号与跨 UTC 午夜的情况，同时保留雷达 ±180 秒边界。12 个日期候选全部用五个 NOAA InPort 项的全部地理外框逐一求交。另 15 个预航摄目录名没有可恢复的日级时间，仍保留为未检查精确时钟的条目。官方说明应急影像拼接产品没有逐像元曝光时刻。单张照片的原始档可带几何与时间线索，正式准入还需独立核验 UTC、有效海面与船体可辨度。[官方单幅曝光字段](https://geodesy.noaa.gov/storm_archive/storms/common/shapefile_attributes.htm) · [拼接图说明](https://oceanservice.noaa.gov/hazards/emergency-response-imagery.html) · [官方预航摄入口](https://geodesy.noaa.gov/storm_archive/coastal/viewer/downloads.html)

| NOAA 事件 | 有日期重合的航摄目录 | 雷达母景尾码 | 官方事件面与雷达名义面 |
|---|---:|---|---|
| [Idalia](https://www.fisheries.noaa.gov/inport/item/70657) | 2 | 82FB | 不相交 |
| [Francine](https://www.fisheries.noaa.gov/inport/item/73486) | 3 | 536C | 不相交 |
| [Helene](https://www.fisheries.noaa.gov/inport/item/73570) | 3 | A2A6 | 不相交 |
| [Erin](https://www.fisheries.noaa.gov/inport/item/77558) | 2 | 86BF | 不相交 |
| [Texas Flooding](https://www.fisheries.noaa.gov/inport/item/76335) | 2 | 95F0 | 不相交 |

## 复核

`python verify.py` 使用最终回执离线核验。`python scan.py <普通公开目录缓存> <新回执路径>` 复查网络。正向控制会随公开目录更新，阴性定义和搜索域固定。依赖 requests、beautifulsoup4、Shapely 2、pyproj 及同级 `sarfish_holdout_honduras_reference/probe.py` 的普通公开目录与 Natural Earth 海面缓存。回执保留 HTTP 状态、接收字节数、响应摘要、逐景候选与受测边界。