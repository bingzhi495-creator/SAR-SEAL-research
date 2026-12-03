# 爱尔兰西岸 D3C7 独立参照复核

2024 年 7 月 13 日的 Sentinel-1A IW VH `D3C7` 过境已取得公开原始脉冲和基线回波。同期船载记录、科学站点、现场活动和光学目录经过时间与位置筛选，未检得合格的独立船舶正样本。该景依然缺少整景检测评估支持。

## 雷达实读

母产品 `S1A_IW_RAW__0SDV_20240713T182326_20240713T182358_054746_06AA71_D3C7` 对应 NASA ASF 两条目录记录，足迹一致，按一次过境计。组 0 首包 HTTP 206 返回 8,192 字节，实测脉冲 UTC 18:23:26.092308，IW2 声明形状为 79 × 24,076。公开 echo 首块使用 91,011 字节，内存解码得到 10 × 6,019 个复数元素，60,190 个均有限，其中 57,941 个非零。没有将波形落盘，也没有建立 RD 单元对应的精确地面足迹。[NASA CMR](https://cmr.earthdata.nasa.gov/search/granules.json?provider=ASF&producer_granule_id=S1A_IW_RAW__0SDV_20240713T182326_20240713T182358_054746_06AA71_D3C7%2A&options%5Bproducer_granule_id%5D%5Bpattern%5D=true) · [ESA Φ-lab RFInject](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20240713t182326-20240713t182358-054746-06aa71.zarr)

## 同期独立来源

| 来源 | 确认结果 |
| --- | --- |
| 爱尔兰海洋研究所航行记录 | `18:19–18:29 UTC` 匿名查询 HTTP 200，返回同一平台的 2 条实测记录，均在名义母足迹外。记录时间为 18:20 和 18:25，最接近母产品时间窗的距离为 62 秒。未作航迹插值。 [官方档案](https://erddap.marine.ie/erddap/info/imipublicunderway/index.html) |
| 国际海洋考察理事会 ICES | 名义足迹外接矩形内逐类查询七类公开测站，整日和母产品前后 180 秒的 14 个查询均 HTTP 200、0 条。另用一个有实测记录的窗口和矩形作阳性对照，CTD 目录返回 1 条。 [ICES 公开 API](https://ocean.ices.dk/scalar/) |
| 海洋研究所 M5 浮标 | 官方目录确认 7 月 13 日部署。公开部署点实际在 D3C7 名义足迹外，条目日期精度为日，两个资源均指机构网页。部署活动无法形成景内同期船位。 [官方项目记录](https://data.gov.ie/ga/dataset/oy-observation-network-imdbon-deployment-of-weather-buoy-at-m5-celtic-sea-from-july-2024-august-2026) |
| Sentinel-2、Landsat | Sentinel-2 L2A 当日外接矩形返回 9 个产品，目录开拍时刻均为 11:43:51.024 UTC，早于雷达约 6 小时 40 分钟。Landsat Collection 2 L2 当日结果为 0。 [Copernicus Data Space](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [Earth Search STAC](https://earth-search.aws.element84.com/v1/) |

这些实测查询的样本覆盖有限，不能推断整个海域无船。此前对同日独立海洋观测与爱尔兰测深航线的范围见[大西洋航次核验](../independent_public_coastal_pairs/RESULT_ZH.md)。

## 波罗的海额外取证

瑞典 Voice of the Ocean 科学滑翔机 `SEA066/M67` 在 2025 年 7 月 24 日的公开任务虽为同日，实际观测始于 `08:29:54 UTC`，全任务最南纬度 `58.114151°N`。对既有 `05:00 UTC` 雷达过境查询 `04:57:00–05:03:30 UTC`，实测 HTTP 404 并明确指出时间超出变量观测范围。该任务首测与雷达相隔超过 3 小时，科学滑翔机的观测也不能替代船舶标注。[数据发布者](https://observations.voiceoftheocean.org/SEA066/M67) · [公开观测字段](https://erddap.observations.voiceoftheocean.org/erddap/info/delayed_SEA066_M67/index.html)

使用 `requests`、`numpy`、`shapely` 和 `zstandard` 执行 `python -B probe.py`，产出带聚合计数的 `receipt.json`。依赖公开接口的可达性，早期 ICES 组合查询曾超时，随后按各类别隔离重试，完整获得 14 条正式查询响应和阳性对照。无单船位置、识别符或原始像元持久化。
