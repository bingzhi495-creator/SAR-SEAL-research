# NOAA ShoreZone 岸线航拍与公开 Sentinel‑1 IW 核验

NOAA ShoreZone 航拍提供独立于 SAR 的 UTC 视频参考。公开接口实际返回肯奈半岛 2022 年 6 月调查的 **19 段、59,545 条飞行位置索引**，从 **2022-06-13 13:27:30 UTC 至 06-18 19:21:16 UTC**，覆盖 6 个日期。首段抽查的三个不同平台位置间隔各为一秒，发布的毫秒 Unix 值与 UTC 字符串一致。飞行日志和接口用于核实时间及航拍平台覆盖。 [NOAA 飞行索引](https://alaskafisheries.noaa.gov/arcgis/rest/services/ShoreZone/MapServer/2) · [NOAA 调查说明](https://www.fisheries.noaa.gov/alaska/habitat-conservation/alaska-shorezone) · [航拍实地日志](https://www.shorezone.org/wp-content/uploads/2026/02/Kenai_Fjords_SZ_Flight_Report_July2022.pdf)

- **现有匿名 RFInject。** 对 145 景母产品的名义足迹，在包住 NOAA 地图服务范围的保守框内仅命中内陆 F690。将该景足迹外框按每边至少 0.05° 放宽后，照片和每秒视频定位层分别接受全时段和前后各扩 180 秒查询，共 4 个 HTTP 200，计数均为 0。另用 CDSE 对该产品精确匹配，成功返回该条目。 [公开雷达档案](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [NOAA 航拍索引](https://alaskafisheries.noaa.gov/arcgis/rest/services/ShoreZone/MapServer)
- **扩展官方原始目录。** 按 19 段飞行的同一空间外框及分日 UTC 采集起点查询 Copernicus Sentinel‑1 IW Level‑0，6 个日期的响应均为 HTTP 200，计数均为 0，无后续分页。相同空间和模式在 2022 年 6 月 13 日至 7 月 14 日之间的范围对照计数为 5。只返回其样例条目用于对照，扩大日期窗不用于评分。 [Copernicus 官方目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [计数与响应摘要](receipt.json)

共读取 14 份 HTTP 200 目录响应，正文 8,472 B。此次航拍记录用于时空筛查，飞机位置和相机实际包含的水面范围需要分别校验。没有读取航拍画面或雷达回波。新增独立评分船只、水域及虚警事件为 0；结论适用于现有匿名母景和上述限定的官方档案查询。 [复跑程序](study.py)

使用现有普通公开目录缓存中的 CMR 与 CDSE 公开母产品几何即可复跑。需要 Python、Requests、Shapely 与该目录同级的现有公开目录读取程序。逐秒抽样坐标在检查中使用，成品仅保留时间和计数。 

```text
python -B study.py <ordinary-public-catalogue-cache> <new-receipt.json>
```

