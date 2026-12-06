# 可匿名读取的 RFInject IW 原始母景与美国 CorpsCam 反向配对

2026-12-07 完成。先确认 ESA RFInject 公开档案的 **145 个** IW Level‑0 文件夹，再逐组筛查美国 CorpsCam 查看器实际列出的 **36 个**站点。两库均通过真实访问对照，但没有雷达目录范围与所查站点地域重叠。此次新增同期参照、可评分采集及可评分面积均为 **0**。

## 母景与相机的地域筛查

RFInject 官方匿名根目录无分页，145 个 Zarr 文件夹以卫星、UTC 起止、轨道号与母采集编号逐项关联既有的 145 条母产品目录查询记录。CorpsCam 公告写有 35 站，实际公开查看器本轮解析到 36 个独立站点档案配置，按实际配置作为总体。进入海岸站点地域的目录外包络先用保守条件筛选，地点跨区时用真实部署地点归类。站点配置还包含首次及最后一天，日期只用于约束相机档案，地理排除在日期过滤以前完成。 [ESA RFInject 官方发布](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [CorpsCam 公告](https://storymaps.arcgis.com/stories/f26cbb9a3c7f45ab88da9c0f445167b8) · [公开查看器](https://coastalimaging.erdc.dren.mil/viewers/CorpsCam_Viewer_Public.html) · [145 母景普通目录证据](../rfinject_full_optical_catalogue_join/earth_search.json)

| 查看器分区 | 站点数 | 极宽筛查框命中母景数 | 地点及官方雷达多边形复核 |
|---|---:|---:|---|
| 美国东海岸 | 24 | 0 | 无 |
| 美国太平洋海岸 | 2 | 1 | 9E4B 在内陆，雷达多边形与南加州站点地域南北相隔约 563 km |
| 夏威夷 | 1 | 0 | 无 |
| 五大湖 | 4 | 1 | 614D 在湖区以西，和密歇根湖岸站点地域至少相隔 4.43° 经度 |
| 美国东南内陆 | 4 | 0 | 无 |
| 墨西哥湾美国海岸 | 1 | 0 | 无 |

两个粗命中均实取一条 NASA ASF CMR 精确官方母产品多边形，进一步与覆盖这些相机部署地点的宽地域框相交，结果均为零。地域框用于保守排除，并未用站点位置推断真实可视水域。美国东海岸的目录零交集意味着，这批已知公开母景没有补上此前 Lynnhaven 同期快照缺少的可匿名读取 RAW。 [NASA CMR](https://cmr.earthdata.nasa.gov/search/) · [反向筛查回执](receipt.json) · [Lynnhaven 近时结果](../lynnhaven_corpscam_iw_admission/RESULT_ZH.md)

## 实际读取对照

- **雷达访问对照。** 9E4B 的官方目录窗口为 2021-01-12 01:51:19–01:51:52 UTC。匿名读到首原生组包头前 18,000 字节，按当日 GPS 到 UTC 偏移换算首包为 **01:51:19.942574 UTC**。实取 656 × 23,882 的 complex64 Zarr 配置，并用 HTTP 206 读取首压缩波形块前 1,024 字节，核对 Zstandard 文件签名。只用作匿名访问对照，未解码或评价船舶。 [雷达官方发布对象](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1b-iw-raw-s-vv-20210112t015119-20210112t015152-025115-02fd69.zarr)
- **同日相机对照。** 夏威夷 Sunset Beach 的 c5 档案同日列出 **12** 张未分页快照。最接近 9E4B 名义时窗的对象名时刻是 **02:00 UTC**，比目录末晚 **488 秒**。对象实际返回 HTTP 206、65,536 字节，核出 2448 × 2048 JPEG，未检出可作为独立拍摄钟的 EXIF 时间字段。该站与 9E4B 分处夏威夷和美国大陆内陆。 [公开 JPEG 对象](https://coastalimaging.erdc.dren.mil/SunsetBeach/Raw/Obliques/c5/2021_01_12/20210112T020000Z.SunsetBeach.c5.snap.jpg)

复算运行 `python -B probe.py`，依赖 Requests、Pillow、PyProj 及 Shapely。默认母景输入为同一续作目录下既有普通公开目录查询回执。保存的结果为查询摘要、公开产品名和聚合量，无原始影像、船位或波形文件。
