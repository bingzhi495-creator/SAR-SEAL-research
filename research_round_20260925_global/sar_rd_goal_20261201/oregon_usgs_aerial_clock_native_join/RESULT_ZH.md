# 俄勒冈白天航空影像与 Sentinel‑1 IW 时间核验

**新增独立可评分水域 0 km²。** 2026 年 5 月 3 日 USGS 在哥伦比亚河口至 Heceta Head 的航空测量提供完整的公开单图索引。实读 3,930 张照片的名称和 3,930 项相机位置。最近的候选 Sentinel‑1D 原始采集与全套照片中最末实读 GPS 时钟仍分离 8 小时 16 分 41.693 秒。最近的任务过境位于同一当地日约 19:00，按 UTC 跨日；已按两个 UTC 日查询，而非只对齐日历日期。 [USGS 发布与定位方法](https://doi.org/10.5066/P9M3NYWI) · [公开原图索引](https://cmgds.marine.usgs.gov/data-services/rscc/pcmsc_planecam/OR_coastal_20260503/jpg_adobe/)

## 时钟与几何

- 相机文件名记录 08:00:01.80–09:43:46.25，首张、末张和最后一个名义相交位置的原始 JPEG 各匿名读取 65,536 字节，均 HTTP 206。解出 7,360×4,912 像素尺寸、EXIF 照相机钟、子秒及 GPS UTC 日期和秒位。首末 GPS 时钟为 15:59:58 和 17:43:46 UTC。与将摄影机读数加 8 h 的标签相差 0.25–3.80 s，符合档案指向 PST 的编码。官方仍只保证 EXIF 时间量级为数分钟，独立 GPS 标签不等于逐帧快门真 UTC，也没有将文件百秒精度直接作为定位时钟误差。 [详细元数据](https://cmgds.marine.usgs.gov/catalog/pcmsc/DataServices/rscc/pcmsc_planecam/OR_coastal_20260503_metadata.html)
- 实读 USGS KML 的公开 KMZ 79,947 B。KML 含 3,930 个相机位置，没有任意单帧像元足迹多边形或 KML 时间字段。[ASF CMR](https://cmr.earthdata.nasa.gov/search/granules.umm_json) 在同一海岸框和两个 UTC 日返回 30 条局部 burst 条目。60 个相机位置落在聚焦 burst 名义联合足迹中；最后一个位置关联图像 GPS 标签 16:00:57 UTC，距最先母产品起点 9 小时 59 分 30.693 秒。相机位置的几何交集只用于初筛，未用作水域实地覆盖。
- Columbia 河口代表点离最近摄影机位置约 395 m，但该点没有落入查询所得的聚焦 burst 多边形。Astoria 代表点有两条 IW1 双极化时钟，2026 年 5 月 4 日 02:01:19.401720–02:01:22.480943 UTC 及 02:01:22.159996–02:01:25.239219 UTC，距其中最近的摄影机位置约 11.27 km。点间距离采用局部平面近似。由于照片为斜视，位置距离无法确认具体水带是否进入照片。

## 原始产品入口

[Copernicus](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) 在 5 月 3 日 00:00 UTC 至 5 月 5 日 00:00 UTC 的有界查询返回 3 个 RAW 产品，均属 Sentinel‑1D datatake 004629。最早产品为 DF4A（5 月 4 日 02:00:27.693291 UTC），另外两个为 111C 和 32F2。三条准确的公开 NASA CMR 目录记录均已读取，下载端点实际返回 307 到 ASF 文件服务器，再返回 302 至 Earthdata 登录。[MET Norway NBS 当日目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1D/2026/05/04/IW/catalog.xml) HTTP 200，但无这三个准确产品名。没有读到雷达回波，也未解码光学像元和人工船清册。

运行 `python probe.py receipt.json` 可通过公开入口重算，依赖 requests、Beautiful Soup、Pillow 和 Shapely。输出仅保存公共出处、文件摘要、时钟、公共代表点与聚合。未在磁盘保存图像、航测完整航迹或回波。
