# 密苏里河 2025 年 7 月 8 日 Sentinel‑1 IW 准入

NASA ASF 的 RAW 母产品 `G3601939993-ASF` 在 **00:13:44.853–00:14:24.113 UTC** 过境。母产品目录覆盖 Omaha、Decatur、Plattsmouth 与 Nebraska City 附近的通航河段。ESA Φ-lab 的第 0 组 VV 基线回波数组元数据实读 667 B，声明 `complex64` 和 1,168 × 23,868 形状。本次仅读元数据，未读取科学回波。 [NASA ASF 母产品](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3601939993-ASF) · [ESA 公开数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20250708t001344-20250708t001424-059985-0773a9.zarr) · [美国陆军工程兵团通航说明](https://www.nwo.usace.army.mil/missions/dam-and-lake-projects/missouri-river-navigation/)

美国地质调查局 NHD 的 Omaha 验证矩形与母产品交集中，名为 Missouri River 的中心线合计 **66.25 km**。其中与该线相交的常年有水河道面约 **13.87 km²**，由 3 条水面要素组成。全母产品的同名河道面查询为空，因而在小区域中用已命名的中心线配对有水河道类型。这些数字只描述该段公开水文地图的覆盖。 [USGS 命名中心线](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6) · [USGS 河道面](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/9) · [几何复核及回波元数据](missouri_support.json)

NOAA 全国日档在固定 ETag 下连续实读 **4,194,304 B**，共解出 141,645 条报位。00:11:04–00:17:04 UTC 窗内全国有 30,711 条，扩展母产品外接矩形内为 0。实读前缀中相邻报位时间倒退 **52,359 次**。最大时刻为 23:57:59 UTC，末条为 00:29:27 UTC，时间排序和整个日档检验均未通过前缀建立。零计数只约束此次实读的范围。 [NOAA 船位档案说明](https://www.fisheries.noaa.gov/inport/item/77594) · [NOAA 对密苏里河覆盖的说明](https://coast.noaa.gov/data/marinecadastre/ais/faq.pdf#page=3) · [读取回执](missouri_receipt.json)

该景可供后续内河验证。目前未取得能用于配对的船位、完整日档覆盖或真实雷达可搜索范围，未启动检测评分。未保存个体报位、身份或回波数组。

