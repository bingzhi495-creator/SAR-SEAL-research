# 2025 年 3 月 15 日拉布拉多 Sentinel‑1 IW 资料准入

NASA CMR 确认原始母产品 `G3450734480-ASF` 的采集时段为 **21:48:40.472–21:49:12.871 UTC**。同窗和宽矩形的 VV/VH 聚焦突发查询得到 74 条目录记录，尚未逐组对齐。ESA Φ-lab 发布的对应 VH 第 0 组数组元数据可匿名读取，声明大小为 656 × 23,808、类型为 complex64。这个步骤未读取实际复数回波。 [NASA 原始母产品](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3450734480-ASF) · [ESA VH 条目](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20250315t214840-20250315t214912-058321-0735b4.zarr)

实际母产品多边形约 54,202.39 km²。与 Natural Earth 海面相交仅 **56.63 km²**，位于 Goose Bay／Lake Melville 西南端附近。采用该地图和局部面积近似，仍须实测当日开阔水面。省政府在采集 3–4 天之后的冰情测量显示，位于母产品内的 Causeway 测点冰厚 0.97 m，边缘外约 290 m 的 English Point 测点为 1.30 m。时差使这些冰厚值只可作局部冬季环境证据。 [Natural Earth 海面](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/) · [省政府 3 月 18–19 日实测](https://www.gov.nl.ca/eccc/files/2025-03-18-19_All-Ice_Thickness_Measurements.pdf)

| 公开来源 | 目标时空筛查结果 |
|---|---|
| Compusult 船位服务 | 当前数据有 75,510 条的正对照，目标时窗及矩形返回 0。其已声明时间范围从 2025 年 10 月 4 日开始，晚于本次过境。 |
| 加拿大 DFO／CIOOS 船载水文测量 | 四套目录接口均返回明确无符合条件记录。资料仅覆盖所列科研任务。 |
| Suomi NPP、NOAA‑20、NOAA‑21 VIIRS DNB | 三套地理定位目录均返回 0 个同时满足边界和过境前后 60 秒条件的条目。EOG 加拿大候选 CSV 匿名访问进入登录页。 |
| 加拿大 RADARSAT Constellation Mission | RCM ARD 同一矩形当天与短窗均返回 0 条。RCM Image Products 的两次请求超时。 |

这些结果只约束列明的数据源和时间区间。未取得可定位的同期船舶参照、可搜索水域分母或检测评分。匿名结果文件保存来源和响应摘要，个体船位和原始回波均未落盘。 [Compusult 目录](https://dbwms-srv1.compusult.com/ServiceDBWMS/webservices/geodb/AIS/ogcapi/collections/ships) · [CIOOS 目录](https://erddap.cioosatlantic.ca/erddap/index.html) · [加拿大 EODMS 图像目录](https://www.eodms-sgdot.nrcan-rncan.gc.ca/search/collections) · [匿名回执](labrador_receipt.json)

