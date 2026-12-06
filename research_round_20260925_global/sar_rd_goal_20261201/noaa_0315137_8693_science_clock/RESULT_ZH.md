# NOAA PMEL 船载定位与 Sentinel‑1 母景 8693 的同期核查

NOAA 的民用科考仪器档在 8693 过境前后确有船载定位，最近一条距母景结束仅 45 秒，但距名义母景约 **2,838.34 公里**。母景 33 秒采集窗内没有这条航次的实际定位。这个数据源提供独立的船载观测时间和位置，未给 8693 增加同景船舶真值。 [NOAA PMEL 0315137 官方数据目录](https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0315137/) · [Science RoCS 船载仪器与来源说明](https://sciencerocs.org/data-access/) · [一并公布的官方 Sentinel‑1 RAW 目录](https://cmr.earthdata.nasa.gov/search/granules.json)

## 正向与反向检查

- 目标母产品是 2023‑11‑20 11:46:00–11:46:33 UTC 的 Sentinel‑1A IW RAW，后缀 8693。用两个匿名 HTTP 206 响应读取船载 PMEL 文件中的表头和过境时段附近的行，形态与范围均经验证，共读取 11,148 B，完整发布文件为 363,418 B。上下两个响应的 ETag 一致。范围内有 60 条有效、按时间排列且无重复时刻的位置记录。
- 过境前最近实际定位早于开始 97 秒，过境后最近定位晚于结束 45 秒。扩大至两端各 180 秒后有两条记录，两条均在名义母景足迹外。扩到各 15 分钟后有 8 条，仍均在足迹外。母景采用 ASF CMR 实时核对的普通缓存多边形。距离按多边形经纬度最近点进行近似，数千公里量级足以判断这些观测不在采集范围。
- 以时间上最近的公开仪器定位作为空间查询条件，反查 NASA CMR 的 Sentinel‑1A 和 1B IW Level‑0。母景前后各扩 180 秒和整 UTC 日的目录查询均为 0。同一位置附近日期的对照查询得到 2 个 RAW 科学条目。这两个仅用于核验目录可返回结果，其日期不属于目标过境。

本次没有保存关联船位、坐标查询参数和逐行仪器数据。未读取原始卫星波形、未得到可用的同景正例或新增 RD 可评分面积。复算使用 Python、requests、Shapely 和普通 CMR 缓存，运行 `python -B screen_science_gps.py ORDINARY_CMR_CACHE receipt.json`。 [公开 NOAA 数据文件](https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0315137/MLYD20231119.csv) · [Sentinel‑1A IW RAW 目录](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html) · [Sentinel‑1B IW RAW 目录](https://cmr.earthdata.nasa.gov/search/concepts/C1327985647-ASF.html)

