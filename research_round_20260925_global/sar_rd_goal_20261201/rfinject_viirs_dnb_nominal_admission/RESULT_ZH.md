# 三套 VIIRS 夜光定位档与公开 SAR 原始过境的同期筛查

从 43 个已核验名义涉海的公开 RFInject Sentinel‑1 IW 母产品出发，逐景查询 NASA LAADS 的 Suomi NPP、NOAA‑20、NOAA‑21 VIIRS DNB 定位档。按母产品 UTC 起止各放宽 180 秒，先查目录外接框，再检查两个产品多边形与 Natural Earth 名义海面交集。109 次目标请求成功，实际读取 **42,509 字节**目录正文，返回 **2 条**有名义海面相交的记录。先前的近时 VIIRS 检查覆盖十个母景，两个本轮交会都在其范围之外。 [三个馆藏入口](https://ladsweb.modaps.eosdis.nasa.gov/missions-and-measurements/viirs/) · [此前十景筛查](../non_sar_catalogue_coastal_screen/RESULT_ZH.md) · [逐景回执](receipt.json)

| 公共馆藏 | 查询数 | 名义海面交会 | 源产品期之前排除 |
| --- | ---: | ---: | ---: |
| Suomi NPP VNP03DNB | 43 | 1 | 0 |
| NOAA‑20 VJ103DNB | 43 | 1 | 0 |
| NOAA‑21 VJ203DNB | 23 | 0 | 20 |

- **2BCB，2019-06-10。** NOAA‑20 公共产品 G2123607335‑LAADS 时段是 05:24:00–05:30:00 UTC。SAR RAW 的目录时段是 05:29:01–05:29:33 UTC，完整落在光学条带的目录包络中。两套传感器在名义海面交会位置的实际逐行观测时钟仍待核。 [官方光学条目](https://cmr.earthdata.nasa.gov/search/concepts/G2123607335-LAADS.html)
- **8E49，2021-04-02。** Suomi NPP 公共产品 G2127687029‑LAADS 时段是 04:24:00–04:30:00 UTC，晚于 SAR RAW 04:23:14–04:23:46 UTC 的结束时刻 14 秒，在放宽的时窗内。光学记录的局部时刻、照明和实际船舶状态仍待核。 [官方光学条目](https://cmr.earthdata.nasa.gov/search/concepts/G2127687029-LAADS.html)

三集合均对一条已知非跨日界线产品成功复查同源目录 ID、空间和采集时段，另做 1990 年任务前的零返回对照。VIIRS DNB 原生尺度约 750 m，当前只核验定位档案的名义覆盖与时段。未读取科学像元、逐像元时钟或船的位置，同期灯光、船舶身份与暗船均未核实。新增正式评分海面为 **0 km²**。 [NOAA‑20 地理定位产品](https://ladsweb.modaps.eosdis.nasa.gov/missions-and-measurements/products/VJ103DNB/) · [Suomi NPP 产品](https://ladsweb.modaps.eosdis.nasa.gov/missions-and-measurements/products/VNP03DNB/) · [NOAA‑21 产品](https://ladsweb.modaps.eosdis.nasa.gov/missions-and-measurements/products/VJ203DNB/)

用 `python -B study.py ORDINARY_CATALOGUE_CACHE NEW_RECEIPT_JSON` 复算，普通目录缓存和海面选择沿用此前公开核查，依赖 requests、Shapely 2 及 NumPy。 [程序](study.py)
