# Sentinel‑1C/D 无 FDBAQ 发布的海事准入核查

西雅图 `B783` 找到同日、时段相容的独立渡轮运营记录。华盛顿州交通部实录一次 **07:06** 从 Bainbridge 出发至 Seattle 的航次，预计 **07:44** 抵达。同一船到达港的下一次实录离港为 **07:58**。论文给出雷达起时 **2025-04-10 14:28:40 UTC**，在当地夏令时为 **07:28:40**。没有同期经纬度或实际到港时间。雷达母景的完整足迹尚未取得，无法将该航次作为雷达检测的逐船真值。 [WSDOT 历史查询](https://wsdot.com/ferries/vesselwatch/VesselWatchHis.aspx) · [ESA 原论文附录 A](https://doi.org/10.3390/rs18213682) · [匿名核对回执](receipt.json)

## 原始数据范围

ESA 发布 **65 件** Sentinel‑1C/D 在轨调试 RAW Level‑0，包含条带 SM 及超宽幅 EW。论文说明仪器数据率限制排除了 IW。以下六项均为 Sentinel‑1C 条带模式，按普通模式约 80 km 名义横向幅宽理解，实际母景的止时、多边形、文件长度和可搜索海面仍未知。 [ESA 发布公告](https://dataspace.copernicus.eu/news/2026-11-3-copernicus-sentinel-1-sar-dataset-acquired-without-onboard-fdbaq-compression) · [ESA 观测模式](https://sentiwiki.copernicus.eu/web/s1-mission)

| UPID | 论文给出的起时 UTC | 模式／极化 | 地域 |
| --- | --- | --- | --- |
| B783 | 2025-04-10 14:28:40 | S2-DV | 西雅图 |
| D294 | 2025-04-14 01:58:29 | S2-DH | 旧金山 |
| DCC1 | 2025-04-12 14:15:01 | S4-DV | 旧金山 |
| 0AEB | 2025-04-10 12:19:14 | S6-DH | 孟加拉国海岸 |
| 79AD | 2025-04-13 06:38:58 | S2-DH | 英吉利海峡 |
| 5361 | 2025-04-16 11:24:44 | S2-DH | 马六甲海峡 |

两套普通产品目录的 12 个精确起时及 UPID 查询均为 HTTP 200、0 条。阳性对照在 ASF 返回已知 44A7 RAW 的两条同产品记录，在 Copernicus 返回已知 S1C `C426` RAW 的一条记录。官方发布指向另一个 CDSE S3 特殊集合，匿名目录请求实测 **HTTP 403**。注册账户及 S3 凭据是官方访问要求。本次原始回波读取量为 **0 B**。表中产品属于发布方公开列出的集合，普通目录结果只约束所用查询。 [ASF 目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json) · [Copernicus 常规目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [特殊归档说明](https://dataspace.copernicus.eu/news/2026-11-3-copernicus-sentinel-1-sar-dataset-acquired-without-onboard-fdbaq-compression)

## 实际独立参照覆盖

对六个预选渡运对象，西雅图同日导出合计 **95 条**实际离港字段有效的记录，另一天的同一查询模板验证返回 23 条。只检出一项 Bainbridge 至 Seattle 的记录，其实录离港和预计到港覆盖雷达首时刻，分别相差 1,360 和 920 秒。WSDOT 导出字段只到分钟且无显式时区，以西雅图当地时钟解释。按官方公布的码头参考点估算，两端距作者报告的圆整雷达中心分别为 **16.351 km** 和 **10.542 km**，两端的直线距离是 **13.005 km**。这些是端点参考值，航次是否处于有效雷达搜索域仍未知。 [WSDOT 码头设计手册](https://apps.wsdot.wa.gov/publications/manuals/fulltext/M3082/AppendixP.pdf#page=29) · [官方码头坐标](https://wsdot.wa.gov/publications/manuals/fulltext/m3082/340.pdf#page=6)

| NOAA 日期 UTC | 对象大小 / B | 前缀实际解码记录 | 前缀钟回退次数 | 雷达起时前后 180 秒的记录 |
| --- | ---: | ---: | ---: | ---: |
| 2025‑04‑10 | 237,006,750 | 7,722 | 3,372 | 0 |
| 2025‑04‑12 | 225,110,668 | 6,333 | 2,364 | 0 |
| 2025‑04‑14 | 227,325,303 | 6,325 | 2,478 | 0 |

NOAA 每日对象的开头 262,144 个压缩字节及末尾 64 B 均可匿名按指定字节范围实读，三件均未检出标准 Zstandard 可寻址尾标。三个前缀的时钟均有回退，最晚钟分别为 `23:59:59`、`23:59:02` 和 `20:06:38 UTC`，因此前缀无法说明完整日或局部水面是否有船。官方资料为一分钟间隔筛选的广播船位，还缺未广播船只的独立调查。此次未取得同期可评分的整水域或逐船精度。 [NOAA 官方 2025 元数据](https://www.fisheries.noaa.gov/inport/item/77594) · [NOAA 日资料目录](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/index.html)

`python -B probe.py` 可用 `requests`、`pyproj`、`zstandard` 和 IANA 时区资料复取公开响应。实际工作仅在内存里处理运营档和小型 AIS 前缀。 [核对规则](PROTOCOL_ZH.md) · [复查脚本](probe.py)
