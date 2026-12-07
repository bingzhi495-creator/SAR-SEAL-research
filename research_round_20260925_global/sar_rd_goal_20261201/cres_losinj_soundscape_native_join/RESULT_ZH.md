# Cres–Lošinj 人工目视船舶与 Sentinel‑1 IW 原始数据的同刻核验

**新增独立可评分水域为 0 km²。** 实读官方 29 条人工目视记录的分钟字段，并按三种时区解释与 2020–2021 年两个站周围全部列出的 Sentinel‑1 IW RAW 候选作时间比对。所有候选与已发表记录不重合。就最近的两个候选，新增科学回波读取量也为 0。

## 独立观测

Interreg SOUNDSCAPE 的 Blue World Institute 岸基经纬仪观测涵盖 AIS 船和无 AIS 船。实读 [SOUNDSCAPE 船舶与声学报告](https://keep.eu/api/project-attachment/53208/get_file/) 1,969,377 B 及 [相关观测与覆盖报告](https://keep.eu/api/project-attachment/53197/get_file/) 2,051,228 B。前者表 5（PDF 第 16 页）在 Susak 一侧列出 9 条记录，表 6（第 18 页）在 Lošinj 水声站附近约 1 km 边长方区列出 20 条记录。记录到月、日、分钟，坐标按表分辨率为 0.01°，约相当于当地 1112 m 南北、793 m 东西。第 7 页说明 6–12 月属于 2020 年，1–4 月属于 2021 年，5 月缺失。报告未交代表 5、6 的分钟时区和舍入方式。程序分别假设 UTC、UTC+1 和 UTC+2，并用完整分钟区间进行对时。此处的时间和位置元数据用于排除不相交候选；报告并未提供可重建全部观测秒和视场内真阴性的日志。另一个报告的海豚发声表即使标有 UTC，也属于不同的观测变量。

## 时间和匿名原始产品入口

两处测区的 [CDSE Sentinel‑1 产品目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) 分别返回 2020 年 143 个、2021 年 70 个 RAW 产品条目。两处查询互有重复，数量不可跨站相加。最近候选如下。

| 站与候选 | 已核对的采集时钟 | 最近可能差时 |
| --- | --- | --- |
| Susak 44EA | 2020-07-15 16:50:10.161–16:50:42.560 UTC，CDSE 产品范围；当地及邻近区 ASF 查询四个 granule，均未覆盖水声站参考点 | 257.440 s，假设报告分钟按 UTC，仍相差超过四分钟 |
| Lošinj FEC4 | 2020-07-21 16:49:41.533237–16:49:44.616571 UTC，ASF IW1 VV/VH、覆盖水声站参考点 | 距表中记录的完整一分钟至少 581.533237 s，假设报告分钟按 UTC+1 |

两个母景都实测 [CDSE 匿名下载端点](https://download.dataspace.copernicus.eu/odata/v1/Products) HTTP 401。[ASF CMR](https://cmr.earthdata.nasa.gov/search/granules.umm_json) 有精确母产品记录，公开下载链接先 HTTP 307 到 ASF 文件服务器，接着 HTTP 302 到 Earthdata 登录。在 [MET Norway S1A](https://nbstds.met.no/thredds/catalog/nbsArchive/S1A/2020/07/15/IW/catalog.xml) 和 [S1B](https://nbstds.met.no/thredds/catalog/nbsArchive/S1B/2020/07/21/IW/catalog.xml) 日目录，都没有相应母产品条目。本轮匿名读取只确认产品元数据与访问状态。最近的两次采集均与表中船舶的记录时间错开。

## 复算

使用 Python 与 requests、PyMuPDF、Shapely 运行 `python probe.py receipt.json`。只读取有界公开文档及目录，两个 ZIP 端点仅试 64 B 范围，未保存第三方文件或全量船表。JSON 只含公共站点、两条最接近的匿名分钟、采集元数据、聚合计数。该结果不改变工程验收状态。
