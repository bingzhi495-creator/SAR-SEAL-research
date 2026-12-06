# 欧盟 JRC 船型尺寸实测的五景 Sentinel‑1 原始准入

从 Stasolla 与 Greidanus 2016 年论文第 3 节图 3 的五个精确起始秒出发，使用 Copernicus 官方目录逐一实测。五个原版 Sentinel‑1A IW GRDH 均可唯一识别，另各有一个 COG 版本。按平台、绝对轨道、datatake 三项相同并要求两端精确采集时段相交，四件 GRDH 有 10 对对应关系，归并得到 8 个 RAW 母产品。五次目录请求实际读取 24,132 B。8 个 RAW 产品 ZIP 的匿名单字节范围请求均返回 HTTP 401，未得到回波。五次采集日期也均未出现在已核 RFInject 的 43 个名义涉海记录内。新增正式可评分海面 **0 km²**。 [论文第 3 节图 3](https://doi.org/10.1080/2150704X.2016.1226522) · [Copernicus 目录 API](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [涉海目录范围](../rfinject_iss_hsi_catalogue_join/RESULT_ZH.md)

| GRDH 起始 UTC | 原版产品尾号 | 时段相交的同次 RAW |
| --- | --- | --- |
| 2014-11-08 16:29:05 | 87BF | 0 |
| 2015-06-22 15:18:20 | 9BD7 | [DBBA](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(fabe6f3a-b176-5d60-8ae5-76570a9a8a62))、[15F0](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(e74eeebe-a8cf-518d-855b-6c0242e91cf4))、[C96E](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(46535961-edb4-5858-91f0-085cefa7799c)) |
| 2015-08-21 15:18:40 | 612C | [E359](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(757e9920-781f-5c6a-a3de-aa5857cca922))、[7F39](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(acbcc5b4-da02-510f-b03a-f71adf38786e)) |
| 2015-08-21 15:19:08 | 9F42 | E359、7F39、[448C](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(68a378a6-3244-5641-85eb-a278a765d5bc)) |
| 2015-08-23 16:29:28 | 9C40 | [AC8F](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(8ab4a35a-0057-5a26-8ab2-84059269f197))、[C6E4](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(79f0d95a-c9e7-5d62-9699-aa8e277356f9)) |

论文的 127 个 AIS 关联对象长度为 24–366 m，用于估计已经检出船舶的大小。公开正文提供场景图和总体实验统计，未找到可下载的逐船坐标与完整海域目标清单。这套资料可追溯历史配对，暂无法提供整片海面的召回和误报分母。没有读取 OpenSAR 正式确认数据。 [论文及数据说明](https://doi.org/10.1080/2150704X.2016.1226522)
