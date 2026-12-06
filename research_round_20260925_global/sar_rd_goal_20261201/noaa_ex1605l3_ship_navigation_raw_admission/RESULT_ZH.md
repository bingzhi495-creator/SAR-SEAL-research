# NOAA EX1605L3 船端 GNSS 与 Sentinel‑1 IW 原始数据的反向准入

NOAA Okeanos Explorer 的民用科研航次 EX1605L3 官方公开船端导航 ZIP 为 323,349,260 B。通过精确匿名 HTTP 206 范围请求共实收 **55,322 B**，在内存中核实 **478** 个 ZIP 条目和一个小型原始 `CNAV-GGA` 文件。该文件解压 1,345 B，有 12 条原始行，其中 9 条校验和通过且定位字段有效。船端 NMEA UTC 时刻为 2016 年 7 月 10 日 01:43:29–01:43:37。文件校验值与每段回执保留，未保存船舶坐标或导航档案。[NOAA 航次档案](https://www.ncei.noaa.gov/waf/okeanos-rov-cruises/ex1605l3/) · [读取和目录回执](receipt.json)

2016 年 6 月 17 日至 7 月 10 日的正式航期内，同一马里亚纳地域范围中 CDSE 的 IW Level‑0 为 **0**，ASF 的 Sentinel‑1A 和 1B IW Level‑0 也均为 **0**。ASF 同期识别到 1 个 `S4` 条带模式 Level‑0，制式不同。用次年同季、相同空间查询做地理阳性对照，CDSE 和 ASF 均找到相同 4 个 Sentinel‑1B IW 母片，四片分属 2 次独立观测，不在 EX1605L3 的正式日期内。[Copernicus 原始目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [ASF Sentinel‑1A](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html) · [ASF Sentinel‑1B](https://cmr.earthdata.nasa.gov/search/concepts/C1327985647-ASF.html)

目录未形成同次候选，原计划的逐定位、+24 小时对照和突发关联无适用对象。读取卫星回波 0 B，未做检测评分。已核实的导航格式可作为后续同次采集的单船独立参考，覆盖范围限于这条实测船舶轨迹。使用 `python -B check.py` 可重跑准入。[固定协议](PROTOCOL_ZH.md) · [复现代码](check.py)
