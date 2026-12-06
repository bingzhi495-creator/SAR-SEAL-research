# 安纳巴 473C 民用同期资料准入

本轮核查围绕 2020 年 6 月 28 日 17:28 UTC 的 473C 雷达母景。检验过的公开资料未提供能与过境配对的移动船舶位置，新增可正式评分整景为 0。[目录与准入回执](receipt.json)

- **岸边照片。** 两张安纳巴公开海岸照片在平台都标为 2020 年 6 月 28 日。实际相机 EXIF 日期分别为 2016 年 5 月 15 日和 2011 年 7 月 9 日。Chapuis 照片同时保有 2016 年的 GPS 日期和 UTC 06:23:21。该证据排除它们作为同期照片。核查只读取图片元数据，未下载照片或对船舶判读。[Chapuis 公开元数据](https://commons.wikimedia.org/wiki/File:Le_coucher_du_soleil_sur_la_plage_de_chapuis_%C3%A0_Annaba.jpg#Metadata) · [Oued el Gueb 公开元数据](https://commons.wikimedia.org/wiki/File:Plage_Oued_el_gueb_%C3%A0_Annaba.jpg#Metadata)
- **港口活动。** IMF PortWatch 的公开 AIS 派生日表在 2020 年 6 月 28 日为安纳巴 `DZAAE` 记录 1 次港口靠泊统计，前后两日分别为 2 次和 1 次。字段的时间分辨率为日，无法确定单船何时何处出现在雷达母景。保留港口日级统计，未读取 AIS 航迹或船舶身份。[IMF PortWatch 数据与方法](https://portwatch.imf.org/pages/data-and-methodology) · [公开日表](https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Ports_Data/FeatureServer/0)
- **漂流观测。** NOAA GDP 小时质控资料在 473C 母景外框的全天查询明确返回 0 条。较大的西地中海当日阳性对照返回 120 条小时记录，严格母景多边形内仍为 0。这些是漂流浮标插值记录，无法替代船舶或空水域真值；原始记录行未落地。另一 NOAA OSMC 查询按过境两侧各扩 180 秒，服务访问失败的结果在回执中保留为空值。[NOAA GDP 小时质控资料](https://erddap.aoml.noaa.gov/gdp/erddap/info/drifter_hourly_qc/index.html) · [NOAA OSMC](https://osmc.noaa.gov/erddap/tabledap/OSMC_flattened.html)
- **验潮档案。** REFMAR 公开技术报告确认安纳巴自 2016 年有数字验潮站。IOC 匿名站表与 PSMSL 两类月值站表均未给出安纳巴条目，无法从本次档案提交恢复过境实测水位。[REFMAR 验潮网络报告](https://refmar.shom.fr/sites/default/files/2024-07/Hassen-Reseau-maregraphique-reference-altimetrique-Algerie.pdf#page=12) · [IOC 站表](https://www.ioc-sealevelmonitoring.org/service.php?query=stationlist&format=json) · [PSMSL 数据入口](https://psmsl.org/data/)

## 重放

在含 `requests` 和 `Shapely` 的 Python 环境运行 `python -B -X utf8 probe.py`，再运行 `python -B -X utf8 verify.py`。外部目录可能更新，回执按现场日期、查询状态及元数据计数保留证据。发布物没有照片、漂流浮标逐点数据、船舶轨迹或波形。
