# ADC5 同天港口活动与光学参照

2022 年 7 月 20 日，Guayaquil、Puerto Bolívar 和 Posorja 的公开港口参考点均落在 Sentinel‑1A ADC5 原始母足迹内。独立的 IMF PortWatch 当天分别记录 **2、0、0** 次港口活动。公开字段只精确到日。全国官方船运记录只精确到月，所查光学目录也没有在雷达前后 180 秒内覆盖 Puerto Bolívar 或 Posorja 参考点的影像。现阶段无法为过境时刻建立可评分的船只名单或水面分母。 [原始回波和港口几何](../ecuador_adc5_port_admission/RESULT_ZH.md) · [本次回执](receipt.json)

## 同天实读

| 港口 | 7 月 19 日 | 7 月 20 日 | 7 月 21 日 |
|---|---:|---:|---:|
| Guayaquil | 7 | 2 | 6 |
| Puerto Bolívar | 2 | 0 | 0 |
| Posorja | 1 | 0 | 1 |

从官方服务实际读到完整的 9 条港口日记录。Guayaquil 在 7 月 20 日的 2 次活动均归入集装箱船，货船与油轮分项能复算总数。PortWatch 从联合国平台 AIS 中推定港口活动，数据以港口和日期发布，没有逐船位置、靠泊时间及停留船数。0 次只适用于此产品的当天活动计数。过往日期进港后仍停泊的船只、未报告的船只及港外船只均未核验。 [IMF 原方法](https://www.elibrary.imf.org/view/journals/001/2025/093/article-A001-en.xml) · [日活动字段和服务](https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Ports_Data/FeatureServer/0) · [港点目录](https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/PortWatch_ports_database/FeatureServer/0)

## 行政记录与光学交会

- 厄瓜多尔国家统计局 INEC 的问卷要求填入进出港日期，公开 2022 年船运明细却只能核对进入月及离开月。对官方 ZIP 只读选定成员所需的 **171,861 B**，完成 ZIP CRC 验证，解码 CSV 有 **3,360 行、32 列**，与 2022 年数据字典一致。7 月进入月有 Puerto Bolívar **28 条**、Guayaquil **61 条**。Posorja 未以独立港名出现，不能据此推定当月船数。没有可配对的日期、时段及坐标字段。 [INEC 归档](https://www.ecuadorencifras.gob.ec/estadisticas-de-transporte-2022/) · [问卷方法，第 28 页](https://www.ecuadorencifras.gob.ec/documentos/web-inec/Estadisticas_Economicas/Estadistica%20de%20Transporte/ESTRA_2022/2022_METODOLOGIA_ESTRA.pdf#page=28) · [船运字段字典](https://anda.inec.gob.ec/anda5/index.php/catalog/1001/data-dictionary/F47)
- 用实际 RAW 区间两侧各扩展 24 小时，分别查询 Puerto Bolívar 与 Posorja。Earth Search 的 Sentinel‑2 和 Landsat 对两个港口小框各返回 2 条候选。在足迹检验中只有 Sentinel‑2A `S2A_17MPS_20220720_0_L2A` 覆盖 Puerto Bolívar 参考点，它比 RAW 起点早 **7 小时 52 分 30.345 秒**。没有候选覆盖 Posorja 参考点。NASA CMR 的 ASTER L1T 在两处小框同时段均返回 0 条。以上是对指定目录、时段和地点的查询，未读影像像元。 [Sentinel‑2A 条目](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_17MPS_20220720_0_L2A) · [ASTER 产品说明](https://www.earthdata.nasa.gov/s3fs-public/2025-04/AST__L1T_User_Guide_V3.pdf)

本次只保留匿名统计、公共元数据和响应校验值。可用 `python -B probe.py receipt.json` 复核，依赖 Requests 和 Shapely。 [程序](probe.py) · [回执](receipt.json)
