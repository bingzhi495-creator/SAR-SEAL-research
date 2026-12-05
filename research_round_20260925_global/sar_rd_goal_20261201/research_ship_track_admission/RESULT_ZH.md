# NOAA 历史科考航迹与公开 Sentinel‑1 原始母景准入

用 NOAA Ocean Exploration 的公开历史科考船航迹图层核查 ESA Φ‑lab 的 145 个可公开读取原始母采集。NOAA 2019–2025 图层本次返回 **80** 条，计数接口与要素表一致。按图层的实际航次日期字段筛出 **83** 对候选，涉及 **68** 个雷达母景及 **45** 条航线。独立向图层逐个查询 68 个雷达母景的经纬度外接框，并将查询限制在该景的候选航线编号，**68 次请求均可解析，返回的航线交集为 0**。同一查法用官方已知覆盖的东南美国航线做了空间阳性对照，返回该航线一条。因查询外接框包含原始母足迹，当前层没有任何候选可进入更窄的同刻逐点核验。目录核验没有引入船舶标签、正式误警面积或检测分数。[NOAA 产品说明](https://www.ncei.noaa.gov/products/ocean-exploration-and-research-oer-data-management) · [NOAA 历史航迹要素层](https://noaa.maps.arcgis.com/home/item.html?id=d3df253ca2d847bb8dc829e5148b4357) · [ESA 公开原始回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

地理字段是整航次线，时间字段是航次日期范围，无法直接把线中的任何点标为卫星过境时的船位。一项 2025 财年航次的公开日期实际为 2024 年，按日期值检索。一项日期只写月日而无年份，沿用目录 2025 年，且其日期区间未新增雷达时间候选。此处只用该历史图层的 80 条公开航线核查。当日航行的其他船舶数未知。[NOAA 历史航线与质量控制说明](https://oceanexplorer.noaa.gov/technology/mapping/)

另核查了能侦测无 AIS 小船的加州 M2 岸基雷达研究。原文记录其 2019 年在 Piedras Blancas、Campus Point 与 South La Jolla 采集，典型间隔 2 秒，名义近岸上限 9.3 km。取包含各公开地名及近岸范围的保守外接区域，三处与 145 个公开原始母景的多边形均没有空间交集。该研究不直接公开历史逐点资料。没有查询私人站点坐标或索取受限轨迹。[原研究和数据范围](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0269490)

## R2R 科考船队与三份船载导航实读

通过 R2R 的按日期航次接口查询 145 个原始母景的 **139** 个不重复日期，均实际成功。共返回 **1,209** 个航次日条目，其中 **1,063** 个有可用的航次经纬度范围。一条航次可能多日出现。仅 **3** 个母景与当日航次的全航次地理范围相交。其余 **146** 个航次日条目无合格边界，保持未知。对命中的民用科考航次 FKt250331 另实读官方 **59** 点简化线，未进入巴塔哥尼亚 C426 原始足迹。另两项是 HLY2202 联合科学调查的全航次范围候选，R2R 没有返回这两项的导航线，调查报告提供远离母景的现场站位。[R2R 公开接口](https://service.rvdata.us/) · [FKt250331 官方科学航次](https://www.rvdata.us/search/cruise/FKt250331) · [HLY2202 调查报告](https://arctic.cbl.umces.edu/documents/HLY2202_Ashjian_CruiseReport.pdf#page=63)

再从 FSU SAMOS 按文档选取可用的最高质控等级，匿名实读三个船日的 `time,lat,lon` 及相应时钟字段，共 **229,353 B**。时钟按声明的 UTC 分钟从 1980 年 1 月 1 日复原，并逐项验证仍在公历当日。三个文件合计 **4,184** 个有效位置，采集时段两侧各放宽 3 分钟合有 **20** 条；全天和扩展时窗内进入相应母足迹的记录均为 **0**。C426 的 Falkor (too) 有一条实测分钟点在母采集时段内，为 09:43:00 UTC，位置在母足迹之外。该结果只覆盖由 R2R 全航次地理范围筛出的三组记录。没有保留逐点经纬度与原始响应。[SAMOS 官方目录](https://tds.coaps.fsu.edu/thredds/catalog_samos.xml) · [匿名船载验证](position_results.json) · [既有巴塔哥尼亚原始回波与渔业报告](../patagonia_iw_vms_admission/RESULT_ZH.md)

NOAA 和三个船日的结果可分别运行 `python -B audit_routes.py CATALOGUE_CACHE result.json` 和 `python -B audit_positions.py CATALOGUE_CACHE position_results.json` 复算。`CATALOGUE_CACHE` 使用现有普通发布审阅所用的 145 母景 CMR 与 Copernicus 产品元数据，脚本复用 SARFish 核查中的目录解析。R2R 初筛以 `/api/cruise/?date=YYYY-MM-DD` 为准，比较每条可用航次的最小及最大纬经度与同日母多边形。R2R 的空间 WKT 检索测试返回 500，未计作任何负样本。[NOAA 聚合结果](result.json) · [目录核查程序](audit_routes.py) · [分钟核查程序](audit_positions.py)
