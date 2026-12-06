# 西非 133／207 的九月未关联报警与公开参照覆盖

同一历史工作点下，九月未关联报警为 **156 条，占两日 177 条的 88.1%**。九月实搜水域占 76.0%，按实搜面积归一后，未关联密度仍为八月的 **2.34 倍**。九月全部 156 条未关联都在已登记设施 50 米以外，设施近邻不是这一分层的优先解释。 [原 133／207 冻结回放](../west_coherence_support_release/RESULT_ZH.md) · [20 米实搜格和独立计数](../west_common_water_nonship_recurrence/RESULT_ZH.md) · [设施近邻复算](../west_mixed133_overlap_counterfactual/RESULT_ZH.md)

| 历史开发日 | 实搜面积 km² | 未关联 | 未关联／千 km² | 明确非船／千 km² | 设施 50 m 内未关联 | 两类地图支撑中的未关联 |
|---|---:|---:|---:|---:|---:|---:|
| 2020‑08‑24 | 768.3884 | 21 | 27.33 | 31.23 | 2–3 | 9／12 |
| 2020‑09‑10 | 2,439.5072 | 156 | 63.95 | 2.05 | 0 | 83／73 |

最后一列依次为原位与东移图共同支持，以及放开东移实搜限制后的新增相干支持。两列九月未关联都上升，后者没有聚集九月大多数未关联。两日实搜面积的空间交集为 328.9196 km²，所以上述日期归一仍不能控制同一海面上的位置差异，或区分船舶参照缺口和真正非船。九月可优先做独立逐报警身份复核，同时在两类相干支持各保留抽样，而不把设施半径作为主过滤手段。

## 九月已实读的公开来源

- NASA CMR 核实目标 SLC 的精确轮廓与采集时间，UTC 为 05:30:04.918–05:30:34.736。Microsoft STAC 分别查询 Sentinel‑2 和 Landsat，采集窗前后各 5 分钟没有条目。整 UTC 日 Landsat 有 2 个外包框命中，逐一比较精确轮廓后均在母景外。相邻日期阳性对照有 5 个 Sentinel‑2 和 3 个 Landsat 真实轮廓相交，最近仍提前约 19 小时 32 分钟，只具历史地理辅助价值。 [NASA CMR](https://cmr.earthdata.nasa.gov/search/granules.json) · [Microsoft Planetary Computer STAC](https://planetarycomputer.microsoft.com/api/stac/v1/)
- GESLA 在目标外包框及扩大的几内亚湾海岸框，查询 2020‑09‑10 02:30–08:30 UTC 均返回明确的零行。历史同一地点的阳性查询返回 Lagos 站 6 条记录。这个核对不能替代对过境时水高和垂直基准的核验。 [UHSLC GESLA](https://uhslc.soest.hawaii.edu/erddap/info/global_hourly_gesla/index.html)
- IMF PortWatch 的 Lagos 站当日报告商业到港 3 次，八月 24 日报告 7 次，各自以相邻两日做公开表查询对照。它是日级港口活动指标，且 Lagos 与八月名义图幅的空间关系不同，不能用于配对单次报警或估计两幅海景船数。 [IMF PortWatch](https://portwatch.imf.org/) · [日港口活动服务](https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Ports_Data/FeatureServer/0)

公开汇总没有支持这批报警的坐标或原始影像。本轮未读卫星波形、未新评分候选、未新增身份或合格面积。复算命令为 `python -B september_reference.py PUBLIC_CONTINUATION_DIRECTORY receipt.json`。输出只保存公开目录元数据及原结果的匿名日期、面积和角色计数。

