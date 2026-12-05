# 爱尔兰 D3C7 港区档案核查

Galway 港在 2024 年 7 月 13 日的公开 Sentinel-1A Level-0 `D3C7` 母足迹内，有同一次雷达过境的两条 IW2 burst 目录记录。公开历史相机入口未交付过境时的实帧。已核实的其他物理观测存在时段或地理差异，本轮新增合格独立船标注 0 条，同步可调查水域面积仍未知。 [原始脉冲及回波实读](../ireland_d3c7_reference/RESULT_ZH.md) · [本轮查询凭据](receipt.json)

| 核查对象 | 精确证据 | 评价范围 |
| --- | --- | --- |
| Galway 港及历史相机 | 官方港点在名义母产品边界内 61.650 km，1 km 缓冲区也在母足迹内。`157113` 和 `157114` 两个同 datatake IW2 burst 覆盖港点，两个极化不重复计数。其 UTC 目录时段为 `18:23:30.596–18:23:33.700` 及 `18:23:33.355–18:23:36.459`，当地钟为 `19:23:30.596–19:23:33.700` 及 `19:23:33.355–19:23:36.459`。相机正常入口、网络说明页和旧页面均返回 HTTP 200 的网页壳，未取得该时刻的相机帧。公开 Wayback CDX 对当日旧址返回 HTTP 200 和空清单。 | 未知当时摄像是否有帧、相机覆盖水域和船舶出现情况。CDX 结果仅限指定旧地址与该日。公开站点的档案可用性依具体点位而异。 [港务机构坐标](https://theportofgalway.ie/location-of-the-port-of-galway/) · [相机公开入口](https://www.farsondigitalwatercams.com/locations/galway-city) · [旧站入口](https://www.farsondigitalwatercams.com/live-webcams/ireland/Galway-Harbour/Galway-City) · [运营方档案范围](https://www.farsondigitalwatercams.com/ireland/locations) |
| Mace Pier 小船赛 | 官方码头点在母足迹内 75.393 km，一个同 datatake IW1 burst 在 `18:23:35.281–18:23:38.362 UTC` 覆盖此点。赛讯标明小船赛计划当地 `13:00` 开始，即 `12:00 UTC`，距母产品开始 23,006.092 秒。 | 查到的赛讯只给计划开始时刻，缺少同期参赛船实测。 [官方码头登记](https://www.galway.ie/sites/default/files/2025-06/Appendix%206%20Record%20of%20Protected%20Structures.pdf#page=359) · [赛讯](https://tuairisc.ie/feile-mhic-dara-the-bear-padraig-jack-agus-na-leideanna-ata-sna-clocha/) |
| 港工 RTK/DGPS 实测 | 爱尔兰 EPA 报告第 5 页公开了 10 条作业日期行，分布在 7 月 5–10 日。提取 14 个定位字段，去重为 3 个位置，均在名义母足迹外，最近位置距名义边界 6.728 km。目标日记录 0 条。 | 精确结论只覆盖这份报告的登记范围。 [EPA 实测作业表](https://leap.epa.ie/docs/f882c689-4b6d-45fd-a958-edc462ddaf5b.pdf#page=5) |
| 历史航行照片 | 两个已筛选公开照片页实际元数据 `dateTaken` 是 7 月 13 日 `15:21:54` 和 `16:31:42`，时区未经证实，地点为 Whiddy Island。当地公开渡船点到母足迹最近边界 108.083 km。 | 渡船点定位仅用于地区排除，未用作船体或照片定位。共查两条目标日期候选照片元数据。 [历史照片一](https://www.flickr.com/photos/84069450%40N03/53889408559/) · [历史照片二](https://www.flickr.com/photos/84069450%40N03/53889069601/) · [Sport Ireland 渡船点](https://www.sportireland.ie/outdoors/walking/trails/sheeps-head-whiddy-island-loop) |

母产品覆盖和同 datatake SLC 足迹通过 ASF 公开目录核验。母产品起止为 `18:23:26.092–18:23:58.491 UTC`；两个 ASF 条目足迹和时钟一致。既有组 0 的公开原始回波和首包证明了波形可读。港口的精确 RD 可观测水域未建立，母产品范围不能作为评估面积。整景召回和虚警率尚不可计算。 [ASF IW burst 目录](https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2709161906-ASF) · [既有实读](../ireland_d3c7_reference/RESULT_ZH.md)

使用 Python 及 `requests`、`shapely`、`pyproj`、`PyMuPDF` 和 IANA `Europe/Dublin` 时区数据运行 `python -B probe.py`。公开响应原件在内存中处理，输出只保留汇总和响应摘要。网页响应的内容摘要可能随站点更新变化。 [复现规则](PROTOCOL_ZH.md) · [脚本](probe.py)
