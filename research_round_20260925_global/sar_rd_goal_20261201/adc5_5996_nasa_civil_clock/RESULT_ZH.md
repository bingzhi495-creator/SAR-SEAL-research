# 厄瓜多尔 ADC5 与波罗的海 5996 的民用独立时钟核验

两个已实读 Sentinel‑1 原始母景都未取得同时段的独立船位。新增核查的 NASA 约翰逊航天中心公开地理配准航天员照片索引，在两个完整母足迹内，距雷达时间前后 180 秒和前后 24 小时的正面积相交均为 **0**。波兰 5996 当日的两项官方帆船赛在约三至四小时后才有排定赛事时钟。 [匿名结果](receipt.json) · [NASA 照片地图](https://eol.jsc.nasa.gov/ExplorePhotos/)

| 原始母景 | 母产品 UTC | 地理配准照片目录特征数 | 相交照片，180 秒／24 小时 |
| --- | --- | ---: | ---: |
| 厄瓜多尔 ADC5 | 2022‑07‑20 23:36:51–23:37:24 | 1,220 | 0／0 |
| 波兰 5996 | 2025‑07‑24 04:59:56.146–05:00:28.546 | 103 | 0／0 |

两份母足迹实际由 NASA CMR 查询返回。NASA 照片地图共读 8 张 7 级配准足迹瓦片，全部 HTTP 200 且完整，共 **124,770 B**。特征数是瓦片解码后去重前的所有时段条目数。照片筛查只覆盖该地图发布且包含 UTC 与有效多边形的子集，未包括无足迹或未配准照片。无光学照片像元或新增回波读取。 [ADC5 原始目录](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G2357454051-ASF) · [5996 原始目录](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3621632688-ASF) · [NASA 目录与元数据说明](https://esrs.jsc.nasa.gov/SearchPhotos/)

世界青年对抗赛组织文件把首信号排在 7 月 24 日 **10:00 CEST**，距母景结束 10,771.454 秒。Open Skiff 次日场次表中的周四排期为 **11:00 CEST**，距母景结束 14,371.454 秒。比赛日和计划时刻只约束文件描述的赛事活动，不提供雷达过境时刻的船位或完整船况。此前 ADC5 的 PortWatch 只给到日，5996 的登记设施仅约束固定非船位置。本次未增加可查全水域、船只分母或正式可评分面积。 [对抗赛文件第 6 页](https://events.pya.org.pl/res/regatta/d2c09771-f154-419a-9165-8ccf85dfc84c.pdf#page=6) · [Open Skiff 赛程第 2 页](https://events.pya.org.pl/res/regatta/aa191d8d-1222-4336-b64d-e92ef1493c10.pdf#page=2) · [ADC5 港务记录](../ecuador_adc5_independent_port_scope/RESULT_ZH.md) · [5996 固定参照](../baltic_5996_dated_nongeneric_reference/RESULT_ZH.md)

运行 `python -B study.py OUTPUT_JSON` 可重新核验官方目录、日期换算和公开照片配准足迹的相交。赛事计划时刻人工复核，代码只执行时区换算和时间差计算。 [复算程序](study.py)
