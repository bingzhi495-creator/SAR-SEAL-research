# 145 个公开 Sentinel‑1 原始母采集的同期光学复核

对 **145 个**已核定 Sentinel‑1 IW Level‑0 母采集逐景检索 Sentinel‑2 L2A 和 Landsat Collection 2 L2。各母产品起止 UTC 各放宽 180 秒，145 次合并 STAC 请求都成功，返回 **0 条**同期光学产品。另查 Maxar 和 Vantor 开放灾害光学档的 **67 个**事件集合。有五个事件集合的总体时空包络与原始母景可能相交。其 **104 个**直接公开子目录均可读取，没有找到同地同时的实际采集。上述结果未新增可评分海面、空海域或船舶真值。 [已核对的 ESA 原始数据源](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Earth Search 实测](earth_search.json) · [商业目录逐项实测](commercial_public.json)

| 公开来源 | 已成功核对 | 同期结果 |
| --- | ---: | --- |
| Earth Search 的 Sentinel‑2 L2A 和 Landsat C2 L2 | 145 个原始母景，145 次合并请求 | 0 条实际时空记录 |
| Maxar／Vantor 公共灾害光学 | 55＋12 事件集合，104 个时空可能相交事件的子项 | 0 条实际时空记录 |
| Satellogic EarthView 1 m 光学 | 数据日期覆盖内的 5 个沿海母景、7 个 UTM 分区 | 0 条同窗文件时名 |
| 福建论文人工船框的光学采集清单 | 14 幅精确 ID 均返回官方光学多边形和时钟 | 无母景地理交集 |

## 检索边界与对照

母景名称与轮廓来自已核验普通 NASA ASF CMR 的 144 项和一项 Copernicus C426 记录，组合结果必须正好 145 个唯一有效多边形。时间来自产品名称两个 UTC 时刻，时差比较用该完整母景区间。Earth Search 请求以母景实际轮廓的外接框保证预筛回传宽于多边形。实际匹配要再比较光学条目的 UTC 与多边形正面积相交。检查 STAC 的 context.matched 与实际返回数量一致。丹麦同址约晚五小时的阳性对照真实返回 **12 个 Sentinel-2 图幅**。本轮 145 个目标回复合计 **39,585 B**。 [Earth Search STAC](https://earth-search.aws.element84.com/v1/) · [NASA CMR](https://cmr.earthdata.nasa.gov/) · [原母景核对方法](../sarfish_holdout_honduras_reference/probe.py)

商业集合的多边形包络允许明显不同时的历史底图，因此只作筛选。实际已读的子集合包括 Belize、Emilia‑Romagna、Nepal、Afghanistan 和 Pakistan 五个事件。104 项读取合计 **792,293 B**，无解析或访问失败，所有实际采集无法满足原始母景的共同条件。两份 Vantor 根目录中的日期含五位秒小数，第二轮按标准秒字段补齐后核验完毕。未读取商业影像像元。 [Maxar 公共根目录](https://maxar-opendata.s3.amazonaws.com/events/catalog.json) · [Vantor 公共根目录](https://vantor-opendata.s3.amazonaws.com/events/catalog.json)

## 两项独立来源补查

EarthView 的公开 1 m 光学发布覆盖 2022 年 7 月至 12 月。对相应 145 个母景中的 5 个海面候选，只读取能够按官方排序完整夹住目标 UTM 区号的文件名目录段。5 个中 4 个此前未核对，另复测既有爱琴海对照 DD75。累计 **81 个 HTTP 206 区间、808,002 B**。其中 5B0E 的 36N 发现同一拍摄时刻的 1,461 个瓦片名，距其雷达母景窗口 **22,236 秒**。其余六个分区无所查同日光学目录链接。ADC5 的代理握手异常经单独重试解决。分区时标来自文件名。没有同期条目可继续核对像元曝光、原生地面覆盖或可见船体。 [EarthView 官方格式与许可](https://registry.opendata.aws/satellogic-earthview/) · [范围回执](earthview.json) · [ADC5 补查](earthview_ADC5.json)

福建 2026 年人工光学论文的 14 个标签源图使用官方精确 Sentinel‑2 产品名称重定位。所有 14 项均读取到 Copernicus 多边形与时钟。其中 2024 年 5 月 17 日与一幅母景同 UTC 日期，地理上仍无交集。论文链接的 Figshare 实际公开 **24 个 .npy 月度密度矩阵**，没有逐场船框文件。文章的人工标注也排除了部分靠岸静泊、狭水道及邻港复杂目标。这一资源未进入同期民船或空海核验。 [作者论文表 1 与标注条件](https://www.mdpi.com/2072-4292/18/14/2378) · [实际公开文件清单](https://api.figshare.com/v2/articles/32113534) · [匿名联表](fujian_manual.json)

范围限于所查版本与实际目录，零交集不能判定当时海上无船。全部请求只读公开元数据，没有光学像元、回波、船号或候选点。固定工程工作点未改，误报密度及完整场景检测指标仍未获可评分真值。运行 `python -B study.py ORDINARY_CMR_CACHE` 重做两类目录查询，`earthview.py`、`fujian.py` 分别复算补查，`python -B verify.py` 校验每类范围和实际回执。 [复算代码](study.py) · [核验源码](verify.py)
