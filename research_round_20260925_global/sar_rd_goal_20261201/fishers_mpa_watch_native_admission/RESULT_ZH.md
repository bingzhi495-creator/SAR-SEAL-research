# Fishers Island MPA Watch 岸基巡查与 Sentinel‑1 时间核验

2026-12-07 完成复核。Fishers Island 的公开岸基巡查记录载有起止时间。对 50 次巡查和实际查询到的 Sentinel‑1 IW Level‑0 目录记录核对，**零次**雷达过境落在巡查时段内，最短同日时差约 **2 小时 10 分 37 秒**。此次新增可评分采集 **0 次**、可评分面积 **0 km²**。

## 从作者附录恢复巡查时间

发布方的报告 PDF 可公开读取，实际读取 4,534,008 字节，在内存解析 64 页。PDF 第 60 页的附录 4A 给出地点、日期和巡查起止钟，第 64 页的附录 4E 给出同一次巡查的船事活动分项和总数。用调查编号联结，两表各 50 行全部对应，跨 31 个当地日。2019 年有 38 次，2020 年有 12 次，16 次记录至少一项船事活动，总计 47 项。博物馆图注的 2019 年 7 月 26 日不在这 50 条报告记录内。作者报告的方法包括为部分见到的船估计位置，但公开附录提供的是巡查起止钟与分项计数，未找到逐船曝光时刻及随巡查变动的可视水域。 [作者报告](https://alligator-purple-r4ye.squarespace.com/s/SArnott-Final-MPA-Watch-report.pdf#page=60) · [船事活动表](https://alligator-purple-r4ye.squarespace.com/s/SArnott-Final-MPA-Watch-report.pdf#page=64) · [博物馆公开摘要](https://fergusonmuseum.org/2023/06/conserving-seagrass-human-activities-in-the-nearshore-waters-of-fishers-island/)

## 原始数据目录交叉核验

按美国东部当地钟 `America/New_York` 将巡查时段转为 UTC。CDSE 查询使用覆盖五站的宽矩形筛出可能相关的 IW Level‑0 项，2019 年与 2020 年各自实际应答 24、38 条。因整个宽矩形是空间筛查，候选仍可能落在单个巡查的可见水域外。

| 当地巡查日 | 同日目录产品 | 最近雷达产品与巡查时段的间隔 |
|---|---:|---:|
| 2019-08-25 | 3 | 14,679.007 秒 |
| 2019-10-12 | 3 | 7,837.404 秒 |

在这 31 个巡查日内，只有表中的两日有粗空间交和同日命中，±180 秒筛查为 **0**。同日结果含同一次过境的连续切片。时间证据已经排除这些目录产品用于同时巡查配对，因此本次未读取波形、未作船检评分。 [CDSE Sentinel-1 产品说明](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1) · [实际查询回执](receipt.json)

在本目录用 `python -B probe.py` 复算，需 `pypdf`、`requests` 及 IANA 时区数据库。PDF 和原始巡查记录均不写盘，回执只保存按年、按日的汇总和公共档案元数据。
