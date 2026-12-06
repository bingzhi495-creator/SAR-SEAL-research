# 波兰同链 RD 的实测船位来源核查

在波罗的海 5996 第 25、31 组和已登记的六个区域 Sentinel‑1 原始母产品上，新增核查海洋研究船 CTD、海事实际事故记录及独立入口。本轮新增可评分船位 **0**。最接近的是 2024 年 9 月 18 日的新母产品 **1C24**。同日实测研究船的 66 个 CTD 位置在该产品名义多边形内，最近一个位置距产品开头 **270.617 秒**，没有满足事先采用的 ±180 秒。原生回波没有通过匿名准入。 [实验回执](final_receipt.json)

## 实读结果

| 公开来源 | 实读结果 | 时空资格 |
| --- | --- | --- |
| 波兰科学院海洋研究所南波罗的海 CTD | 作者目录 96 航次。已登记六个区域母产品均不存在同月表。补读 B0523、B0923、B0924、B1223 的经纬和 UTC 三列，共 188 条有效记录。B0924 有 63 条落在 44A7 名义足迹内，最近仍早约 36.46 天。 | 对四个航次还反向查询 Copernicus 全 Sentinel‑1 L0 公共目录。返回 8 个产品，其中 6 个实际多边形包含至少一条记录，±180 秒同时匹配为 0。 |
| 波兰科学院海洋研究所 AREX 2025 实测航次日志 | 挪威渔业局公开的 77 页报告实际读取 3,900,356 字节。第 37 页 7 月 24 日数据合并重复采样，得到三次 UTC 记录。最近距 5996 第 25／31 组时窗约 2,980／2,975 秒，最低纬度 79.41°N。 | 两组名义多边形均为 0，未进入雷达条件评分域。 |
| 波兰海事调查委员会 078/25 | 实际读取 29 页调查报告，内有 2025 年 8 月 20 日格但斯克湾时间标注航迹与 UTC+2 岸基摄像时钟。NASA CMR 和 Copernicus 各以统一范围查询 06:00–09:00 UTC，均返回 0 个 L0 母景。 | 同日检索得到两个约 16:36 UTC 的独立母景。它们与公开位置、摄像记录的时间不匹配。 |
| 波兰政府港口历史档案 | 匿名实读全部 18 项目录条目，最新资料日 2020‑09‑30。 | 没有 2025 年目标历史条目。 |
| Open Waters 公共 AIS 关键词对应船舶档案 | 匿名测试施工方所用商用海工船公告对应的 7 月 24 日档案，返回 0 条。用服务文档的丹麦示例测试 10 分钟窗口，实得 10 条且未截断，数据来源标记 DMA，间隔 60 秒。 | 接收覆盖可不同。仅支持该单船档案查询结果，不能推出海上没有船，也不能代替独立全域真值。 |

[CTD 数据发布](https://doi.org/10.48457/IOPAN.2025.531) · [作者论文的数据与时间定义](https://essd.copernicus.org/articles/18/2653/2026/essd-18-2653-2026.html) · [AREX 官方实测日志](https://www.fiskeridir.no/english/marine-scientific-research/cruises-2025/_/attachment/inline/89d273ee-e881-4e73-b85f-e3730d48002b%3Adb55d17e7d062b37c46928d7017f31e238aacc90/IOPAN_AREX2025_cruise_report_EN.pdf#page=37) · [海事调查](https://redakcja.www.gov.pl/attachment/b9bd6c3c-c7e4-4a6d-bf52-079deee11f59) · [港口历史目录](https://dane.gov.pl/en/dataset/1468) · [Open Waters 档案定义](https://openwaters.io/api/ais/) · [施工日报入口](https://www.gospodarkamorska.pl/balitc-power-jak-przebiega-instalacja-morskich-turbin-wiatrowych-86463)

## 距离近的 1C24 候选

名义采集中点前后最近两条发布的 B0924 CTD 位置分别距中点 286.04 秒和 1,053.43 秒。两条之间相隔 22.32 分钟、约 1.91 km。公开表是按 CTD 剖面整理的位置，两个端点无法约束这个时段内的实际船位。本次没有进行位置插值。 NASA CMR 实读到官方 L0 条目，ASF 原地址返回 307，移动到当前 Sentinel‑1 文件主机后返回 302 至 Earthdata 登录；相应区域 S3 返回 403。公开 RFInject 两个极化的同名路径列表都返回空数组。五次探测均没有取得 ZIP 前缀或科学回波。 [ASF 原始目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3242771110-ASF) · [现有独立航次地理口径](../pangaea_northern_civil_navigation_join/RESULT_ZH.md)

使用 `python -B probe.py ORDINARY_CATALOGUE --output NEW_JSON` 复核，ORDINARY_CATALOGUE 为已有 145 景普通 CMR/CDSE 索引，依赖 Python、numpy、requests、Shapely、PyMuPDF 和该索引共用入口。实际读取只在内存解析公开文件，输出为匿名统计，不保存逐船位置、原始文件、密码或雷达科学数据。正式独立工程评分仍未完成。 [复现代码](probe.py)
