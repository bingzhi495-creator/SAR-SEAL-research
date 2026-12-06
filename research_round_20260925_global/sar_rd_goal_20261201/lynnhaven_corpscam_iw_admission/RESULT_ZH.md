# Lynnhaven Inlet 公开岸基正射快照与 Sentinel‑1 IW Level‑0

2026-12-07 完成美国弗吉尼亚 Lynnhaven Inlet 民用航道的独立来源核验。CorpsCam 公共档案有 **61 个日期**的 23:00 UTC 快照与 Sentinel‑1 IW Level‑0 目录区间相距不超过 **180 秒**。最近一对相距 **45.015511 秒**。三景正射图已读出实际像元，岸基快照与雷达目录面的重叠包含内缩水域。所查三景的原始档案入口需登录，实际未读到波形，新增可评分采集 **0 次**。

## 时空配对结果

用公开航道定位点在 2022 年 9 月 1 日至 2026 年 11 月 1 日之间查询了 CDSE 目录。265 条 Sentinel‑1 IW Level‑0 项的目录多边形包含该点。固定以当天 23:00 UTC 的合成正射快照筛查，139 条目录项、124 个日期理论时差不超过 180 秒。逐日直接核对官方对象，61 个日期的指定快照存在，且一日各配到一个目录产品。分年计数为 2022 年 9 日、2023 年 27 日、2024 年 23 日、2025 年 2 日。此范围只覆盖所查固定钟点及目录项。快照时钟由档案对象名得到，时差计算至目录 RAW 产品区间的最近端点。逐帧曝光 UTC、航道在有效脉冲中的本地时钟及同位置的实测距离与多普勒支持仍未验证。 [CorpsCam 查阅入口](https://coastalimaging.erdc.dren.mil/viewers/CorpsCam_Viewer_Public.html) · [技术报告](https://www.erdc.usace.army.mil/Media/Publication-Notices/Article/4470268/conceptual-sediment-budget-creation-using-corpscam-imagery-lynnhaven-inlet-virg/) · [CDSE 查询及快照对象回执](receipt.json)

| 快照 UTC 日期 | 民用 S1A 目录产品后缀 | 到目录区间的最短时差 | 非黑像元与内缩水域、目录面的交集 |
|---|---|---:|---:|
| 2023-10-01 | D66A | 45.015511 秒 | 0.742184 km² |
| 2023-08-26 | 9514 | 46.256355 秒 | 0.739924 km² |
| 2024-06-21 | 29A7 | 49.130074 秒 | 0.717845 km² |

三景均为 23:00 UTC 合成正射 RGB 快照，总共读取 **3,006,084 字节**。GeoTIFF 标注 EPSG:6594，图像 3264 × 1052，网格约 1 m。以像元中心计数，剔除 RGB 全零像元，与 Census TIGER/Line 水域及雷达目录面相交，并保留距水域边界内侧 20 m 的部分。非黑像元规则用于初步估计有像元值的水面，船体可辨性、遮挡、照明及正射误差仍未验证。45 秒内行驶 10 节的船可移约 232 m，因而目录时间差不足以确定点状真值。 [正射数据说明](https://storymaps.arcgis.com/stories/f26cbb9a3c7f45ab88da9c0f445167b8) · [TIGER/Line 水域来源](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html) · [正射读取回执](receipt.json)

单景 **0.742 km²** 相当于 1,000 km² 工程误报密度口径的 **0.074%**。即便三景均可入评，它们的面积总和也只有 **2.200 km²**。该航道适合检查少量船与岸线附近报警，独立面积仍不足以验证每千平方公里一次虚警的预算。

ASF CMR 对这三景均给出精确 RAW 元数据。匿名尝试前 32 字节区间，CDSE 档案端均返回 HTTP 401；ASF 路径均是 HTTP 307 到文件主机，随后 HTTP 302 转至 Earthdata 登录。三景均读到 **0 字节原始档案载荷**。近时快照提供了后续数据配对候选。真正用于独立评分还需合法可读的 RAW、航道同点的实际采样时钟，以及在可视共同水域内对船舶和空水域的审核。 [ASF Sentinel-1 说明](https://docs.asf.alaska.edu/datasets/using_ASF_data/) · [CDSE Sentinel-1 数据说明](https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html)

在本目录运行 `python -B probe.py` 可复算，依赖 Requests、NumPy、Pillow、PyProj、PyShp 和 Shapely 2。正射图和水域几何只进入内存，留存查询摘要与匿名聚合，无影像、逐船坐标或原始波形。
