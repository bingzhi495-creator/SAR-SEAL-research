# 两次验证航过的独立复核材料

2026 年 12 月 1 日核查。两次 Sentinel-1 航过尼日尔三角洲沿海，分别是 2020 年 5 月 3 日 05:13:44–05:14:13 UTC、11 月 21 日 17:53:19–17:53:46 UTC。沿用预定的 Natural Earth 搜索海面 556.846 和 2,079.346 km²，两景合计 2,636.192 km²。查阅材料时采用整个搜索多边形，包含近岸和港区，未使用模型输出。区域内原基准分别有 26、61 艘中高置信参考船和 25、124 个明确非船。

公开资料足以复核部分固定设施是否具有长期观测支持。对航过时刻的移动船舶，未找到同时具备独立观测、可判读分辨率、整片海域覆盖和人工审定的公开参考。因此，可报告原基准误报密度；相对于真实海上所有船舶的绝对虚警密度仍待独立复核。

这两景本来就有基于聚焦 SAR 的专业判读，来源包括人工和 AIS。OpenSAR、SARFish 与 xView3 有上游继承关系。同一检测 ID 在不同发布表中重复出现能核对转录，无法增加第二份观测。下文核查的是其外部证据。[xView3 标注步骤](https://papers.nips.cc/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf) · [既有参考溯源](../OPEN_SAR_REFERENCE_ZH.md)

## 光学影像与海面报告

双向检索前后各 4 个日历日的 Sentinel-2 L2A 和 Landsat Collection 2 地表反射率。以传感器实际成像 UTC、影像足迹和搜索水域相交来筛选，按过境而非处理版本计数。对最近一期读质量掩膜；5 月还读了最近的前后两次 Sentinel-2。抽查相应可见光红波段的 GeoTIFF 头，以检验匿名实际读取。Sentinel-2 可见光分辨率为 10 m，场景分类层 SCL 为 20 m。Landsat L2 可见光和 QA_PIXEL 为 30 m。以长 20 m 的船为例，投影长度通常至多约为 2 个 Sentinel-2 采样间距或不到 1 个 Landsat 采样间距，几何方向、对比度、海况和点扩散都会影响判读。[Copernicus 波段及云分类](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S2L2A.html) · [Earth Search 影像目录](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md) · [USGS 开放目录](https://www.usgs.gov/landsat-missions/spatiotemporal-asset-catalog-stac) · [Digital Earth Africa 匿名影像副本](https://docs.digitalearthafrica.org/en/latest/data_specs/Landsat_C2_SR_specs.html)

| 雷达验证航过 | 最近光学资料 | 相对雷达时刻 | 足迹覆盖 km² | 质量层云或云影 km² | 质量层明水 km²（占雷达水域） |
|---|---|---:|---:|---:|---:|
| 5 月 3 日 | Sentinel-2，5 月 2 日 | 早 19.07 小时 | 16.9 | 16.88 | 0.00（0%） |
| 5 月 3 日 | Sentinel-2，5 月 4 日 | 晚 28.76 小时 | 556.8 | 526.16 | 19.92（3.58%） |
| 5 月 3 日 | Landsat，5 月 6 日 | 晚 76.51 小时 | 192.0 | 111.40 | 74.77（13.43%） |
| 11 月 21 日 | Sentinel-2，当天 | 早 7.57 小时 | 477.4 | 380.75 | 97.92（4.71%） |
| 11 月 21 日 | Landsat，当天 | 早 8.03 小时 | 701.2 | 661.67 | 6.06（0.29%） |

足迹列来自产品目录多边形的等积交集。质量列在实际 20／30 m 质量掩膜上，按 EPSG:6933 的 100 m 网格中心取样；两次水域的格网面积与原矢量面积分别相差 0.024、0.074 km²。重叠瓦片选用同日最有利的质量类别。明水要求 S2 的 SCL=6，或 Landsat 的有效像元同时具有 clear 和 water 标志且无云、云影或雪。质量层与目录边缘略异，另有干地或不确定类别。这些面积是人工复核时寻找可见水面的线索，实际能判别船体的面积仍须逐案审阅。14 个红波段头匿名返回 HTTP 206；相应质量文件均为 HTTP 200。两传感器同日明水可能重叠，按上界相加，11 月也只到 约 5.00%。以 1 节航速沿直线作量级示例，7.57 小时可移动约 14 km，已远超本任务的 200 m 配对半径。[USGS 质量标记](https://www.usgs.gov/landsat-missions/landsat-collection-2-quality-assessment-bands)

NOAA 的海面观测可独立核查少量船舶、浮标或其他平台的气象报告。按 UTC 当天实际多边形筛选，5 月域内 0 条，11 月域内 1 条，记录时间为 00:00 UTC。两次雷达过境前后 5 分钟内均为 0 条。西中几内亚湾渔业委员会的区域中心整合 VMS、AIS 及目视资料，会员国保留数据共享权，公开说明未提供这两次过境的全海域观测。Global Fishing Watch 的船舶记录也部分来自 Sentinel-1 自动检测，且 AIS 对未广播目标存在遗漏。以上来源无法以缺报判定无船。[NOAA 海洋观测](https://www.ncei.noaa.gov/products/international-comprehensive-ocean-atmosphere-data-set) · [FCWC 区域资料使用范围](https://fcwc-fish.org/regional-monitoring-control-and-surveillance-centre/) · [Global Fishing Watch 数据与局限](https://globalfishingwatch.org/platform-update/2024-may-data-download-portal-new-dataset-released-featuring-vessel-detections-from-sentinel-1-sar/)

## 哪些固定非船能得到额外支持

表中计数为现有明确非船点在目录站点 100 m 内的数量。两者都按预定水域裁剪，边缘外设施不参与。一个目录设施有时临近多个参考点，数目反映参考事件覆盖；表中不同资料之间的命中可能重合。

| 参考来源 | 两景域内站点数，5月／11月 | 100 m 内明确非船，5月／11月 | 时间与证据范围 |
|---|---:|---:|---|
| 美国 NETL GOGI | 1／0 | 0／0 | 2018 年已公开；联合包围盒 8 条均为浮式生产储卸船 FPSO，具备船体，类别需逐案核对 |
| VIIRS 火炬，2018 年观测 | 6／9 | 2／1 | 独立热红外传感器。报告和站点工作簿均形成于 2019 年 |
| VIIRS 火炬，2019 年观测 | 5／7 | 1／0 | 世界银行于 2020 年 7 月发布，当次工作簿内部修改时间为 2020-11-15，晚于 5 月航过 |
| OOGP 年标签 2018 | 15／21 | 15／20 | 2017–2023 多年 Sentinel-1 重建，加入多源审查，2026 年发布。仅作回顾性核对 |
| OOGP 年标签 2019 | 17／20 | 18／19 | 先期年份仍含后见信息；缺少截至 2019 年底即可取得的该版本 |
| OOGP 年标签 2020 | 17／19 | 18／18 | 包含两次验证航过之后的观测 |

2019 年 OOGP 条目在 100 m 内覆盖第一景 72.0%（18/25）、第二景 15.3%（19/124）的已知非船。两景合计 37/149。将范围扩大至原计分的 200 m，第二景还有一艘参考真船在设施附近。2020 年标签在第二景 100 m 内也含一艘参考真船。靠近设施不能单独决定该时刻的散射源类别。按作者方法，平台识别使用 Sentinel-1 月均、年度持续性、光学等资料，目视核验覆盖一部分设施；安装／拆除时间精度约为月。其来源与当前 SAR 有传感器重叠，且全目录版本晚于验证时间。[OOGP 发布数据与许可](https://zenodo.org/records/18350974) · [原文方法与验证](https://essd.copernicus.org/articles/18/6545/2026/)

VIIRS 使用独立热红外观测，只覆盖有火炬活动的设施。2018 年表在 200 m 内覆盖 3／1 个明确非船，第二景同时临近一艘真船。当前可取 2018 年站点工作簿的内部修改时间为 2019-06-28，世界银行在 2019-06-14 已公开年度统计；2019 年工作簿内部修改时间为 2020-11-15，世界银行在 2020-07-21 已公开统计。官网文件服务器的 Last-Modified 显示 2026 年。早期年度公开日期与工作簿属性可以证明历史产品和制表时间，当前响应无法提供过境当天逐字节相同的历史归档证明。[VIIRS 站点数据](https://eogdata.mines.edu/products/vnf/global_gas_flare.html) · [2018 年统计发布时间](https://blogs.worldbank.org/en/opendata/global-gas-flaring-inches-higher-first-time-five-years) · [2019 年统计发布时间](https://www.worldbank.org/en/news/press-release/2020/07/21/global-gas-flaring-jumps-to-levels-last-seen-in-2009) · [NETL 2018 年发布说明](https://netl.doe.gov/node/4174)

## 复现与数据范围

在同目录运行 `python fixed_reference.py` 和 `python optical_intake.py`。输入为已核对的两个验证水域多边形和上游参考表，匿名读取公开目录、质量掩膜和设施资料。输出只保留公开影像产品元数据和按航过汇总的计数，没有读取模型预测或最终测试资料。设施表与影像采用原发布者入口，本目录不包含原始影像、站点位置及船舶位置。
