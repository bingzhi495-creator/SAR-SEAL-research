# 两个 RFInject 过境的同日光学可见性核验

丹麦 0674B9 的 10.50 km² 已实测水域有一景同日 Sentinel‑2 完整覆盖。公开 20 米场景分类栅格中，位于这片水域的 **26,241 个像元中心全部为高概率云**。该图幅的 Earth Search 记录时刻为 **10:35:22.291 UTC**，比最近的原生雷达接收窗参考时刻晚 **5 小时 10 分 17.246 秒**。本次未取得这两个雷达过境可供独立逐船判读的同期影像。 [丹麦实读回执](danish_scl.json) · [Sentinel‑2 场景分类码](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S2L2A.html) · [丹麦雷达实测水域](../denmark_0674b9_signal_background_transfer/RESULT_ZH.md)

两景均由两个指定的官方 ASF VH 聚焦突发限定名义查询多边形。按各自 UTC 日期查询四个匿名目录，再用目录条目的实际多边形计算相交。所有八次定时空间查询和四个目录阳性对照均返回 HTTP 200，各场景查询均未触及分页。表中数字是与名义雷达突发多边形相交的同日产品资料条数，丹麦另与原 42 个 500 米海格精确相交。 [时空查询回执](receipt.json) · [NASA CMR 查询规范](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html) · [CDSE STAC 文档](https://documentation.v1.dataspace.copernicus.eu/APIs/STAC.html)

| 目录 | 挪威 06685C，2024‑03‑11 | 丹麦 0674B9，2024‑04‑03 |
| --- | ---: | ---: |
| NASA CMR CSDA 全部已编目商业产品 | 0 | 0 |
| NASA CMR CSDA PlanetScope 3 波段 | 0 | 0 |
| CDSE Sentinel‑2 L2A | 4 | 3 |
| Earth Search Landsat Collection 2 Level‑2 | 0 | 0 |

按 ±180 秒的时间窗口，上表两个案例都没有合格光学目录相交。挪威的四个 Sentinel‑2 图幅属于同一次过境，产品起始时间 10:18:31.024 UTC，距离最近的雷达参考时刻约 **5 小时 25 分 14 秒**。挪威数字仅用于 ASF 名义覆盖，其云掩膜和有效 904.875 km² 水域的像元交集仍未核验。丹麦有一个 Sentinel‑2 图幅 T33UUB 与全部测量水域重合。CDSE 产品起始时刻为 10:30:21.024 UTC，按同一个 SAFE 名称找到的 Earth Search 图幅记录晚约五分钟，故上文用图幅时刻对照雷达。产品级云量 93.46%，本地实测 SCL 高概率云像元为 100%。 [挪威雷达实测水域与时钟](../norway_06685c_focused_clock_water/RESULTS_ZH.md) · [Earth Search Sentinel‑2 目录](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a)

CSDA 结果仅涉及 NASA CMR 已编目的数据。NASA PlanetScope 档案的下载另受研究员资格审批，未尝试访问受限资源。NICFI 热带月度拼接既未覆盖这两个纬度，也不提供一次精确同时成像。复算记录中的公开元数据和分类栅格累计 1,959,171 B，栅格和查询原始响应只在内存中处理。未下载 RGB 船舶影像，逐船标注及整景参考仍未知，正式确认未读取或评分。 [NASA PlanetScope 数据说明](https://catalog.data.gov/dataset/planetscope-satellite-imagery-3-band-scene) · [Planet NICFI 规格](https://assets.planet.com/docs/NICFI_Basemap_Spec_Addendum.pdf) · [目录复算](query.py) · [丹麦分类栅格复算](probe_classification.py)
