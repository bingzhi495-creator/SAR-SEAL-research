# RFInject 母景的独立光学与热红外目录筛查

在 145 个已经用普通公共目录核实的 RFInject Sentinel‑1 IW Level‑0 母景中，526 次目标目录请求全部成功，共返回 157,735 字节元数据。所有请求返回零条目。未增加可独立判读的水面或船舶参考，正式工程评估仍无本分支可计分输入。此前同一批母景的 Sentinel‑2、Landsat、部分 Maxar 和 EarthView 普查为另一轮结果。[RFInject](https://huggingface.co/datasets/RFInject/v1)

| 本轮目录 | 已通过的母景查询 | 时空候选 | 名义海面相交 |
|---|---:|---:|---:|
| NASA CMR 合查 ASTER V004、ECOSTRESS V002/V003、AVIRIS‑5 | 145 | 0 | 0 |
| DLR EnMAP L2A，自 2022 年 4 月 27 日起 | 91 | 0 | 0 |
| Carbon Mapper 当时公开的 10 个 RGB 子集合，逐景按集合时间覆盖挑选 | 145 | 0 | 0 |
| INPE CBERS‑4 PAN5M 和 CBERS‑4A WPM L2/L4 公开目录 | 145 | 0 | 0 |

窗口为雷达母产品 UTC 起止两端各扩展 180 秒，空间为目录母景外框。145 景全部进入适用目录，Natural Earth 海面与其中 43 景有名义相交。此筛查未读影像像元、船舶身份或雷达样本。海面可判读性、舰船尺幅、局地定时和实际位置仍无本分支的观察证据。提供零同期目录候选这一约束，只适用于列出的产品、母景清单与查询条件。[NASA ASTER L1T](https://registry.opendata.aws/nasa-astl1t/) · [ECOSTRESS V002](https://doi.org/10.5067/ECOSTRESS/ECO_L1B_GEO.002) · [ECOSTRESS V003](https://doi.org/10.5067/ECOSTRESS/ECO_L1B_GEO.003) · [NASA AVIRIS‑5](https://doi.org/10.3334/ORNLDAAC/2483) · [EnMAP](https://www.enmap.org/data_access/) · [Carbon Mapper STAC](https://api.carbonmapper.org/api/v1/stac/collections) · [INPE STAC](https://data.inpe.br/docs/stac/)

NASA 4 个集合、EnMAP、Carbon Mapper 和 INPE 4 个集合各通过已知产品的联合时空正向控制与 1990 年任务范围以外空值控制。NASA、Carbon Mapper、INPE 另外分别用多集合请求复取已知场景，确认合并查询可返回正例。`receipt.json` 是不含 INPE 的第一轮 381 条目标网络回执。`receipt_inpe.json` 来自加入 INPE 后的第二轮 526 条回执。重复的 381 条请求结果一致。EnMAP 与 Carbon Mapper 的 236 条响应逐字节一致。NASA CMR 145 条响应字节数一致，摘要随返回的 `feed.updated` 时间戳变化。

## 复核

`python verify.py` 可以离线检查目标查询、正反控制、重复结果和回执摘要。`scan.py <普通目录缓存> <新回执路径>` 可重新查询公共目录，依赖 Python 3.10+、requests、Shapely 2、pyproj，以及同级 `sarfish_holdout_honduras_reference/probe.py` 使用的普通公开母景及 Natural Earth 海面缓存。重查时保留既有回执，源目录新增条目可能改变检索结果。