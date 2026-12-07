# 德国 BfG Elbe 河口同次 Sentinel‑1 与航空光学时间核验

德国联邦水文研究所 BfG 的 Sat-Land-Fluss 数据同时提供 Sentinel‑1 附近的测线、航拍或差分 GNSS 岸线实测。本次匿名按字节读取并解码三个 ZIP64 目录、Otterndorf 的原始飞行线 CSV、三站作者时钟示意原图及 Neufeld 正射头。**7 月 12 日 Otterndorf 的航拍与雷达实际错开约 8 分 18 秒，7 月 20 日 Neufeld 的总飞行段跨过雷达，但公开档无逐帧曝光与有效水域范围。** 两者新增可评分水域仍为 **0 km²**。[德国政府数据发布说明](https://data.gov.de/suche/daten/digital-orthophotos-and-water-land-boundaries-at-the-elbe-estuary-germany-july-2022-sat-land-fl4a24c) · [BfG 数据固定 DOI](https://doi.org/10.5281/zenodo.13953070)

| 现场 | 官方 Sentinel‑1A 局部聚焦 burst，UTC | BfG 独立记录 |
| --- | --- | --- |
| Otterndorf，2022-07-12 | IW3 140369，05:33:43.132972–05:33:46.267695，母景 5D4F | 原 CSV 标明当地夏令时 MESZ，经 UTC+2 转换。雷达落在 UAV1 最后一线结束 04:41:49 与 UAV2 第一线开始 05:42:04 的空档。没有任何公开航空测线相交，最近一线从 burst 结束后 497.732305 秒开始。作者图中的同期工作为 PDGNSS 岸线测量。 |
| Neufeld，2022-07-20 | IW3 030388，17:17:46.211434–17:17:49.329713，母景 6040 | 实读作者图上读得 UAV 总段约 15:50–17:44 UTC，持续约 2 小时，跨过雷达时刻。其公开 ZIP 内只有一份厘米级拼合正射和水位/作业时间图，没有逐照片时间或逐测线记录。 |

同版第三个地块 NeufelderkoogPriel 的 ZIP 也只有拼合正射与作业时间图，未提供逐帧记录。07-20 Neufeld ZIP 的 131,072 B 首段实际解包得到 BigTIFF 头，其首个影像文件目录位于解压后 9,608,190,782 字节处。此有限读取未得到可量测的像元地理边界。无需把近两个小时的拼幕当作单个时刻，也无需将此次潮滩、岸面调查等同于逐船影像普查。

NASA ASF 的两条聚焦条目提供各自固定岸点的范围和时刻。MET NBS 的两个日期目录均实返 HTTP 200 并列出 5D4F、6040，精确 ZIP 对象的 64 B 请求重试后仍超时。本轮最终复算读取的 BfG 文件段共 497,157 B。没有读取或解码卫星科学回波，也没有足够资料划出在过境秒内可穷尽广播与不广播船舶的可视水域。[Otterndorf NASA CMR](https://cmr.earthdata.nasa.gov/search/concepts/G2972238853-ASF.html) · [Neufeld NASA CMR](https://cmr.earthdata.nasa.gov/search/concepts/G2971834568-ASF.html)

复算 `python -B probe.py receipt.review.json`，依赖 `requests`、`Pillow`、`shapely`。回执仅保留时钟、文件结构、响应摘要和固定公共岸点。
