# 希腊渡轮、EOPF 原始样例与公开运营船位准入

在 145 个公开 RFInject 母采集中，邻近 13 个希腊民用港口的候选只有 **DD75**（2022-10-25 16:15:27–16:15:59 UTC）。六个港口参考点在该母景名义足迹内，另一个 Lavrio 距足迹约 7.48 km。对这七港逐一实读一个独立渡轮进港记录，全部 **25,260** 行都具 POSIX 秒值，实际样本日期为 **2025-01-28 至 2025-02-02**，与该雷达采集无同期匹配。已读文件包含帧号、时间及船载毫米波点云字段，未包含 WGS84 船位字段。出现在 ZIP 中央目录的 2025 年 5 月修改日期与实际发报日不同；其余 653 个会话未逐一查询实际时钟，不能以修改日或进港名推断整个档案的采集范围。 [公开档案](https://zenodo.org/records/16936465) · [传感器同步及发布字段](https://www.mdpi.com/2079-9292/14/20/4065) · [DD75 精确母景](https://cmr.earthdata.nasa.gov/search/concepts/G2525061474-ASF.html)

| 范围 | 已核实结果 |
| --- | --- |
| R‑BAD 定向 ZIP64 复核 | 31,561,733,950 B 的发布档，实读完整目录和 7 个 CSV 共 2,636,662 B。1,252 个成员含 660 个 CSV 和 521 个 MP4。每个 CSV 校验 CRC 和完整字节，未下载 MP4。 |
| EOPF 公共浏览器实际后端 | 成功读取未分页的全部 16 个集合。Sentinel-1 的 5 个集合为 GRD、SLC、各自的 Zarr3 staging 及 OCN，无 Level‑0 集合。范围限于这一个公开 STAC 库存。 |
| GTFS‑RT 独立渡轮资料档 | 成功读取归档全库存 76 个源。满足显式渡轮名称且类型为 vehicle_positions 的仅有 NYC Ferry。其库存 2026-03-01 至 2026-12-05，与这版 RFInject 所有母采集均无日期交集。因此没有读取逐船定位。 |

[范围请求与扣除口径](PROTOCOL_ZH.md) · [匿名聚合回执](admission.json) · [EOPF 公共集合](https://stac.core.eopf.eodc.eu/collections) · [GTFS 库存](https://storage.googleapis.com/parquet.gtfsrt.io/inventory.json)

另核对最新 65 个未压缩 Sentinel-1C/D 一级前原始产品的研究。作者 §2.5 说明采集速率限制排除了 IW；其数据按发布方要求使用已登记的 CDSE S3。可用于条带等模式下的量化控制，本轮未作为 Sentinel‑1 IW 独立原生船检入场。 [原文 §2.5、附录 A 和数据可得性](https://www.mdpi.com/2072-4292/18/21/3682)

运行 `python -B probe.py CATALOGUE_CACHE NEW_OUTPUT.json`，使用已复核的普通公开产品目录缓存，以实际发布源重取。报告只保存发布范围、聚合和校验摘要。本轮新增同期可独立评分的船位、海面面积和正式得分均为零，未改动工程状态。 [复算实现](probe.py)
