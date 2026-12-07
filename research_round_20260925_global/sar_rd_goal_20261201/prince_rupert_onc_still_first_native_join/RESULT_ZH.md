# Prince Rupert 绝对时钟岸基静帧与十次 Sentinel‑1 过境

从可匿名读取的 ONC 历史静帧日期反查另一批 Sentinel‑1 采集。在 Prince Rupert 固定公共航道点，CDSE 两段共返回 20 个 Level‑0 切片母产品，去重为 10 次采集。NASA ASF 为该点给出十个精确 VV/VH 共同时窗。20 次 ONC 定时小查询实读取 60 条绝对 UTC 照片登记，最接近的是 **2025-05-18 的 Ridley 观测，晚于雷达窗末 11.285562 s**。没有登记的静帧落入实际局部雷达时窗，新增独立可评分水域仍为 0 km²。

| 已核对采集 | 共同 burst 时窗 UTC | 最近 ONC Ridley 静帧 | 时间差 |
| --- | --- | --- | --- |
| S1C F5E6，2025-05-18 | 02:19:46.633159–02:19:49.714438 | 02:20:01 | 晚于窗末 11.285562 s |
| S1C 7B58，2025-05-06 | 02:19:45.997387–02:19:49.078666 | 02:20:01 | 晚于窗末 11.921334 s |
| S1A 1276／812A，2024-05-29 | 02:21:07.677081–02:21:10.764527 | 02:20:01 | 早于窗首 66.677081 s |

所有十日的 Ridley 窄窗均有四条文件时钟记录；五个 2024 年日期的 Digby 也有四条，五个 2025 年日期的 Digby 在这项查询均为空。用时间差检验的是公开登记 JPG 格式的时标，没有把视频回放帧推算为绝对 UTC。对第二近的 2025-05-06 照片另外实读精确单文件元数据，返回 HTTP 200、812 B，照片登记大小为 74,478 B；文档所列像元下载端点返回 HTTP 401 和 194 B 状态响应。两个最接近时窗均未检验相机像元、船数和地面视域。[ONC 港区公开仪表盘](https://data.oceannetworks.ca/PrinceRupertPort) · [ONC 文件时间文档](https://oceannetworkscanada.github.io/Oceans3.0-API/API_Guide.html#archive-file-download-methods)

对表中三天，MET NBS 同日公开目录均实返 HTTP 200，未列出四个时窗母片。NASA ASF 四个原始科学 ZIP 从公共产品链接经历 HTTP 307 和 HTTP 302，后者指向 Earthdata 授权。没有取得科学载荷。用于发现其他采集的 Umbra 社区目录在较宽港区返回两个同为 2024-05-29 18:18 UTC 的条目，仅一项列 CPHD。它对应先前核验的日对照。本轮 02:21 UTC Sentinel‑1A 采集与该商业采集独立。[NASA ASF 官方聚焦目录](https://cmr.earthdata.nasa.gov/search/concepts/C2709161906-ASF.html) · [官方 CDSE OData](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [Umbra 社区目录说明](https://umbra-py.space/replace-crawler/) · [先前早晚窗口边界](../prince_rupert_onc_surface_umbra_clock/RESULT_ZH.md)

`python -B probe.py receipt.review.json` 可重复公开目录、秒级文件入账及匿名有界访问核验，依赖 `requests` 与 `shapely`。输出只有固定航道点、归档时钟、公共产品名与 HTTP 汇总，未保存像素或逐船信息。
