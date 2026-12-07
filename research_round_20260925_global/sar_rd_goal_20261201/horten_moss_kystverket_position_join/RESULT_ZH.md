# Horten–Moss 五个同期渡轮航次的独立 AIS 位置复查

Kystverket 开放 AIS 历史端点实读了两个已由 Entur 实际到离确认的 Horten–Moss 航段窗口。**5 个渡轮旅程均有唯一匹配的公开 AIS 轨迹，五个插值位置均在同次 VV、VH 聚焦 burst 的共同足迹内。** 单次轨迹的两个包围顶点相隔 6–11 s，两个顶点间距 49.428–73.038 m。完整的约 3 s burst 内无直接 AIS 顶点。结果为独立位置参照，仍无可用于完整船舶检测评分的水域。

## 两个过境窗

| 原始母景及官方聚焦 burst | 雷达时窗 UTC | 唯一航次 | 最近原始轨迹顶点相对 burst 窗首／窗尾 |
| --- | --- | --- | --- |
| S1C A8BD，IW3 092712 | 2026-12-05 17:01:45.372392–17:01:48.488615 | 2 | 窗首前 1.372–6.372 s；窗尾后 0.511–1.511 s |
| S1D 0C85、379E，IW1 311802 | 2026-12-06 16:53:46.466957–16:53:49.552347 | 3 | 窗首前 1.467–6.467 s；窗尾后 1.448–4.448 s |

实际查询使用 Kystverket API 开放的 `/ws/api/ais/positions/within-bbox-time`，限定民用渡轮区间的小矩形与 37 min、49 min 两个时间窗，并用 `minSpeed=-1` 放宽到包含静止轨迹顶点，保留端点慢速匹配。两次返回 1,786、3,070 条 AIS 轨迹顶点，响应共 425,014 B，匿名轨迹键分别为 15、19 个。到离匹配在同一匿名 AIS 轨迹内完成，两端各需要在实际 Entur 时刻 ±90 s 和对应公开码头 350 m 内存在顶点。收紧距离到 120 m 时仍为 5/5，再把时间阈值收紧至 ±60 s 或 ±30 s 时分别为 4/5、2/5。各码头端点最近几何距离 80.383–84.292 m，相关时间差 1–87 s。采用轨迹顶点可读结果作为证据，Kystverket 明确文档说明这些是由 AIS 航迹得到的顶点。[Kystverket 官方 OpenAPI](https://kystdatahuset.kystverket.no/ws/swagger/index.html)

对每条匹配轨迹，使用完整 burst 前后最近的两个顶点进行时间线性插值。四份 NASA CMR 双极化精确条目再独立读取，两个顶点和插值中点均通过 VV/VH 覆盖核验。按相邻顶点在中点 ±45 s 内做留一插值，并将每次包围间隔上限设为 20 s，共 33 个诊断样本，分旅程最大残差 1.071–8.192 m。该量只检查短时间段的局部插值敏感性，实际船心、岸站定位精度、天线偏置和雷达散射中心未校准。原始公开 AIS 对小船、未广播或不公开对象的观测不完整，不能用来给其余水域贴无船标签。[NASA ASF Sentinel‑1 Burst](https://asf.alaska.edu/datasets/daac/sentinel-1/bursts/) · [挪威海岸管理局 AIS 范围说明](https://www.kystverket.no/en/sea-transport-and-ports/ais/access-to-ais-data/)

## 接口界限与复算

Entur 当前 `/realtime/v1/rest/vm` 实读 HTTP 200 和 45,794 B XML，含 VehicleMonitoring；本次还实读公开历史归档前端 580,681 B，在该发布的归档入口只识别到 ET 旅程查询，未找到公开可回放 12 月 5–6 日 VM 的入口。位置证据来自独立 Kystverket 轨迹。原研究所测匿名 Sentinel‑1 RAW 对象依然需授权，本轮新读科学原始回波 0 B，新增独立可评分水域 0 km²。[Entur 实时 API 说明](https://developer.entur.org/pages-real-time-api/) · [Entur 历史实时档案](https://realtime-archive.entur.org/)

从本目录运行 `python -B probe.py ../horten_moss_entur_burst_backtest/receipt.json receipt.review.json`，需 `requests` 和 `shapely`。发布产物仅有代码、官方产品标识、聚合时间和几何量。AIS 轨迹标识及坐标仅在本次计算内存中使用。
