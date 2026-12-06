# 西非 2020 年 9 月历史民用船舶记录与 Sentinel-1 过境核对

西非 9 月 10 日评估的 156 个未匹配候选继续记为未匹配。这次查到一条非 AIS 船舶事件记录，历史位置落在目标景的名义足迹内，但事件早于过境 **48 小时 4.918 秒**。两份港航材料提供到港和离港日期，可用于界定值得调取的港口日志范围。现有材料无法给出过境时的位置，符合目标时空要求的新增船舶参考数为 **0**。

| 核查 | 实测 |
| --- | --- |
| IMO 2020 年 9 月公报 | 三页共一条标为 West Africa 的记录，民用冷藏货船历史观测时刻为 9 月 8 日 05:30 UTC |
| 同一事件位置复核 | IMO 与海事历史基金会采用两种坐标记法，相距约 1.70 km，均位于 9 月 10 日 SLC 名义多边形内。两者涉及同一事件，原始坐标的来源独立性未确认 |
| 同次观测匹配 | 对 IMO 公报历史点查 NASA CMR 的 6 个 Sentinel-1A/B 集合，观测时刻前后各 5 分钟以及 9 月 8 日整个 UTC 日均返回 0 项 |
| 正对照 | 同一个历史点在 9 月 10 日目标时刻附近返回 3 项，分别是同一 datatake `03FC65` 的 RAW、SLC、GRDH，计为一次采集。目标 SLC 名义时间为 05:30:04.918–05:30:34.736 UTC |
| 港区线索 | 9 月 11 日刊发的港航媒体报道给出 9 月 9 日到港，报道到港时分未标时区。海事历史记录给出 9 月 18 日自拉各斯离港。未取得目标时刻的港务记录、泊位或连续位置 |

目录检索覆盖两颗卫星的 RAW、SLC 和双极化高分辨率 GRD 集合。目录命中表明产品存在及名义几何相交。它不能判定船舶位置、RFInject 有效覆盖或 RD 候选是否命中。复核没有下载雷达数据，也没有把船名、坐标或档案原文写入结果。

来源与复跑资料见 [IMO 2020 年 9 月公报](https://wwwcdn.imo.org/localresources/en/OurWork/Security/Documents/Piracy%20monthly%20report%20September%202020.pdf)、[Baird Maritime 同期报道](https://www.bairdmaritime.com/shipping/boxships/pirates-kidnap-two-from-reefer-ship-off-nigeria)、[海事历史基金会记录](https://www.marhisdata.nl/schip?id=9281)、[NASA CMR 目标 SLC 元数据](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G1939428191-ASF) 和 [本次核查回执](receipt.json)。

```powershell
python -B screen_maritime_archive.py receipt.json
```

复跑依赖 `beautifulsoup4`、`pymupdf`、`requests` 和 `shapely`。匿名读取公报、网页与目录元数据；响应内容只用于内存计算。
