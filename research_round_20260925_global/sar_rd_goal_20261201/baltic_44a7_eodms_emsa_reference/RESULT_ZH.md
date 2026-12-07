# 44A7 北欧民用海事参照的加拿大与欧盟官方档案核验

加拿大自然资源部官方 EODMS 目录在 44A7 名义范围内未返回同期 RCM 或 RADARSAT‑2 条目。欧盟海事安全局公开的 CleanSeaNet 2024 年事件表有 33 个事件中心落在该范围内，但表中没有日期、UTC 时刻或成像足迹，因此无法加入 44A7 真值。两路均未新增可独立判读的正式海面面积。全场评分保持待核验。[加拿大官方目录说明](https://github.com/eodms-sgdot/eodms-website/wiki/Search-Service) · [EMSA 年度开放事件数据](https://emsa.europa.eu/we-do/digitalisation/maritime-monitoring/items.html?cid=77&id=4645)

## 加拿大 EODMS

先实读 ASF 母产品公开元数据，确认名义范围为 14.9008°–19.2686°E、53.1966°–55.4476°N，UTC 2024-10-26 05:08:38.229 至 05:09:10.628。以该外框查询各集合。两种时间限定为 10 月 26 日 00:00:00–23:59:59 UTC，以及从母场景起止两端各加 180 秒的 05:05:38.229–05:12:10.628 UTC。母场景外框包含目标水面，同一目录查询的零条目仅适用于所测入口和边界。[ASF 母场景元数据](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3275891210-ASF&page_size=1)

| 官方集合 | 同日全球首屏 | 同日外框 | 外框且 ±180 秒 |
|---|---:|---:|---:|
| [RCMImageProducts](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/RCMImageProducts) | 2，有下页 | 0 | 0 |
| [Radarsat2RawProducts](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/Radarsat2RawProducts) | 2，有下页 | 0 | 0 |
| [rcm-ard](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/rcm-ard) | 0，跨日期控制至少有 2 | 0 | 0 |
| [Sentinel-1](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/Sentinel-1) | 2，有下页 | 0 | 0 |

各零结果均为 HTTP 200、无下页。RCM 和 RADARSAT‑2 的同日全球条目说明 EODMS 能匿名返回当天的项级记录，比 NASA CMR 中 RCM 同日全球为空的结果覆盖更多。EODMS 的 Sentinel‑1 项同时在已知具备 Sentinel‑1 数据的目标区域返回零，直接表明该入口不能代表任何任务的全球完整档案。未读取卫星像元或原始测量字节。

## EMSA CleanSeaNet

实际匿名读取 2,336,612 字节年度公开 ZIP，并解析其中电子表格。8,567 条年内记录全部有事件中心坐标，对应 2,557 个有事件的图像顺序号。在 44A7 名义外框内有 33 条年度事件、28 个有事件的图像顺序号。来源为 Sentinel‑1 的 23 条、RADARSAT‑2 的 5 条、PAZ1 的 5 条。有回馈记录的事件 17 条，不能按回馈有无判定船体存在。事件是以疑似污染检测为主的记录，登记的是事件中心和年度内顺序号。表中缺少实际获取 UTC、图像多边形和逐船清单，无法从 33 条事件辨认任何一条是否在目标过境，也无法从缺少事件推断海面为空。EMSA 说明国家海事机构通过专用界面获取已订购影像。[开放事件文件与说明](https://emsa.europa.eu/we-do/digitalisation/maritime-monitoring/items.html?cid=77&id=4645) · [CleanSeaNet 官方服务说明](https://emsa.europa.eu/csn-menu.html)

## 复核

运行 `python probe.py receipt.json --verify` 离线复核当前回执。使用新路径运行 `python probe.py 新回执.json` 重做匿名公开元数据与年度文件检查。依赖 requests、openpyxl。文件只保留公开来源、统计与响应摘要，无事件逐条坐标、第三方表格或影像。此前 44A7 的 604.5625 km² 波形覆盖和 603.963125 km² 聚焦影像可见范围各有既有回执，均未因本轮证据获得独立海面全查。当前新增正式评分面积 0 km²。
