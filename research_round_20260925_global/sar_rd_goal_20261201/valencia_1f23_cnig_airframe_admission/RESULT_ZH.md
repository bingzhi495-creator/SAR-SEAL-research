# 瓦伦西亚 1F23 同期航空照片的官方目录核查

针对 2025 年 5 月 5 日 Sentinel‑1C 1F23 港区 IW3 实测时段 **18:01:50.352–18:01:56.228 UTC**，从西班牙国家地理信息中心（CNIG）Fototeca 实际查询了五个民用海岸点。该机构 2025 年度飞行的影像足迹图层在这五个位置均明确返回零条记录。2024 年在同一海岸的查询以及 2025 年不同城市的查询都实际取得了含拍摄日期的航空照片足迹。未取得同期独立航空影像，新增正式评分海面 **0 km²**。[CNIG 官方航空摄影服务](https://pnoa.ign.es/pnoa-imagen/visualizadores-y-servicios-web) · [政府目录与许可](https://datos.gob.es/es/catalogo/e00125901-fotogramas-del-plan-nacional-de-fotografia-aerea-pnoa) · [此前港区雷达时钟](../valencia_may_static_reference/RESULT_ZH.md)

| 公开海岸查询点 | 2025 原片足迹 | 2024 原片足迹及拍摄日 |
| --- | ---: | --- |
| 瓦伦西亚港 | 0 | 10，5 月 29 日 |
| Malvarrosa | 0 | 8，5 月 29 日 |
| Sagunto | 0 | 4，6 月 17 日 |
| Cullera | 0 | 7，6 月 21 日 |
| Gandia | 0 | 6，6 月 5 日、14 日 |

五点均经原始母景公开 CMR 多边形验证。2024 年同地合并去重后为 32 条相异航空照片足迹。2025 年对照的 Cádiz 港 23 条，拍摄日为 6 月 29 日或 7 月 19 日；Sevilla 河岸 20 条，拍摄日为 6 月 13 日或 27 日。实时 WMS `GetCapabilities` 显示 2024、2025 两个图层均可查询。12 次点查询和 1 次图层检查均返回 HTTP `200`，合计读取 **254,642 B**。只统计逐照片地面足迹记录，响应中额外的航次总体覆盖图层不计入照片数量。各点均低于每次查询的 30 条上限。[Fototeca WMS](https://wms-fototeca.idee.es/fototeca?SERVICE=WMS&REQUEST=GetCapabilities) · [机器可读回执](receipt.json)

五个位置用于公开航空档案的局部准入筛查。点坐标落入母景名义轮廓，只表明可做地理筛选；尚未核验五处雷达有效距离–多普勒格和照片可见水域的交集。本轮读取光学像元和原始回波均为 0，结果限定于查询时可见的公开 PNOA 足迹，未知是否还有其他机构照片或未公开的同日飞行。[执行代码](probe.py)

```text
python -B probe.py --cache <ordinary-public-catalogue-cache> --out receipt.json
```
