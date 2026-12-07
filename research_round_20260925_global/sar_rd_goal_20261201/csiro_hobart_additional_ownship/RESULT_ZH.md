# 霍巴特新航次与原生 IW 的独立船载时钟核查

CSIRO 的霍巴特航次 E01 提供一个新过境正样本候选。2025-02-19 Sentinel‑1A 母景 BB9E 与同一艘科考船的船载 GPS 在名义时空内相交，并与官方聚焦 IW1 VH burst 314936 建立了 5 秒前后夹逼。公开档案尚未给出可匿名读取的 BB9E 原始回波，当前新增可评分原生 RD 场景和水域面积均为零。

## 独立航次与时钟

将两个早于珊瑚海主实验且尚未使用的公开科考航次，按限定的澳大利亚东南部查询矩形反查名义 IW Level‑0 母景。只读取各母景前后一分钟的 GPS 列，保留公开表 `GPS_QC=0` 的报告。

| 航次及本轮地理范围 | 名义 IW 母景 | GPS 短窗 | 有效去重 GPS | 足迹与采集时段内同时匹配的母景 |
|---|---:|---:|---:|---|
| IN2025_E01，霍巴特及周边外海 | 3 | 2 | 65 | BB9E，5 条 |
| IN2025_V04，霍巴特近岸段 | 15 | 9 | 267 | 0 |

V04 的零结果只适用于本轮霍巴特查询矩形。BB9E 名义采集区间为 19:18:30.320229–19:18:59.601616 UTC。官方 IW1 VH burst 314936 的目录区间为 **19:18:42.267430–19:18:43.140981 UTC**，`AzimuthTime` 为 **19:18:41.159155 UTC**。名义 burst 多边形内的 **19:18:40／19:18:45 UTC** 两条独立 GPS 报位夹住该时段。该持船记录来自本船，不提供其他船只或背景的同时标注。[CSIRO E01 航次](https://www.cmar.csiro.au/data/trawler/survey_details.cfm?survey=IN2025_E01) · [CSIRO V04 航次](https://www.cmar.csiro.au/data/trawler/survey_details.cfm?survey=IN2025_V04) · [官方 IW1 burst](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts(58de64b2-e5ba-412c-9d82-7bac7653018d))

## BB9E 同批聚焦图实际响应

匿名读到 GRD VH 科学瓦片，定位数据与压缩图块合计 **2,975,532 字节**，97×97 像元窗的 **9,409** 像元均有效。沿用此前的两环 16 个固定同面积圆盘，每盘 29 像元，比较同幅未经定标的局部 3×3 DN² 平均功率峰值。按 burst 目录区间中点插值，中心峰比背景圆盘峰值的中位数高 **10.006 dB**，有 **1/16** 个背景圆盘比中心亮，最亮背景圆盘高出 **9.957 dB**。改用 `AzimuthTime` 插值后中心位置移动 0.423 像元，差值为 **+9.840 dB**，最亮背景仍高出 **9.957 dB**。局部对照的无船状态和亮点归属均尚未独立核验。[公开 Sentinel‑1 GRD](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd)

## 匿名回波读取及 11 月备选切片

BB9E 的 ASF CMR 返回精确目录记录。对新候选 BB9E 发起 32 字节匿名试读，CDSE 返回 HTTP 401，ASF 返回 307、302 后跳转至 Earthdata 登录，取得 0 字节原始回波。未重新访问 8603 或 1430 的原始档案。[CDSE Sentinel‑1 数据说明](https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html) · [NASA ASF RAW 数据目录](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html)

补查 2025-11-10 同一船载 GPS 时刻、同一批次的两份公开 GRD。19:12:12–19:12:41 的候选切片既不覆盖插值船位，也早于对应 IW3 burst 目录时段。19:12:41–19:13:06 的切片满足二者，是已完成等面积复核的公开 GRD。第二切片没有合格的独立支撑，因此本轮只读了目录。[公开 Sentinel‑1 GRD](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd)

## 复算

运行 `python study.py`。脚本使用相邻公开入口和聚焦图读取模块，局部 GPS 与图块在内存处理。收据只保留公开产品标识、时间和聚合计数。
