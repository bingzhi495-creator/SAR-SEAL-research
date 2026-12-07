# Øksfjord 双极化 IW 与公共渡轮实际时钟

2026-12-07 以公共 CDSE、ASF CMR 和 Entur 匿名接口复查挪威民用渡轮三处固定码头。发现三次真实、已编目的采集，且每次的官方聚焦 burst 足迹至少覆盖三个固定码头各一次。已有可解析运营实时报文，但本次查询在雷达时窗内没有获得可用同船参照。已下载的科学原始回波为 0 B，新增独立可评分水域为 0 km²。

## 雷达与实际运营

CDSE 以 2026-12-03 至 2026-12-07 UTC 为时间窗口、以 22.10–22.41°E、70.20–70.52°N 为边界，命中四个在线 SAFE。12 月 3 日晚间的两个 SAFE 属同次 datatake，共享下表第 2 行的 Øksfjord burst 范围。ASF CMR 用完整母景名各返回一项 RAW；聚焦足迹 VV/VH 去重后为八种局部时间区间。表中只列 Øksfjord 固定码头代表点，时刻为 UTC。

| 母景后缀 | 采集轨道与分区 | 覆盖 Øksfjord 的聚焦 burst | 最近已获码头实际记录 |
| --- | --- | --- | --- |
| 13A0 | S1D 005736，IW2 | 12-03 05:11:42.551379–05:11:45.673769 | 线路 500 到达，晚 4,878.326231 s |
| B39F、72ED | S1C 010612，IW1 | 12-03 15:42:36.305325–15:42:39.394826 | 线路 510 离港，晚 450.605174 s |
| C812 | S1C 010620，IW3 | 12-04 05:03:18.895277–05:03:22.019723 | 线路 500 到达，晚 5,472.980277 s |

Entur 12 月 3 日、4 日分别返回 80,193 和 85,323 个 FIN 更新，三条渡轮线路分别索引到 8、14、2 个旅程每天。用计划离站时间距母景粗窗开始不超过 90 分钟预筛，共读 9 个旅程的 2,603 条更新和 867,177 B 响应。只接受有正式码头键、非取消且原系统有效的实际到离字段，同旅程、同码头、同事件时间去重后有 22 条。实际对时使用聚焦 burst 的起止点。Øksfjord 和 Tverrfjord 所有带实际事件的钟差比较均在窗外，最近边界差为表中的 450.605174 秒。每个 RAW 局部比较所得同窗事件和唯一同旅程同码头的实际到、离夹逼数均为零。Hasvik 未获得可匹配的实际码头记录。没有逐船水上视认范围，开放记录可覆盖的船型限于相应运营线路。

## 可访问性与复算

CDSE SAFE 节点公开可枚举。四个 SAFE 各请求 VV、VH 原始 DAT 的头 256 B，八次均返回 HTTP 401 和 96 B JSON，缺少科学负载。S1D 13A0 同时检查了 ASF 和 EODC。ASF 首次 307 跳转到官方文件服务器，后者 302 指向 Earthdata；EODC 官方目录为 HTTP 200，其实际 VV 对象为 HTTP 401。没有跟随登录跳转。聚焦 burst 足迹指向可以事先对时的水域，真实原始脉冲支撑仍需在经正常授权读取后实测。

普通复算命令为 `python -B probe.py receipt.review.json`，需要 `requests`、`shapely`。`receipt.json` 保存公开目录和民用运营聚合。线上归档内容、接口和近期产品可访问方式可随时间变化。同一秒的预计事件、运营记录缺失、正例近邻均无法生成全水域分母。

数据入口见 [CDSE OData](https://documentation.dataspace.copernicus.eu/APIs/OData.html)、[NASA ASF Sentinel‑1 Burst 说明](https://asf.alaska.edu/datasets/daac/sentinel-1/bursts/)、[Entur 历史实时档案](https://realtime-archive.entur.org/)、[渡轮运营方 Snelandia](https://snelandia.no/reise/rutetabeller/) 及 [EODC 目录](https://catalogue.services.eodc.eu/collections/S1_RAW)。

## 接下来的官方规划

2026-12-07 UTC 读取两份 ESA KML 并复查 CDSE。12 月 7 日上午 S1C 015545 的 KML 覆盖 Hasvik，CDSE 同轨同 datatake 已出 34 个切片，三个固定码头点均不在这些切片内。以下六次规划均覆盖三个固定码头，查询时尚无对应日期、轨道和 datatake 的 CDSE RAW。表中给出完整规划段时刻，具体码头过境时刻需等待实测母景与 burst。

| 官方 datatake | 规划段 UTC |
| --- | --- |
| S1D 00B2B3 | 12-07 15:46:21–16:00:14 |
| S1D 00B2FE | 12-08 05:18:42–05:30:45 |
| S1C 0155FB | 12-08 15:49:53–15:51:55 |
| S1C 01563F | 12-09 05:10:20–05:12:16 |
| S1D 00B3BC | 12-09 15:31:25–15:43:50 |
| S1D 00B400 | 12-10 05:02:16–05:14:41 |

`python -B plan.py plan_receipt.review.json` 复算规划、三点覆盖和同日期实际产品。重跑时已发产品计数可能改变。[ESA 采集计划](https://sentinels.copernicus.eu/copernicus/sentinel-1/acquisition-plans)
