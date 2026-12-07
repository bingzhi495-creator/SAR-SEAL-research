# 基尔港 A9F3 同时段民用船舶身份核验

2026 年 7 月 14 日 17:00:22 UTC，照片中岸边候选仍无已确认船名。丹麦海事局来源的历史 AIS 在该秒两侧实测排除了四艘常规大型渡轮。另外 15 个本地渡轮或其他民用标识查询中，14 个成功应答，1 个返回 404。距目标秒 ±60 秒内没有内港位置报告。新增同场已核验的船舶正例 **0**，可独立完整评分的水域 **0 km²**。 [相机与突发时标核验](../kiel_july14_unstitched_daylight_time/RESULT_ZH.md) · [历史 AIS 接口定义](https://openwaters.io/api/ais/#vessel-track)

## 四艘常规大型渡轮

Open Waters 匿名返回了四艘船截至过境秒两边的真实 AIS 位置。每条历史轨迹的来源字段均为丹麦海事局。距离为该条位置到宽松内港矩形上经纬度截取点的球面距离，四舍五入到 0.1 km。这个矩形只用于排除相距数十至数百公里的身份。 [基尔港航线汇总](https://www.portofkiel.com/cruise-ferry-en/ships-in-kiel.html) · [丹麦海事局 AIS](https://www.dma.dk/safety-at-sea/navigational-information/ais-data)

| 船名 | 前一报告偏时 / 离内港 | 后一报告偏时 / 离内港 | 15:00–17:30 UTC 内港点数 |
| --- | --- | --- | ---: |
| Stena Germanica | −27 s / 368.3 km | +33 s / 367.8 km | 0 |
| Stena Scandinavica | −23 s / 23.3 km | +37 s / 23.7 km | 7 |
| Color Fantasy | −36 s / 439.6 km | +31 s / 439.0 km | 0 |
| Color Magic | −28 s / 131.7 km | +32 s / 132.0 km | 0 |

哥德堡港记录独立印证了 Stena Germanica 的去向。该船于当日 15:43 UTC 从哥德堡 Majnabbehamnen 49 号泊位实际出发前往基尔，距目标时刻 77 分 22 秒。Stena Scandinavica 次日 07:14 UTC 从基尔实际抵达哥德堡。两个记录均为 isActual=true。基尔港公布的常规班表只提供计划，基尔内港的同刻排除使用上表观测。日期内的定向记录没有发布整个水域的船只清单。 [哥德堡港官方船期与实际到离](https://www.portofgothenburg.com/maritime/arrivals-departures/) · [基尔港公布班表](https://www.portofkiel.com/cruise-ferry-en/ships-in-kiel.html)

## 本地船与展船

- 历史接口查询了 10 个本地渡轮标识，含新旧 Schilksee 和新船的不同旗国标识。Wik 最后一次已读内港位置早 336 秒，Laboe 早 318 秒，新 Schilksee 的荷兰标识早 1,873 秒。这三条轨迹均无目标秒之后的位置。还有 5 个民船候选标识已查，无同期近时内港点。空轨迹及 404 保留为资料缺口。接口将匿名历史请求降至每分钟至多一点，停泊状态可压缩为每处约 30 分钟一点，且数据源覆盖不保证完整。 [基尔市属渡轮船队](https://www.sfk-kiel.de/flotte) · [渡轮标识资料](https://ferriesworldwide.de/listing/schlepp-und-faehrgesellschaft-sfk-faehren-auf-der-kieler-foerde/) · [接口分辨率](https://openwaters.io/api/ais/#vessel-track)
- 基尔市在西岸 Seegarten 博物馆码头公开列有历史消防船 Kiel、Bussard 和 Hindenburg。历史图册也提供红色消防船外观，便于相机几何复核。馆方资料表明常设位置，过境时段的光学候选仍需视线定位及独立时间证据。 [基尔市展船名录](https://kiel.de/de/kultur_freizeit/museum/museumsbruecke_seegarten.php) · [消防船详情](https://kiel.de/de/kultur_freizeit/museum/_museumsbruecke_seegarten_feuerloeschboot_kiel.php) · [城市图册](https://www.kiel.de/de/kultur_freizeit/_dokumente_kulturkompass/kulturkompass_kiel.pdf#page=33)

运行 `python -B probe.py receipt.json` 可重新通过公开接口读入 19 条定向轨迹应答及 2 项到离港应答。收到 18 项历史轨迹 HTTP 200 和 1 项 404，成功的轨迹及两份港口结果约 120 kB。应答校验值、距离、相对时刻和公开船期事实保存在聚合回执。原始船位、开阔水域空缺标签和相机图像均未保存。

定稿脚本独立重读所得聚合回执逐字节一致，SHA-256 为 105836c4e3fceab5682325fd9af5fb2c8e8f1ad4879c84df435b3bec3323f9a0。
