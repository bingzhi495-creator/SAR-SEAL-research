# Kristiansand 民用港口相机与同链 RD 前瞻核验

截至 2026-12-07，已实际打通两端的公开读取。12 月 5 日的 Sentinel‑1C IW VV/VH 原始产品 3ED6、5DBD 和 A8BD，均在 Copernicus 目录覆盖本轮检查的两个港区地图点。各从挪威气象局 NBS 匿名读取 512 B，返回 HTTP 206 与 ZIP 文件头。三个产品感测区间分别为 UTC 05:47:23.493813–05:47:55.893349、17:01:00.433357–17:01:32.833214、17:01:25.433510–17:01:57.833000。这些是产品时段，港区本地 burst 和有效波束仍需另读。 [Copernicus 数据目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [挪威气象局 NBS 目录](https://nbstds.met.no/thredds/catalog.html)

港务局嵌入的 Fædrelandsvennen 相机来源附有一处实际 1280×720 H.264 视频片断读取。HTTP 200 返回 337,272 B MPEG‑TS。实读帧的下半部为连续水面，远岸可见固定建筑。2026-12-07 的画面标签是当地 15:58:40，按 CET 折合 14:58:40 UTC。片断路径的 Unix 秒数折合 14:58:44 UTC，HTTP 最后修改 14:58:50 UTC。前两者实测相差 4 秒，HTTP 时间较画面标签晚 10 秒。尚未验证烧录时钟相对传感器实际曝光的偏移。播放列表的 10 个片段累计约 60 秒，两次读取均无 PROGRAM-DATE-TIME 或 VOD 标识。本次只证实滚动直播，公开历史留存范围仍未确定。 [官方港务入口](https://www.portofkristiansand.no/maritimt-og-trafikk/kai-og-terminaler/webkamera) · [相机运营方](https://play.fvn.no/video/1009184/livekamera-over-kristiansand-havn)

两个 ESA 计划实读并解码 3,188,448 B 和 2,390,579 B。两处港区地图点最近的 4 个计划共同覆盖窗如下。时间是区域 datatake，不能替代具体港区短时 burst。

| 日期 | 任务 | 计划区间 UTC | 当地 CET |
| --- | --- | --- | --- |
| 12 月 10 日 | S1C 0156C5 | 05:51:24–06:06:17 | 06:51:24–07:06:17 |
| 12 月 10 日 | S1C 015700 | 16:59:13–17:13:12 | 17:59:13–18:13:12 |
| 12 月 11 日 | S1D 00B47F | 05:43:22–05:55:03 | 06:43:22–06:55:03 |
| 12 月 11 日 | S1D 00B4BF | 16:53:04–17:05:18 | 17:53:04–18:05:18 |

当地民用曙暮光 12 月 10 日为 08:11–16:29、11 日为 08:12–16:29，这 4 个窗均在其外。已解码的地面例子为傍晚 15:58，不能证明计划过境时水面上小船可辨。12 月 10 日两项的 Copernicus 精确搜索各返回空列表，与过境尚未发生一致。 [ESA 公开计划](https://sentinels.copernicus.eu/copernicus/sentinel-1/acquisition-plans) · [Kristiansand 日照表](https://www.timeanddate.com/sun/norway/kristiansand?month=12)

现为合法匿名可实读的备选民用观测点。尚未确认画面所见水面在地图上的界线、同步曝光、夜间小船识别率及查全范围。未产生同期逐船样本，正式可评分水面为 0 km²。留存读取收据及无媒体复算代码。
