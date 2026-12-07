# Saltstraumen 岸基公开直播、历史录像与 Sentinel‑1 同刻核验

**原始档案的匿名入口已通过 3 个真实读头测试。新增独立可评分水域 0 km²。** 现场视频有正在播出的新源，也有可公开读取节目清单的旧实况。历史实况对应日期的窄水道官方原始数据目录为空。对于近期原始数据，播放器元数据没有给出可回放的目标秒、该帧真实 UTC 或取景覆盖。未读取影像像素或雷达科学回波。

## 近期原始产品与新直播

[Copernicus CDSE](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) 在 2026 年 11 月 29 日至 12 月 7 日（UTC）对峡口附近返回 10 个 IW RAW 产品。[MET Norway NBS](https://nbstds.met.no/thredds/catalog/nbsArchive/S1C/2026/12/07/IW/catalog.xml) 的 BD4D、C959、1E62 都实际支持匿名 HTTP 206，分别读取 512 B，确认为 ZIP 签名。未读取档案内回波包。[NASA ASF CMR](https://cmr.earthdata.nasa.gov/search/granules.umm_json) 提供代表点的精确聚焦 burst 时间，此处仅用于核对时钟。

| 母景 | 当地实际 VV/VH burst UTC |
| --- | --- |
| BD4D | 2026-12-04 16:22:52.632331–16:22:55.721832，IW1 |
| F571 | 2026-12-05 05:45:12.628543–05:45:15.728322，IW1；未试 RAW 读头 |
| C959 | 2026-12-06 05:37:13.710303–05:37:16.832693、05:37:16.468580–05:37:19.590970，IW2 |
| 1E62 | 2026-12-07 05:28:49.922655–05:28:53.057378、05:28:52.680932–05:28:55.815655，IW3 |

[Kystvær 官方相机页](https://xn--vindn-qra.no/webkamera/nordland/bod%C3%B8/saltstraumen-saltstraumen-bb6953) 列的 [新直播](https://www.youtube.com/watch?v=LkcFtSk7g_k) 实测播放器 HTTP 200，标称自 2026-11-05 07:30:57 UTC 起播，状态为直播和 DVR 已启用。[旧直播](https://www.youtube.com/watch?v=5SDUaXu1ZzE) 结束于 2026-09-14 13:25:30 UTC，播放器为 UNPLAYABLE。新源的起播时间只界定整个直播，尚无现场帧的绝对 UTC。官方说明镜头在北向、南向、横跨水道三方向切换。[平台的 DVR 说明](https://support.google.com/youtube/answer/9296823) 表明长直播的回看能力可能受限。没有证实回看目标秒的能力，也没有标定单帧可见范围。夜间照明条件只可通过实际图像判定。

## 已发布规划及历史对照

欧洲空间局 [Sentinel‑1 规划页](https://sentinels.copernicus.eu/copernicus/sentinel-1/acquisition-plans) 的 12 月 4 日版 S1C、S1D KML 分别实读 3,188,448 和 2,390,579 B。下两次目录几何过峡口参考点的规划为 S1D 00B338（12 月 8 日 16:28:44–16:41:03 UTC）和 S1C 015680（12 月 9 日 16:30:07–16:32:36 UTC）。这些时间是全数据段的计划首尾。在计划窗两端，太阳几何高度分别为 −18.45° 至 −19.61°、−18.64° 至 −18.87°。计算使用等时差、太阳赤纬近似，不含地形、折射和岸灯。工程评分仍需实际原始包、可校准绝对曝光、目标识别及明确全水域覆盖。

2016 年 5 月 7 日的 [Kartverket 海事公告](https://kartverket.no/efs-documents/editions/2016/Efs07-2016.pdf#page=28) 和 [NRK 年报](https://fido.nrk.no/a0bbd43d172669bb44c0834d9dd2798e484f5cb0cc3990a76fda87429c508321/NRKs%20%C3%A5rsrapport%202016.pdf#page=59)共同支持历史实况为 12 小时，公告时间换算为 10:00–22:00 UTC。实读 [NRK 首节清单](https://psapi.nrk.no/playback/manifest/program/DVST40000115) 与其余五节，均标记可播放。首节官方 HLS 清单 200，列出 1280×720 / 25 fps 变体。该日对应水域的 CDSE IW RAW 目录 HTTP 200 且零条目。节目切换视角及未核验曝光的范围也不具备连续水面评分资格。

复算命令为 `python probe.py receipt.json`，依赖 requests 与 Shapely。标称在线状态和当日档案条目可能随时改变。仅保留公共节目、产品元数据与聚合，无视频或原始数据文件。
