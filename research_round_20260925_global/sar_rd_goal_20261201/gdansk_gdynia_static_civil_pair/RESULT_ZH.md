# 波兰两个长期泊位与 Sentinel‑1 原始回波

格但斯克的 Sołdek 和格丁尼亚的 Dar Pomorza 是两艘具有独立机构资料的长期系泊民用船。两处泊位分别落在三次公开 Sentinel‑1 母采集和同次 IW1 VV 突发足迹内。44A7 采集已实读两组匹配的原生回波。未取得雷达采集秒级对应的独立图像或在位记录，船体与已读 RD 格仍未对齐。新增的是 **2 艘独立身份和长期泊位已证的固定民船参照候选**，覆盖三个日期的 6 次名义同址观测。 [Sołdek 船体档案](https://nmm.pl/ship/soldek/) · [Dar Pomorza 船体和泊位](https://nmm.pl/dar-pomorza/) · [匿名回执](receipt.json)

## 雷达时钟与实际可读性

| 母景 | 日期 | Sołdek 名义突发 UTC | Dar Pomorza 名义突发 UTC |
| --- | --- | --- | --- |
| 115F | 2023-06-15 | 16:28:39.437–16:28:42.525 | 16:28:42.195–16:28:45.283 |
| 44A7 | 2024-10-26 | 05:08:53.285–05:08:56.385 | 05:08:50.527–05:08:53.627 |
| 2AE9 | 2024-12-18 | 16:28:37.538–16:28:40.625 | 16:28:40.296–16:28:43.383 |

同轨同次 VV 覆盖的六个泊位点距对应突发名义边界均超过 8.3 km，泊位引用为离散参考点。44A7 的当地民用时钟为 UTC+2，母产品为当地 `07:08:38.229–07:09:10.628`。三次母产品各有两条足迹和时钟一致的 ASF 目录记录。 [ASF 突发目录](https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2709161906-ASF) · [Sołdek 参考点](https://pomorskie.travel/obiekt/soldek-oddzial-nmm/) · [Dar Pomorza 参考点](https://www.outdooractive.com/en/poi/gdynia/dar-pomorza/807650431/)

44A7 的 14 组首包为 `05:08:50.527290 UTC`，较格丁尼亚目录晚 0.290 ms。17 组首包为 `05:08:53.285561 UTC`，较格但斯克目录晚 0.561 ms。两组均为同一公开 VV 母产品 IW1，数组声明均为 1,409 × 23,802。两组 `c/0/0` 实读分别为 195,107 与 194,864 B，解码的 89 × 1,488 个复数每组均有限，非零分别为 131,696 与 131,801。精确地面斜距窗及任意船体的回波贡献尚未核验。 [ESA Φ‑lab 公开回波](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr)

## 独立参照与现场档案

- 两艘船的所有者发布了两份独立的 2024 开放时刻表。10 月 26 日是星期六，两艘船均计划当地时间 10:00–16:00 开放，晚于雷达过境约 2 小时 51 分钟。两船于 12 月 2–31 日不开放，12 月采集当日的实际在位仍未知。年度报告列出两船 2024 年实际参观计数分别为 69,499 和 100,894，只用于证实全年有登船活动。馆方 2024 年 9 月简报另记有 9 月 10 日到访 Sołdek 船体的实际事件。馆方资料也明确记载 Sołdek 曾在 2020 年短期移船检修。 [Sołdek 开放表](https://nmm.pl/soldek-godziny-otwarcia-w-2024-roku/) · [Dar Pomorza 开放表](https://nmm.pl/dar-pomorza-godziny-otwarcia-w-2024-roku/) · [到访汇总](https://nmm.pl/2025/01/13/imponujace-wyniki-odwiedzin-w-2024-roku/) · [到访纪实，第 20 页](https://nmm.pl/wp-content/uploads/2024/10/NMMbiuletyn_09.24.pdf#page=20) · [临时拖航检修记录](https://www.youtube.com/watch?v=7E47tJNISAg)
- 格丁尼亚码头公开相机视野包括 Dar Pomorza。运营方 324,078 B 公开条款第 1 页明确说明直播不录制、不保留画面。另一独立缩略图聚合页实测 HTTP 200，本次可见 13 个 2026-11-21 至 2026-12-03 日期，三个目标日期均未取得实际画面。缩略图结果只约束这一可见页面。 [相机视野说明](https://gdynia-imgw.webcamera.pl/) · [相机服务条款](https://static.webcamera.pl/webcamera/regulamin_230123.pdf#page=1) · [缩略图档案](https://www.worldcam.pl/kamery/polska/gdynia/14005-skwer-kosciuszki-marina)
- 格但斯克市 2024 正射影像清单于 2,935 B 的匿名元数据中列出 WMS 服务。该市 WMS 及波兰 Geoportal 政府 WFS 的连接均未返回可用数据，本次仍未知航摄准确时刻及相关条带是否可判读。已区分无法读取与没有图幅。 [城市影像目录](https://ckan.multimediagdansk.pl/hr/dataset/ortofotomapa-2024) · [国家影像目录](https://www.geoportal.gov.pl/pl/dane/ortofotomapa-orto/)

本轮新增秒级独立船标注及动态船标注均为 0 条，充分调查的同期水域面积仍未知。仅适合固定泊位配对的预筛，尚未评分。两个 Zarr 数据块及独立网页原件只在内存中使用。用 `requests`、`pyproj`、`shapely`、`numpy`、`zstandard`、`lxml`、`PyMuPDF` 和 IANA 时区数据运行 `python -B probe.py` 可复查。 [核对规则](PROTOCOL_ZH.md) · [复查脚本](probe.py)
