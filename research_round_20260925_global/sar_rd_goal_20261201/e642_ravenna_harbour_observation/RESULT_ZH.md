# E642 拉韦纳港口的独立同期证据核查

Sentinel‑1A E642 的波段目录确认，2022 年 10 月 6 日 **05:19:52.954661–05:19:56.077051 UTC** 同一个 IW2 突发的 VV、VH 都覆盖拉韦纳 Porto Corsini 客运码头和前港入口两个固定参考点。发布方四个相机对象均可读取 JPEG 文件头，但本次没有获得过境时刻的历史曝光。港务日历有一条符合过境时刻的计划，乘客记录确认同日稍晚已登船。新增正式评分面积 **0 km²**。 [ASF 科学原始母景](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2501362017-ASF) · [ASF VV](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2968225308-ASF) · [ASF VH](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2968225460-ASF) · [固定点来源之一](https://www.giringiro.it/it/terminal-crociere-di-ravenna-porto-corsini)

| 资料 | 实际访问 | 可用范围 |
| --- | --- | --- |
| 拉韦纳辅助海岸警卫队相机 | 4 个发布页面返回 HTTP 200，共 18,688 B。四个发布页面链接的 JPEG 各读 8,192 B，均为 HTTP 206。三个 1280 × 720，一个 2688 × 1520。 | 3 个响应的 Last-Modified 为 2026-12-07，1 个为 2025-07-28。检查的 JPEG 前缀没有 EXIF 原拍摄时刻和时区。4 个页面未提供可按日期检索的公开曝光链接。 |
| 港务方 2022-03-31 版邮轮泊位日历 | HTTP 200，实读 66,515 B，4 页，第 3 页找到目标日期的关联行。 | Azamara Journey 预计当地 10 月 6 日 06:00 泊靠，预计次日 18:00 离泊。将港口时表按 Europe/Rome 解释，对应 04:00 UTC 和次日 16:00 UTC。 |
| 乘客独立旅行记 | 当天条目报告当地约 13:45 已在 Ravenna 登船，即约 11:45 UTC。 | 确认该船同日稍后实际在港。登船时间在雷达突发后约 6 小时 25 分钟，未证实开拍时刻船已泊靠。 |
| 港航调度资料 | 规程要求记录穿越防波堤、系泊的实际时刻。项目说明另载港口监控系统具有实时及回放能力。 | 本次未找到可以公开匿名读出目标时刻的实际事件或回放。 |

[相机年度运行记录](https://www.guardcostaus-ravenna.it/attivita/attivita-2020-2025/attivita-2022/) · [2021 临海镜头安装](https://www.guardcostaus-ravenna.it/2021/08/11/grazie-ad-anmi-la-gca-installa-unulteriore-webcam/) · [当前相机](https://www.guardcostaus-ravenna.it/MeteoPagine/webcam.html) · [前港临海相机](https://www.guardcostaus-ravenna.it/MeteoPagine/webcamlatomare.html) · [正式日历转载及原件](https://www.confartigianato.ra.it/news.php?idnews=4639) · [乘客当日记录](https://boards.cruisecritic.com/topic/2903466-review-of-azamara-journey-adriatic-wonders-cruise-october-6-2022/) · [港口调度规程](https://www.pilotiravenna.com/index_htm_files/REGOLAMENTO%20ACCOSTI%20Consolidato%20con%20Ordinanza%2076-2019.pdf#page=9) · [港口监控系统说明](https://www.ramspa.it/sites/default/files/allegati/minardi_intesa_local_ws_verona_180322.pdf#page=5)

辅助海岸警卫队 2022 年记录写明塔楼相机覆盖前港，防波堤镜头有其单独视域。ASF 测的是参考点是否在目录足迹之内。视场的实际海面范围、光学分辨和该范围的有效 RD 尚未对应。日历仅安排邮轮，休闲船、港作船、其他商船与未广播船均未穷尽。该候选只作为当天独立旁证，尚未确认一次同刻船位。此前 Senigallia 岸基路径与 Ancona 的 AIS 留档在本港之外，本次结果没有重用它们作为港区参照。 [Senigallia 归档复核](../adriatic_e642_camera_archive/RESULT_ZH.md) · [Ancona AIS](../ancona_e642_terrestrial_ais/RESULT_ZH.md)

运行 `python -B probe.py receipt.json` 可复查公开记录。动态相机头的大小、时间和摘要会随服务器更新。文件中只保存目录、固定港口参考点、响应摘要和两个行政时间，没有保存图像或逐船航迹。
