# 港区 UTC 独立观测与原生 IW 报警真值准入

**巴塞罗那 Espai Vela 的公开水声计划与一条官方 Sentinel-1A IW 原始目录有同日同址候选。** 2024-07-17 的 **649D** 原始条目覆盖官方站点，目录时段 **17:47:10.613–17:47:43.013 UTC**。论文把该站 46.8 小时的部署记为 7 月 17 日开始，并把整个夏季批次列到 7 月 19 日。已读公开样例的同日文件名时间为 14:30:20，两个事件另列文件内偏移。样例没有能核实 17:47 UTC 的音频持续覆盖、同期独立船位或绝对时区标记。向 ASF 官方 SAFE 链路发送 256 B 范围请求，三个公开交付状态为 **307→302→401**，末端仅返回 27 B 文本。没有读到 649D 原始测量；145 个普通 RFInject 母景不含该条目。 [原始目录记录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3162760361-ASF) · [DeuteroNoise 原文表 1 与 §5](https://boa.unimib.it/retrieve/d5750c52-16e3-44ac-a933-2316c2997ca8/Nou-Plana%20et%20al-2026-Applied%20Acoustics-VoR.pdf#page=5) · [作者公开样例](https://github.com/Ignasinou/deuteronoise-dataset-preview/tree/817d0f4f7ab28278fb62e5915090f72de9fec8dc)

| 观测源 | 实读或外部查询 | 独立评分范围 |
| --- | --- | --- |
| NTNU Maritime Urban Tracking，Trondheim 民用运河 | 官方 15,722,140,565 B tar.gz 的 2 MiB 前缀返回 HTTP 206。流式展开核验 5 个完整 JPEG 成员及其文件名纳秒时标，最早至最迟 2024-07-17 10:21:02.745560–10:21:53.410959 UTC。用原站点和约 10 km 盒查询 NASA Sentinel-1A/B，作者两次采集日期 7 月 17、19 日各 0 条 IW 原始母片，空档对照 7 月 18 日两种口径均命中 3 条。 | 未取 GNSS 成员。5 个 JPEG 只核完整成员结构和时标，未逐帧判船或配准海面。 |
| MV2，Ulsan 六机位原始观测 | 实读作者下载页，公开入口为一份申请表，页面无直接归档地址。Ulsan 港口参考点距 145 个 RFInject 母景最近约 802 km。 | 35 km 空间检索内零母景。作者以 KST 秒标命名影像，尚缺实际发布的时钟清单。 |
| Pohang Canal，港池实测雷达、影像和导航 | 其公开 S3 完整对象目录实读 64 个键，含 6 个雷达 ZIP、6 个导航 ZIP，分别属于六组。港口参考点离 145 个母景最近约 805 km。 | 35 km 检索内零母景，未读实体归档。 |
| DeuteroNoise 另两地样例 | Venice 和 Constanța 两表各实读 3 个有时段的事件，样例文件名日期分别为 2024-03-12 与 2024-09-06。以作者列出的 AqualAlta、Chioggia 与 Constanța 港站点查询相应日期，NASA CMR 三次均返回零。三地共 9 条样例均缺绝对经纬度字段。 | 实测声场可提供同点旁证，其覆盖与方向、声源身份和船位及无船面积需要独立核查。 |

[NTNU 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13230884/) · [NTNU 原始归档](https://doi.org/10.11582/2026.dfc5yksv) · [MV2 原文](https://rasevents.org/uploads/documents/pdfviewer/59/42/206279-0720.pdf#page=3) · [MV2 原发布页](https://sites.google.com/view/multi-view-maritime-vision/home/download) · [Pohang 官方开源入口](https://github.com/dhchung/pohang_canal_dataset) · [预先记录的准入规则](PROTOCOL_ZH.md) · [完整匿名回执](admission.json)

按公开普通目录运行 `python -B probe.py CATALOGUE_CACHE OUTPUT.json` 可复核。存档仅含查询条件、范围回执和汇总数据，未访问账号凭据或保留音频、图像及身份。本次新增可正式计分的逐船真值和经核验海面为 **0 和 0 km²**。649D 可作为完整水声部署记录和官方原生回波均能读取后的独立配对候选；单站声学时序不会单独提供整域无船参照。 [复算程序](probe.py) · [独立重读回执](verification.json)
