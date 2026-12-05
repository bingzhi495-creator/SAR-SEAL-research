# 亚得里亚海 E642 同次采集的 Senigallia 岸基影像核查

**卫星实际经过两处观测站，获得的公开影像为近期对照。** 2022 年 10 月 6 日，公开 Sentinel‑1A 科学原始母片 E642 的 UTC 时间为 05:19:43–05:20:16。岸边 ISPRA Senigallia 站和离岸 CNR‑IRBIM Meda Senigallia 平台的公布位置均在母片几何内。对站点附近查询返回两个 VH 突发，分别用目录多边形查站点后，同一个 IW1 VH 突发覆盖两站的参考点，采集时间为 **05:20:03.155566–05:20:06.255345 UTC**。目录位置核查的对象是站点，画面海面视场和逐像元原生 RD 搜索支持尚未配准。此前已建立 E642 原生复数距压及同轨聚焦资料。本轮的独立证据对象是实拍影像档案。[科学原始母片](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2501362017-ASF) · [同处 IW1 VH 突发](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2968225452-ASF) · [已有 E642 复数回波初验](../adriatic_reference_intake/RESULT_ZH.md)

| 公开来源 | 实际核查 | 对本次过境的证据范围 |
| --- | --- | --- |
| 意大利 ISPRA 岸站 | 站方说明从 2016 年 5 月运行。公开站页有最新图和最近七日视频。两者匿名分别返回 4,096 字节的有效 JPEG 和 MP4 文件前缀，均为 HTTP 206。公开岸线分析索引含 Senigallia 相关链接 13 条，链接内可识别日期仅 2026 年 3 月 2 日 | 本轮取得 0 个 2022 年 10 月 6 日影像文件，站方历史原始曝光与留存情况未核实 |
| 意大利国家研究委员会 IRBIM 平台 | 匿名读取当前站页，官方媒体链接为最近一段视频，页面列出站点位置 | 本轮取得 0 个过境时刻历史视频，目标日录像留存未知 |
| Università Politecnica delle Marche 的 SGS 港口系统 | 作者记载 2015 年部署，白天在每小时**最初 10 分钟**以 2 Hz 拍摄，记录的可用距离约 700 m | 若 2022 年目标日沿用该时程，本景开拍比这一小时拍摄段名义结束晚 583 秒；原相机当天日志仍未读到 |
| Emilia‑Romagna 地区 Arpae camERa | 主管部门 2023 年度报告记载该网络安装，工作页提供当前截图与时均图 | 已知网络安装晚于目标日，相关早期独立相机未由这份资料核实 |

[ISPRA 官方 Senigallia 站页](https://videomonitoraggio.isprambiente.it/senigallia.html) · [ISPRA 公开分析目录](https://videomonitoraggio.isprambiente.it/analysis_results/) · [CNR‑IRBIM 平台](https://www.irbim.cnr.it/sitoss-dettagli/stazione-meteo-marina-senigallia/) · [SGS 作者论文第 3 章](https://iris.univpm.it/retrieve/e18b8790-f02d-d302-e053-1705fe0a27c8/Tesi_Perugini.pdf#page=47) · [Arpae 年报](https://www.arpae.it/it/arpae/amministrazione-trasparente/performance/relazione-performance-e-relazione-annuale-attivita-anno-2023-2.pdf#page=198) · [Arpae 网络说明](https://www.arpae.it/it/temi-ambientali/meteo/dati-e-osservazioni/webcam/rete-webcam)

记录 0 km² 已准入同期独立光学面积和 0 个新增船舶真值。这个结果限定于已访问的条目和该次过境，海面实际船数、局地可见度及未匹配报警均待核验。复算执行 `python -B verify.py receipt.json`，近期对照的时间与哈希随服务更新。响应仅在内存解析，发布回执保留字节、哈希与聚合范围。
