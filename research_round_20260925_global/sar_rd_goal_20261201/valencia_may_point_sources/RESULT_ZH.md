# 瓦伦西亚港同期独立船位来源核验

针对 Sentinel‑1C IW3 在瓦伦西亚港的 2025 年 5 月 5 日 18:01:50.352–18:01:56.228 UTC 两段过境，尚未取得可匿名获取的同期逐船坐标。已核验的港务档案有 26 条实际到离港区间跨过两段采集，其中 23 条带码头名称。这些记录支持港内停留的行政旁证。公开查询没有经纬度，港务地图也没有历史船位。依码头名称与岸线叠加，仍无法确定船舶位于哪个泊位、在该秒处于何处，或形成完整的逐船检出分母。 [既有港务回执](../s1_iw_valencia_may2025/valencia_reference.json) · [官方码头线图层](https://sigapv.valenciaport.com/server/rest/services/Hosted/Muelle/FeatureServer?f=pjson)

## 可重读的公开研究数据

同在瓦伦西亚港采集的 PORTIA v2 发布了三个水声窗口与 AIS 标签的基准。匿名下载并在内存解析三个 ZIP，共 2,432,758 压缩字节。逐条读取九张 CSV 的 `start_utc` 字段，三个基准的最早及最晚窗口日期均为 2025 年 5 月 16 日和 6 月 12 日，目标日均为零。三个基准的记录可重叠。公开表含以水听器为参考的径向距离字段，未提供经纬度字段。这三个压缩包与独立音频资产分开发布。 [PORTIA 数据发布](https://zenodo.org/records/21409381) · [数据论文](https://doi.org/10.1038/s41597-026-08384-9)

| PORTIA 基准 | 目录字节及实读字节 | 有效 UTC 窗口行 | 2025 年 5 月 5 日行 |
|---|---:|---:|---:|
| 二分类检测 | 786,789 | 36,148 | 0 |
| 单船分类 | 749,050 | 39,125 | 0 |
| 多标签监测 | 896,919 | 34,996 | 0 |

巴塞罗那海事学校的公开 Dataverse 条目包含 2020 年 10 月至 2024 年 12 月的 51 个归档月份，没有 2025 年月档。另一个确实使用瓦伦西亚港接收器的研究收集了 700,614 条 AIS 记录，原文给出的日期是 2021 年 5 月 11 日至 6 月 24 日。 [巴塞罗那数据条目](https://doi.org/10.34810/data2026) · [瓦伦西亚早期 AIS 研究](https://riunet.upv.es/server/api/core/bitstreams/865001f9-b41b-4f66-b94f-39fbcf815bec/content#page=5)

## 运营方记录

西班牙 CEDEX 在 SASEMAR 支持下维护 2012 年起的历史 AIS 库。官方说明确认库中包括高频位置原始消息，并按月份及西班牙沿岸六个区域组织。项目页面说明服务于西班牙交通及生态转型主管部门，未列出匿名逐点下载或查询接口。库的总体时间范围覆盖目标日期，具体目标时段的接收情况及授权可用性仍待核验。 [CEDEX 历史 AIS 库](https://www.cedex.es/centros-laboratorios/centro-estudios-puertos-costas-cepyc/proyectos/base-datos-ais-historica)

Puertos del Estado 的公开门户提供海洋气象历史数据及港航统计。LocalizaTodo 基本页面提供近期轨迹，其运营方说明历史数据导出需要登录，船位导出按记录量计费。港务部门的详细靠泊查询服务要求登录取得的 SessionTicket。 [Puertos del Estado 历史数据](https://www.puertos.es/en/services/oceanography/faqs) · [港航统计入口](https://datos.gob.es/es/aplicaciones/puertos-del-estado) · [LocalizaTodo 服务](https://www.localizatodo.com/web.html) · [ValenciaportPCS 接口](https://www.valenciaportpcs.net/services/lookup.asmx?op=NewSearchVesselPortCalls)

本轮只保留匿名字段和计数，未保存逐船记录、坐标或音频，未用于检测评分。 [机器回执](source_receipt.json)
