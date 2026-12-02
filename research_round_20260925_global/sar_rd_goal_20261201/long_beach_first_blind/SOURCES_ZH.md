# 后续独立采集的入场核验

以下来源按公开数据许可与民用场景筛选。入场核验确认同次信号及独立同期参考的可取得性，未锁定报警或报告检测指标。

## 长滩港另外两次同次产品组

| 实际发射时间 UTC | 雷达源核验 | 发布的货船／油轮点档在三种产品共同足迹内 |
| --- | --- | --- |
| 2025-01-25 18:40:14.002808 至 18:40:22.917409 | UMBRA-10，VV FX/CF8，61,355 × 64,152。匿名 206 实读，同次 SICD 嵌入名称与起点一致，128 个抽查复值有限且非零。 | 发射区间内直接报位 2 艘货船。主规则前后各 60 秒夹持 0 艘。 |
| 2025-01-28 18:43:27.002599 至 18:43:35.481546 | UMBRA-10，VV FX/CF8，59,685 × 75,460。同次 SICD 及有效复值核验通过。 | 发射区间内直接报位 2 艘货船。前后各 60 秒夹持 0 艘，120 秒关联前可用 6 艘货船、1 艘油轮。 |

两日仅从作者按港区筛选的货船／油轮 Parquet 获取同期实点，约读 2.89 MB 的 ZIP 索引和两个日分区。两日官方 NOAA 日包均确认 206 可读；这两次采集未读取官方全档，也未叠加制图水面。直接报位属于完整发射区间，未提前选任何短窗。拖轮、客船、渔船及可能未广播的目标仍需要额外证据。[1 月 25 日 Umbra 条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Long%20Beach%2C%20California%2C%20United%20States/9861a233-2ace-49db-8a46-03657a82ff68/2025-01-25-18-40-13_UMBRA-10/2025-01-25-18-40-13_UMBRA-10.stac.v2.json) · [1 月 28 日 Umbra 条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Long%20Beach%2C%20California%2C%20United%20States/8bac2a71-38dd-4392-a6ff-0203bbf68e01/2025-01-28-18-43-26_UMBRA-10/2025-01-28-18-43-26_UMBRA-10.stac.v2.json) · [点档来源](https://zenodo.org/records/22169952)

## 可匿名取得的 Sentinel‑1 C 波段解码示例

2026-03-11 18:53:15–45 UTC，Sentinel‑1A S5 条带覆盖圣赫勒拿岛商港。ESA 附件首 4,096 字节匿名返回 ZIP 数据，首个成员名为 `S1A_S5_RAW__0SDV_20260311T185315_20260311T185345_063583_07FDB9_D98B_Decoded.zip`，所列压缩长度 2,602,359,299 字节。附件端此次响应 HTTP 200，首段验证后关闭，没有整包或成员深读。ASF 有同采集批次的 SLC 与 GRD，GRD 载荷匿名 HEAD 403。该路径可供独立距压与聚焦检查。[ESA 目录](https://sentiwiki.copernicus.eu/web/s1-documents) · [公开附件](https://sentiwiki.copernicus.eu/__attachments/a_f572669102367ee701c9d0dcb7a31856f75b36aa896a0d49719b6b6faafd27bb/DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip)

港务方公告列同日货船计划靠泊，缺少传感器过境时刻的实测船位。该来源可用于核查设备和已知泊位，尚不具备移动船的独立评价条件。[港务方公告](https://www.sainthelena.gov.sh/arrival-of-mv-karoline-20/)
