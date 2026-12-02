# 独立公开相位历史的民用海事入场核验

**2021 年 11 月 16 日路易斯安那州福尔雄港（Port Fourchon）的 Capella C06 采集具备盲检入场所需的雷达来源和可复核时钟。** 发布方的 VV 相位历史（CPHD）和聚焦地理编码强度图（GEC）具有相同采集标识 `3aa2e010-43a3-4eb7-93b7-893ae9a9e499`，其目录足迹有实质重叠。两件科学载荷实际读到 HTTP 206，CPHD 中间矢量抽查的 128 字节对应有限且包含非零的复数采样。完整公开目录为此采集列出 CPHD、GEC、GEO、SIDD。公开水面掩膜、独立目标覆盖及检测评分仍待分别核验。 [CPHD 条目](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-11/capella-open-data-2021-11-16/CAPELLA_C06_SP_CPHD_VV_20211116053705_20211116053733/CAPELLA_C06_SP_CPHD_VV_20211116053705_20211116053733.json) · [GEC 条目](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-11/capella-open-data-2021-11-16/CAPELLA_C06_SP_GEC_VV_20211116053705_20211116053733/CAPELLA_C06_SP_GEC_VV_20211116053705_20211116053733.json) · [NOAA 港区导引](https://nauticalcharts.noaa.gov/publications/coast-pilot/files/cp5/CPB5_WEB.pdf#page=381)

## 同次采集的时钟核验

CPHD 原生 UTC 发射区间是 `05:37:33.000000–05:38:01.162898`，GEC 扩展元数据的采集区间是 `05:37:05.553045072–05:37:33.530647685`。直接按 CPHD 时间代入 GEC 轨道，平台位置相差至少 201.17 km。使用 GEC 元数据的 135 条地心地固坐标（ECEF）位置和速度做 Hermite 插值。只用 CPHD 中间矢量的发射位置估计时钟差，再检查首、四分之一、四分之三和末矢量。接收时钟用接收位置独立复算。 [GEC 扩展元数据](https://capella-open-data.s3.us-west-2.amazonaws.com/data/2021/11/16/CAPELLA_C06_SP_GEC_VV_20211116053705_20211116053733/CAPELLA_C06_SP_GEC_VV_20211116053705_20211116053733_extended.json)

| 核验量 | 发射矢量 | 接收矢量 |
| --- | ---: | ---: |
| 加在 CPHD 原生 UTC 上的偏移（秒） | −27.636982978 | −27.636982977 |
| 四个留出矢量的最大位置误差（毫米） | 1.928 | 1.923 |
| 对齐后首矢量 UTC | 05:37:05.363017022 | 05:37:05.367900897 |
| 对齐后中间矢量 UTC | 05:37:19.428597795 | 05:37:19.433435339 |
| 对齐后末矢量 UTC | 05:37:33.525914856 | 05:37:33.530793704 |

对齐后的末接收时刻与 GEC 所载停止时刻相差 0.146 毫秒。轨道对齐同时给出一个可复查的采集时钟参考。它的毫米级结果描述两份同发布方产品内的平台位置一致性，AIS 自身的时间和位置误差仍需独立评估。CPHD 为 `CPHD/1.0.1`、`CI4`，共有 286,887 条矢量，每条 24,578 个频域样本。完整科学文件体积分别为 28,284,775,544 与 440,008,097 字节。核验脚本限制读取预算为 1 MiB，实读 169,633 字节。 [可复算脚本](verify_port_fourchon.py) · [科学文件及核验回执](port_fourchon_admission.json)

美国 NOAA 同日民用 AIS 的 Zstandard 与 ZIP 档均允许匿名范围请求。原档体积分别为 237,716,948 和 330,141,382 字节，官方按一分钟抽样。脚本只核验响应头，未读任何 AIS 轨迹。进行运动区分时，应先锁定共同水域和雷达评分，再检查固定时间窗内是否同时存在可用的移动与静止参考。该日期的参考船数量、运动状态以及是否能从档案限定前缀取得合格样本均未确认。 [NOAA 2021 年 AIS 元数据](https://www.fisheries.noaa.gov/inport/item/65082) · [日档](https://noaaocm.blob.core.windows.net/ais/csv2/csv2021/ais-2021-11-16.csv.zst)

## 另外核查的入口

- 长滩 Umbra 命名目录的完整 S3 列表共 215 个文件，仅有 2025-01-09、01-25、01-28 三个公开 CPHD，三个日期已有项目评分。另查 06-22、09-10、10-23 的 STAC 虽列相位历史，但其公开目录没有对应对象，按该条目给出的文件名请求各返回 404。这只约束该命名目录和所核验对象。 [Umbra 开放数据](https://registry.opendata.aws/umbra-open-data/)
- 休斯敦 Umbra 2024-10-29 和 10-30 已实际读到 CPHD 和 SICD 的范围响应。两景名义东界均在港务方回旋水域及其商用码头的西侧，场景主要是市中心，因此未用于验证该商船航道。项目正在处理的另一景休斯敦来源不属于这两景。 [10-29 官方条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Houston_TX/fec81d5f-7ead-412a-bfe2-5f41efe5359d/2024-10-29-17-25-00_UMBRA-08.stac.v2/2024-10-29-17-25-00_UMBRA-08.stac.v2.stac.v2.json) · [10-30 官方条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Houston_TX/8f28779a-7cfa-412d-9856-4d4d08079198/2024-10-30-16-10-33_UMBRA-06.stac.v2/2024-10-30-16-10-33_UMBRA-06.stac.v2.stac.v2.json) · [港务方航道资料](https://porthouston.com/infrastructure/development/navigation-information-soundings/)
- 南加州近海 Capella 2026-11-09、11-12、11-15 的三次采集均有可匿名范围读取的真实 CPHD。同期三份 NOAA 日档的匿名请求均返回 404，未见已核实的同时间 AIS 来源。 [Capella 海事公开目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-use-case/capella-open-data-maritime/collection.json) · [NOAA 2026 年公开目录](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/index.html)
