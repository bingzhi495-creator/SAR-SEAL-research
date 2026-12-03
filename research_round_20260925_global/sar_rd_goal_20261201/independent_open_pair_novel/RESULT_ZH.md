# 新采集的原始数据与同期民船参照

**旧金山海湾两次独立采集的同期参照达到每景至少 4 艘的目录共同足迹预筛线。** 2024 年 12 月 5 日为 8 艘，12 月 6 日为 5 艘，其中分别 2 艘和 3 艘在实测发射期间直接报位。每景雷达产品共同几何约 24–25 km²。现有计数仍需按实际 RD 可搜水域复核，可用于独立港区关联验证。 [逐景匿名回执](sf_pair.json) · [Umbra 官方公开数据和许可](https://registry.opendata.aws/umbra-open-data/) · [上游 NOAA 2024 船位元数据](https://www.fisheries.noaa.gov/inport/item/73064)

## 旧金山海湾相位历史和同期参照

| 采集中心 UTC | CPHD、SICD、STAC 几何交集 | 实测孔径内直接报位 | 中心 ±30 秒直接报位 | 中心两侧各 ≤60 秒插值 | 较紧并集 | 较紧并集有速度证据 |
|---|---:|---:|---:|---:|---:|---:|
| 2024-12-04 06:42:14 | 24.049 km² | 1 | 1 | 0 | 1 | 0 |
| 2024-12-04 18:57:36 | 24.497 km² | 1 | 1 | 3 | 3 | 1 |
| 2024-12-05 19:11:11 | 24.473 km² | 2 | 6 | 6 | 8 | 2 |
| 2024-12-06 06:48:37 | 24.441 km² | 3 | 4 | 5 | 5 | 1 |

中心为实测首末发射时钟的均值，表中四舍五入到秒。计数仅含可确认民用类别的独立船只，各参照组可能重叠。速度证据按直接报位或插值两端至少 1 节计。仅有一个不明确船型或同秒报位互相矛盾时无法进入民用计数。面积为局部等距近似，含陆地，不可替代海面搜索面积。经官方文件核验，四景 CPHD 与 SICD 的采集核心标识及起始 UTC 一致，分别实读首、中、末三个原生发射矢量和 128 个有限非零 VV 复数样本。AIS 由 NOAA 公开船位的 Fused 日分区提供，已核对日期清单、六分钟 UTC 约束及实际位置，四景内存读取的 AIS 响应体共 **19,776 B**。未存逐船记录、标识、坐标或复信号阵列。 [12 月 5 日官方场景](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/6825f00e-506f-46af-bf8d-7519847b390c/2024-12-05-19-11-11_UMBRA-08/2024-12-05-19-11-11_UMBRA-08.stac.v2.json) · [12 月 6 日官方场景](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/83e4d59b-1b84-4b13-aece-a75a56e71a8c/2024-12-06-06-48-36_UMBRA-10/2024-12-06-06-48-36_UMBRA-10.stac.v2.json) · [Fused 公开日分区和查询方法](https://docs.fused.io/guide/h3-analytics/ais-end-to-end/)

Census 水域接口返回非 GeoJSON 或超时，SF 县的 2024 水域 ZIP 匿名范围请求返回 403。四景均未获得固定水面掩膜，未测实际 RD 搜索覆盖，也未计算误警和召回。四景同在一小片湾区，空间面积不能简单累加为广域独立曝光。 [Census Areal Hydrography](https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Hydro/MapServer/1) · [TIGER 2024 水域名录](https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/)

## 波士顿原始采集及有限参考核查

波士顿 2025 年 3 月 15 日实测发射区间 **02:19:47.002169–02:19:55.984344 UTC**，三方几何交集 24.857 km²。128 个有限非零 VV 复样本与 SICD 同次。NOAA 日档的 2 MiB 连续前缀读取到 68,821 条完整记录，无任何全国记录落在该时刻 ±180 秒。该前缀中另出现一条 20:06 之后的时间，触发了以最大时间截断的初版读取逻辑。该时间不能代表前缀已覆盖目标窗口。原始匿名回执保留，复算脚本的默认停止条件已改为先观察到目标时段，再检查后续块的最早时间。Census 返回非 GeoJSON，未核实水面。没有据此前缀估计波士顿船数。 [波士顿官方场景](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/30e18805-23cc-460e-815c-d5aa47db9dfc/2025-03-15-02-19-51_UMBRA-08/2025-03-15-02-19-51_UMBRA-08.stac.v2.json) · [NOAA 日档](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-03-15.csv.zst) · [波士顿匿名回执](boston_pair.json)

## 其它目录边界

旧金山采用的 Fused 索引实际列出 47 个日期，包含三个 12 月日期。目录和逐点查询均显示 Miami 2024-10-17 及 Tampa 2024-10-11／15 缺同日分区，本轮保留为源覆盖缺口。OpenSAR Insight 官方 RFI 场景表列出 Florida Scene 17，但三个分割的 XML 压缩元数据发生连接超时，尚未从该源确认具体过境时间或与 NOAA 的同次覆盖。 [OpenSAR Insight 数据说明](https://opensarinsightweb.web.uah.es/rfi_detection.html)
