# 美国港区公开 CPHD 与民船参考补查

新增七个以前未评分的 2025 年公开 Umbra 采集候选。**Long Beach 2025-08-16** 有 1 艘在名义雷达采集期间直接报位，8 艘在中心前后 30 秒内报位，5 艘可由前后各 120 秒内的两个报位插值到名义包络。所有新增样本在要求参与的报位速度均至少为 1 kn 时，相关计数均为 0。现阶段最适合用新增参考核对少量低速或泊位船舶。运动检出、整景召回和误警率仍缺足够的独立分母。[Long Beach 发布方采集条目](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/3cdd6b5c-3ea7-4835-934f-a680416838a7/2025-08-16-06-13-06_UMBRA-10/2025-08-16-06-13-06_UMBRA-10.stac.v2.json) [参考数据作者发布页](https://zenodo.org/records/22169952)

## 新候选与已测参考数量

| 港区、UTC 日期 | 名义孔径内直接报位 | 中心 ±30 秒直接报位 | 中心两侧各 ≤60 秒可插值 | 中心两侧各 ≤120 秒可插值 |
|---|---:|---:|---:|---:|
| Long Beach 2025-08-16 | 1 | 8 | 0 | 5 |
| Long Beach 2025-02-02 | 0 | 7 | 0 | 3 |
| Newark 2025-03-19 | 1 | 5 | 0 | 0 |
| Newark 2025-05-06 | 0 | 2 | 0 | 4 |
| Newark 2025-09-21 | 0 | 1 | 0 | 4 |
| Savannah 2025-08-03 | 0 | 2 | 1 | 4 |
| Houston 下游航道 2025-12-17 | 0 | 0 | 0 | 0 |

所查参考仅覆盖作者定义的 15 个港区以及货船和油轮。以发布方 STAC 作为雷达范围和名义时钟，先在中心前后各 180 秒和扩 0.018° 的包围盒读取来源记录，再按同一匿名标识、类别一致且同一时刻无冲突位置的条件去重。直接组的报位和双侧组的中心插值须在真实 STAC 多边形内。各列分母允许重叠。表中只是名义足迹的参考可用性，尚未结合水面掩膜、脉冲时钟或可搜的同支持域。[来源和筛查口径](../bounded_umbra_ais_intake/RESULT_ZH.md)

Long Beach 2025-08-16 的名义采集时段为 06:13:00–06:13:12.400000 UTC，中心为 06:13:06.200000 UTC，名义面积为 24.994601 km²。作者日成员有全国 142,819 个发布记录，筛入扩框且前后各 180 秒的 56 条候选报位。只读取 `pings_2025-08-16.parquet` 及它在 ZIP 中的索引，压缩成员为 1,424,224 字节，校验 CRC32 `394d38ed`。社区索引有 CPHD 指针，已经核对发布方 STAC 足迹和时间。此次未重新读取该新候选的 CPHD 区间或运行脉冲重放。其它候选的发布方 STAC、时钟和可用计数记录在回执中。[发布方采集条目](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/3cdd6b5c-3ea7-4835-934f-a680416838a7/2025-08-16-06-13-06_UMBRA-10/2025-08-16-06-13-06_UMBRA-10.stac.v2.json) [回执](intake.json)

## 2024 年补查和数据读取上限

- ICEYE Houston 2024-05-16 的名义区间为 08:00:40.466–08:01:00.915 UTC，中心为 08:00:50.690 UTC，覆盖城区及上游水道。NOAA PMEL 与作者整日分区的扩框小窗均查到 0 条。作者成员有 159,191 条全国记录，压缩成员 1,589,088 字节，CRC32 `287a98a6`。这一回退可排除把该城区片当作已具备密集港航参照的候选，无法说明其它详细来源或真实物理场景是否有船。[ICEYE 发布方场景](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/05/ICEYE_9VK1MC_20240516T080040Z_4076767_X38_SLEDP.json) [NOAA PMEL 查询表](https://data.pmel.noaa.gov/pmel/erddap/tabledap/AIS2024_AIS.html)
- 之前仅查过 PMEL 的 San Francisco 2024-12-03 和 2024-12-13 两景，现在再读取作者这两个完整日成员，CRC 校验通过。两景的扩框小窗也均为 0 条。它们不是新的独立阳性重放。[前期 CPHD 和 PMEL 调查](../bounded_umbra_ais_intake/RESULT_ZH.md)
- NOAA 官方真实日 GeoParquet 的 2024-05-16 涵盖 9,123,700 行，HTTP Range 实读文件尾验证共有 9 个行组。9 组的时间上下界都含 08:00 左右的核验时段。相关列缺少文件内的列页索引与页偏移索引，文件仅保留 WKB 空间列，无法利用独立经纬度标量分区筛掉相应全国组。按行组字节，读取位置、时间、标识、船类、速度及航向需 198,780,669 个压缩字节，超过本轮小范围读取口径。不读取数据列。[NOAA 官方日 GeoParquet](https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024/ais-2024-05-16.parquet) [官方字段说明](https://github.com/NOAA-OCM/ocm-marinecadastre-ais-vessel-traffic)

10 个作者日成员连同 ZIP 索引总计传输 14,067,013 字节。无整年 ZIP 或 NOAA 整日压缩文件下载。公开回执无船号、坐标、逐报文记录或模型分数，也没有完整真阴性区域。[2024 年作者分区](https://zenodo.org/api/records/22169952/files/national_port_ais_2024.zip/content) [2025 年作者分区](https://zenodo.org/api/records/22169952/files/national_port_ais_2025.zip/content)
