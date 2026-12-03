# Long Beach 同日公开 AIS 取回与准入

Long Beach 2025-02-02 的同日货船和油轮发布文件已完整取回。Zenodo 原发布版本按 ZIP 成员精确请求字节 `414019904–415535860`，一次 HTTP 206 在 98.36 秒内返回 1,515,957 字节。解压后 1,964,740 字节，CRC32 `7b70608f`、154,929 条发布记录和 NOAA 当日来源标签均通过核验。之前 34 秒的读取上限内，三个同内容入口均已返回部分字节。此次只延长精确区间的等待时间，读取上界仍为一个发布日成员。 [Zenodo 发布记录](https://zenodo.org/records/22169952)

## 共同水域参考

按既定 24 m 网格和 20 m 内缩 Census 水域，官方 PVP 与 1 MiB 中央频带计划得到 19,881 个模型可搜中心，面积 11.446 km²。以 17:10:12.217372051–17:10:12.226404856 UTC 的实际中央 64 矢量窗口核对参考。

| 参照组 | 官方足迹内 | 模型共同水域内 | 共同水域内速度 ≥1 kn |
| --- | ---: | ---: | ---: |
| 实际短窗直接报告 | 0 | 0 | 0 |
| 名义采集窗直接报告 | 0 | 0 | 0 |
| 距中心 30 秒内最近报告 | 7 | 1 | 0 |
| 中心两侧各 60 秒内可插值 | 0 | 0 | 0 |
| 中心两侧各 120 秒内可插值 | 3 | 1 | 0 |

共同水域共有 2 艘不同船只，仅 1 艘属于直接、±30 秒最近或双侧 60 秒插值的较紧参考并集。两艘的报告或插值速度均低于 1 kn。现有参考数量低于本轮至少 3 艘较紧参考的准入条件，雷达波形和 GEC 像素读取量均为 0。船位仅用于内存计算，输出保留匿名汇总。 [原几何准入记录](../unscored_short_cphd_reference/RESULT_ZH.md)

## 官方来源的访问范围

- NOAA 当日 CSV.ZST 的头尾及前 262,144 字节均获匿名 206。尾部缺少 Zstandard 标准可寻址格式的寻址表标识。前缀解析出 6,329 个完整时间记录，存在 2,317 处时间回退。因此现有文件和样本不支持按时间索引直接截取、把 CSV 当作严格按时间升序处理，或把前缀计数视为整日计数。 [NOAA 当日文件](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-02-02.csv.zst) · [Zstandard 可寻址格式](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
- NOAA 同月轨迹 GeoParquet 以轨迹线及起止时间为单位，目标时刻落在全部 11 个行组的起止时间范围内，所需列缺乏可用的页索引。几何列压缩合计 609,383,342 字节。只读取了文件尾元数据。官方点位定制通过 AccessAIS 订单与邮件交付，本轮未提交。 [NOAA 轨迹格式](https://github.com/NOAA-OCM/ocm-marinecadastre-ais-vessel-traffic/blob/main/docs/ais-tracks-readme.md) · [AccessAIS 说明](https://coast.noaa.gov/data/marinecadastre/ais/accessais-help.pdf)
- Newark 2025-09-21 旧发布成员回执仍可核对。名义足迹内直接报告、±30 秒、双侧 60 秒、双侧 120 秒依次为 0、1、0、4，原速度敏感性筛查没有合格运动报告。实际直接窗位于名义区间内，中心相差约 22 ms。在该准入口径下暂无三个较紧参考的依据。本轮未读取 Newark 波形与 AIS 日成员，新证据范围为 Long Beach。 [原成员回执](../us_port_cphd_reference_screen/intake.json)
