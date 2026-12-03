# 查尔斯顿全船型独立参照的取件验证

对 2024 年 8 月 11 日两个已选 Capella 采集重新核验公开 CPHD 与 GEC 的共同足迹，并沿用此前由轨道校正的中央采集时刻。USGS 的 48 个公开水域面复算，内缩 20 m 后为 223.489186 km²。其中一项 Capella 进一步元数据查询超时，建模水域无法与本轮全船型报位联合检查。程序转入已核验的两景共同足迹和原时间窗分支。雷达信号读取量为零。[原几何与时钟](../charleston_capella_august_admission/RESULT_ZH.md) · [几何复算传输状态](result.json)

NOAA 原始全国日报位 ZIP 查询返回 HTTP 206，核对对象 ETag、文件名和本地头。400 MB 级成员实际接收 **4,194,304／403,816,357 B**，达到有界运行时限，任务耗时 452.219 秒。传输未达完整成员 CRC 核验条件，四个时间角色的参照计数均未生成。此前货船和油轮档案在两景的覆盖结论适用于原档的船型范围。另一官方日档采用 Zstandard。已核验总长 302,125,673 B、HEAD 的完整压缩对象 MD5、帧声明有校验和。1 MiB 样段耗时 49.031 秒，未读取整个成员。[ZIP 状态](outline_result.json) · [两种官方入口探针](access_probes.json) · [NOAA 日档](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/index.html) · [NOAA 元数据与 Zstandard 入口](https://www.fisheries.noaa.gov/inport/item/73064)

## 两日的可投影点数据入口

从 NOAA 固定历史文件清单核实 2024 年 8 月 11 日和 26 日两件真实 GeoParquet 点数据。两件均可读取官方 206 页脚，合计读取尾部和页脚 56,962 B。8 月 11 日页脚记录 10,107,710 行、10 行组，8 月 26 日为 9,867,926 行、10 行组。数据提供逐行 UTC 时间字段及 WKB Point。空间列没有可核验的行组覆盖索引，仅按时间统计规划读取。下列是每景 ±180 秒可能重叠行组的五列压缩块字节总量，五列分别是时间、身份、船型、位置和航速。实际读取也需计入范围与页脚开销。本轮只读了 GeoParquet 元数据。[NOAA 历史索引](https://github.com/NOAA-OCM/ocm-marinecadastre-ais-vessel-traffic/blob/1259e868fa7d/data/daily-2024-parquet-filenames.md) · [文件页脚与计划字节数](geoparquet_footer.json)

| UTC 过境 | 涉及行组 | 计划压缩量 |
| --- | ---: | ---: |
| 8 月 11 日 04:08 | 10／10 | 206,835,676 B |
| 8 月 11 日 23:19 | 2／10 | 35,601,526 B |
| 8 月 26 日 16:41 | 6／10 | 116,490,849 B |
| 8 月 26 日 18:20 | 4／10 | 73,676,362 B |

对 8 月 11 日 23:19 对应行组的时间列实测一个 128 KiB 范围，HTTP 206 长度与 ETag 一致，耗时 4.875 秒。这一小段未解码记录。35.6 MB 是按相关行组读取整列块的计划开销，实际大段吞吐仍需实测。[范围样段与用时](access_probes.json)

再次按两个 ETag 和已验页脚核对可用的列块。8 月 11 日的 50 个相关列块和 8 月 26 日的 30 个相关列块均未声明 Parquet 页偏移索引或列页索引，相关行组也没有声明排序列。不能依赖文件提供的页级索引自动进一步缩减计划。范围清单记录五列压缩块的准确字节边界。本轮核验仍只读页脚。 [页级可裁索引核验](geoparquet_page_probe.json) · [复算入口](geoparquet_page_probe.py)

还核验了 NOAA 的公开空间和日期定制订单服务 AccessAIS，覆盖 2024 年，提供 CSV 或 GeoParquet 点记录。公开服务通常要求提交者邮箱并确认隐私说明，处理是异步的。本轮仅查阅公开服务资料，未提交订单。[NOAA AccessAIS](https://coast.noaa.gov/accessais/) · [官方流程](https://coast.noaa.gov/data/marinecadastre/ais/accessais-help.pdf)

离线合成夹具通过了 7 B 块拆分、错误 CRC 拒绝、非船舶站号过滤、未知船型保留和时间插值核对。实际运行只保存了范围与匿名聚合，没有落盘原档、报位或船舶标识。已核验两景足迹和历史采集时钟，全船型参照数与正式独立评分仍待补齐。[预定方法](PROTOCOL_ZH.md) · [流式复算](all_ais.py) · [GeoParquet 页脚复算](geoparquet_footer.py)
