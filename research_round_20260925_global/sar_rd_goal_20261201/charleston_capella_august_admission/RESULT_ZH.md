# 查尔斯顿四景 Capella 原生相位历史入场复核

范围沿用已预选的 2024 年 8 月 11 日和 26 日民用港区四景。USGS 公开水域按上一轮相同的 48 个海域和河流面身份重新取得。固定经纬框内水面并集内缩 20 m 后为 223.4892 km²。每景另取同次 CPHD 与 GEC 交集，采用官方轨道核验实际发射时钟，建模中央 64 条矢量与窄带全带共有距离覆盖。真实几何探测分母须在采集信号后再核验。 [本轮入场口径](PROTOCOL_ZH.md) · [USGS 先前水域核验](../charleston_usgs_water_access/RESULT_ZH.md) · [USGS 官方层](https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/8)

| UTC 日期和中央时刻 | USGS 建模共同格 | 建模面积 | Hann 最宽主瓣半高全宽 |
|---|---:|---:|---:|
| 2024-08-11 04:08:51.251893227 | 38,361 | 22.084842 km² | 4.43 m |
| 2024-08-11 23:19:51.224404675 | 15,191 | 8.746117 km² | 4.15 m |
| 2024-08-26 16:41:01.055618737 | 16,117 | 9.278283 km² | 4.04 m |
| 2024-08-26 18:20:47.589391630 | 3,513 | 2.022355 km² | 4.02 m |

各景公开 GEC 轨道留出位置残差最大为 1.25 mm。采集的全孔径起时、窗口时刻及 ETag 分别保留。四景均规划同一预算的 64 条 CI4 区间，每条 16,384 字节。该阶段原始相位历史请求量为零。 [完整初检回执](admission.json)

首次联合验证中，8 月 11 日和 26 日的 AIS 日成员传输分别在 1,237,065 和 1,388,617 字节时超时，均未达到完整 CRC 门槛。这个失败只说明当前取件未完成。此前其它轮次完整 CRC 的记录仍成立，本次首轮未据它们推定查尔斯顿有多少船。 [初检准确字节与原因](admission.json) · [AIS 源档](https://zenodo.org/records/22169952)

经授权对 8 月 11 日另行执行一次分块复读。24 次精确 206 请求均完成，实收 1,452,972 字节，耗时 20.813 秒。解码 145,875 行，CRC 与前期记录 c103f028 一致。用该日完整成员检查 04:08 和 23:19 两个采集的实际中心前后各 180 秒与扩框，两景均无本数据档内的当地行。直接孔径、最近 ±30 秒、两端各 ≤60 秒和两端各 ≤120 秒的共同水域参照数均为 0。这个结果只约束发布档案与本次时间及地理口径，整景实际船舶覆盖仍未知。 [分块复读和匿名计数](aug11_replay.json)

独立重解 NOAA US5CHSFD 的当代海图，CRC、要素数、图件指纹及 20 m 内缩水面均复现，水面为 8.284643 km²。该图幅与两景 8 月 11 日已建模 USGS 搜索区没有面积交集，因而没有提供这两景的水域交叉佐证。当前图幅的 2026 发布头也不提供 2024 年潮位或水体边界的直接观测。 [同图解码基准](../capella_august_cross_port_intake/s57_dictionary_check.json) · [海图官方入口](https://charts.noaa.gov/ENCs/US5CHSFD.zip)

8 月 26 日两景的精确射频窗口和水域建模已固定，当日联合参照数量仍待核验。4 景本轮均无已确认达到读取波形的参照门槛，科学信号读取为 0。含两次旧不完整回读及一次完成的 8 月 11 日复读，AIS 实收总计 4,078,654 字节。AIS、制图几何和 NOAA 图档均在内存处理，隔离图件读取依赖及其目录已清理。 [初检复算](admit.py) · [有界复读源码](aug11_replay.py)

## AIS 原档的船型及地域范围

发布者仅保留可解析为 NMEA 70–89 的货船和油轮广播，单条广播的船型字段仍可能缺失。15 个可分配港区是 San Pedro Bay、New York/New Jersey、Savannah、Norfolk/Newport News、Charleston、Houston、Baltimore、Miami、Philadelphia、Port Everglades、Jacksonville、New Orleans、Mobile、Boston 和 Wilmington（北卡罗来纳）。范围按作者划定的空间分配区，查尔斯顿在发布清单中已标为可分配。这里的零行只适用于该货船及油轮档与固定扩框时间段，范围外船舶、其他船型和全部 NOAA 原始广播没有用此结果判定。 [数据发布说明](https://zenodo.org/records/22169952/files/README.md?download=1) · [港区清单](https://zenodo.org/records/22169952/files/port_area_assignment_coverage.csv?download=1)
