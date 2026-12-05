# 西非三次过境前后的 NASA 热异常实读核验

完整流式读取 NASA FIRMS 标准处理的 2020 年尼日利亚两份年度表。S-NPP 有 456,950 条记录，NOAA‑20 有 456,556 条，水上异常代码分别有 419 和 353 条。三次 Sentinel‑1 过境在精确 CMR 名义足迹内，当日水上异常数均为 **0**。采集窗外延 5 分钟及 3 小时时，所有类型也都为零。前后各三日内，只有 8 月过境图幅获得一个合格的水上热异常，距采集时窗 **20 小时 26 分 35 秒**，没有同日或相邻日期重复的入场记录。该点未用于判断单条 RD 报警。 [NASA 年度归档说明](https://firms.modaps.eosdis.nasa.gov/download/) · [VIIRS 数据手册](https://www.earthdata.nasa.gov/s3fs-public/2025-06/VIIRS_C2_AF-375m_User_Guide_1.2.pdf#page=9) · [匿名计数](result.json)

| 西非过境 | 当日图幅内所有类型检测，S-NPP／NOAA‑20 | 当日图幅内水上异常，S-NPP／NOAA‑20 | 前后各三日内图幅内水上异常，S-NPP／NOAA‑20 |
| --- | ---: | ---: | ---: |
| 2020-07-24 | 2／1 | 0／0 | 0／0 |
| 2020-08-24 | 1／13 | 0／0 | 1／0 |
| 2020-09-10 | 0／0 | 0／0 | 0／0 |

两份公开响应各完整复读一次。每次共实收 **71,034,411** 字节。两个源的 SHA‑256 各自一致，84 个固定图幅统计项全部复现。图幅采用此前的三份精确 CMR SLC 边界。标准产品把所有水上热异常归在同一类。单个国家切片不覆盖所查图幅的全部海域，当前结果限于确实已读档案。资料没有提供与过境足够近的报警身份，不足以支持剔警，未读取模型标签、输出新工作点或计入正式分母。两份年表及逐点位置均未保存。 [前序图幅与年表入口](../west_2020_chart_independent_reference/RESULT_ZH.md) · [300／500 轮历史模型工作点](../west_rd_training_length_profile/RESULT_ZH.md) · [复验计数](verification.json)

运行 `python -B thermal_reference.py result-new.json` 可从相同的 NASA 公开文件复算，依赖 requests、pyproj、Shapely。 [读取及计数](thermal_reference.py)
