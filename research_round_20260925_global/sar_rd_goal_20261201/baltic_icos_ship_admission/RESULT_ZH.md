# 波罗的海 5996 的船载观测外部核验

2025‑07‑24 波罗的海实测 Sentinel‑1A `5996` 过境在 ICOS Ocean 数据中新增可配对船数为 **0**。直接读取公开船载观测数据，目标 UTC 日有 1,092 条时间及位置记录。5996 RAW 母片和已核验的 22、25、31 组 SLC 名义多边形内，当日记录均为 0。实际过境前后 15 分钟也没有该船的观测记录。区域近时段另外返回的一条记录来自固定海洋观测站。[母片和聚焦范围](../baltic_july_regional_access/result.json) · [已实测的 RD 支持](../baltic_azimuth_support/RESULT_ZH.md) · [机器可读回执](receipt.json)

## 配对核验

| 雷达范围 | 当天多边形内船载记录 | 实际区间及两端外扩 30、180、900 秒，各自时间窗内的船载记录 |
| --- | ---: | --- |
| RAW 母片 `5996` | 0 | 0 / 0 / 0 / 0 |
| IW3 组 22 聚焦目录多边形 | 0 | 0 / 0 / 0 / 0 |
| IW3 组 25 聚焦目录多边形 | 0 | 0 / 0 / 0 / 0 |
| IW3 组 31 聚焦目录多边形 | 0 | 0 / 0 / 0 / 0 |

船载观测的当天覆盖为 00:54:01–23:59:01 UTC。过境附近的相邻记录是 03:13:01 和 07:00:01 UTC。距母片 04:59:56.146 UTC 起点最近的观测相隔 6,415.146 秒。未形成任何 30、60 或 180 秒内的前后夹持。以实际 Zarr 的 50,157 行 `time`、`lat`、`lon` 数组作基准，REST 返回的 1,092 条当天记录在时刻和位置上均与该数组一致。数据为 Leibniz IOW 提供的 ICOS 2025 Ocean Level 2，PID `11676/mtoxHZe7J8aK_RwObHHvxHDV`，许可证 CC BY 4.0。IOW 说明了船载测量设备来源，Zarr 接口提供了分航次读取规则。[发布对象](https://meta.icos-cp.eu/objects/mtoxHZe7J8aK_RwObHHvxHDV) · [IOW 平台说明](https://www.iow.de/finnmaid_en.html) · [Zarr 接口](https://zarr.icos-cp.eu/icos-socat.zarr/agent_guide)

区域交叉核对使用 53–58°N、13–24°E，04:56–05:04 UTC，读取合并接口的 fCO₂ 观测流。05:00:05 UTC 单条记录经部署索引 455 指向 `77FS20250717`，元数据 `fixed=true`。精确固定站过滤回传相同的 135 字节，SHA‑256 `3670754fc20d0143f62df45affb16789e3f1a3306c0afe74d164edea5030b40d`。该固定海洋观测站位于 3 组聚焦范围外，距母片 104.801 km，距离在 EPSG:3035 投影下量取。所查的相邻 SMHI Svea 航次已在 7 月 20 日结束。[固定站数据](https://meta.icos-cp.eu/objects/JX9Rb9L-rkK69gILqf6BsnX3) · [固定站说明](https://www.icos-sweden.se/Ostergarnsholm) · [SMHI 航次报告](https://www.smhi.se/publikationer-fran-smhi/sok-publikationer/2025-08-05-rapport-fran-havet-med-r-v-svea-vecka-29-2025)

## 证据范围和复核

结果适用于已发布并逐条筛过的观测流。整海域船只总数、漏检和误警均仍未知。Finnmaid 是单个平台，其不同公共门户的记录按单船计。全过程无新增回波读取，位置和海洋观测值未保存。保留定长公开读取程序、散列、时刻及匿名计数。[核验规则](PROTOCOL_ZH.md) · [程序](probe.py) · [回执](receipt.json)
