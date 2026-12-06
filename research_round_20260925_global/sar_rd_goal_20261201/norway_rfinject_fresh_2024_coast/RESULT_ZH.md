# 2024 年以来 RFInject 挪威海域独立采集筛查

实时读取公开 RFInject 目录，实际得到 148 个根级条目，其中 **145 个母产品 Zarr**，没有后续页。145 个名称与此前核验清单逐一一致。**56 个**产品采于 2024 年 1 月 1 日及以后，其中 14 个官方母景触及宽北部矩形，10 个在矩形内有水面。按官方母产品多边形、海面和挪威本土、Svalbard、Jan Mayen 的开放海区相交，只有已经实测的 **2024-03-11 06685C** 入选，名义挪威水面 **1,880.06327 km²**。相邻联合区没有增加候选。 [ESA Φ-lab 实时目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [海区边界数据](https://www.marineregions.org/eez.php) · [匿名回执](receipt.json)

| 最近尚未进入挪威海区的母产品 | UTC 日期 | 距所筛海区约 |
| --- | --- | ---: |
| 06C625／AD36 | 2024-09-04 | 53.39 km |
| 0674B9／C1E0 | 2024-04-03 | 146.08 km |
| 06711A／75E5 | 2024-03-27 | 287.38 km |

对唯一相交的 06685C 和这三个最近的排除景，重新匿名读取 NASA ASF 目录。每景两个登记条目的官方多边形，在采用与原目录一致的经度变换后均精确复现。距离在 EPSG:3035 中估算，用于核对排除范围。由于本版 RFInject 目录在所筛日期和海区内没有新的正面积母产品，本轮的新增 Kystverket 查询数为 0。历史位置接口和可评分船舶分母沿用户授权的原范围继续登记。 [NASA CMR 查询](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html) · [既有 06685C 原生盲扫](../norway_06685c_blind_OS_CFAR/RESULTS_ZH.md) · [Kystverket 日期覆盖核验](../norway_d14f_2bcb_kystverket_archive/RESULT_ZH.md)

[预注册](PROTOCOL.md) · [地理复算](screen.py) · [回执校验](verify.py)
