# 两套国际空间站高光谱档案的同期复查

以 145 个经核 Sentinel‑1 IW RFInject 母景为基础。按 Natural Earth 海面名义相交保留 43 景，再依据公布的 ISS 数据空间范围及任务日期筛查。在官方匿名接口成功运行 49 次雷达起止两端各放宽 180 秒的目录请求，零返回条目，零名义相交。新增正式可评分面积 0 km²。 [RFInject 原始发布](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [匿名回执](receipt.json)

| 传感器 | 已成功查询的母景 | 目标回执字节 | 同期候选 |
| --- | ---: | ---: | ---: |
| DLR DESIS HSI L2A，30 m | 29 | 10,521 | 0 |
| NASA EMIT L2A 反射率 V001＋V002，60 m | 20 | 7,478 | 0 |

DESIS 采用 DLR 发布的纬度 −52° 至 55° 与 2019 年起始日期。EMIT CMR 报告两个版本均始于 2022 年 8 月 9 日，纬度预筛使用保守的 ±60°。均使用实际母景外框并核对分页。DESIS 和两个 EMIT 版本均先以明确已知条目实测时空联合查询，再用同地 1990 年空窗做查询对照。光学像元和回波均未读取。该结果约束这些公开集合的同步覆盖，与船的物理存在无关。 [DLR DESIS 档案](https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/DESIS_HSI_L2A?f=text%2Fhtml) · [NASA EMIT 档案](https://cmr.earthdata.nasa.gov/search/collections.json?short_name=EMITL2ARFL) · [既有目录复算工具](../rfinject_new_optical_flightline_admission/scan.py)

使用 `python -B study.py PUBLIC_CATALOGUE_CACHE NEW_RECEIPT_JSON` 可复算，依赖 requests、Shapely 和 pyproj。 [本轮入口](study.py)

独立复查复现 49 条目标请求的状态、字节数、范围和零目录结果。
