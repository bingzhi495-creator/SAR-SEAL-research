# 波罗的海独立 AIS 通道核验与挪威留出场景

## 2025 年 7 月 24 日波罗的海

- 依照已固定的原始组号，重新通过 NASA CMR/ASF 取回 22、25、31 组同条带 SLC burst 完整多边形，核对 burst 名称和目录边界。三组与旧丹麦查询使用的父产品多边形分别重叠 **85.2955%、85.2142%、85.0971%**。比例按经纬度平面多边形几何面积计算，用于范围诊断。三组均有区域超出旧查询，因此父产品内搜索结果无法外推到三个组的全范围。SLC 目录多边形用于公开界限比对，RD 有效覆盖仍需核对。 [NASA CMR/ASF burst 查询](https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2709161906-ASF&temporal=2025-07-24T04%3A59%3A50Z%2C2025-07-24T05%3A00%3A36Z&bounding_box=14%2C53%2C22%2C57&page_size=150)
- Fintraffic 的匿名接口按 UTC 时间和圆形范围查询。目标时间 **04:57:00–05:03:40 UTC**，圆心 **55.25°N、17.86°E**，半径 **75 km**，三个 burst 边界框角点距圆心最大 64.354 km。开启服务要求的 gzip 后，HTTP 200 返回空 FeatureCollection。各组三个近时窗和直接扫描时窗的返回行数均为零。同历史赫尔辛基控制组也是空响应。2026 年 12 月 3 日近期赫尔辛基控制组检出了 **81** 条有效定位，近期目标区域响应为空。接口说明为芬兰水域的最新船位，该结果不能证明目标时间无船。初次未接受压缩时的四个 406 保留在独立回执，本结论依据修正请求。 [Fintraffic AIS 说明](https://www.digitraffic.fi/en/marine-traffic/#vessel-locations) · [Fintraffic 压缩规则](https://www.digitraffic.fi/en/support/instructions/#compression)
- 瑞典 Sjöfartsverket 的 RAIS 可按地理范围或过线查询历史 AIS，可提供原始 CSV，官方通过有偿订单交付。HELCOM 的 2025 排放报告只支持全年区域性的接收概况。EMODnet 船舶密度产品提供月级栅格。以上途径均未交付该时刻、三个完整多边形内的独立定位记录。 [RAIS](https://sjofartsverket.se/sv/tjanster/sjokortsprodukter/digital-data/ais-data/) · [HELCOM 数据说明](https://helcom.fi/wp-content/uploads/2026/11/Emissions-from-Baltic-Sea-Shipping-in-2025-BSEFS.pdf#page=35) · [EMODnet 元数据](https://ows.emodnet-humanactivities.eu/geonetwork/srv/api/records/0f2f3ff1-30ef-49e1-96e7-8ca78d58a07c)

| 原始组 | 采样覆盖 UTC | 父多边形面积重叠 | 档案级历史 AIS |
|---|---|---:|---|
| 22 | 05:00:16.046440–05:00:16.882236 | 85.2955% | 未获得 |
| 25 | 05:00:18.804710–05:00:19.640506 | 85.2142% | 未获得 |
| 31 | 05:00:24.321266–05:00:25.157062 | 85.0971% | 未获得 |

采样终点沿用已有公开覆盖回执中的 PRI 推算。匹配时间窗定义为每组采样中点前后 30、60、180 秒，直接时窗为该组首尾之间。丹麦历史大文件在本轮未重读。

## 新挪威场景 2021 年 7 月 30 日

- 已确认 ESA 公开 RFInject Sentinel-1B **VH** 目录 `s1b-iw-raw-s-vh-20210730t163839-20210730t163912-028026-0357e5.zarr`。归属母产品 `S1B_IW_RAW__0SDV_20210730T163839_20210730T163912_028026_0357E5_D14F`，文件名时间范围 **16:38:39–16:39:12 UTC**。官方存储网页列出 **37** 个原始组，`burst_0` 元数据目录包含 `echo`。NASA CMR/ASF 区域和时段查询得到 **39** 个 VH SLC burst 候选，代表条目 `S1_374119_IW1_20210730T163839_VH_6909-BURST` 等。记录了目录时钟和边界。尚未逐组核配雷达 PRI、确认可建图的 RD 有效海域或读取回波。命令行匿名 bucket API 当次连接超时，目录和 `echo` 链接分别由官方网页复核。 [ESA 原始组清单](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1b-iw-raw-s-vh-20210730t163839-20210730t163912-028026-0357e5.zarr?direction=desc) · [第 0 组 echo 清单入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1b-iw-raw-s-vh-20210730t163839-20210730t163912-028026-0357e5.zarr/burst_0?direction=desc) · [NASA CMR/ASF 同时段目录](https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2709161906-ASF&temporal=2021-07-30T16%3A38%3A39Z%2C2021-07-30T16%3A39%3A12Z&bounding_box=9%2C63%2C16.5%2C66&page_size=150)
- Kystverket 的同步匿名查询覆盖 **9–16.5°E、63–66°N**，请求 **2021-07-30 16:35–16:43 UTC**。HTTP 200 和 `success=true` 同时返回空行。官方响应头说明迁移期间只提供 2026-01-01 及之后的派生轨迹点，且部分船被隐去。用官方示例中的 2026-01-01 **10:00–14:00 UTC** 和原示例范围做阳性控制，获得 **116** 条有效定位，返回时间范围为 11:21:09–13:12:34 UTC。当天查询和更近期的若干短时请求返回空响应或超时，细节见回执。2021 年候选仍缺同日独立参考，不能作船舶缺失证据，也未进入已验收留出集。HAIS 区域数据另有电子邮件交付方式，本轮没有提交订单。 [Kystverket 同步接口规范](https://kystdatahuset.kystverket.no/ws/swagger/v1/swagger.json) · [HAIS 交付说明](https://hais.kystverket.no/)

## 复核范围

只固化匿名合计、公开目录元数据和查询脚本。未存任何船舶级行、标识或位置，未下载雷达回波，未计算检测指标，未更动原实验。该挪威场景可在有同日参考时继续做工程留出验证。两项核验目前都缺全覆盖参考，结论用于接入决策和限定证据范围。

