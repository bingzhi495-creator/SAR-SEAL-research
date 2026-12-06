# 挪威 06685C 的独立船载历史位置与民用参照

**一条既有 AIS 位置参照获得同期年度民用船型证据，登记为水产养殖支持船。** 两套公开船载定位档案均未在 2024 年 3 月 11 日的实测 Sentinel‑1 RD 范围补入新的同期船位。挪威海岸管理局四条 AIS 参照沿用原锁定的 14,478 个水格和 904.875 km² 条件域。本次沿用原检测阈值。 [原盲测与历史参照](../norway_06685c_blind_OS_CFAR/RESULTS_ZH.md)

| 船载档案 | 按日实际读取的有效位置 | 第 30 组 ASF 足迹内同日位置 | 第 33 组 ASF 足迹内同日位置 | 两组各自 ±180 秒直接位置及双侧插值 |
| --- | ---: | ---: | ---: | ---: |
| Copernicus Marine 北极及西北欧洲陆架 `FB` 月档 | 2,786 | 0 | 0 | 0 |
| NIVA Norbjørn 岸端接收的船载传感器档案 | 723 | 0 | 0 | 0 |

原始包头时钟为 15:43:44.956383–15:43:45.776360 与 15:43:47.714668–15:43:48.534645 UTC。直接记录同时受时钟及对应 ASF 轮廓约束。双侧插值使用同一 NetCDF 文件中的时间、位置，筛除冲突并限制端点平均速度。完整日期及扩展时窗均未给出轮廓内参照，因此没有增加可进入更窄水格及 64 脉冲窗的船位。 [第 30 组 ASF](https://cmr.earthdata.nasa.gov/search/concepts/G2893285837-ASF.html) · [第 33 组 ASF](https://cmr.earthdata.nasa.gov/search/concepts/G2893286673-ASF.html) · [原固定范围](PROTOCOL_ZH.md)

两个 Copernicus Marine 公开月目录都完整返回，合计 6 个发布对象、**1,860,654 B**，按内容 SHA‑256 去除两个重复对象后得到 4 个独立内容文件、73,619 条有有限时间与位置的月记录。目标日期的 2,786 条记录同时符合来源定义的时间与位置质量条件。前后 180 秒内质量合格的船载点距两组轮廓最近约 1,744、1,758 km。 [北极产品](https://doi.org/10.48670/moi-00031) · [西北欧洲陆架产品](https://doi.org/10.48670/moi-00045) · [匿名月档回执](cmems_result.json)

NIVA 的 Norbjørn 数据通过官方 OPeNDAP 提供。59 个连续数组切片完整解码 **700,575** 项时间值，总计 **8,414,391 B**，覆盖 2023-01-05 至 2026-12-04。重新核对切片计划前后的数组声明，一致。只下载目标日期对应的时间及经纬度，共 **24,724 B、723 条有限点位**。此发布数组没有单独位置质量字段，以上点位只经过时间和数值检查。两次过境前后各 180 秒内没有该船报告。NIVA 目录里的同地航线 Richard With 公开近实时序列标出的资料起始为 2026 年。 [NIVA 公共目录](https://data.niva.no/ferrybox-data-catalog) · [Norbjørn OPeNDAP](https://thredds.niva.no/thredds/dodsC/datasets/nrt/norbjoern.nc.html) · [Richard With 元数据](https://thredds.niva.no/thredds/dodsC/datasets/nrt/richard_with.nc.das) · [匿名船载时间检查](niva_result.json)

这些查询能验证已发布船载档案的覆盖缺口，未覆盖的船只及未关联报警仍保持未知。恢复的范围、雷达信号和全部海上目标仍按原证据等级处理，正式工程的查准率、召回率与误报密度继续未评分。只发布方法、来源与聚合回执，未保存轨迹、逐船位置、第三方文件或雷达原始数据。

## 同年船籍对原 AIS 位置参照的核验

复算原两组物理水格、历史开发域及首、中、尾 64 脉冲时钟，重新核出 **1 次和 4 次**位置接触，跨组去重为 **4**。匿名 Kystverket 年度船籍接口返回 **5** 条年度登记记录，其中 **1** 个既有 AIS 键得到非空且一致的 `ShiptypeLevel5`，登记原文为 `Fish Farm Support Vessel`，可用于支持民用船型身份。另三个既有位置的船型字段未获得同等历史记录。当天 AIS 静态消息接口返回 0 条，两个当前船册接口均要求授权。本结果为历史 AIS 与同年度船籍匹配，对原盲测报警仍未作逐目标重配，也没有把新增船型证据作为新增一艘船。 [Kystverket 公开 API 规范](https://kystdatahuset.kystverket.no/ws/swagger/index.html) · [Kystverket 船籍来源与分类方法](https://www.kystverket.no/contentassets/b89ed30e45a5488189612722f8239a1a/method-description-maru_rev.0.pdf/download#page=26) · [年度船型匿名回执](static_result.json)
