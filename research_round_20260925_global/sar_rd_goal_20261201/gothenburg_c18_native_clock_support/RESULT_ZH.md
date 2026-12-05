# 哥德堡同次采集的时钟核对与实测覆盖

2026-12-05 实测。Capella C18 对哥德堡的单次 X 波段 HH 民用港域采集，在 SICD 内嵌时间标记及同次轨迹对照下支持 UTC 06:11:40 开始的参考时钟。邻近民用渡轮泊位的两处固定海图水域均取得商业同源聚焦图有效像元与原生波形距离支持。独立船体位置及全水域检测评分保持待验证。

## 实测时钟

- 官方目录中 CPHD、GEC、GEO、SICD、SIDD、SLC 共六个产品具有相同 collect ID。CPHD STAC 起点为 2026-11-21 06:11:40.266476 UTC，正式 SICD 的 NITF 图像段记录 06:11:40。直接从实际 8.27 GB SICD 文件末端限读取得内嵌 XML，其 CollectStart 为 06:11:40.269611741 UTC，CollectDuration 为 59.999820441 秒。SIDD 内嵌 XML 的采集字段为 06:12:04.571017 UTC 和 11.4322416 秒，对应较短的聚焦时段。CPHD 自身 XML 声明 CollectionStart 为 06:12:40 UTC，与 SICD 内嵌字段相差约 59.730389 秒。 [Capella 官方开放目录](https://capella-open-data.s3.us-west-2.amazonaws.com/index.html) [Capella 产品格式说明](https://support.capellaspace.com/hubfs/CE%20Team/Capella_Space_SAR_Products_Format_Specification_v1.8.pdf)
- 从首、中、末及三段孔径附近取得 11 条独立字节范围的 CPHD PVP。以 PVP 发射和接收时间的均值为自变量，SICD ARP 多项式所得 ECEF 位置与 PVP 收发位置均值相差 0.019–0.079 米。将 CPHD XML 声明的较晚 UTC 起点直接套入同一模型时，唯一仍处在 SICD 有效时间范围的样本已相差约 455.624 千米。其余十个相对位置转换落在 SICD 时间范围外。内部时间解释由真实数据交叉支持，对外部独立地面时钟的校准仍待验证。本次沿用前次保守筛查，保留覆盖两套时标的官方港靠区间。 [NGA SarPy 的 CPHD 时间解释](https://sarpy.readthedocs.io/en/stable/io/phase_history/cphd1_elements/global.html)

## 固定水域的实测支持

- 沿用上轮独立海图事先确定的 Masthuggskajen 两处水域。GEO 原生 GeoTIFF 的 WGS84 UTM 32N 仿射和 0.25976 米像元间距直接由头部核验。在固定 2 米网格检验 2018 年海图区域的 478 点与 2026 年海图区域的 484 点，分别读取 2 和 4 个原生瓦片。所有 962 个网格点都有有效非零像元。这里测量的是水域覆盖。 [瑞典海事局 Ufs 13467](https://ufs.sjofartsverket.se/pdf/2018/723EN.pdf#page=9) [瑞典海事局 Ufs 20456](https://ufs.sjofartsverket.se/en/Current/NoticeDetails?from=products&notice=20456)
- 在原生 CPHD 的约 10%、50%、90% 相对孔径位置分别读三个完整距离频率行。314,928 个大端 CI4 复数均为非零。11 条 PVP 的每行存储频率跨度为 600 MHz。利用实际收发位置与参考点，计算海图多边形顶点及中心相对参考点的双程时延。按 −20、0、20、40、60 米椭球高作敏感性检查，55 个位置与高度组合在 11 条 PVP 中均落入各自记录的 TOA 窗，最小余量 5.10 微秒。高度是预定的测试网格，实际水位未独立测量。结论限于指定位置的距离支持与同源聚焦成像覆盖。距离频率取样尚不足以给渡轮生成独立标签或对连续孔径逐点验收。

## 同期独立图像复核

Copernicus Sentinel-2 和 USGS Landsat Level-1 公开目录在 06:11–06:14 UTC 的目标位置窗口均返回零条。Sentinel-2 扩展到 11 月 20–23 日后返回 16 个产品，最近的目录观测起点是当日 10:32:51.024 UTC，比 SICD 采集相隔约 4 小时 21 分。瑞典哥德堡路况摄像官方服务说明其不归档摄像图片。前次港方业务记录继续提供一个民用渡轮泊位级时间参考。同期独立船体像素、掩膜、完整船表和可供 precision/recall 评分的覆盖分母均待获得。 [Copernicus 官方目录 API](https://documentation.dataspace.copernicus.eu/APIs/OData.html) [USGS Landsat 官方目录](https://landsatlook.usgs.gov/stac-server/) [哥德堡路况摄像服务说明](https://trafiken.nu/goteborg/vanliga-fragor/)

执行 `python -B probe.py` 可重测。依赖 requests、NumPy、Shapely 2、pyproj、tifffile。最终复现收到约 4.72 MB 受限公开响应，所有图像、相位历史数据与业务源数据均在内存处理。发布记录只包括来源、受限响应哈希和聚合数值。

