# Savannah 2024-10-04 独立公开 AIS 参照核验

Capella C09 当次 HH 相位历史与同一采集的 GEC 元数据交集为 178.815 km²。利用同组 GEC 星历校正 CPHD 时标 +0.941484536 秒。四个留出矢量的拟合位置残差最大 0.00443 m，这一数字衡量两产品时标的一致性。修正后首、中、末发射时刻分别为 00:53:26.941484531、00:53:33.930969921、00:53:40.920365086 UTC。此阶段只有标称足迹，实际雷达可评分面积另计。[CPHD 元数据](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2024/capella-open-data-2024-10/capella-open-data-2024-10-04/CAPELLA_C09_SS_CPHD_HH_20241004005327_20241004005341/CAPELLA_C09_SS_CPHD_HH_20241004005327_20241004005341.json) · [GEC 元数据](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2024/capella-open-data-2024-10/capella-open-data-2024-10-04/CAPELLA_C09_SS_GEC_HH_20241004005327_20241004005341/CAPELLA_C09_SS_GEC_HH_20241004005327_20241004005341.json) · [已有时钟核验](../capella_civil_ais_intake/native_clock.json)

按 Charleston 预定规则，在实际共同标称足迹中筛选同身份、同类的 70–89 类货船和油轮。时间窗都用修正后的时钟，轨迹插值需双侧报位、插值位置落入共同足迹，且两报位间的弦速不大于 50 节。AIS 报告速度一致性和两端具体类型一致性另作核验。

| 独立参照口径 | 船数 | 速度（节） |
| --- | ---: | --- |
| 首末发射时刻闭区间内实际报位 | 0 | — |
| 距中心最近报位，最多 30 秒 | 1 | AIS SOG 为 0 |
| 中心前后各最多 60 秒，双侧插值 | 1 | 弦速 0.071 |
| 中心前后各最多 120 秒，双侧插值 | 3 | 弦速 0.012–0.071 |

三个非空组共三艘独立船。最近 30 秒与前后 60 秒组指向同一艘船，并均落在 120 秒组。三个宽窗参照在两端的具体 AIS 类型一致，端点报告速度均可用并满足原定的弦速一致性核验。该次采集适合近静止船的小样本排名外部检查。可用记录不足以验证运动船检测、整景召回率或误报率。

对开放档案只读取 2024-10-04 的 Parquet 日成员。校验成员 CRC32 为 `00b90d38`，日成员含 112,843 行，标明原始美国 AIS 文件 `ais-2024-10-04.csv.zst`。7 次 HTTP 206 范围请求共 1,256,759 字节，另读取 8,877 字节雷达目录元数据。参照位置只在计算进程内使用，永久文件保存匿名计数、时间、速度区间、代码及公开获取入口。[AIS 派生归档](https://zenodo.org/records/22169952) · [NOAA/BOEM Marine Cadastre 船舶交通档案](https://marinecadastre.gov/ais/) · [匿名复核结果](reference_receipt.json) · [参照程序](ais_reference.py)



