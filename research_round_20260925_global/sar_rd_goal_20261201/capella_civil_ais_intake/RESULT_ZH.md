# Capella 原始雷达与独立民船 AIS 的公开同景核查

补充。三景的独立 AIS 检验现均按 CPHD/GEC 交集和轨道对齐后发射时间完成。Charleston 9 月 14 日扩框 7 条均不满足任何时间组。Savannah 10 月 4 日扩框 10 条中，1 艘在中心 ±30 秒直接报位，两侧各 ±60 秒可插值 1 艘，两侧各 ±120 秒可插值 3 艘，实际发射段直接报位为零。这两次过境的雷达检测尚未评分。[三景复读汇总](registered_reference.json)

**Charleston 2024-09-06 14:25 UTC 可用于少量有独立船位的研发复验。** 在 CPHD 与 GEC 足迹交集内，实际解码的 NOAA 衍生公开日成员提供 1 艘采集中心前后 30 秒内直接报位的民船，以及 3 艘可由采集中心两侧各 120 秒内报位插值的民船。使用轨道对齐后的实际发射时段，区间内直接报位和两侧各 60 秒内插值均为 0。一艘可同时落入直接报位与插值规则，保留两类独立计数。同港上午另一景以名义足迹和时钟扩框取到 16 条报位，各项合格计数为 0。[下午 CPHD 条目](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2024/capella-open-data-2024-09/capella-open-data-2024-09-06/CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519/CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519.json) · [发布数据](https://zenodo.org/records/22169952) · [范围与计数](screen_observations.json)

| 场景 | 轨道对齐后的发射 UTC | CPHD 与 GEC 名义足迹交集 | 留出发射位置最大残差 |
| --- | --- | ---: | ---: |
| Charleston 2024-09-06 | 14:25:01.110229459–14:25:19.074133525 | 42.619464 km² | 0.47 mm |
| Charleston 2024-09-14 | 13:24:50.362334556–13:25:06.230190666 | 43.105554 km² | 0.81 mm |
| Savannah 2024-10-04 | 00:53:26.941484531–00:53:40.920365086 | 178.815149 km² | 4.43 mm |

三景均从发布桶匿名读取 CPHD XML、5 条 PVP 与 128 字节非零复信号探针。用同采集 GEC 地心地固轨道，仅在中间 PVP 拟合时钟偏移，并核对另 4 条 PVP。三个对齐接收时刻与 GEC 结束时刻的绝对差均小于 0.073 ms。三景合计读取 432,687 B。Charleston 下午场景同时完成名义范围与轨道对齐范围的 AIS 检验，计数一致。[轨道及读取回执](native_clock.json) · [时钟核验脚本](native_clock.py) · [对齐后船位检验](registered_reference.py)

PMEL 公共 API 在同一 Charleston 下午场景的扩框和中心前后 180 秒返回 3 条报位，严格民船检查为 0。它与面向 15 个美国港群、以货船和油轮为主的作者衍生档是不同采样产品。可连接的另外 6 景也没有合格民船报位。其它请求的网络超时保持未测。作者档采用匿名 HTTP206 读取精确 ZIP 成员。初次端点仅解码 9 月 6 日，后续校正读取覆盖上述三景。无 AIS 的候选仍是未知身份。后续若以 NOAA 海图与 USCG 同期航海通告构造固定人工物对照，需核定结构当时确实存在，并检查对应雷达回波。当前结果没有整景召回率、误警率或已核实非船分母。[PMEL 数据文档](https://data.pmel.noaa.gov/pmel/erddap/info/AIS2024_AIS/index.html) · [NOAA 海图](https://nauticalcharts.noaa.gov/charts/noaa-enc.html) · [同期 USCG 航海通告](https://www.navcen.uscg.gov/sites/default/files/pdf/lnms/lnm07362024.pdf) · [分区复现脚本](author_paired.py)

目录筛查读取 1,098 个 2021–2025 Capella CPHD 公开 STAC 条目，另一个请求超时。从 1,175 个产品的全类别目录检索，能发现按用途标注的 Maritime 子目录未集中列出的港区覆盖。威尼斯 2024-08-16 的公开 Capella CPHD 核验实读，意大利 CNR AIS 文件列表实际止于 2024-06-22，独立渔船传感器库 AdriFOOS 在成像短窗和同日足迹外接矩形内均明确无匹配。这两源不能为威尼斯这一景提供船位参考。[Capella CPHD 全产品目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-product-type/capella-open-data-cphd/collection.json) · [意大利 CNR AIS 文件索引](https://erddap.ve.ismar.cnr.it/erddap/tabledap/ASIHUBDATA.html) · [AdriFOOS](https://data-nautilos-h2020.eu/erddap/info/Adrifoos_FV/index.json)
