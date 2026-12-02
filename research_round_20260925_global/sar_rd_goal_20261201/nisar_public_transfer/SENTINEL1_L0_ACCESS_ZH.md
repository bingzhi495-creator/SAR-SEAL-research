# Sentinel-1 海事 Level-0 公开入口与准入核验

2026 年 12 月 3 日。已经确认机构公开标准 Level-0 目录及少数真实回波样例。尚未在这些匿名样例中确认可新增的完整民用船舶评价航次。以下记录产品和档案访问状态，未下载回波或船舶文件。

## 匿名样例与正式档案

| 入口 | 实测格式与模式 | 匿名访问证据和范围 |
|---|---|---|
| ESA SAR-MPC 2020-06-08 | S1A IW 双极化标准 SAFE 和已解码复数 TIFF，尾号 A50C | [公开 ZIP](https://sar-mpc.eu/files/S1A_RAW_Decoding_sample_20200608.zip) 匿名 HEAD 200，15,280,586,762 B，响应声明支持字节范围。ASF 目录定位于亚马孙内陆，未找到合格海事参考。 |
| ESA SAR-MPC 2020-06-15 | S1B S3 双极化标准 SAFE 和已解码复数 TIFF，尾号 F3E6 | [公开 ZIP](https://sar-mpc.eu/files/S1B_RAW_Decoding_sample_20200615.zip) 匿名 HEAD 200，17,704,147,508 B，响应声明支持字节范围。ASF 目录定位于南印度洋，未核到同次船舶档案。 |
| ESA SentiWiki 2026 样例 | S1A S5 2026-03-11，尾号 D98B，圣赫勒拿岛。S1C IW 2026-03-12，尾号 D0EB，乍得湖区域。原始 SAFE 与解码复数二进制流均列入说明。 | [官方附件](https://sentiwiki.copernicus.eu/__attachments/a_f572669102367ee701c9d0dcb7a31856f75b36aa896a0d49719b6b6faafd27bb/DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip) 匿名 HEAD 200。请求末尾 65,557 字节得到 HTTP 200，未给出范围响应，随即关闭。MPC 页所列另一个附件地址 HEAD 404。圣赫勒拿仅有靠泊计划可参考，缺过境时刻船位。 |
| NASA ASF 和 Copernicus 标准入库 | 同一 S1C IW 原始样例有两套机构目录。ASF 归档记录约 1.51 GB，Copernicus 目录记载约 1.55 GB。 | ASF 公共搜索返回相同产品，匿名 RAW 文件 HEAD 403。Copernicus [实际目录项](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(2e87c1cd-5d3e-4c6d-b92d-f6366c34bd5e)) 可查询，下载路径 HEAD 405，请求首字节的匿名 GET 返回 HTTP 401。ASF 官方指南要求 Earthdata Login，CDSE 正常下载要求官方用户访问。 |

[MPC 样例主页](https://sar-mpc.eu/test-data-sets/) · [官方两版解码资料](https://sentiwiki.copernicus.eu/web/s1-documents) · [ASF 下载说明](https://docs.asf.alaska.edu/api/basics/) · [Copernicus 产品与可用方式](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1)

ESA EOPF 产品规范包括 Level-0 Zarr，并另有处理器开发用样例的说明。直接查询 [Explorer 公开集合](https://api.explorer.eopf.copernicus.eu/stac/collections) 和 [EODC 公开集合](https://stac.core.eopf.eodc.eu/collections)，本轮 Sentinel-1 条目均为 GRD、RTC、SLC 或 OCN。CSC 处理器发布服务的验证测试数据包需向 ESA 注册。由此两条路线尚未取得匿名雷达回波。[EOPF Level-0 规范](https://l0.pages.eopf.copernicus.eu/l0/1.2.0/icd.html) · [CSC 发布服务说明](https://sentinelprocessors.copernicus.eu/)

## 有官方同日 AIS 的新海域候选

ESA 与 Aresys 的论文附表 A1 列出以下 Sentinel-1C 条带原始包。仪器在这些特殊观测中保留未经过常规有损量化的复数回波。产品起点和尾号来自原作者，结束时间、共同有效海面与同期合格船数须用实际产品复核。下表 NOAA 日文件用匿名 HEAD 核验，国家日档可领取的证据不等于过境参考已完成。[原论文、附表与访问声明](https://doi.org/10.3390/rs18213682) · [NOAA 2025 年 AIS 说明](https://www.fisheries.noaa.gov/inport/item/77594)

| 民用研究海域 | 作者记录的 UTC 起点、模式和标识 | NOAA 官方同日点档 |
|---|---|---|
| 休斯敦航道周边 | 2025-04-07 00:25:39，S6-DV，0C77 | [HTTP 200，223,790,352 B](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-04-07.csv.zst) |
| 西雅图海域 | 2025-04-10 14:28:40，S2-DV，B783 | [HTTP 200，237,006,750 B](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-04-10.csv.zst) |
| 路易斯安那近海 | 2025-04-11 11:57:24，S4-DH，2B9F | [HTTP 200，250,689,757 B](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-04-11.csv.zst) |
| 纽约港周边 | 2025-04-12 10:56:45，S6-DV，CA7E | [HTTP 200，225,110,668 B](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-04-12.csv.zst) |
| 旧金山海域 | 2025-04-14 01:58:29，S2-DH，D294 | [HTTP 200，227,325,303 B](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-04-14.csv.zst) |

作者指定 CDSE 的 `eodata/Sentinel-1/SAR/S1CD_Uncompressed/` 专用路径，要求注册账户与有效 S3 凭据。匿名前缀请求返回 HTTP 403，以附表时间和尾号查询标准 OData 目录未找到上述五个特殊包。DV 为 VV/VH，DH 为 HH/HV。路易斯安那沿海另有可独立核验安装和拆除日期的 BSEE 设施登记，实际设施与回波支持的交集仍需复核。NOAA 开放海岸广播档约按一分钟抽样，缺测船与固定散射体需独立区分。[CDSE S3 官方说明](https://documentation.dataspace.copernicus.eu/APIs/S3.html) · [Sentinel-1 产品命名](https://sentiwiki.copernicus.eu/web/s1-products) · [NOAA AccessAIS](https://coast.noaa.gov/accessais/) · [BSEE 字段说明](https://www.data.bsee.gov/Platform/PlatformStructures/FieldDefinitions.aspx)