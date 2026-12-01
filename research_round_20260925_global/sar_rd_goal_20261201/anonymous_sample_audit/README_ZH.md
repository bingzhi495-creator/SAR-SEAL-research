# ESA 解码样例与独立船舶参考核查

核验日期为 2026 年 12 月 1 日。两份 2020 年样例都能匿名读到原始回波包。覆盖海洋的 2020 年样例在马里恩岛一带，波束为条带式 S3。2026 年圣赫勒拿 S5 样例有同日港务活动的线索。这两处都缺少航过时刻可定位的独立船舶标签，新增可评分航过为 **0**。

## 四个样例的证据

两个 2020 年外层 ZIP 均支持 HTTP 206。每包仅读取 84,058 字节，其中包括外层和内层 ZIP 中央目录、局部文件头及两个极化各 1,024 字节的压缩前缀。内层均出现与目录产品编号一致的 SAFE 清单，VV 和 VH 测量文件的首个仪器源包均通过 Sentinel-1 同步标记检查。此项核验覆盖文件头，完整产品的校验和、数据连续性与聚焦质量另需实测。四个产品还分别在 CDSE 和 NASA CMR 精确匹配到目录记录。[SAR MPC 官方样例](https://sar-mpc.eu/test-data-sets/) · [Sentinel-1 产品定义](https://sentiwiki.copernicus.eu/web/s1-products)

| 采集 | UTC 时间和区域 | 实际可读内容 | 对船舶验证的意义 |
|---|---|---|---|
| S1A，2020-06-08，IW | 10:13:09–10:13:42，巴西亚马孙内陆 | 原始 SAFE、VV/VH 包头 | 可核 IW 解码链。足迹不覆盖海岸与外海 |
| S1B，2020-06-15，S3 | 16:24:10–16:24:35，南印度洋爱德华王子群岛，包括马里恩岛附近 | 原始 SAFE、VV/VH 包头 | 可研究条带式海上回波。工程迁移须重新核定 S3 的时间、几何、成像及极化参数 |
| S1A，2026-03-11，S5 | 18:53:15–18:53:46，南大西洋圣赫勒拿岛 | 新版官方下载可读到本产品已解码包的文件头及 Aresys 描述符 | 同日有货船靠泊计划，过境瞬时缺少可核位置 |
| S1C，2026-03-12，IW | 04:45:59–04:46:31，乍得／乍得湖地区 | 官方技术说明及两个目录均列出；合包前缀未达此产品 | 内陆足迹；当前缺少海上标签用途 |

2026 年的旧 MPC 链接返回 404。**SentiWiki 文档库中的新链接可以匿名读取**，请求开头或末尾时均返回 HTTP 200，从包头开始传输。本次在开头读取 16 KiB，在末尾请求中读取 30 字节即关闭，两者开始的局部 ZIP 文件头相同。可直接核实圣赫勒拿已解码子包约 2.60 GB，未取得合包中央目录及两景原始测量包头。两景 CDSE 目录可查，产品下载接口均返回 401。产品完整 ID、精确起止时间、公开产品足迹边界、对象大小和访问状态见同目录 observed.json。[新版文档库](https://sentiwiki.copernicus.eu/web/document-library) · [新版合包](https://sentiwiki.copernicus.eu/__attachments/a_f572669102367ee701c9d0dcb7a31856f75b36aa896a0d49719b6b6faafd27bb/DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip) · [2026 技术说明第 13 页](https://sentiwiki.copernicus.eu/__attachments/a_ceadcd1c956d52abe584de88b7d34fc692e82361463a561c2719dad65dc9f966/COPE-GSEG-EOPG-TN-15-0005-S1-L0-Data-Decoding-Package-2026-2.0.pdf#page=13)

## 独立观测和覆盖范围

**马里恩岛。** 按 UTC 当天和略大于整个 SAFE 足迹的矩形查 NOAA NCEI Global Marine 数据，HTTP 200、0 条。同日扩大至东经 32–48 度、南纬 40–52 度后返回 137 条，已核对日期和坐标都在查询条件内。另一套 NOAA PMEL SOCAT v2025 海洋碳观测按原场景当天查询，服务明确返回匹配行数 0。两者收集的是船舶、浮标或其他平台的科学观测，区域内报告条数不等于船数。南非环境部门与岛屿相关的 Voyage 042 航次元数据列出 2020 年 5 月 13 日至 15 日，早于本次 6 月 15 日成像。[NOAA 全球海洋观测](https://www.ncei.noaa.gov/products/international-comprehensive-ocean-atmosphere-data-set) · [SOCAT 数据说明](https://data.pmel.noaa.gov/socat/erddap/info/socat_v2025_fulldata/index.html) · [南非航次目录](https://odp.saeon.ac.za/mims/catalog/10.15493/dea.mims.26052160)

Statsat 的 2020 年 6 月汇集陆基和星载 AIS，公开元数据包括 UTC 时间、船舶标识和经纬度字段。实际文件标为 restricted，公开记录接口列出 0 个可取文件。南非 OCIMS 综合船舶跟踪系统限获授权用户。这些材料可说明档案的存在，目前无法提供同航过真值。[Statsat 数据记录](https://zenodo.org/records/7415948) · [南非 OCIMS 官方说明](https://ocims.environment.gov.za/IVT)

**圣赫勒拿。** NCEI 同日同足迹矩形为 0 条，扩大区域查询为 57 条。港务局发布了同一天的靠泊计划，预计一艘货船于 3 月 10 日晚抵达、视天气于 11 日清晨靠泊。公告未给出 11 日 18:53 UTC 的实测位置、实际离泊时间或完整当班船舶清单。此记录作为下一轮核查线索保留，船舶状态标记为未知。[港务局当次公告](https://www.sainthelena.gov.sh/arrival-of-mv-karoline-20/) · [圣赫勒拿港务程序](https://www.sainthelena.gov.sh/st-helena/government/portfolios/safety-security-and-home-affairs/port-control/)

确认某艘船需要同一采集时刻的独立位置证据和可量化的定位误差。即便找到单船 AIS，仍有未装、未发送或未被接收的船只。计算整片海域的虚警密度还需要明确搜索范围、有效面积和独立复核的候选类别。这里的空查询全部按未知处理。这项核查没有增加训练、验证或保留测试样本，既有两景开发集的统计量不变。

## 复核

从本目录运行 `python probe_mpc_samples.py`，输出 observed.json。脚本匿名读取公开目录、短数据范围、海洋观测接口，并只保存聚合状态和公开产品元数据。HTTP 状态和独立观测数量随资料修订可能改变，本文列的是本次观测值。
