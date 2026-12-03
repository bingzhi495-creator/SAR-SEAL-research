# 独立整海区原生 RD 的大面积公开候选

目前确认的长条带实测先例来自已用于开发的丹麦采集。两次实际搜索面积为约 9,662 和 5,615 km²，官方 AIS 能独立定位部分船，但多个其他公共来源无法补成完整的警报身份和漏船参考。它们证明可在合适的普通输入上完成大面积搜索。下列候选保留为独立资料准入记录，均未读取回波、未冻结检测输出，未进入三次正式确认。[已有实际面积和参考核查](../denmark_reference_completeness/RESULT_ZH.md)

| 候选 | 已核实的数据与时空依据 | 尚缺 |
| --- | --- | --- |
| 休斯敦 2025-01-02 Sentinel-1A IW VV/VH | ASF 与 Copernicus 独立列出同一 RAW，Copernicus 有对应 SLC。NOAA 当日档的 4 MiB 前缀产生 148,687 条完整记录。固定港湾和目录共同足迹内，100 艘目标类别船在 RAW 名义时间直接报位，85 艘在 SLC 名义时间直接报位。 | 两个官方 RAW 下载的匿名范围请求都返回 401。未实测每波束时钟、当地搜索水域及海面面积，没做身份齐全性评价。 |
| 2011 年 7 月美国普吉特湾及胡安·德富卡海峡附近 RADARSAT-1 | 加拿大官方 RAW 目录查到 7 月 1 日 ScanSAR Wide、7 月 3 日 ScanSAR Narrow 和 7 月 4 日 ScanSAR Wide 名义足迹分别约为 330,328、142,060 和 318,863 km²，均与预定海区相交。NOAA 当月 Zone 10 地理数据库的 ZIP 匿名短范围请求返回 HTTP 206，完整对象 667,657,034 字节。 | 未取得真实 CEOS L0 与同景 SLC，未读取 AIS 行。整块名义包络包含陆地与无数据区，不能作为有效搜索面积。跨传感器证据单列。 |

## 具体数据身份

休斯敦 RAW 为 `S1A_IW_RAW__0SDV_20250102T001849_20250102T001922_057258_070B29_056F.SAFE`。Copernicus RAW 和 SLC 目录分别为 `9f8e6030-2ccd-4354-a634-29890faf92c9` 与 `f6b6a27d-eeee-4f08-81ca-1a6f7aea09d9`。用已有组织方式，通过官方普通副本验证 manifest、两极化索引及测量成员，按同采集 SLC 的波束时钟和轨道锁定实际海面。100 个报位只是名义时间与足迹初筛，约一分钟的 AIS 间隔没有在名义中间前后各 30 秒提供同时两边都有点的目标。AIS 身份和沿轨偏移按现有时序级别、测量域和匹配规则处理。[已实际读取的来源与范围](../houston_public_reference/RESULT_ZH.md) · [Copernicus 下载规定](https://documentation.dataspace.copernicus.eu/APIs/OData.html#product-download)

加拿大官方 RAW 项为 2011-07-01 01:53:29 UTC `d816b0b6-b51b-4fb0-b567-a443f3e4c161`、2011-07-03 14:43:46 UTC `543f0b4e-6835-4f85-b319-c7f7c4d3b7d5` 及 2011-07-04 14:14:49 UTC `b30ffd88-0484-4592-9524-e2ae5bf8aebd`，均为 C 波段 HH。EODMS 的 RAW STAC 项只发布了当前核验的缩略图资产。官方客户端支持凭正规权限从源场景产生 CEOS L0 RAW 和 L1 SLC。7 月 4 日另有多个 Fine 约 2,830–2,852 km² 的名义帧，单帧连名义面积都小于约 2,996 km² 的零误报置信上界计算所需曝光量。未发起任何订单或传输。[官方 RAW 目录查询](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/Radarsat-1-Raw/items?bbox=-125.3,47.4,-122.5,49.1&datetime=2011-07-01T00%3A00%3A00Z%2F2011-07-31T23%3A59%3A59Z&limit=15) · [加拿大航天局数据入口](https://www.asc-csa.gc.ca/eng/satellites/radarsat1/data-access.asp) · [EODMS 官方程序](https://github.com/eodms-sgdot/eodms-cli#process) · [NOAA 月度报位档](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2011/07/Zone10_2011_07.gdb.zip)

休斯敦继续列为优先同传感器候选，加拿大为可明确识别的备选。实际验收仍用盲锁工作点、有效搜索海面、适时船位和独立身份复核。没有用目录名义面积或全体报位替代验收分母。[验收面积、查准与召回定义](../ENGINEERING_READINESS_20261203_ZH.md)
