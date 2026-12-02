# 2025 年 1 月美国港区真实相位历史与民用参考入场

2025 年 1 月 23 日取得纽瓦克商港同次 VV 采集的复数相位历史、聚焦复图和地理编码聚焦图。按时间选取该月两个合格候选中较早的一次。该日期独立于旧纽瓦克和萨凡纳试验。按四县图绘水面计算，两次纽瓦克采集仍有 8.003 km² 重合，新增水面为 1.517 km²。[Umbra 同次目录条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Newark%20%28NY/NJ%29%2C%20United%20States/ed0ad5a7-5a39-4cfa-8d86-c83db1e51094/2025-01-23-01-31-39_UMBRA-05/2025-01-23-01-31-39_UMBRA-05.stac.v2.json)

从文件实读 CPHD 的核心标识、起始 UTC、发射时刻和 CF8 型 FX 复数样本，并在 SICD 文件内确认同名、同一 UTC 起点和图像尺寸。54,887 脉冲各有 62,500 个采样，在抽取的 128 个复数中全部实测非零。SICD 为 19,008 × 44,800。CPHD、SICD 和目录轮廓的实际共同面积为 25.0003 km²，其中官方图绘水面为 9.5193 km²。整次实际发射持续 7.604757 秒，中点为 01:31:43.803242 UTC。Umbra 开放影像采用 CC BY 4.0。[发布者开放数据与许可](https://registry.opendata.aws/umbra-open-data/) [美国人口普查局 2024 水面矢量](https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/)

| 各侧与全孔径中点的最大时间差 | 共同足迹中的参考数 | 其中在图绘水面的参考数 |
|---|---:|---:|
| 30 秒 | 0 | 0 |
| 60 秒 | 5 | 5 |
| 120 秒 | 13 | 11 |
| 完整发射期间有直接报位 | 0 | 0 |

美国官方历史 AIS 日文件为 201,726,149 压缩字节，读取从起始字节开始的 32 MiB。逐行扫描所得 **1,214,416 条完整报文**，参考位置用同一民船在中点前后的报位线性插值。60 秒规则的五个参考均为拖轮或拖带类，端点相隔 65–81 秒。120 秒水面内为十个拖轮或拖带类、一个货船类，端点相隔 65–150 秒。文件时间顺序有交错，前缀中未出现的船和后续数据均属未知。报位本身不能确认雷达像素的类别。NOAA 资料标注 CC0。[NOAA 元数据与许可](https://www.fisheries.noaa.gov/inport/item/77594) [官方当日文件](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-23.csv.zst)

加拿大交叉核验覆盖公共 RFInject 目录中的 145 次原始观测，以及加拿大渔业与海洋部目录中的 939 个现有渔业与休闲港点。2023 年 12 月 23 日有一处核心渔港落在一次 VV 观测名义足迹中，该点位于所用 Natural Earth 海洋多边形之外。目录未独立证明观测当日存在可定位、可测的水面固定目标，故该条仅保留为资料线索。该检查的范围限于联邦小型渔业与休闲港清单。[加拿大联邦数据条目及许可](https://open.canada.ca/data/dataset/262451e7-6416-47b5-8453-f31d212ea657) [官方分类图层](https://egisp.dfo-mpo.gc.ca/arcgis/rest/services/open_data_donnees_ouvertes/small_craft_harbours_en/MapServer)

后续同次短窗的海域面积、船舶参考和评分独立核算，完整前缀亦经第二套解析器重算。[短窗搜索结果](../newark_january_search/RESULT_ZH.md)
