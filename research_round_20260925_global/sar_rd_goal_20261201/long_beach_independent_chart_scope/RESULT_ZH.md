# 长滩两次 RD 观测的官方民用航标核验

对 2025 年 2 月 2 日和 8 月 16 日两次长滩 Umbra 实测，各自在发布方约 25 km² 的名义足迹内找到 **3 处**同时通过 USCG 年版交叉和 NOAA 航图空间核验的民用固定助航设施，两景可以覆盖相同设施。2 月短孔径的 **11.446088 km²** 共同模型水面中包含 **2 处**，对应 19,881 个原规则分析格。现有证据支持把这些点作为后续盲测的有限背景参照。当天运行状态、实际散射归因和整片水域报警身份仍待核实。[回执](results.json) · [2 月真实 PVP 及 AIS](../long_beach_feb02_official_ais_all_types/RESULT_ZH.md) · [8 月真实 PVP 及 AIS](../long_beach_aug16_official_references/RESULT_ZH.md)

| 日期及范围 | 2025 年登记固定设施 | 2025 年登记浮标 | 通过两版登记和 NOAA 邻近检查的固定设施 | 通过两版登记和 NOAA 邻近检查的浮标 |
| --- | ---: | ---: | ---: | ---: |
| 2 月 2 日名义足迹 | 9 | 6 | 3 | 0 |
| 2 月 2 日共同模型水面 | 4 | 6 | 2 | 0 |
| 8 月 16 日名义足迹 | 9 | 6 | 3 | 0 |

年表采用 2024 和 2025 两版相同登记编号、经大小写归一的名称、同结构类别和距离不超过 15 m。航图采用七个 NOAA 港区点层，并要求来源日期完整且不晚于雷达采集日。在符合平台类型的图层记录中，检查是否存在距年表位置不超过 15 m 的点。两景符合者的最大全部最近位置差为 **11.523 m**。跨产品的位置差用于核对登记一致性，其本身无法量化当时的雷达几何误差。2025 年另登记的浮标在本次匹配规则下缺少跨版支持。对 8 月使用名义足迹，暂未重新计算其共同搜索域。[USCG 2024 第 84 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V6_2024.pdf#page=84) · [2024 第 85 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V6_2024.pdf#page=85) · [USCG 2025 第 20 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V6_2025.pdf#page=20) · [2025 第 21 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V6_2025.pdf#page=21) · [NOAA ENC 海港图层](https://gis.charttools.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer)

## AIS 和独立船位的可得性

- 两份 NOAA AIS 官方日档各实读 128 B，确认 HTTP 206、完整对象大小及 Zstandard 文件头。既有全天读档分别得到前后各 120 秒的 9 和 5 条共同搜索域内插值参照，实际发射窗内分别 0 和 1 条直接报位。两次测量和日档获取已核实。未收到 AIS 的船、不能配对的警报及全部无船空间仍待独立验证。[NOAA 2025 数据说明](https://www.fisheries.noaa.gov/inport/item/77594) · [2 月官方文件](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-02-02.csv.zst) · [8 月官方文件](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-08-16.csv.zst)
- Smithsonian 与 USCG 的 NBIC 数据目录说明，来源包括实际提交的压舱水报告。项目介绍指明抵达日期与港口，未确认可提供逐秒经纬度及完整海面覆盖。本机匿名访问其数据库入口发生 HTTP 403 或连接超时，发布方也要求下载前同意数据使用条件，未取个体数据。南加州船舶交流机构的独立实到和移泊报告可提供泊位或锚地线索，当前仅核读其公开说明。对齐港务外部记录时，8 月这次 06:13 UTC 对应长滩当地 8 月 15 日 23:13，须使用当地日界。[NBIC 数据库](https://nbic.si.edu/database/) · [Smithsonian 项目](https://serc.si.edu/research/projects/national-ballast-information-clearinghouse) · [Marine Exchange 报告目录](https://mxsocal.org/mx-reporting/)
- 既有 RFInject 普通目录的美国临海筛查没有可直接匹配此 NOAA 海岸站组合的母景。两次长滩采集也属于 Umbra X 波段 CPHD，适合辅助检查外部平台空间背景。本次增加的正式船真值 **0 条**、工程验收覆盖 **0 km²**。查准率、召回率和整景误报预算保留未评分。[普通目录历史筛查](../labrador_sep2022_independent_nav/RESULT_ZH.md) · [2 月发行方采集清单](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/2619f454-5271-4a4a-ad15-a79d301e88f4/2025-02-02-17-10-12_UMBRA-05/2025-02-02-17-10-12_UMBRA-05.stac.v2.json) · [8 月发行方采集清单](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/3cdd6b5c-3ea7-4835-934f-a680416838a7/2025-08-16-06-13-06_UMBRA-10/2025-08-16-06-13-06_UMBRA-10.stac.v2.json)

## 复算

在相邻公开脚本和原 2024 Census 水面多边形缓存可用时运行 `python -B probe.py GEODESY_DEPENDENCY_PATH`。原入口以公开 CPHD 头、XML 和 PVP 重算 2 月共同模型水面，未请求信号块或读取报警。两份官方 Light List 共实读 8,034,968 B，十四份 NOAA 航图查询共实读 31,069 B，所有原始记录均仅存在于进程内存。公开回执仅含名单类别的计数、检验距离、来源及版本摘要。2024 与 2025 两份 PDF 布局不同，程序分别按版识别表格列。NOAA ENC 是可变服务，复跑查询返回值仍取决于当时服务器版本。[复算脚本](probe.py) · [核验回执](verification.json)
