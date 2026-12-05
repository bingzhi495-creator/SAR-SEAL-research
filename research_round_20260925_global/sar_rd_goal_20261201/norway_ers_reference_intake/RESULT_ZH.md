# 挪威 6669 过境的独立渔业作业参照

新增的挪威官方渔业日志共筛出 2024‑03‑11 的 **656 段捕捞作业、196 个匿名船舶键**。原始产品的名义足迹内无当天的作业起止测报。一个时段与雷达重合的作业，其两端连线穿过母片足迹。第 30、33 组的名义足迹都没有这样的交线或端点。这次增加了独立资料覆盖审计，同期可评分的船舶参照仍为 0。[聚合结果](receipt.json)

本轮核查 2024‑03‑11 的挪威北部 Sentinel‑1A 公开原始回波过境。既有第 30、33 组的实搜并集为 641.6043 km²。两组在 NASA CMR 分别绑定 `G2893285837‑ASF` 和 `G2893286673‑ASF`，实测首脉冲与目录起点均相差不足 1 ms。使用这两段的实测接收时段和同次 IW1 聚焦目录足迹筛查独立报位。官方聚焦足迹只作为实测有效海面的空间初筛。[既有实测](../norway_rd_search/RESULT_ZH.md) · [RAW 目录](https://cmr.earthdata.nasa.gov/search/concepts/G2893240476-ASF.html)

## 独立采集来源

渔业主管机关的 ERS/DCA 记录捕捞作业起止时刻、船载 GPS 起止点及渔获种类。作业时刻公开精度为分钟，经纬度为 WGS84，GPS 报位和日志报送时钟分别使用。DCA 以作业为单位，本次在内存按船舶、区间、两端的位置和渔具去重。报告时间处于给定前缀不保证迟报、重报和修订均已收齐。只有明确的实测端点能参加严格时刻与位置筛选，作业区间及两端连线仅作辅助筛查。渔获种数描述捕捞记录，不能推断船舶类别或海区船舶总量。数据来源署名为 Kilde: Fiskeridirektoratet。[主管机关档案及许可](https://www.fiskeridir.no/statistikk-tall-og-analyse/data-og-statistikk-om-yrkesfiske/apne-data-elektronisk-rapportering-ers)

匿名响应返回年度 ZIP 尾部 **65,536 B** 及 DCA 成员前缀 **5,000,000 B**。解码 **104,456 行**，在所读前缀内按报送时间单调排列，覆盖 2024‑01‑01 00:15 至 2024‑03‑25 02:32 UTC。3 月 11 日作业有效记录 **1,862 行**，端点秒字段有 3,722 个 `00` 及 2 个 `01`。筛查覆盖该日期已读到的报告。3 月 25 日以后可能发布的目标日迟报或修订尚未核验，全年成员未做完整 CRC 校验。[官方年度 ZIP](https://register.fiskeridir.no/vms-ers/ERS/elektronisk-rapportering-ers-2024.zip) · [协议](PROTOCOL_ZH.md)

| 筛查范围 | 当日任一端点在足迹内的作业 | 距雷达时窗 ≤15 分钟且有域内端点的匿名船舶 | 作业时段重合且两端连线穿过足迹 |
| --- | ---: | ---: | ---: |
| RAW 母片足迹 | 0 | 0 | 1 |
| IW1 第 30 组名义足迹 | 0 | 0 | 0 |
| IW1 第 33 组名义足迹 | 0 | 0 | 0 |

三处在原时窗、外扩 30 秒和外扩 180 秒也均无域内端点，15 分钟范围内可统计的渔获种类数均为 0。连线相交只说明记录的作业两端位于可能穿越该边界的位置。缺少逐时轨迹，无法在连线上的指定时刻给出实测位置。

同期对照中，ICES 七类海洋观测目录的当日和前后约三分钟查询合计 14 次，均返回 HTTP 200 和 0 条记录。NOAA 当日区域海气报告查询也返回 HTTP 200 和 0 条记录。两类目录覆盖受参与平台和作业地点限制，零回包无法判断海面是否无船。[ICES 海洋观测目录](https://ocean.ices.dk/scalar/) · [NOAA 数据服务](https://www.ncei.noaa.gov/support/access-data-service-api-user-documentation)

同日 MAREANO 项目确有作业记录。挪威海洋研究所航次日志及实测站表将其定位到约 61°N 的 Vestavind B，远离 6669 官方足迹的 68.31–70.68°N，无法关联此过境。早前用 VMS 与研究船公开航行档案进行的四次挪威过境核查仍保留原口径。[MAREANO 航次日志](https://www.hi.no/hi/nettrapporter/toktrapport-2024-11) · [地质调查站位置](https://static.ngu.no/upload/Publikasjoner/Rapporter/2025/2025_026.pdf#page=8) · [既有 VMS 核查](../norway_vessel_references/RESULT_ZH.md)

复算 `python -B audit.py <既有公开证据目录> <输出 JSON>`。程序使用 `requests`、`shapely`，仅保留取数回执与汇总。原始渔获记录、船舶标识、源坐标、雷达波形和模型打分不保存。[复算代码](audit.py)
