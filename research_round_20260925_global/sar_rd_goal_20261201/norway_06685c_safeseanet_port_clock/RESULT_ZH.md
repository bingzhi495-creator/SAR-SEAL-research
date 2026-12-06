# 挪威 06685C 同日港口申报与官方航摄项目

挪威海岸管理局 SafeSeaNet 的公开入口可以实读 2024-03-11 的进出港申报。核对 ASF 独立名义覆盖后，Storekorsnes 码头进入 **第 30 组**，Lillebukt 港点进入 **第 33 组**。两处官方登记点均在此前明确发布的历史开发水域外，距离各自组普通旧范围约 **350 m 和 452 m**。该距离只衡量登记点到旧水域的距离，船只实际所在位置未知。 [Kystverket 接口](https://kystdatahuset.kystverket.no/ws/swagger/index.html) · [第 30 组官方时空范围](https://cmr.earthdata.nasa.gov/search/concepts/G2893285837-ASF.html) · [第 33 组官方时空范围](https://cmr.earthdata.nasa.gov/search/concepts/G2893286673-ASF.html)

| 公开来源 | 实际读取 | 同期证据 |
| --- | --- | --- |
| SafeSeaNet 全国日聚合 | 494 进港行、504 出港行 | 日期正确，缺事件秒级时刻 |
| Storekorsnes 2024 年逐航次 | 436 进港行、408 出港行 | 目标日均为 0 |
| Lillebukt 2024 年逐航次 | 120 进港行、113 出港行 | 当日两条到港申报去重为同一船与同一预计时间 **08:00 UTC**；同键的下一条预计离港为次日 **14:00 UTC** |
| Kartverket 航摄空间项目目录 | 2024 年空间查询返回 6 项 | 发布项目的照片参考日期为 8 月 14 日、9 月 19 日和 10 月 3 日，均无 3 月 11 日匹配 |

Lillebukt 的预计到离档涵盖雷达过境时刻，但进港预计时间早约 **7 小时 44 分钟**，没有经确认的实际到离港时间、泊位、逐船坐标或港区完备船单。航摄产品只核查了目录返回的项目参考日期，逐帧时刻与海面覆盖未经核实。本轮新增可确认船舶 **0**、独立可核海面 **0 km²**，未用港口报告缺失推定无船。 [航摄机构](https://www.kartverket.no/til-lands/flyfoto) · [实际匿名聚合回执](receipt.json)

复现用 `python -B study.py ORDINARY_GEOMETRY NEW_RECEIPT_JSON`，只读先前发布用于开发水域的 `domain_30.wkb` 和 `domain_33.wkb`。依赖 Requests、Shapely 与 PyProj。只保存公开来源、计数和日期，未保留逐船身份与申报对象。

