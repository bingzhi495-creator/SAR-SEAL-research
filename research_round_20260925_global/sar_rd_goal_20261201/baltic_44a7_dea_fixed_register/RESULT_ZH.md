# 丹麦 44A7 实扫海域的独立固定目标登记核查

在 Sentinel‑1A 44A7 的第 1、4 组 **9,673 个已实扫 250 m 海格，604.5625 km²** 的并集中，所查的风机、海洋观测站均没有进入海格或距其边界 500 m 内。两组逐格重建的并集与原普通几何的逐格构成一致，其中两组重复 239 格。以 EPSG:25833 量算登记点到海格多边形边缘的距离。 [已有实扫并集](../baltic_engineering_exposure_update/RESULT_ZH.md) · [本轮公开请求回执](receipt.json)

| 独立来源 | 时间条件与实际读数 | 到实扫海格最近距离 |
| --- | --- | ---: |
| 丹麦能源署现行、历史风机登记 | 实读两个工作簿共 3,859,593 字节。现行表含 736 条海上风机记录，按 2024-10-26 的并网日期、退役日期及坐标保留 663 条。历史表另有 14 条海上记录，当日均不满足在役筛选。 | 138.154 km |
| 瑞典 Vindbrukskollen 公开风机点 | 查询覆盖整个实扫范围及 500 m 外围的矩形，返回 1 个审批处理中点位。按建成状态及日期筛选后为 0。 | 无合格点 |
| 丹麦 DMI 海洋站 | 查询了目录第 1 页及下一页，共 233 条登记，按观测日运转区间保留 138 处独立位置。在覆盖实扫范围的矩形和 05:05:41–05:11:42 UTC 另查实际观测，返回 0 行。 | 26.042 km |
| 瑞典 SMHI 波高站 | 波高目录公开返回 33 条，观测时刻在登记期内且标记为非移动的 5 处。 | 238.422 km |

丹麦能源署的坐标说明采用 EUREF89 UTM 32，Bornholm 例外使用 UTM 33。本轮按表内地区判断为 UTM 32 的丹麦风机，另将其强制解释为 UTM 33，最近距离仍有 40.117 km。瑞典风机结论限于被查空间和公开点图层。DMI 和 SMHI 结论限于这两个海洋观测目录。 [丹麦能源署原始表与投影字典](https://ens.dk/analyser-og-statistik/data-oversigt-over-energisektoren) · [瑞典能源署登记说明](https://www.energimyndigheten.se/energisystem-och-analys/elproduktion/vindkraft/vindbrukskollen/) · [DMI 接口](https://www.dmi.dk/friedata/dokumentation/apis/oceanographic-observation-and-tidewater-api) · [SMHI 波高目录](https://opendata-download-ocobs.smhi.se/api/version/1.0/parameter/1.json)

这些来源缩小了当前非船目标的候选来源范围。本轮未获得能判定既有告警类别的固定物对照，实扫海格中的航行船只和其他散射体仍待核实，**新增可计入工程误报密度的面积为 0 km²**。没有读取 AIS、告警或原始回波。工作簿及服务返回仅在内存读取，交付保留摘要与复算代码。 [预定面积与误报口径](../baltic_engineering_exposure_update/RESULT_ZH.md)

运行 `python -B verify.py` 离线核对面积和回执。在安装 openpyxl、pyproj、requests、shapely 的环境，用 `python -B study.py GEOMETRY_JSON GROUP_MASKS_JSON NEW_RECEIPT_JSON` 从官方入口重读，输入为已有普通海格文件。目录可能随机构更新。