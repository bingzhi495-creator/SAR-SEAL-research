# 丹麦两次过境的公开参考完整性核查

2024-04-03 与 2024-10-26 的原始雷达复放可用丹麦官方 AIS 验证一批有记录的民用船。原有纳入数分别为 34 与 14 艘，实际搜索面积分别为 9,662.00 与 5,615.08 km²。此次查到可直接查询的独立潮位记录，也核实了 4 月名义成像范围内的三处历史风电场，但三处均在本次实际搜索区域之外。在核查的开放目录中，尚未找到能补齐两次过境船舶或给出整景误警率的独立参考。[原有覆盖核查](../denmark_route_footprint/RESULT_ZH.md)

## 实际核查结果

| 项目 | 2024-04-03 | 2024-10-26 |
|---|---|---|
| Sentinel-1 RAW UTC 名义起止 | 05:24:34–05:25:07 | 05:08:38–05:09:10 |
| 丹麦气象局实测水位 | 名义范围内的 Drogden Fyr 在 05:20、05:30 为 43、44 cm，Dragør Havn 同时段均为 42 cm | 名义范围内的丹麦海洋站目录检索返回 0 站。范围外的 Bornholm Tejn Havn 在 05:00、05:10 都为 8 cm，仅用于区域背景 |
| Sentinel-2 L2A 与 Landsat Collection 2 L2 | ±30 min 和 ±4 h 均为 0 个相交项目。±8 h 有 12 个，最近为 Landsat 9 约晚 4 h 30 min，整景云量字段 100% | ±30 min 和 ±4 h 均为 0 个相交项目。±8 h 有 11 个，最近为 Sentinel-2B 约晚 4 h 56 min，整块云量字段约 98.7% |
| 官方海上风电记录 | 三处已投运设施的园区多边形完整位于名义 RAW 多边形内。三处均未进入实际搜索支持 | 目录筛出 23 条相交点记录和 6 条相交园区面记录，所查修订版中处于 `Production` 的记录为 0 |

海面水位值采用丹麦 DVR90 垂直基准。若后续要检验潮间带或防波堤反射，还需要同一高程基准的岸线、地形或结构资料。单个潮位站无法证明某段水面无船。光学云量是产品元数据，并非实际水面云掩膜。两种光学目录中最近一次命中与 SAR 相隔数小时，因此不能用于对运动船舶做同刻匹配。[DMI 海洋观测变量](https://www.dmi.dk/friedata/dokumentation/oceanographic-observations-data) [DMI 查询接口](https://www.dmi.dk/friedata/dokumentation/apis/oceanographic-observation-and-tidewater-api) [Earth Search 目录](https://earth-search.aws.element84.com/v1)

### 4 月固定设施与普通候选库的空间交集

采用 EMODnet 的园区面和其 WFS 原生输出的 EPSG:32633 坐标。三个设施均经厂方或主管部门证实在 2024 年之前投运。Avedøre Holme 为岸边设施，归因时需留意岸线混合回波。三处园区只有面级外边界，尚未匹配到每台风机或雷达散射中心。[EMODnet Human Activities Wind Farms](https://emodnet.ec.europa.eu/geonetwork/srv/api/records/8201070b-4b0b-4d54-8910-abcea5dce57f) [丹麦能源署投运目录](https://ens.dk/energikilder/etablerede-havvindmoelleparker) [Vattenfall Lillgrund](https://powerplants.vattenfall.com/lillgrund/) [瑞典能源署 2007 年度统计](https://www.energimyndigheten.se/globalassets/statistik/officiell-statistik/statistikprodukter/vindkraftsstatistik/vindkraftsstatistik-2007.pdf#page=13)

| 设施 | 园区面积 km² | 240 m 外环面积 km² | 搜索核心格点内／环 | 经典低预算告警内／环 | CNN 低预算告警内／环 |
|---|---:|---:|---:|---:|---:|
| Avedøre Holme | 0.342 | 0.841 | 0／0 | 0／0 | 0／0 |
| Lillgrund | 7.085 | 2.699 | 0／0 | 0／0 | 0／0 |
| Middelgrunden | 1.112 | 2.074 | 0／0 | 0／0 | 0／0 |

既有 4 月普通候选库经 SHA-256 对照公开清单一致，读取 `core`、`classic_low`、`cnn_low` 三个数组，分别有 779,514、96、96 行。以列 2、3 的投影坐标判定园区内含和 240 m 缓冲差集，园区边界计入园区。以上设施周围无被搜索格点，因此零告警表示这里欠缺测量支持，不能计作正确排除，也不能用于估计误警率。10 月风电审计仅排除了本目录中未证实投入生产的设施，不能推断海面缺少其它固定物。[公开候选库清单](../scandinavia_candidate_union/blind.json)

## AIS 漏报、身份与证据口径

- 从船出发，经广播、岸站接收、归档和项目筛选，任何环节都可能造成缺口。IMO 的 AIS 强制配备标准按吨位、航行范围和船类区分。丹麦海事部门还说明了本国渔船长度要求，以及自报信息需正确录入。静态船类、天线位置偏置、动静状态和时间字段分别存在不同误差，船型空白、报文断续、时刻偏移或附近存在多个发射端时，应单列不确定性。既有对照证明仅以 AIS 地理点直接比较 RD 峰会漏掉一部分运动船。[IMO AIS 配备规则](https://www.imo.org/en/ourwork/safety/navigation/ais.aspx) [丹麦官方 AIS 说明](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) [4 月运动位置对照](../april_motion_diagnostic/RESULT_ZH.md) [10 月运动位置对照](../october_motion_diagnostic/RESULT_ZH.md)
- 瑞典 Sjöfartsverket 的本国岸基 VHF 网可补接部分相同船只的广播。RAIS 自 2006 年 9 月 28 日归档，支持地理区域或过线记录，历史产品约每 10 秒更新。主管部门的细粒度产品提供定制有偿出口，未找到此次两次过境的匿名按时空下载。HELCOM 汇聚各国岸基接收，其公开船类图提供密度背景。多台岸站收到同一广播可以检验接收缺口，不会给未发射 AIS 的船补上真值。Baltic AIS Figshare 的七月至十月数据不涵盖 4 月，现有探查也未验证 10 月过境的精确时空覆盖或独立岸站来源。[瑞典 RAIS 档案](https://sjofartsverket.se/sv/tjanster/sjokortsprodukter/digital-data/ais-data/) [瑞典政府监测说明](https://www.havochvatten.se/overvakning-och-uppfoljning/overvakning-i-akvatisk-miljo/faktasidor/sjofart.html) [HELCOM AIS Explorer](https://maps.helcom.fi/website/AISexplorer_v2/) [Figshare 数据](https://doi.org/10.6084/m9.figshare.29062715) [既有数据准入核查](../nisar_public_transfer/ALTERNATIVES_ZH.md)
- 对 4 月 Øresund 航段，联合 SOUNDREP 可作为独立运营记录来源候选，对通过相应报告区的大型商船更有意义。公开的是报告程序，未发现所查时刻的过线或岸基雷达档案可匿名取得。丹麦统计局的港口和渡轮申报提供独立运营分类，公开的 `SKIB101` 为年粒度，而 `AIS1` 是基于 AIS 的月粒度统计。它们适合验证交通类型和季节背景，无法把分钟级个体告警归为真船或误报。[SOUNDREP 报告程序](https://sjofartsverket.se/en/services/maritime-traffic-information/soundrep/reporting-procedures/) [丹麦统计局港口申报](https://www.dst.dk/en/Statistik/dokumentation/documentationofstatistics/maritime-transport-over-danish-ports/statistical-processing) [独立渡轮申报](https://www.dst.dk/en/Statistik/dokumentation/documentationofstatistics/transport-by-ferries-and-passenger-ships) [SKIB101 表元数据](https://api.statbank.dk/v1/tableinfo/SKIB101?lang=en&format=JSON) [AIS1 表元数据](https://api.statbank.dk/v1/tableinfo/AIS1?lang=en&format=JSON)

当前两次复放可继续报告同预算下对纳入 AIS 船的关联召回和单位搜索面积告警数。船舶归类缺乏独立证据的告警应保留为未判定。误警率要求对覆盖责任区域内的船和已独立证实的非船反射有可核验的判定。此次三处固定物交集为零，因此没有新增的可裁决固定物样本。

## 复核入口与读取范围

- [ASF Search API](https://api.daac.asf.alaska.edu/services/search/param) 使用下列公开 `granule_list` 查询 `output=geojson`，平台不同分发记录按 `sceneName` 去重。RAW 是成像名义范围，项目实际范围按候选库 `core` 判定。
- Earth Search `/v1/search` 同时查 `sentinel-2-l2a,landsat-c2-l2`，提交 ASF RAW 包围盒和以表中参考时刻为中心的 UTC 区间，跟到末页后按项目 ID 去重，对返回场景多边形与名义 RAW 多边形作精确相交。表中 ±8 h 查询分别传回 268,352 和 300,696 字节的 JSON。无光学图像读取。[Earth Search STAC](https://earth-search.aws.element84.com/v1)
- DMI 的 `oceanObs/collections/station/items` 以 RAW 包围盒查询站点，再做精确几何相交。`oceanObs/collections/observation/items` 根据站号、`sealev_dvr` 和 UTC 时段查询历史点值。4 月最近两站分别为 30357 和 30361，10 月范围外站号为 32048。[DMI 观测 API](https://opendataapi.dmi.dk/v2/oceanObs/collections/observation/items)
- EMODnet WFS `GetFeature` 使用 `emodnet:windfarms` 和 `emodnet:windfarmspoly` 两层、ASF RAW 包围盒与精确相交。复放只请求三个已核准园区面，指定 `srsName=EPSG:32633` 和 `CQL_FILTER=name IN ('Avedøre Holme','Lillgrund','Middelgrunden')`。该 10,236 字节 GeoJSON 响应未保存。目录署名 CETMAR、EMODnet，许可 CC BY 4.0。数据库持续更新，当前结果对应 WFS 核查时所见的 2026-07-10 目录修订。[WFS 端点](https://ows.emodnet-humanactivities.eu/wfs) [目录版本和许可](https://emodnet.ec.europa.eu/geonetwork/srv/api/records/8201070b-4b0b-4d54-8910-abcea5dce57f)

公开 RAW 产品名为 `S1A_IW_RAW__0SDV_20240403T052434_20240403T052507_053265_0674B9_C1E0` 和 `S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7`。光学查询中心为 05:24:50 与 05:08:54 UTC。此次只读取公开地理目录、官方潮位点值和授权的普通候选库阵列，发布内容仅含汇总统计和公开来源。
