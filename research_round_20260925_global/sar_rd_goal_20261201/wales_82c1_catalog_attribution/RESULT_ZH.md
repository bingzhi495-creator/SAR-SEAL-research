# 威尔士 82C1 的官方航标与固定设施归因核查

对原盲检未调阈值、未扩波形窗，先冻结英国西侧 82C1 两组突发的海格、候选摘要和预设 120、240、500 m 对照半径，再与爱尔兰航标、测绘沉船、欧洲固定采油设施及风电项目四类目录交叉核查。**未取得可归因的 2020 年同期海面固定物，也没有目录位置与回波候选在 500 m 内重合。** 已有严格 −6 dB 范围的 6 个候选仍未定身份。 [读前锁](lock.json) · [匿名结果](results.json) · [原盲检](../wales_82c1_blind_water/README_ZH.md)

| 政府公开目录与对象 | 检索外接框 | 两组精确突发 | 有完整距向搜索及邻域保护 | 最严 −6 dB 支撑 | 距相同范围最近候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 爱尔兰航标（19 浮标、1 灯塔） | 20 | 10 | 0 | 0 | — |
| INFOMAR 测绘沉船 | 59 | 25 | 4 | 0 | 3.683 km |
| EMODnet 抽采设施 | 0 | 0 | 0 | 0 | — |
| EMODnet 风电项目（全部仍计划中） | 5 | 1 | 1 | 0 | 7.207 km |

四处进入距向实测范围的沉船中，三处沉没日期未能核实。余下一处沉没早于 2020 年，测绘水深 87.41 m，距最近候选 5.354 km，仅作为空间对照。其余三处可读深度的最小值为 52.7 m。风电项目点只是计划位置。现代航标登记中的十处精确突发内浮标都未进入本次实测搜索，登记不提供 2020 年当秒的锚位。水下物与计划点不具备当日海面散射源归因条件。 [Commissioners of Irish Lights 航标](https://basemap.marine.ie/arcgis/rest/services/Physical/IrishLights/FeatureServer) · [Geological Survey Ireland / Marine Institute 沉船数据](https://data.gov.ie/dataset/infomar-shipwrecks/resource/89092f33-553a-4709-beba-74bf271ddce9) · [EMODnet 抽采设施](https://ows.emodnet-humanactivities.eu/geonetwork/srv/api/records/ddbe3597-4e3f-4e74-8d31-947c4efef2e9) · [EMODnet 公开数据主题](https://www.emodnet-humanactivities.eu/)

独立重读原 15 个公开回波对象，共 2,909,093 字节。已有双时钟、三孔径的锁、检测结果和匿名候选摘要完全复现。西非此前证实的 55 条历史非船属于另一地域的海图或跨日参照，现有西非 603／603 的八脉冲实测覆盖亦不提供威尔士现场身份。删去西非历史确认集合所需的共享计费额度仍至少为 9 次，工程预算为 3 次。查准率、召回率和实际误报密度仍为空。 [西非八脉冲覆盖](../west_last_short_support/RESULT_ZH.md) · [西非核验非船与预算](../west_pair_verified_nonship_capacity/RESULT_ZH.md)

使用 `python -B study.py --ocean OCEAN_GEOJSON` 复取目录、生产资料及公开回波。使用 `python -B verify.py` 核验锁链、对象和范围计数。只保留聚合和来源摘要。
