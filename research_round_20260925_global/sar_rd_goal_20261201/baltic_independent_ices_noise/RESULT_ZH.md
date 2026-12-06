# 波罗的海 44A7 与 5996 的独立同期水声记录

从 ICES 匿名实读波兰环境监测部门的 11 个历史水声月档，共 **11,149,201 B** 和 **1,133,759 条 20 秒聚合记录**。两次 Sentinel‑1 过境各有多台民用水听器在同期正常记录。按数据文件内的有效站号查对官方站表后，已读站点均在对应雷达名义足迹外。最近的是 5996 第 31 组外约 **2.406 km** 的站点。当前水声资料可用作相邻海域独立环境记录，未提供可评分的逐船真值。[ICES 数据服务](https://underwaternoise.ices.dk/continuous/webservices) · [数据实读回执](results.json) · [5996 实际组时钟](../baltic_5996_whole_water_steering/RESULTS_ZH.md) · [44A7 实际组时钟](../baltic_44a7_iw3_groups1_4_reference/geometry_lock.json)

| Sentinel‑1 观测 | 同期实读站点 | 落在组级名义足迹内 | 最近站点至足迹边界 | 有效声压时标距真实脉冲中点 |
| --- | ---: | ---: | ---: | ---: |
| 2024‑10‑26 44A7 第 1 组 | 5 | 0 | 71.695 km | 0.936 s |
| 2024‑10‑26 44A7 第 4 组 | 5 | 0 | 53.111 km | 1.822 s |
| 2025‑07‑24 5996 第 25 组 | 6 | 0 | 39.515 km | 0.777 s |
| 2025‑07‑24 5996 第 31 组 | 6 | 0 | 2.406 km | 4.739 s |

HDF5 字段按 ICES 规范解释为 UTC。22 个站点与雷达组合的实际约 **0.836 s** 脉冲区间内均没有落入一个离散的声压时间戳，在区间两端各扩 180 s 后每项都能读到 18 个三频带有效时标。源数据是单通道的 **63 Hz、125 Hz、2,000 Hz** 等效声压级。来源给出 20 s 平均时长，文件没有指定时间戳是每段起点、中点还是终点。分别按三种定义重算时，22 个组合的每一种定义都恰有一个有效平均时窗覆盖整个实测脉冲区间。该检查只确认时间覆盖，未核验设备与雷达之间的亚秒时钟偏差，也未用声强推断特定船舶、声源方位、船数或空场状态。[ICES 文件字段规范](https://datsu.ices.dk/web/selRep.aspx?Dataset=143) · [2024 年邻近站文件](https://underwaternoise.ices.dk/continuous/submissionsDetails/3339) · [2025 年邻近站文件](https://underwaternoise.ices.dk/continuous/submissionsDetails/7811)

2021 年波兰监测计划列出的旧站 2 与 2025 年 HDF5 的实际站点属于不同部署。旧站号 **13698** 在 ICES 登记的部署已于 2021 年 7 月 14 日结束，距 5996 第 31 组实际名义足迹约 0.636 km，位于其外。HDF5 使用的 **13703** 自 2021 年 10 月 9 日启用，与该足迹边界相距约 2.406 km，也在足迹之外。两站均用完整 ASF 多边形判断，表内距离为局部米制近似。[波兰公报表 VI.49](https://www.dziennikustaw.gov.pl/M2021000041401.pdf#page=125) · [历史站号](https://vocab.ices.dk/services/pox/GetCodeDetail/Station/13698) · [实际数据站号](https://vocab.ices.dk/services/pox/GetCodeDetail/Station/13703) · [第 31 组 ASF 目录](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3621643842-ASF)

本轮只检验已列出的波兰民用监测档案。单通道平均不含可定位的逐船声学标签，因此新增工程验收船舶真值 **0 条**，新增可验收的误报面积 **0 km²**。604.5625 km² 和 3,153.75 km² 分别为此前两个场景的雷达条件实扫面积。此次未重读回波或候选，不改变这两部分未识别报警的类别。复算 `python -B probe.py OUTPUT.json` 依赖 `requests`、`shapely`、`numpy` 和 `h5py`。两类依赖分装时可用 `--hdf-python` 指定 HDF5 环境。仅保存匿名聚合和来源摘要，未保存声压序列、坐标或身份字段。[复算脚本](probe.py) · [44A7 实扫合并](../baltic_44a7_cross_group_alarm_union/RESULT_ZH.md) · [5996 实扫](../baltic_5996_two_group_blind/RESULT_ZH.md)
