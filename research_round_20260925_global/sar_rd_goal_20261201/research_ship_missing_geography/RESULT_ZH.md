# R2R 缺地理边界航次的补充核查

在固定的 145 景公开 Sentinel-1 原始母景中选定 16 个沿海优先日期。R2R 官方日期接口返回 **142 个航次日条目**，其中 **17 项缺少合格地理边界，涉及 9 个不同航次**。单航次导航接口为 6 个航次返回了 **33 段、1,414 个顶点**的简化航迹，与各自关联的名义母足迹交集为零。KM2501、NA173 和 SAV-25-08 三个查询均为 HTTP 200、接口业务状态 204，响应明确未提供导航文件。没有把缺航线列为负例。 [日期和航线回执](navigation_result.json) · [R2R 官方接口](https://service.rvdata.us/api/) · [预登记方案](PROTOCOL_ZH.md)

R2R 将 NBP2410 的抵港日期列为 **2025-12-07**。美国南极计划的实际船史记录表明该航次于 **2024-12-07** 抵达 Lyttelton。按船史核验，17 项中 5 项匹配到了错误航次，日期分别为 2024-12-18、2025-03-15、05-05、07-04 和 07-24。五项仍各有这艘船本身的独立同日船载观测，数据不再用作 NBP2410 航次的证据。未将本批的校正外推到未复查的所有初筛日期。 [USAP 实际船史第 17 页](https://www.usap.gov/vesselScienceAndOperations/documents/nbp_history.pdf#page=17) · [R2R 日期记录](https://www.rvdata.us/search/vessel/Palmer)

## 船载时钟核验

按 R2R 官方船舶短名、ICES 标识与船舶呼号查 FSU SAMOS THREDDS 年度目录。优先选择研究级，其次使用中间级，仅实读 `time`、`lat` 和 `lon` 及声明单位。17 对原始航次日中，12 对有同日中间级文件，5 对在所查目录中未列对应日期。各数据文件验证 UTC 日期和坐标范围。以原始母景记录的采集首尾两侧各扩展 3 分钟。 [FSU SAMOS 分级](https://samos.coaps.fsu.edu/html/data_availability.php) · [逐对匿名结果](samos_result.json)

| 参照范围 | 同日文件数 | 实读有效定位 | 扩展窗内定位 | 全天进母足迹 | 扩展窗内进母足迹 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R2R 日期原始筛选 | 12 | 17,265 | 79 | 0 | 0 |
| 用 USAP 船史纠正航次后 | 7 | 10,080 | 46 | 0 | 0 |

丹麦 2024-04-03 的 C1E0 和 2024-10-26 的 44A7 各读取一份 Palmer 实测船载日志，最近定位分别距雷达中心 **+9.5 和 +6.0 秒**，船位均在母足迹之外。独立复读这两份日志重现全部业务计数与实际数据响应摘要。2024-12-18 的 2AE9 也读取一份同期 Sikuliaq 实测日志，扩展窗有 **6 条**，母足迹内为零。NA173 的主办机构另明确发布其同期航次区域为所罗门群岛，独立支持把它从 1A67 的高纬海域候选中降级。该区域说明仅用于航次地域核对。 [NA173 官方航次](https://nautiluslive.org/cruise/na173) · [丹麦已登记的雷达几何](../denmark_april_iw2_geometry/RESULT_ZH.md)

本批只检验上述船日和名义母景。当前无新增可评船舶标签，无法确定海域船只总数、实搜面积或误警。只保存聚合、公开源入口和响应摘要，无逐点位置、训练数据或模型分数。 [原有 R2R 同日准入核查](../research_ship_track_admission/RESULT_ZH.md)

运行 `python -B audit_missing.py CATALOGUE_CACHE navigation_result.json`，随后执行 `python -B audit_samos.py CATALOGUE_CACHE navigation_result.json samos_result.json`。`CATALOGUE_CACHE` 指定已核验的 CMR 与 CDSE 公开产品元数据缓存。两段代码复用此前的母景注册和 SAMOS UTC 校验，未读取雷达测量件。 [航线查询及几何相交](audit_missing.py) · [同日数据复算](audit_samos.py)
