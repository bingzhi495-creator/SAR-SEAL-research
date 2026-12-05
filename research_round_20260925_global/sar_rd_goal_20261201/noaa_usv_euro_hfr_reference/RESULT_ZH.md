# NOAA 无人艇定位和 EuroGOOS 岸基雷达的同期核查

## NOAA 无人艇定位

通过 NOAA AOML 和 PMEL 的公开 ERDDAP 实读 Saildrone 相关目录的时空范围。筛选使用数据集 ID 的正则表达式 `.*(saildrone|sd[0-9]{4}).*`。分别得到 23 和 133 条有有效时空范围的目录记录。用 145 个已核实匿名可读的 Sentinel‑1 IW L0 母景各自的开始和结束时间及产品覆盖多边形，分别与每个目录项的完整时间范围和经纬外包络做交集。两套目录均为 **0 个名义同期匹配**。记录数可以包含同一平台的多个产品。结果限定于两个接口发布且命中筛选式的目录和这 145 个母景。 [AOML 公开数据接口](https://erddap.aoml.noaa.gov/hdb/erddap/tabledap/allDatasets.html) · [PMEL 公开数据接口](https://data.pmel.noaa.gov/pmel/erddap/tabledap/allDatasets.html)

两个四分钟定位查询均得到 HTTP 200。AOML 返回 45 行，其中 36 行的时刻在窗内且经纬度均有限。PMEL 返回 5 行，全部通过此条件。阳性对照验证能读取船载定位记录。即使此类定位与某个原生 burst 同期，也只能验证相应仪器平台的位置，无法覆盖同一水域的其余船只。 [AOML 2023 年任务数据](https://erddap.aoml.noaa.gov/hdb/erddap/info/saildrones_2023/index.html) · [PMEL 2022 年任务数据](https://data.pmel.noaa.gov/pmel/erddap/info/sd1052_tpos_2022/index.html)

## EuroGOOS 岸基高频雷达

公开 ERDDAP 目录实读 122 条，其中 112 条公布了 `griddap` 路径。42 条同时有可解析的时空范围，剩余 70 条未进入交集计算。42 条中有 11 对目录包络与 Sentinel‑1 母景的时间和几何同时相交，涉及 9 个母景。对每一对请求相邻整点及交叠包络的有限网格，比较接口实际返回的时刻与母景的 UTC 中点。只将母景多边形内且两个速度分量均有限的记录计为有效读取。 [EuroGOOS 欧洲岸基高频雷达目录](https://erddap.hfrnode.eu/erddap/griddap/)

| Sentinel‑1 母景 | 官方网格 | ±1 小时内的有限流速记录 | 其中 `QCflag=1` | 请求返回的最近时刻与母景中点之差 |
|---|---|---:|---:|---:|
| 82C1 | WHub‑PEND 单站径向海流 | 9 | 0 | 92 秒 |
| 82C1 | WHub‑PERR 单站径向海流 | 21 | 21 | 92 秒 |
| EC7F | DeltaEbro‑Total 合成海流 | 7 | 4 | 631 秒 |
| 其余 8 对 | 见机器记录 | 0 | 0 | 见机器记录 |

82C1 的两个岸站属于同一母景，统计单位为数据集与母景对，未把站点计为不同过境。表中时间差是接口返回的最近时间与母景中点之差，可以早于或晚于卫星观测。C1E0 的 Skagerrak 查询虽返回 HTTP 200，时间轴实际取到约 35 天后的记录，在所设的一小时窗内没有数据。地理包络交叠、HTTP 200 和当前字段的质量标记各有独立含义。网格按空间步长抽样，用作读取和变量核验。有限记录计数不能用于推算全覆盖面积。 [WHub‑PEND 元数据](https://erddap.hfrnode.eu/erddap/info/EUHFR_NRTcurrent_HFR-WHub-PEND_v3/index.html) · [WHub‑PERR 元数据](https://erddap.hfrnode.eu/erddap/info/EUHFR_NRTcurrent_HFR-WHub-PERR_v3/index.html)

已读取产品发布的是表层海流分量及其质量字段。发布的变量定义没有船体观测记录，也没有足以复核船舶目标的雷达原始回波。发生实际海流重叠的两个母景因此暂不能通过此来源纳入同期船舶验证。两个来源合计新增 **0 个船舶验证母景**，没有整景评分或背景阴性标签。尚未核查这些岸站是否另行发布有适用许可和精确时间的独立船舶观测档案。

## 复核和开放范围

使用 `python -B probe_public_catalogs.py <普通母景目录缓存> <输出 JSON>` 复核。需要 Python 3.10+、requests 和 Shapely。输入普通目录缓存为 `independent_pass_inventory/catalog_cache`，由已核验的 NASA CMR 和 Copernicus 数据空间产品元数据组成。机器记录保留目录文件的 SHA‑256、匿名查询、HTTP 状态、响应正文 SHA‑256 和聚合计数。此次保存的运行共 27 个匿名响应，解码正文共 186,215 字节，未保存定位行、海流网格正文、船只标识或原生回波。官方目录动态更新，复跑时先核对范围和响应 SHA‑256。WHub PERR 数据说明要求在发布中引用数据来源，并要求商业用途先联系管理方。 [NASA CMR 接口](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html) · [Copernicus 数据空间产品查询](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [WHub 数据使用说明](https://erddap.hfrnode.eu/erddap/info/EUHFR_NRTcurrent_HFR-WHub-PERR_v3/index.html)
