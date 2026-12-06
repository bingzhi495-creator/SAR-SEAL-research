# CSIRO 民用科考船船载 GPS 与同期 Sentinel‑1 IW

CSIRO 的公开船载定位为珊瑚海的 **3 次 Sentinel‑1A 过境**提供了独立的民用船舶正样本候选。五个名义 Level‑0 母景与船位同期相交，其中 8603 的同批次官方 IW1 VH 聚焦 burst 有两侧 5 秒 GPS 夹逼。当前新增可评分原生 RD 场景 **0**，可评分水域 **0 km²**。

## 两个公开航次

从 CSIRO GeoServer 匿名读取船载 GPS，不使用 AIS。按两个已完成航次的公开时间和空间范围查询 CDSE 的名义 IW Level‑0 母景，再检查真实报告点的时间和名义多边形。珊瑚海 V06 航次读取 12 个雷达对应短窗口共 472 行，艇载 GPS 间隔通常为 5 秒。布里斯班至霍巴特 T01 航次读取 9,933 行，实测 9,932 个相邻间隔均为 60 秒。合计读取船载 CSV 约 1.09 MiB，包含额外用于核查 5A44 的 4 分钟查询。[CSIRO V06 数据页](https://www.cmar.csiro.au/data/trawler/survey_details.cfm?survey=IN2025_V06) · [CSIRO T01 航次](https://www.csiro.au/en/about/facilities-collections/mnf/voyages-schedules/voyages/2025/november/in2025_t01)

| UTC 日期 | 名义母景 | 母景采集时段内、名义足迹内的 GPS 报位数 |
|---|---|---:|
| 2025-10-17 | 6574、8603 | 7、7 |
| 2025-11-03 | 1430 | 6 |
| 2025-11-10 | 2E66、D235 | 6、6 |

33 个 V06 名义母景中，上述五景还各有前后 60 秒扩窗内的双侧船位。逐景累计为 32 个报位匹配，按 UTC 去重后为 **29 个船载 GPS 时戳**。它们来自同一艘研究船和三次采集，相邻切片有重复报位。T01 的 51 个目录母景在同样规则下没有同期地理交集。5A44 当时的四分钟内确有 49 条 V06 船载定位，但均在巴斯海峡范围外，无法替代 5A44 的独立参照。[CSIRO 珊瑚海航次](https://www.csiro.au/en/about/facilities-collections/MNF/Voyages-schedules/Voyages/2025/October/IN2025_V06)

## 8603 的局部时钟

官方查询返回同一成像批次 `07AC87` 的 IW1 VH 聚焦 SLC burst 314817。目录给出的时段为 2025-10-17 **19:13:12.109262–19:13:12.982813 UTC**，`AzimuthTime` 为 **19:13:10.971819 UTC**。名义 burst 多边形覆盖 **19:13:10** 和 **19:13:15 UTC** 两条真实 GPS 报位，两点在前后夹住整个 burst 目录时段，区间内没有直接报位。该目录时段完全落在 **8603** 的名义采集区间内，晚于相邻切片 6574 的名义结束时刻，故后续原生回波核查应锁定 8603。[官方 burst 目录项](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts(25b4079c-71e2-4af1-be6d-aa9f35715e57)) · [官方 burst 字段说明](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html)

同一批次 `061469/07AC87` 的聚焦 GRD VH 先以 4,096 字节确认 TIFF 文件头，再用轨迹的两侧 GPS 报位线性插值到 burst 目录时段中点，按图像地理定位取 **97×97** 像元窗。单个压缩瓦片实读 846,244 字节，含定位及 TIFF 索引的本次小窗操作读取共 2,904,588 字节，获得 **9,409 个有效像元**。以当地 3×3 DN² 平均值计算，中心半径 3 像素内峰值为 42.276 dB，半径 12 至 32 像素环带的中位值为 31.208 dB，相差 **11.068 dB**。该数值描述聚焦图局部的未经定标的功率对比，尚未判定亮点是否对应目标船，也未计为船舶检测命中。[Earth Search Sentinel‑1 GRD](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd)

对 8603 官方原始回波提起 `bytes=0-31` 的匿名请求，CDSE 返回 HTTP 401，ASF 返回 HTTP 307 和 302 后指向 Earthdata 登录。本轮从两处取得的原始回波均为 0 字节。既有 145 个匿名可读的 IW 原始回波目录包围框与两个航次检索区域均无交集。验证原生 RD 还需取得 8603 实际回波并解算有效支撑。航次记录只覆盖本船，不能取得整景查准率、召回率或面积误报率。[CDSE Sentinel‑1 数据说明](https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html) · [NASA ASF RAW 数据目录](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html)

## 复算

运行 `python probe.py --output receipt.json`。脚本使用相邻的公开 145 景目录回执与已有 GRD 读取模块，另需 `numpy`、`requests`、`shapely`、`scipy`、`tifffile`。输出只保留公开卫星产品信息、时间及聚合数据，不写船位经纬度。
