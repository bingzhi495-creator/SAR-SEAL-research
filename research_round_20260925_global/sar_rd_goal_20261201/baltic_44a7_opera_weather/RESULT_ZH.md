# 44A7 同期地面天气雷达覆盖核查

2024 年 10 月 26 日，欧洲地面天气雷达合成图在覆盖 44A7 过境的两个时窗中，未在第 1 组和第 4 组的**名义多边形**内检出数值反射率。同期母景其他位置有数值回波。这给出了两组的天气混杂对照。没有新增可评分船舶参考，也无法据此核实整景海面是否有船。[EUMETNET OPERA 产品说明](https://www.eumetnet.eu/observations/weather-radar-network/) · [实测回执](receipt.json)

## 实测结果

按三个原始 ODIM 文件的 `/dataset1/what` 实际起止时间核对 CMR 过境。母景是 05:08:38.229–05:09:10.628 UTC。05:10 和 05:15 两张合成的时窗完整覆盖母景和两个组的目录时窗。两张合成时间约重叠五分钟，因此不能作为两个独立天气事件。三张都是 1 km × 1 km 的最大水平反射率 `DBZH` 合成。共匿名读取 6,964,323 字节天气资料，未下载 SAR 或 RD 数据。[NASA CMR 母景](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3275891210-ASF) · [第 1 组](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3275916855-ASF) · [第 4 组](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3275916926-ASF)

| 合成时窗 UTC | 母景数值 DBZH / 名义格数 | 母景 ≥30 dBZ | 第 1 组 `undetect` / 名义格数 | 第 4 组 `undetect` / 名义格数 |
| --- | ---: | ---: | ---: | ---: |
| 04:55:01–05:05:00，过境前对照 | 661 / 54,417 | 28 | 1,807 / 1,807 | 1,806 / 1,806 |
| 05:00:01–05:10:00 | 671 / 54,417 | 33 | 1,807 / 1,807 | 1,806 / 1,806 |
| 05:05:01–05:15:00 | 734 / 54,417 | 34 | 1,807 / 1,807 | 1,806 / 1,806 |

统计选取 1 km 网格中心位于 CMR 多边形内的格子，包含陆地并未套用原生有效海面掩膜。两个组所有格子的 DBZH 均为 `undetect`，而非 `nodata`。对应质量层没有可读数值，因此不能逐格确认仪器灵敏度、局部有效取样时刻或降雨是否确为零。三个文件的节点元数据均列出 144 个代码，其中丹麦节点有 `dkrom`、`dksin`、`dkste`，未列 Bornholm 的 `dkbor`。这个复核只支持“合成产品在两组名义区域没有报告数值回波”，不能解释单个 RD 候选或用于计算误报率。[ODIM 规范与站点编码](https://www.eumetnet.eu/wp-content/uploads/2024/10/ODIM_H5_v2.4.1_final.pdf) · [DMI 雷达站说明](https://www.dmi.dk/friedata/dokumentation/radar-data)

## 复核

`python -B probe.py receipt.json`。依赖 `h5py`、`numpy`、`pyproj`、`requests` 和 `shapely` 2.x。回执记录匿名公开来源以及窗口、格数、质量层和阈值统计。复现时下载的天气文件只在内存中处理。[EUMETNET OPERA 公开目录](https://s3.waw3-1.cloudferro.com/openradar-archive/) · [发布与许可说明](https://eumetnet.github.io/openradardata-documentation/1-ORD-API-overview/)
