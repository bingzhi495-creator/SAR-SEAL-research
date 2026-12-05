# Swansea IW2 的实测斜距、相位与条件性水域

2020-12-03 18:06:23.657585–18:06:23.700981 UTC，Sentinel‑1A 82C1、VV、IW2、RFInject 第 8 组。仅使用固定的第 808–871 行与 10–14 列数据块，生成 64×4,141 个有限且非零的复数 RD 单元。20 个直接匹配滤波点和 Parseval 检查均通过。精轨与同次采集生产级 GRD 的 210 个地理定位点相比，斜距绝对差异最大 4.592 mm。扣除完整匹配滤波和两侧守卫后，测得的斜距支持为 890.655666–901.384136 km。两个发射时钟解释使用同一批回波，最大斜距差 0.01471 m，最大视向差约 0.00006625°。[RFInject 波形与源目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [ASF 同组条目](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3012741605-ASF) · [同轨 ESA 精轨](https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2020/12/S1A_OPER_AUX_POEORB_OPOD_20210318T172333_V20201202T225942_20201204T005942.EOF.zip)

## 网格面积

以 ASF 聚焦突发多边形限定候选域。所有角点在两个发射时间解释、64 个脉冲和 EGM96 海面高程 ±5 m 的三个假设下，通过斜距守卫。全部相交的 EMODnet 像元必须低于最低天文潮面（LAT）1 m，未覆盖、零值、浅于阈值的像元排除。相位约束使用静止目标预测，移除一阶相位变化后，保留 Hann 加权相干功率 ≥0.5 的网格。该条件下最弱角点功率 0.8073。面积以 EPSG:6933 整格计数。[EMODnet 深度与 LAT 基准](https://emodnet.ec.europa.eu/en/bathymetry) · [EMODnet WCS 说明](https://emodnet.ec.europa.eu/en/emodnet-web-service-documentation) · [NGA EGM96 模型](https://cdn.proj.org/us_nga_README.txt)

| 固定处理条件 | 250 m | 500 m |
| --- | ---: | ---: |
| 海图水面、实测斜距与静态模型相位 | 120.3125 km²（1,925 格） | 112.0 km²（448 格） |
| 同上，全部海图像元低于 LAT 10 m | 81.7500 km²（1,308 格） | 72.5 km²（290 格） |
| 同上，叠加标称 −3 / −6 dB 方位波束 | 0 / 0 km² | 0 / 0 km² |
| 同上，标称轴角 ±0.05° 的共同波束 −3 / −6 dB | 0 / 0 km² | 0 / 0 km² |
| 仅将假设的波束中心时间推迟 0.30 s，−3 / −6 dB | 11.50 / 21.25 km² | 8.0 / 15.5 km² |

海图深度阈值对 250 m 范围的影响可量化。改用低于 LAT 0 m 或 3 m，斜距与相位面积分别为 125.125 和 112.3125 km²。固定 250 m 网格上，0.30 s 敏感性对照中的 −6 dB 面积有 20.8125 km² 含至少一个 −10 m 或更浅的海图像元。该对照只改变波束的理论中心。零格结果限于标称轴与固定增益门限，实际绝对指向仍待校准。raster.json 保存 250/500 m 的整数格索引，便于复算或用独立标签相交。

## 天线与潮位的独立检查

同一实测包头的 64 个方位波束地址有效，依时间从 513 变化到 534，有 22 个不同地址。公开规范给出地址字段的含义和取值范围，本次公开元数据能约束相对扫描。生产 AUX_INS 给出的 IW2 扫描率 0.979863325°/s。8 个等斜距带的 IQ 一阶自相关估计均向正向变化，幅度 7.48–221.12 Hz，中位数 31.40 Hz；标称扫描在同一两个估计窗口相隔 27.554 ms 时预测 +128.96 Hz。回波统计受场景散射影响，该实测结果不足以校准波束轴或将 +0.30 s 对照作为实际指向。[级别 0 包头规范 §3.2.5.13.1.4](https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf#page=47) · [ESA Sentinel‑1 加工说明](https://sentiwiki.copernicus.eu/web/s1-processing)

独立 Mumbles 水位记录与采集时点同日。CMEMS 数据在 18:00、19:00 UTC 分别为 7.59 和 8.76 m，两个质量字段均接受；相同查询中的 10 条 BODC 记录质量字段不接受。两个合格小时值包围采集时点，证实该站该时段水位读数上升。站点水位基准尚未转换至 EGM96 或海图 LAT，数值只验证独立现场背景，网格仍用已登记的三个海面高度假设。潮位不能提供逐格船舶标签。[UHSLC GESLA 查询说明](https://uhslc.soest.hawaii.edu/erddap/info/global_hourly_gesla/index.html) · [Mumbles 站](https://www.ioc-sealevelmonitoring.org/station.php?code=mumb)

完整复现读取 7,106,313 B 公开来源，其中实测回波 1,322,907 B，包含一次 135,001 B 的独立包头复读。波形、完整地形和第三方原始下载文件留在内存。初次面积测量与最终含潮位和包头复读的版本给出相同网格面积。零个同时、独立的船舶身份标签，整景召回率、精度、误报量与工程验收均待评估。这份水域网格约束信号处理的空间范围，检测评价分母仍需当时的独立整景标注。

复现需要同一层级的 celtic_82c1_georeferenced_rd、swansea_static_vessel_native 和 swansea_iw2_calibrated_rd 公共源码与既有公开校验结果。安装 NumPy、SciPy、Shapely 2、PyProj、Requests、tifffile 和 zstandard，运行 python -B measure.py。
