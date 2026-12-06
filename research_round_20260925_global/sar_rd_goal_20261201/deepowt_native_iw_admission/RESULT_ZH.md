# DeepOWT 可提供与公开 IW 原始采集对应的固定设施参照

德国航天中心 DeepOWT v5.25.1 的专家标签在公开 Sentinel‑1 IW Level‑0 目录里找到 **18 个已建风机和 5 处水面**的事件参照，分布于三次采集。丹麦四月这景的 3 个手标风机均未落入复核的 4 组原始回波有效支持格，现有盲扫因此没有新增固定物参照。三景没有联结到作者手标的船舶事件。水面标签只描述固定登记位置当时的状态。[DeepOWT v5.25.1](https://zenodo.org/records/23160399) · [Copernicus Sentinel‑1 产品](https://sentiwiki.copernicus.eu/web/s1-products) · [联结汇总](result_with_public_scan.json)

|Level‑0 母景尾号与日期|母景足迹内登记点|同次聚焦事件|作者训练人工事件|作者测试人工事件|
|---|---:|---:|---|---|
|`C1E0`，2024‑04‑03|65|59|1 已建风机|2 已建风机|
|`3244`，2021‑12‑14|227|149|3 已建风机|12 已建风机|
|`CAB1`，2020‑12‑27|73|73|5 水面|0|
|合计|365|281|9|14|

对先前锁定的 **145 个公开 IW 原始产品目录足迹**，逐一检查 DeepOWT 的 WGS84 设施点。对三景有重叠的原始产品分别查询 Copernicus 目录。聚焦产品与母景共享同一卫星、绝对轨道和 datatake，且两产品时间区间相交。DeepOWT 事件的 UTC 与聚焦切片开始整秒精确一致，登记点也须落在两级产品名义足迹内。标准 GRD 与 COG 版本合为同一事件，281 个事件键均无字段冲突。其中 258 个没有专家事件标签，自动状态没有计入证据。作者训练／测试划分仅描述 DeepOWT 的原始基准，SAR→RD 的分组和用途须另行登记。[DeepOWT 字段说明](https://zenodo.org/records/23160399) · [聚焦目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [公开原始来源](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

`C1E0` 的三个手标已建风机事件均来自 05:25:03 开始的 `B0C5`／`DF38_COG` 聚焦切片。切片与 `C1E0` 的目录时间约相交 4 秒，也和相邻原始切片 `CC42` 时间重叠。59 个目录吻合事件全部落在第 15、18 组各自的 ASF 名义突发足迹之外。将事件 WGS84 点投影到原扫描的 EPSG:6933 250 m 网格后，第 15、18 组经散列复核的 1,557／1,024 格中均为 0 个对应事件，第 30、33 组的 96／72 格中也均为 0。第 30 组中央窗略早于焦图起时，第 33 组中央窗落入焦图起止时间。此次未对报警做目标关联，未改变误报、查准率或召回率状态。[4 月 IW2 第 15、18 组盲扫](../denmark_0674b9_groups15_18_blind_rd/RESULT_ZH.md) · [联结汇总](result_with_public_scan.json)

资料许可为 CC BY 4.0。匿名读取固定镜像版本中的 312,140 字节位置文件和 41,250 字节监督样本索引，MD5 逐个与 Zenodo 公开记录一致。索引有 12,000 条 `unit_id, sequence_id` 引用，覆盖 500 个作者训练设施。时序的页脚和 10 个相关行组的 6 个字段合计实读 **1,481,183 字节**。每段验证 `206 Content-Range` 并记录 SHA‑256。时序全文校验因限定读取范围而未执行。没有下载完整时序文件或原始回波，也没有保存第三方点坐标或分块数据。[数据许可证](https://api.datacite.org/dois/10.5281/zenodo.23160399) · [固定镜像版本](https://huggingface.co/datasets/Zenodo-ML/DeepOWT-v5.25.1-Deep-Learning-Dense-Sentinel-1-Time-Series-Offshore-Wind/tree/25eb567206569aeb1f56296cfb0b5abafb1eb380)

另从独立的 USGS 航空影像核对数据库读取全部 **129 条美国离岸风机记录**。这些记录与所检索的 145 个 IW 足迹无空间交集。结果只适用于这组原始产品和该次数据库响应。[USGS 数据说明](https://energy.usgs.gov/uswtdb/data/) · [USGS 公共接口](https://energy.usgs.gov/uswtdb/api-doc/)

运行 `python -B probe.py <独立普通公开目录缓存>` 可复算目录联结。加入 `--public-scan-recovery ../denmark_0674b9_groups15_18_blind_rd/support.py` 可复算已扫格检查。可用 `--plan` 仅查看无时序正文的读取计划。目录联结依赖 Requests、PyArrow、Shapely 及已有的公开目录验证程序。网格检查另需 PyProj 和原扫描的公开几何依赖。产物保存匿名计数、产品名、范围和校验值。[联结程序](probe.py) · [复算汇总](result_with_public_scan.json)
