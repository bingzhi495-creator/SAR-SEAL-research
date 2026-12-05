# VENµS 船舶标注和 ShipWakes 与公开 Sentinel‑1 L0 的联合核验

以 145 个已有公开 RFInject 母景及其 ESA / NASA 目录足迹为边界，本次核验未找到时空同时符合条件的独立参考。三个主要筛选分别覆盖完整 ShipWakes 标注文件名、VDVRaw 的 COCO 汇总、CNES VENµS 目录。没有读取原始回波、光学像素或船舶身份信息。原有检测分数与工程验证范围维持在现有证据等级。[ESA RFInject 数据存档](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [NASA CMR 搜索接口](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html)

## ShipWakes 人工尾迹

对正式 ZIP 只读 309,008 字节，校验中央目录共 1,751 个成员及 ZIP 结束记录。581 个标注 JSON 文件名均含原始 Sentinel‑2 L2A 产品名，覆盖 2021 年 5 月 20 日至 6 月 28 日间的 41 个产品、19 个日期。与 145 个 L0 母景按 UTC 日期连接，仅有两个同日组合。以光学产品名所含的任务起始时刻计算，距 L0 母景采集窗的最近距离为 5,710 秒和 23,651 秒，均超过 180 秒。两个同瓦片、平台和日期的 Earth Search 光学条目也均与对应 L0 母景空间足迹无交集。使用 Earth Search 返回的条目采集时刻复核，距采集窗分别为 6,218.486 秒和 23,087.499 秒。这里的两种时刻分别取自产品名和目录条目，均形成同一筛选结果。人工标注对象为船舶尾迹，资料没有提供同一 L0 采集时的完整船体或水域覆盖。 [ShipWakes 作者发布](https://zenodo.org/records/7947694) · [6 月 6 日光学条目](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_32VPJ_20210606_0_L2A) · [6 月 27 日光学条目](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_33UWB_20210627_0_L2A)

| L0 母景 | Sentinel‑2 瓦片 | 标注文件数 | 产品名时刻距 L0 采集窗 | 目录足迹相交 |
|---|---|---:|---:|---|
| B238，2021‑06‑06 | T32VPJ | 9 | 5,710 秒 | 否 |
| 9EC8，2021‑06‑27 | T33UWB | 8 | 23,651 秒 | 否 |

## Ashdod 历史光学标注与 2023 年母景 DF54

VDVRaw 作者发布把 284 张光学图像的时期明确为 2018 年初至 2020 年 10 月底，原始多光谱数据说明的地面采样值约为 5.3 m。实读正式发布的 2,304,313 字节 COCO JSON，确认其中有 282 个图像条目与 3,827 个标注条目。v2 与 v3 正式目录记录的 COCO 文件名、大小与 MD5 一致。284 是作者对影像档的描述，282 是所审注释文件的图像清单条目数。ESA 项目说明使用 AIS 增补，无法从这些汇总确认独立清点范围。普通目录几何筛选出一个与目标民用商业港粗边框相交的 L0 母景 DF54，其采集时间是 2023 年 6 月 27 日 03:44:27 至 03:45:00 UTC，日期在公开作者档范围之外。[VDVRaw 作者发布](https://zenodo.org/records/14174195) · [ESA 项目方法](https://cin.philab.esa.int/databases/projects/onboard-vessels-identification-in-raw-images-by-deep-learning)

CNES GEODES 对该港边框的 VENµS VM1 L1C 和 VM5 L1C 空间清单均返回 0。对 VM5 按官方文档的 START_DATETIME 字段分别查询 DF54 采集窗前后 180 秒和 UTC 当日，均返回 0。空间正对照 Denver 返回 314 条，指定采集时段的正对照返回 1 条并重现文档示例的 2023‑11‑06 17:27:57 UTC。该采集时间独立于目录通用 DATETIME 所展示的入库时间。查询范围是已公开的目录和给定港边框，所见结果不能评价历史船舶是否存在。作为额外的公开文献检查，Suez 双模态论文表 2 给出的共同日期为 2021 年 3 月 24 日，145 个母景中该日记录为 0。 [CNES API](https://geodes.cnes.fr/support/api/) · [CNES VM5 产品](https://geodes.cnes.fr/projects/theia_venus_vm5_l1c/) · [Suez 论文表 2](https://www.mdpi.com/1424-8220/25/2/329)

## 复现范围

同目录脚本接收上轮已核验的普通 CMR 和 CDSE 目录缓存。该缓存由 144 个 CMR 足迹和 1 个 CDSE 足迹组成，保留于项目普通缓存目录。脚本默认复核 ZIP 中央目录、两条 Earth Search 记录和 CNES 目录。运行时附加 `--read-vdvraw` 可复核 COCO JSON。本次汇总回执中的 VDVRaw 总数来自独立读取，其他字段来自已执行复核。所保留的是源入口、公开产品编号、目录查询条件、时钟偏差、几何相交状态和汇总计数。新增正标签计数为 0。

