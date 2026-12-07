# Valencia PORTIA 七景的公开原始回波及局部 burst 核查

七个曾在母景时间内与民用标注重叠的 IW 产品，均未在测试入口获得匿名原始回波。将时间缩到覆盖水听器的官方 VH SLC burst 后，**6320、EB75、F55B 三景还有 4 个不同的民用标签窗口重叠**。EB75、F55B 已取得同批次开放聚焦 GRD 的有效 TIFF 文件头。新增可按原生 RD 评分的场景与水域仍为 **0**。

## 七景公开入口

本轮新查 6 景的原始档案，对 6320 使用上轮同条件实测。每个母景在对应平台的 NASA ASF RAW 集合有一条精确产品记录。CDSE 各返回 HTTP 401，ASF 档案各返回 HTTP 307、302 并转至 Earthdata 登录。ESA Φ‑lab 的 CC0 RFInject 镜像对所有目标的定向 VH 和 VV 回波数组元数据均返回 HTTP 404。已知公开 EC7F 的同方式阳性实测返回 HTTP 206 和 666 字节有效元数据。所测七景原始科学字节为 0。[NASA ASF S1A RAW](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html) · [NASA ASF S1C RAW](https://cmr.earthdata.nasa.gov/search/concepts/C3486496642-ASF.html) · [ESA Φ‑lab RFInject 及许可](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## 从母景时间缩到局部采集时刻

在同一个 `DatatakeID`、同平台和 VH 条件下，Copernicus 目录返回 **11 个**覆盖固定水听器位置的 SLC burst。对每景以 PORTIA 的 3 秒窗口和 burst `ContentDate` 正时长交集为主，另统计 `AzimuthTime` 落在窗口内的敏感性。`AzimuthTime` 是另一个目录字段，对比时保留两种定义。窗口按其发布 ID 去重，EB75 的一个窗口落在两个相邻 burst 的目录时间内，所以 4 个不同的民用标签窗产生 5 个逐 burst 的命中计数。[Copernicus 官方 burst 目录与字段](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html) · [PORTIA v2 标注档及许可](https://zenodo.org/records/21409381)

| 母景 | 母景内民用标签窗 | 覆盖水听器的 VH burst | 与任一局部 burst `ContentDate` 重叠的不同标签窗 | 包含任一局部 `AzimuthTime` 的不同标签窗 |
|---|---:|---:|---:|---:|
| B78F | 3 | 2 | 0 | 1 |
| ADA1 | 4 | 1 | 0 | 0 |
| 6320 | 11 | 1 | 1 | 1 |
| EB75 | 2 | 2 | 2 | 2 |
| AA97 | 2 | 2 | 0 | 0 |
| 79D8 | 2 | 1 | 0 | 0 |
| F55B | 4 | 2 | 1 | 1 |

局部空间支持指名义 SLC burst 多边形覆盖水听器。已公开的声学标注不能提供用于确认匹配的逐船地理位置，因而不能确定带标签船只均在该局部支撑内，也不能据此确定原生 RD 有效面积。

## 其它可用入口

- EOPF 公开 SLC 普通集合和 Zarr3 集合在 PORTIA 采样日期对港区返回零项。同一个时段的全球对照也为零，2026 年的同服务阳性查询返回公开 SLC 条目。该检查仅覆盖 EOPF 当前公开样例服务。[EOPF 公共 SLC 接口](https://stac.core.eopf.eodc.eu/collections/sentinel-1-l1-slc)
- 对 6320、ADA1、EB75、F55B 实查 NASA ASF 聚焦 burst 目录，分别有 2、2、4、4 个极化条目。官方 VH TIFF 与 XML 的 32 字节请求均返回 HTTP 307 并转至 ASF 登录域，实际读取聚焦复值像元和 XML 均为零。[ASF Burst Extractor 使用条件](https://sentinel1-burst-documentation.asf.alaska.edu/)
- EB75 和 F55B 的两份同批次 GRD VH 聚焦图，文件名时段包含各自筛选出的局部 burst 区间，名义足迹覆盖水听器。各读得 4,096 字节并核验 TIFF 标记。此次验证了两个聚焦图文件的实际读取入口，未读取科学像元。[公开 Sentinel‑1 GRD](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd)

运行 `python probe.py` 可复取官方小型响应。仅重读 Zenodo 标注压缩文本共 2,433,317 字节，未请求音频。程序使用上轮 6320 原始访问回执，所有公开聚合不含逐船身份或坐标。
