# 两个公开光学源与 145 幅 Sentinel‑1 原始母景的匹配

**没有新增可评分的同时同地海域。** 鹿特丹 SpaceNet 6 的 0.5 m 未切片光学发布与 145 个 RFInject 母景没有空间或时间交集，官方标注为建筑。UEIKAP 的 162 个带船迹芯片标签的源产品逐个核对，其中 8 个与原始雷达母景同日，8 个是否有空间重叠均得到可核查的几何答复，结果全为零。 [RFInject 原始目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [匹配协议](PROTOCOL_ZH.md) · [匿名收据](receipt.json)

| 光学发布 | 核实的时空通过数 | 标签与用途 |
| --- | ---: | --- |
| SpaceNet 6 Rotterdam WorldView‑2，1 个未切片源 | 0／145，逐景比较 | 标注目录 7 个建筑足迹文件。无船舶标注。 |
| UEIKAP Sentinel‑2 光学，162 个芯片标签源 | 0／23,490 条时间配对；8 对同日全部无地理重叠 | 船迹芯片标签，未公开光学 GeoTIFF，也没有完整海面船体标签。 |

使用匿名 AWS 对象接口读取已发布的 GeoTIFF 头部 262,144 B、训练和验证范围的 GeoJSON 及官方建筑标注目录。单一正式母集中的 RGB 图幅在 UTM 31N 上为 16,202×22,800，采样 0.5 m。栅格范围为 92.3514 km²，和发布范围相交 92.3389 km²。数据发布的 WorldView‑2 来源为 `1030050092F8EC00`，拍摄日期为 2019‑08‑31。处理后 TIFF 的日期是 2020‑01‑14，按公开拍摄日期整日扩大作时间筛选仍为零。几何覆盖以发布多边形和 TIFF 外框共同约束，没有检验像元云和空值。 [SpaceNet 官方目录](https://spacenet.ai/rotterdam/) · [未切片光学与标签说明](https://www.iqt.org/library/spacenet-6-expanded-dataset-release)

UEIKAP 光学对象为 11.96 GB。本次只读 65,557 B 文件尾及 **820,031 B** 完整 ZIP64 中央目录，核实 4,468 个成员。2,171 个 PNG 与 2,183 个 TXT 标签按文件名可完全追溯到相同的 162 个 Sentinel‑2 产品。162 个产品包含 108 个不同的名义采集时钟，跨 2017‑08‑28 至 2024‑07‑11。与 145 个雷达母景共比较 **23,490** 对，产品名采集时钟到雷达范围的最短时间差为 **4,588 秒**（1 小时 16 分 28 秒），没有进入 ±180 秒的配对。压缩包只有光学芯片 PNG，公告中的 GeoTIFF 目录为空。 [作者公开档与 README](https://zenodo.org/records/18391027) · [作者方法](https://www.iris.unina.it/retrieve/8417698a-520f-4668-a2e4-4d045eb9bb9a/From_Ship_Wakes_to_Pseudo-AIS_Dark_Vessel_Detection_with_Sentinel-1_and_Sentinel-2.pdf)

8 个同日的精确源键中，CDSE OData 按完整产品名称成功核实 3 个。其余 5 个用 Earth Search 的同传感器、采集时标和瓦片键核实，回执保留下载目录原时标，并按源 ESA 采集名对比。它们是母产品或瓦片空间证据，不能用于推断具体芯片覆盖。8 个同日来源与当天母景的有效多边形交集均为 0。未读取标签内容、影像像素、随包 AIS 或原始回波，未涉及正式确认集。 [CDSE 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [Earth Search 开放目录](https://earth-search.aws.element84.com/v1/) · [复算源码](study.py)

复算使用 `python -B study.py ORDINARY_CMR_CACHE`。目前 0 个新增正式船位，新增面积 0 km²。没有调查冻结工作点的报警，也没有重估已有检测指标。
