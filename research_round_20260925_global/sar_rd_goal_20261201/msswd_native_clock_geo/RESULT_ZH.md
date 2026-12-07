# MSSWD 光学尾迹原始产品与公开 IW 回波的时空核验

读取 MSSWD 作者发布的两个光学 ZIP 的完整中央目录与结束记录，分别核验响应状态 206、精确字节段与摘要。响应提供 ETag 时一并记录。两包共 2,653 个成员，其中 2,645 个 PNG 和 8 个标注 JSON。所有 PNG 文件名均保留可复核的 Sentinel‑2 L2A 产品号，归并为 42 个不同产品号和 19 个不同产品名采集时刻，时段为 2021 年 5 月 20 日至 6 月 28 日。发布页描述 661 张裁片来自 50 幅图像。实读目录有 662 个不同 PNG 基名。文件基名与作者统计的配对单位未经标注内容复核，以下结论限定于从目录实际恢复的 42 个产品。范围读取合计 903,602 字节，无图像像元或标注正文读取。 [作者的公开发布](https://zenodo.org/records/13870226) · [复算回执](receipt.json)

把 42 个产品名中的采集时刻与 145 个已核实的 RFInject IW 原始母产品采集区间逐对比较。6,090 对中有 3 对同日，没有一对进入雷达采集区间前后 180 秒。三个同日对均实取对应 STAC 条目和轮廓，下载元数据共 64,040 字节。三条的原始产品完整版本号与作者文件名相同，三个几何相交面积均为零。表里的两个差值都从时刻到雷达采集区间最近边界计算。 [RFInject 原始目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [复算程序](probe.py)

| 同日 RFInject RAW | Sentinel‑2 瓦片 | 产品名与雷达最近相差 | STAC 条目时刻与雷达最近相差 | 名义足迹相交 |
| --- | --- | ---: | ---: | --- |
| B238，6 月 6 日 | [32VPJ](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_32VPJ_20210606_0_L2A) | 5,710 秒 | 6,218.486 秒 | 无 |
| 9EC8，6 月 27 日 | [33UVB](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_33UVB_20210627_0_L2A) | 23,651 秒 | 23,083.357 秒 | 无 |
| 9EC8，6 月 27 日 | [33UWB](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_33UWB_20210627_0_L2A) | 23,651 秒 | 23,087.499 秒 | 无 |

32VPJ、33UWB 与原 ShipWakes 核查共享源采集。本次补核 33UVB 并确认也无交集。MSSWD 标签的对象为人工勾绘的尾迹及其背景，整片水域的船体可见性和普查完整性没有由这类标签确定。本轮新增独立确证船体 **0**、新增正式评分水域 **0 km²**。复算脚本需要项目普通的 CMR/CDSE RFInject 目录缓存（含 144 个 CMR 与 1 个 CDSE 母景足迹），依赖 Requests、Shapely 和现有目录复用脚本。 [已有 ShipWakes 核查](../venus_shipwakes_native_clock_screen/RESULT_ZH.md)
