# 瓦伦西亚 EC7F 的公开原生回波与 UPC 历史 AIS 核验

Sentinel‑1A `EC7F` 是 2023 年 12 月 18 日 06:10:15.169–06:10:47.569 UTC 的公开 IW 采集。实际读取了 RFInject 第 0 组 VH 包头，首包 UTC 为 06:10:15.169929，属于 IW1；相应压缩波形块实际解码得到 164,065 个有限非零复数样本。此前完成过该对象的获取检查，本轮增加了逐包时标核对与复数解码。 [ASF 原始产品记录](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G2819487281-ASF) [公开回波入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20231218t061015-20231218t061047-051705-063e85.zarr) [此前获取核查](../iberian_open_fleet_admission/RESULT_ZH.md)

从 UPC 巴塞罗那接收站的月归档只读取 12 月 17–18 日成员，完整范围响应 11,710,172 字节，CRC32 为 `d55b60f2`。该成员有 907,044 条记录，其中 683,188 条为时间和 WGS84 位置均有效的动态报告。以原记录 `receiver_timestamp` 自带的 `UTC+0100` 换算采集窗。接收时间和船端报位时钟可能有小幅差异，因此另做扩大窗口核验。 [UPC 发布数据](https://doi.org/10.34810/data2026) [发布数据字典](https://dataverse.csuc.cat/api/access/datafile/557419) [2023 年 12 月归档](https://dataverse.csuc.cat/api/access/datafile/226084)

| 按 UTC 核对的时段 | 接收站同期动态定位记录 | 位于 EC7F 名义原始足迹的记录 |
| --- | ---: | ---: |
| 原始产品采集期间 | 129 | 0 |
| 采集中点前后各 30 秒 | 234 | 0 |
| 采集中点前后各 180 秒 | 1,395 | 0 |

读取范围内属于 12 月 18 日 UTC 的全部记录，在名义原始足迹内也没有动态位置命中。同期记录表明接收站在工作，本次仅排除了这个公开岸基接收站档案作为该景的同期船位来源。资料无法判断雷达搜索域的实际船舶占用，新增可评分面积为 0 km²。不保存原始广播、船标识、坐标或回波。 [匿名回执](receipt.json)
