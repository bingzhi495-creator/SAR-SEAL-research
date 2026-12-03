# 高密度民用港口船舶参考与公开相位历史交集

核对安特卫普、巴塞罗那及一套独立的 11 港口轨迹档，首轮未得到新增合格同次采集。验证了安特卫普四景的公开 CPHD 字节读取，密集船舶档案的年份与实际雷达采集相差近一年。没有下载船位文件、雷达信号块或整景数据，未产生对象级标签、命中和误报计数。

## 安特卫普

University of St Andrews 等作者的 CC BY 4.0 历史档实际记录 **2023-12-31 至 2024-01-24**。原始观测经筛选得到 956,995 条运动轨迹记录、2,377 个假名船舶键。停船和少于三点的运动片段被排除，部分日期少测。公开持出完整表 14,363,369 字节，训练表 200,836,088 字节。档案明确禁止重新识别船舶。即使将来取得时间重合的影像，这套资料也只许可在有可用轨迹的范围判断移动目标，不能据此判定无 AIS 的水域或停泊船的真实误报状态。[作者数据与说明](https://doi.org/10.17632/smb56stcdx.1) · [公开文件清单](https://data.mendeley.com/public-api/datasets/smb56stcdx)

Umbra 官方命名港口前缀列 227 个对象，未分页。四个 CPHD 各实取且只取首 4,096 字节，均收到 HTTP 206 和所请求的精确 Content-Range。其样本块未读，表中是独立 STAC 时间，未用产品名时间充作脉冲起点。对象大小约 25.64–31.63 GB。[官方安特卫普索引](https://umbra-open-data-catalog.s3.amazonaws.com/?list-type=2&prefix=sar-data%2Ftasks%2FPort%20of%20Antwerp%2C%20Belgium%2F&max-keys=1000)

| STAC UTC 起止 | CPHD 文件总字节 | 官方对象 |
|---|---:|---|
| 2024-12-21 21:48:41–21:48:49.2 | 25,636,743,104 | [UMBRA-08](https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/Port%20of%20Antwerp%2C%20Belgium/8832706e-e041-4ce0-b166-db8ec5191833/2024-12-21-21-48-40_UMBRA-08/2024-12-21-21-48-40_UMBRA-08.stac.v2.json) |
| 2025-01-14 10:33:27–10:33:37.4 | 28,914,711,680 | [UMBRA-09](https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/Port%20of%20Antwerp%2C%20Belgium/22594b5a-2d80-4090-ab6e-d5fbfd1d6c83/2025-01-14-10-33-26_UMBRA-09/2025-01-14-10-33-26_UMBRA-09.stac.v2.json) |
| 2025-01-22 21:18:01–21:18:08.2 | 31,626,489,152 | [UMBRA-08](https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/Port%20of%20Antwerp%2C%20Belgium/14a7a36e-34f1-4d41-9eca-630f4bfed243/2025-01-22-21-18-00_UMBRA-08/2025-01-22-21-18-00_UMBRA-08.stac.v2.json) |
| 2025-01-29 10:39:46–10:39:55 | 28,629,161,536 | [UMBRA-10](https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/Port%20of%20Antwerp%2C%20Belgium/16185e61-e73d-4891-8e74-e4d96215d661/2025-01-29-10-39-45_UMBRA-10/2025-01-29-10-39-45_UMBRA-10.stac.v2.json) |

另外枚举 Capella 两个月日期目录，共 9 个 CPHD STAC 对象，均成功取得足迹，交安特卫普固定港口矩形为 0。ICEYE 同两月有 18 项，实际落入参考日期窗的为 0。[Capella 2023-12](https://capella-open-data.s3.us-west-2.amazonaws.com/?list-type=2&prefix=stac%2Fcapella-open-data-by-datetime%2Fcapella-open-data-2023%2Fcapella-open-data-2023-12%2F) · [Capella 2024-01](https://capella-open-data.s3.us-west-2.amazonaws.com/?list-type=2&prefix=stac%2Fcapella-open-data-by-datetime%2Fcapella-open-data-2024%2Fcapella-open-data-2024-01%2F) · [ICEYE 根目录](https://iceye-open-data-catalog.s3.amazonaws.com/catalog.json)

## 巴塞罗那

Universitat Politècnica de Catalunya 的岸基接收站开放了 2020–2024 逐月档，CC BY 4.0。文件内按 1–2 日组织。公开字典经 HTTP 200 取得 15,569 字节，明确 `receiver_timestamp` 为 Barcelona 本地时间并含夏令时，转换应按 Europe/Madrid 的历史日期。传感端接收时间和 AIS 消息内部时间须分开。作者记录了停电或设备故障造成的无覆盖时段。公开范围未证明该接收站对最外围调查区有完整曝光。[作者档案](https://doi.org/10.34810/data2026) · [官方文件元数据](https://dataverse.csuc.cat/api/datasets/:persistentId/?persistentId=doi:10.34810/data2026) · [官方数据字典](https://dataverse.csuc.cat/api/access/datafile/557419)

利用已有 144 个带几何的 ESA RFInject 对应原始产品目录记录，在港区及更宽的近海矩形均无交。ESA 发布目录有 145 项，本次可用于地理检查的是有目录足迹的 144 项。Capella Maritime 官方索引 33 个 CPHD STAC 全部读取成功，无交。ICEYE 官方三种 Dwell 模式的 57 个时限内 STAC 全部读取成功，无交，合计元数据 469,374 字节。ICEYE Dwell 仅为复值影像/视频备选，不作原生 CPHD 归类。[ESA 回波](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Capella Maritime](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-use-case/capella-open-data-maritime/collection.json) · [ICEYE 根目录](https://iceye-open-data-catalog.s3.amazonaws.com/catalog.json)

## 独立 11 港口档案

另一独立档覆盖 2023-10-01 至 31，包括新加坡、釜山、安特卫普、洛杉矶、南安普顿、奥克兰、利沃诺、开普敦、格但斯克、利马索尔和阿尔赫西拉斯。来源为 AISStream 岸基接收，已使用假名，公开单个 ZIP 为 80,844,560 字节，未下载。实测该月 Capella 有 3 个原始相位历史 STAC，ICEYE 有 1 个影像 STAC，现存 RFInject 有 1 个带母产品足迹的原始记录。各自在全部 11 个名义港矩形均无交。Umbra 按港名检查的新加坡、釜山、安特卫普及长滩任务前缀均有 CPHD，年份晚于该档。[作者机构报告](https://research-portal.st-andrews.ac.uk/en/datasets/ais-data-from-11-ports-around-the-globe/) · [原档案及许可](https://doi.org/10.17632/r37vwd493d.1) · [Capella 同月目录](https://capella-open-data.s3.us-west-2.amazonaws.com/?list-type=2&prefix=stac%2Fcapella-open-data-by-datetime%2Fcapella-open-data-2023%2Fcapella-open-data-2023-10%2F)

几何筛选用 STAC/CMR WGS84 多边形与预设港口矩形相交，水域和时空同刻统计仅在取得交集后才执行。以上负结果只限列出的档案及窗口。安特卫普已有可分段读取的真实雷达入口和外部船位来源的明确空档，巴塞罗那已有高密度参考和可复核的真实雷达入口缺口。
