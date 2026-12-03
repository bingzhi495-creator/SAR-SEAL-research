# Jahnke 论文高雄场景的公开 CPHD 识别

在截至论文提交前的高雄范围内，目录发现 19 个影像条目，其中 18 个有可访问的 Umbra 官方 CPHD 对象。逐个实读 CPHD 头、XML 和有限 PVP 辅助记录。唯一完整重现附录表 A.1 场景 D 全部八个网格值的对象，是 2023 年 4 月 15 日高雄的旧版 `2023-04-15-01-17-53_UMBRA-05`，任务 UUID 为 `00174818-00fe-4c89-bf45-cc6149253707`。同任务新版对象也实读作为对照，完整网格与附录有差。全部候选辅助数据实读 627,701 字节，雷达复数信号读取 0 字节。对象名由公开候选内的唯一数值匹配识别，论文未直接给出文件名。[KTH 附录 A.1](https://kth.diva-portal.org/smash/get/diva2%3A2065875/FULLTEXT01.pdf#page=61) · [旧版官方 CPHD](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/tasks/ship_detection_testdata/00174818-00fe-4c89-bf45-cc6149253707/2023-04-15-01-17-53_UMBRA-05/2023-04-15-01-17-53_UMBRA-05_CPHD.cphd)

| 孔径比例 | 东向 FFT 格数 | 北向 FFT 格数 |
| --- | ---: | ---: |
| 100% | 12,132 | 11,590 |
| 80% | 11,963 | 9,278 |
| 50% | 11,736 | 5,795 |
| 20% | 11,544 | 2,419 |

旧对象含 29,958 条存储矢量。前 34 条缺有限几何，索引 34–43 的几何有限且信号标志为 0，从索引 44 起标志为 1。全百分比用包括 34–43 的有限记录估计波数跨度。部分孔径从索引 44 起，按存储行数乘比例并取整，最后一行分别为 24,009、15,022、6,035。以上是复现时采用的元数据计算规则。旧／新 CPHD 大小分别为 5,897,272,528／16,001,800,368 字节，沿用各自时标和来源。[匿名收据](result.json) · [作者用于推荐网格的源码](https://github.com/TovaJahnke/focusing_SAR/blob/94bb792bfab5d2bf6ef7508c22395762da08f8e0/focusing/main_focus.py#L79)

旧版官方 VV 侧车记录采集区间为 01:17:55.103738–01:17:59.966434 UTC，名义足迹覆盖高雄北部海岸及邻近区域。CPHD 内部 XML 起时和首末发射矢量相对秒数另列于收据。官方两个确切任务目录分别有 5、6 个可列出的对象，涵盖 CPHD、成像与元数据，未发现人工框标签。该场景的民用船舶参照、可评分海面和检测指标目前均为空。论文中的预测框不作参照。[旧版官方侧车](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/tasks/ship_detection_testdata/00174818-00fe-4c89-bf45-cc6149253707/2023-04-15-01-17-53_UMBRA-05/2023-04-15-01-17-53_UMBRA-05_METADATA.json) · [新版官方 STAC](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/00174818-00fe-4c89-bf45-cc6149253707/2023-04-15-01-17-56_UMBRA-05/2023-04-15-01-17-56_UMBRA-05.stac.v2.json)

场景 E（和平港）在 121.68–121.86°E、24.20–24.45°N 的检索框、2022 年初至 2026 年 6 月 2 日的时间窗内无公开空间索引记录。Umbra 官方 S3 的 Heping、Port of Heping、Hualien 命名路径返回空目录。开放目录还包括无地名任务路径，当前场景 E 的具体对象仍待识别。[空间索引查找方法](https://umbra-py.space/replace-crawler/) · [Umbra 官方数据计划](https://umbra.space/open-data/)
