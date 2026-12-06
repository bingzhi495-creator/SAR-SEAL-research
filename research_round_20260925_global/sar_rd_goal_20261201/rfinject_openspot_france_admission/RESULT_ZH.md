# 法国 OpenSpot 1.5 m 全色光学与 RFInject 采集配对

2026-12-07 完成公开数据核验。2019–2025 年的 OpenSpot 全色发布包含 **1,718 个**带实拍日期及图幅几何的 1.5 m 记录。五个 RFInject 候选母景与图幅有 **634 对**正面积重叠，其中 **0 对**同时满足同一 UTC 日。本轮新增可评分海域 **0 km²**。

OpenSpot 是 DINAMIS 与 Airbus 开放的法国本土及科西嘉岛年度正射覆盖。公共应用的说明给出 1.5 m 全色产品与数据许可。本轮实际访问该应用使用的七个年度目录，以目录单项 `img_date` 为实拍日，不把年度发布标签当作时钟。从既有 145 条公开 RAW 目录回执用覆盖法国本土及科西嘉岛的宽范围预筛，再向 NASA ASF CMR 实取 5 个母景的官方多边形和采集起止 UTC。比较按原始母景 UTC 全日期进行，图幅空间关系以多边形正面积交为准。一次 HTTP 500 经重新查询恢复，最终七个光学目录及五个 CMR 查询均完整成功。 [DINAMIS 开放资料说明](https://dinamis.data-terra.org/diffusion-open-data-couvertures-france/) · [OpenSpot 应用](https://openspot-dinamis.data-terra.org/) · [ASF CMR](https://cmr.earthdata.nasa.gov/search/) · [实测汇总](receipt.json)

| RFInject 母景 | 历年真实图幅空间交 | 最近实拍日相对母景 | 同日且有空间交 |
|---|---:|---|---:|
| 82C1 | 0 | 无空间交 | 0 |
| 40DA | 156 | 早 61 天 | 0 |
| 3E2A | 230 | 早 54 天 | 0 |
| 79BF | 64 | 早 22 天 | 0 |
| CAB1 | 184 | 晚 116 天 | 0 |

英吉利海峡 CAB1 的最近空间交光学图幅采自 2021-04-22。以这张图幅的公开浏览图作为访问对照，实际收到 JPEG 前 65,536 字节，HTTP 206，头部尺寸 994 × 1,054，未见 EXIF 曝光钟。这个对照验证图幅和公开浏览对象对应，不能作为 2020-12-27 雷达过境的船舶参考。79BF 雷达日有 6 个法国境内同日图幅，和其雷达多边形均无正面积交。 [CAB1 时空来源](../alternative_civilian_iw_archives/RESULT_ZH.md) · [公开浏览图](https://openspot-dinamis.data-terra.org/api/lien_jpg/QL_S7P_2021042238500684CP.JPG)

结论限于实际公开的七批法国年度全色图幅。完整商业 SPOT 档案、未发表图幅与其它产品未获核验。本轮没有访问产品申请表、没有读取全分辨率光学或新波形。目录时钟只有日期，但已足以排除上述候选进入 ±180 秒筛查。 `python -B probe.py` 可复算，依赖 Requests、Shapely 2 和 Pillow，默认用同一续作目录已有的匿名母景回执。 [复算源码](probe.py) · [数据使用政策](https://dinamis.data-terra.org/en/dinamis-services/)
