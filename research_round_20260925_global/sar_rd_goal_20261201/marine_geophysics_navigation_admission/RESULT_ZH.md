# NOAA 地球物理航线和 PANGAEA 船载导航的同期核查

现有 145 个公开 Sentinel‑1 Level‑0 母景中，固定的 36 景沿海及海洋候选在 NOAA 多波束原始航线目录中没有同期候选。档案直接核验了科学测量项目的时间及空间索引，新增独立同期船位和可评分水域均为 **0**。本次未重算任何模型指标。[NOAA 多波束原始目录](https://gis.ngdc.noaa.gov/arcgis/rest/services/multibeam_datasets/MapServer/2) · [公开 Sentinel‑1 原始档案](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## NOAA 两套航线目录

对固定沿海名单的 36 个母景，使用官方原始多波束图层航线、名义母景外框及航次起止时间，分别查询真实采集期及覆盖前后各扩 180 秒的 UTC 整日。**72 次请求均成功，计数均为 0**。同一接口去掉空间限制，两个对应日期分别实得 10 和 5 项记录。图层日期时区配置为空，日期按 ArcGIS 文档的默认 UTC 解释。航次索引的命中与缺失描述它公布的地理和时间范围。对于没有被测绘档案收录的船只，是否在场仍未知。[图层字段](https://gis.ngdc.noaa.gov/arcgis/rest/services/multibeam_datasets/MapServer/2) · [时间字段约定](https://developers.arcgis.com/rest/services-reference/enterprise/query-feature-service-layer/)

另一套 NOAA MGD77 地球物理全球目录独立返回了 **399 条**含 2019–2025 年的调查记录。逐案以公布的起止年和航线外接框预筛，145 景中得到 2 个母景与 3 个调查编号的候选，均在 36 景沿海名单之外。1 条缺少外框的调查通过实际公开简化航线复核后，同年几何相交数为 0。两景候选接着由官方航次日期排除，1 月 12 日过境对应的两个航次分别在 7 月和 11 月进行，6 月 23 日过境对应的航次从 8 月 25 日开始。未读取地球物理原始测线。NOAA 对提交进入公共分发的航线资料说明其进入国际公共领域。本次交付仅使用公开索引及汇总。[MGD77 说明与访问政策](https://www.ngdc.noaa.gov/mgg/gdas/) · [NA127 官方归档](https://www.ncei.noaa.gov/archive/archive-management-system/OAS/bin/prd/jquery/accession/details/253580) · [11 月航次目录](https://data.noaa.gov//metaview/page?header=none&view=getDataView&xml=NOAA%2FNESDIS%2FNGDC%2FMGG%2FMultibeam%2Fiso%2Fxml%2FHLY21TG_Multibeam.xml) · [8 月航次目录](https://www.ngdc.noaa.gov/ships/healy/HLY21TD_mb.html)

## 实际船载位置与延期核验

PANGAEA 的两份 CC BY 4.0 已发布本船导航表分别实读 4,487 条和 5,220 条记录。各有 144 条位置落在相应的雷达日期。两景的前后 180 秒各找到一条同日船载记录，两条位置均落在母景外，全天也没有域内位置。PANGAEA 公开地理时钟约定使用 UTC，所读两表为十分钟抽样，同景全秒导航的公开能力仍需另行核对。[SO279 原表](https://doi.pangaea.de/10.1594/PANGAEA.933671) · [MSM130 原表](https://doi.pangaea.de/10.1594/PANGAEA.973865) · [PANGAEA 时钟约定](https://wiki.pangaea.de/wiki/Event)

| 原始母景 | 船载导航表 | 最近时标至雷达窗 | 母景内同日报位 |
|---|---|---:|---:|
| CAB1，2020‑12‑27 | SO279 | 167 秒 | 0 |
| D3C7，2024‑07‑13 | MSM130 | 2 秒 | 0 |

Eurofleets 官方开放目录实读了 21 项航次元数据。ERODOTO 的公布计划期使其与 DF54 的 2023 年 6 月 27 日采集同日。项目办公室登记延期，执行报告写明实际航期为 7 月 1–11 日。目录中的计划日期不能提供该次原始回波的海上位置。[Eurofleets 公开目录](https://erddap.emodnet-physics.eu/erddap/tabledap/EUROFLEETS_CRUISE_METADATA.html) · [实际航次报告](https://www.eurofleets.eu/download/ERODOTO-Cruise-Report.pdf#page=23)

同目录脚本接收普通 RFInject 的 CMR/CDSE 缓存和已经发布的沿海名单回执。仅保留聚合、公开调查编号、官方入口与读数指纹。船载逐点坐标和原始雷达回波均未保存。

