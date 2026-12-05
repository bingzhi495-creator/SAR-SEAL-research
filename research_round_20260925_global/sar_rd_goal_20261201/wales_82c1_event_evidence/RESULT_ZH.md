# 威尔士 82C1 的独立民用船位复核

2026 年 12 月 5 日。威尔士 Sentinel‑1A 82C1 的采集时段为 2020 年 12 月 3 日 18:06:16–18:06:48 UTC。原始回波可匿名读取。新增海事调查、救生出航和船载 GPS 三个独立来源，均未提供足迹内可与雷达采集配对的船位。该结果只限下列档案及各自覆盖。现阶段没有新增真值标签或可评分海域。[NASA 母景](https://cmr.earthdata.nasa.gov/search/concepts/G1974046750-ASF.html) · [回波和几何准入记录](../celtic_82c1_iw_admission/RESULT_ZH.md)

## 海事现场调查与港口记录

Erebus 海上风电项目在该地区组织民用船舶交通调查，联合船载 AIS、ARPA 雷达与目视记录。冬季调查从 11 月 22 日 05:30 UTC 开始，12 月 3 日 18:00 UTC 因海况暂停，12 月 5 日 22:00 UTC 恢复，12 月 8 日 10:45 UTC 结束。暂停早于卫星采集开始 **6 分 16 秒**。环境声明同时确认这段期间调查船离开调查站位。公开航迹图汇总了多日轨迹，公开版本的港口进出记录提供年、月汇总，无法定位卫星过境时的单船。官方评估中的长期点位 AIS 对照亦来自较早年份。[项目导航风险评估表 8 与 §5.2.2、§5.3.5](https://www.bluegemwind.com/wp-content/uploads/2020/07/Erebus-ES-Vol-3-Appendix-16.1-Navigational-Risk-Assessment.pdf#page=48) · [环境声明表 16.6](https://www.bluegemwind.com/wp-content/uploads/2020/07/Erebus-ES-Vol-1-Chapter-16-Shipping-and-Navigation_final.pdf#page=23)

## 救生出航与船载 GPS

- Donegal County GIS 保存的 2020–2024 年 RNLI 开放数据副本有 **8,254** 条 2020 年记录。在其覆盖范围内，12 月 3 日共有 **6** 条出航记录，82C1 的外接框内 **2** 条，两条均早于过境 **18 小时以上**。过境扩展 5 分钟窗（18:01:16–18:11:48 UTC）在整个服务内以及该框内均为 **0**。同框 12 月共有 **27** 条，证明筛选接口在该月具有非零覆盖。时间字段描述出航，位置服务描述事件地点，无法仅凭紧邻时刻的单条出航记录获得同刻船体位置。RNLI 现行原始服务已滚动至 2021–2025 年，旧范围描述仍留在服务首页，其 2020 年空集仅代表无覆盖。[Donegal County GIS 历史副本](https://www.arcgis.com/home/item.html?id=7ab4a45d15c74703bac8581eaa6478d1) · [RNLI 现行图层时间范围](https://services1.arcgis.com/evM5NkxAYjTi6XPw/arcgis/rest/services/RNLI_Return_of_Service/FeatureServer/0)
- Cefas 的政府开放 FerryBox 记录包含船载 GPS 和分钟级 UTC，接口报告 **9,205,631** 条测量参数行，多个参数可以共享同一船时刻。在官方数据接口按 datetime 升序，以每页 128 行二分查找，实查 18 页并检查每页时序。唯一跨越目标日的页在 2020 年 11 月 24 日 00:00 UTC 与 12 月 7 日 14:41 UTC 之间没有公开时间点。目标日全地域有效时间点为 **0**。这是该单船公开数据的间断。[Cefas 数据 DOI 与 GPS 质控](https://www.cefas.co.uk/data-and-publications/dois/underway-ferrybox-data-collected-in-north-west-european-shelf-waters-from-2010-onwards/) · [官方记录集](https://data-api.cefas.co.uk/api/recordsets/13196?editMode=false)
- 英国 MAIB 匿名事故表的公开首段有当地日期、位置与经纬度字段，缺少逐事件时分秒字段。故其通用表不能独立提供过境时刻的船位。仅查表头，未扫描全表，没有作当天事故数量判断。[英国交通部 MAIB 开放表](https://maps.dft.gov.uk/maib-data-portal/web-pages/download_files_section.html)

## 同地区改期配对

NASA CMR 在 Erebus 项目附近的固定粗框内查询上述调查的整个日期区间，返回 **17** 个 IW RAW 产品，其中 **13** 个的名义采集时段落在调查工作期间。ESA Φ‑lab 的公开 Level‑0 存储桶列出了完整的 **145** 个 Zarr 条目，未列出这 13 个同期开工产品。11 月 27 日两个 S1B RAW 产品和 12 月 6 日一个产品有确切目录记录。对三者 ASF ZIP 各发单字节 Range 请求，均从 307 转到 302，最终到 NASA Earthdata 返回 HTTP **401**，未读到回波。若今后获得官方回波和调查方可供复核的原始轨迹，可优先从 11 月 27 日 18:05:08–18:06:06 UTC 的两片采集开始，同步核对实际调查范围、时刻及各突发雷达支持。现有登记只建立了粗框与工作时段交集，个体配对和可搜海面尚未验证。[11 月 27 日首片](https://cmr.earthdata.nasa.gov/search/concepts/G1971656034-ASF.html) · [11 月 27 日次片](https://cmr.earthdata.nasa.gov/search/concepts/G1971661591-ASF.html) · [12 月 6 日](https://cmr.earthdata.nasa.gov/search/concepts/G1974554341-ASF.html) · [ESA Φ‑lab 公开目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## 已有匿名公开的正配对

如要立即验证真实回波能否在独立船位对应处形成峰值，本项目既有独立芬兰过境可以复用。已在四个广播船位对应的真实 VV 小窗核验正确方向的 RD 功率峰，中位对比 7.76 dB。其中三处不满足全搜索的邻域要求，完整实测段没有合格船舶广播。计入一条部分孔径后才出现一艘可关联的货船。另一已有来源是 2024 年 4 月 3 日丹麦过境，官方日包与同次 Sentinel‑1A VH 回波的原生突发已实读，34 个内部突发的聚焦足迹共含 80 艘有前后各 30 秒广播夹持的民船。足迹 80 艘的全数 RD 配准与搜索资格仍须核验。这两项是实物正配对的不同验证层级，均不能用名义脚印支持真实查准率或虚警密度。[芬兰实测报告](../finnish_full_water/RESULT_ZH.md) · [丹麦官方日包](http://aisdata.ais.dk/2024/aisdk-2024-04-03.zip) · [丹麦同次回波](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr)

## 复核参数

- RNLI 历史副本用图层 0 的 query，参数为 returnCountOnly=true 和 DateTimeOf 时段，空间筛选用 esriGeometryEnvelope、inSR=4326 与母景外接框。范围以采集起止各外扩 300 秒。另查询 YearofCall=2020 的年度分组与 12 月同框数量。[历史图层](https://services2.arcgis.com/WRtfelnPg3R7bCEW/arcgis/rest/services/RNLI_Return_of_Service/FeatureServer/0)
- Cefas 用记录集 13196 的 data 接口，参数为 orderBy=datetime、resultsPerPage=128，并复核第 62126–62128 页相邻边界。本次核验未保存任何逐点坐标或船舶身份。[Cefas 访问说明](https://www.cefas.co.uk/data-and-publications/cefas-data-hub-apis/)
- CMR 查询使用公开项目附近粗框 −5.8° 至 −5.1°、51.2° 至 51.7°，Sentinel‑1A/B RAW 集合 C1214470561-ASF 与 C1327985647-ASF，起止 2020‑11‑22 05:30 UTC 至 2020‑12‑08 10:45 UTC。遥感存储桶以 recursive=false 列根层，与采集卫星、UTC、绝对轨道和数据条带相交。[CMR 查询](https://cmr.earthdata.nasa.gov/search/granules.json?bounding_box=-5.8%2C51.2%2C-5.1%2C51.7&temporal=2020-11-22T05%3A30%3A00Z%2C2020-12-08T10%3A45%3A00Z&collection_concept_id=C1214470561-ASF&collection_concept_id=C1327985647-ASF&page_size=100) · [回波目录根层](https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree?limit=1000&recursive=false&sort=path)
