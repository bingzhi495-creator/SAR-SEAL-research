# 亚得里亚海同次民船与海上系泊观测核验

2022 年 10 月 6 日 05:19:43 至 05:20:16 UTC 的 Sentinel-1 VH 过境，在下表核验的公开入口中取得 **0 条可对时、可定位的民船参考**。本景的实际船数、整海船检出率、每面积虚警均保留为空。另有 **1 处独立的系泊观测浮标**在突发与海域的交集中，能由主管科研机构的几何资料和过境日的原始环境观测交叉确认。[匿名复算结果](results.json) · [过境与名义水面登记](../adriatic_reference_intake/catalogue.json)

| 民船参考候选 | 实查结果 | 本次适用范围 |
|---|---|---|
| 欧洲海洋观测与数据网络 EMODnet | 公开船流密度是 1 km 网格逐月汇总；该机构说明其商业 AIS 源不获准向第三方分发。 | 适合研究月份交通强度，不能确定该 33 秒内有哪艘船。[官方答疑](https://emodnet.ec.europa.eu/en/frequently-asked-questions-faq) · [密度元数据](https://ows.emodnet-humanactivities.eu/geonetwork/srv/api/records/0f2f3ff1-30ef-49e1-96e7-8ca78d58a07c) |
| 欧盟 EMSA SafeSeaNet | 可交换实际船位。历史资料实行申请和访问控制。 | 无匿名可取的本景逐点记录。[官方访问资格](https://www.emsa.europa.eu/fc-default-view/item/2078-requesting-access-to-safeseanet.html) |
| 克罗地亚与意大利 GUTTA 项目 | 原报告的六艘渡轮 AIS 观察期在 2019 年 12 月至 2020 年 12 月。 | 地区和船型适用；年份不覆盖本景。[原项目报告](https://zenodo.org/records/6974180/files/GUTTA__D.4.2.2.pdf) |
| 意大利 CNR AdriFOOS 实船仪器 | 一个正式版本覆盖 2012–2020 年。另一个公开商用渔船数据流始于 2023 年 7 月 16 日。 | 两个经核实的公开版本都没有覆盖 2022 年 10 月 6 日。[早期观测论文](https://essd.copernicus.org/articles/15/3513/2023/) · [新数据流元数据](https://data-nautilos-h2020.eu/erddap/info/Adrifoos_FV/index.html) |
| NOAA ICOADS 海面气象逐报 | 独立解析同日两份原档。NetCDF 子集 182,842 条，IMMA 总报 212,562 条，完整母景全天均为 0。 | 探测不到该时刻的志愿观测船；该资料也接收浮标等平台，同一资料体系的两版本不能合算为独立次数。[当日官方目录](https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/nrt/daily/2022/10/) · [IMMA 字段规范](https://www.ncei.noaa.gov/pub/data/vosclim/R3.0-imma1_short.pdf) |

NOAA 两份档案的坐标和时刻均有效。母景外接矩形内全天也是 0 条。将矩形向四边各扩大 2°，分别出现 361 和 392 条，证明地区筛选确实遇到了附近的观测。以产品起止各宽放 30 秒，全球分别有 205 与 286 条，母景仍为 0。只读取该日的 5.1 MB 和 16.1 MB 原档；NetCDF 文件内载明允许不受限制地使用与分发。[官方资料说明](https://www.ncei.noaa.gov/products/international-comprehensive-ocean-atmosphere-data-set) · [聚合结果及文件摘要](results.json)

**浮标的独立证据。** 意大利国家研究委员会记载该海洋观测浮标由链条系泊于海底。其管理方给出的固定位置落入 1 个已由包头时刻与官方聚焦目录匹配的突发足迹内；与公共水域内原先两期登记的 50 处固定平台均相距超过 1 km。它增加了 1 处不同类型的非船地点。[管理机构的系泊说明](https://www.ismar.cnr.it/cosa-facciamo/infrastrutture-oceanografiche/costa-romagnola-boa-meteo-oceanografica-e1/) · [原有固定平台登记](../adriatic_reference_intake/structures.json)

Riminucci 等发布的温度、溶解氧、叶绿素 a 数据由该浮标实测。只读取公开 CSV 的 230,001 字节；时间覆盖跨越目标日的两端。目标日有 23 行，去重后有 19 个不同时间点，三项测量均有效。时间字段没有 UTC 偏移。若采用 UTC，过境中点之前 19.49 分钟、之后 40.51 分钟都有观测；若采用当地夏令时 UTC+2，则为之前 79.49 分钟、之后 40.51 分钟。两种解释均支持当日系泊站在工作。浮标瞬时偏移、实际雷达亮度和附近是否有船仍未测。原档许可为 CC BY-NC 4.0，这里仅给出归属和汇总，未包含原档数据行。[Riminucci 等，2025，数据与许可](https://doi.org/10.5281/zenodo.14748898) · [聚合复算代码](audit.py)

本项只核验外部参照。50 处平台与这一处浮标在空间上不同，所涉档案的时间和观测证据各有范围。已发表的 17 处平台信号实测应继续用其原分母，浮标仍待雷达信号对应。
