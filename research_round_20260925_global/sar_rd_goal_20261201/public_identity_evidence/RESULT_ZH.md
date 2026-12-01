# 两次几内亚湾开发过境的独立身份覆盖

**3,207.8956 km² 的既有有效海面上，本次新增可核准身份的报警为 0，新增完整人工复核海面为 0 km²。** 本次从历史船载仪器、海面气象报告及事故调查分别核对同日、同时与同一海域。三份来源的观测对象和地理覆盖均有限，现有未匹配报警继续保留身份未决，业务查准率与实际虚警密度继续待审。[匿名结果](coverage.json) · [独立复核](verification.json)

| 2020 年开发日期 | 原有效海面 km² | SAMOS 去重的船日文件 | 全球有效分钟记录 | 雷达时段两端各扩 30 秒的全球记录 | SAMOS 同日进入水域外扩 250 m | ICOADS 同日外接框／外扩水域 | NOSDRA 全国同日事故／外扩水域 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 月 24 日 | 768.3884 | 13 | 16,974 | 12 | 0 | 0／0 | 0／0 |
| 9 月 10 日 | 2,439.5072 | 12 | 17,267 | 24 | 0 | 25／0 | 3／0 |

**船载导航的瓶颈是海域覆盖。** FSU 三个等级各列 49 个平台目录，其中各有 29 个含 2020 年分目录。两日各有 12 个报告平台与雷达时段相符；把时间要求放宽到全天，两日仍各有 0 条导航记录落入相应水域的 250 m 外扩范围。下界和上界同为零，无需依赖模型给出的峰位置。每个日期再抽一份原始 netCDF 与 OPeNDAP 交叉解码，2,879 个时钟值逐项相同，经纬度单分量最大差为 0.000016 度以内。该误差是文本与二进制解码差，船上设备的绝对定位误差另受仪器和一分钟平均影响。[SAMOS 官方产品](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc%3ACOAPS-SAMOS) · [FSU 公开目录](https://tds.coaps.fsu.edu/thredds/catalog_samos.xml)

**区域报告需要逐点检查。** 9 月海气档案返回 25 条位于加宽外接矩形的报告，实际水域与其 250 m 外扩范围均为 0 条。联合事故调查中，9 月的 3 条全国记录均有坐标、设施类型及联合调查日期，全数位于该水域外，记录的“事故日期”精确到日。8 月的两项检索均未取得域内报告。任何一条历史报告都不足以普查当日水面的全部物体。[NOAA 海面报告](https://www.ncei.noaa.gov/products/international-comprehensive-ocean-atmosphere-data-set) · [NOSDRA 资料来源与收录局限](https://www.nosdra.oilspillmonitor.ng/data.html)

此前已核过两条同链来源。ESA Φ-lab 的 145 个 RFInject 基础回波条目与 SARFish 553 个训练景、50 个验证景之间，同日同星同相对轨道的组合为 0；OpenSAR Insight 的船舶归档已核实的观测为 15 景。本次增量是将三条外部身份资料带到既有 8 月、9 月开发海面的实际雷达时段，未增加原生 RD 采集数。以上结论限于列明的公开版本、时间和水域。[ESA 基础回波公开目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [SARFish 作者产品对应表](https://github.com/DIUx-xView/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv) · [OpenSAR 船舶归档](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a) · [口径与复算](METHOD_ZH.md)
