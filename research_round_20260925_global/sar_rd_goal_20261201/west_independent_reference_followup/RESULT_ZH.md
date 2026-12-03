# 两次公开雷达过境的丹麦 AIS 与高分辨率光学参考核验

**丹麦官方档在 2024 年 4 月 3 日 Level-0 雷达采集期间，为公开母产品名义足迹内 123 艘可按广播类型归入民用类别的船提供直接报位。** 同一名义足迹内，有 88 艘在雷达采集中点两侧各 30 秒内至少各报一次。四月过境已经用于模型开发，这次增加的是一个由丹麦主管机关发布的参考来源。10 月 26 日只核验了档案存在及午夜附近的样本，过境时段覆盖仍未知。本轮的四个高分辨率光学事件抽样无新配对。[四月官方时窗汇总](april_official_window.json) · [丹麦应急管理部门 AIS 入口](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/) · [来源总表](availability.json)

## 丹麦官方日档可实际读取

| 雷达母产品 UTC | 压缩日档字节 | 实读字节 | 解出完整记录 | 所读记录 UTC 范围 |
|---|---:|---:|---:|---|
| 2024-04-03 05:24:34–05:25:07 | 549,963,316 | 524,451 | 23,812 | 00:00:00–00:02:32 |
| 2024-10-26 05:08:38–05:09:10 | 636,263,727 | 524,451 | 26,373 | 00:00:00–00:02:18 |

原网页主机的 CNAME 指向官方桶的静态网站，HTTPS 握手在当前环境超时。对同一官方桶使用 eu-central-1 的 HTTPS 对象端点，两日各有六次 HTTP 206 核验。初查中央目录确认两个档案各有一个 DEFLATE 成员，解压尺寸分别为 2,580,513,272 和 3,273,752,395 字节，暂未找到单独的时间偏移索引。字段含秒级时间、经纬度、船舶类型、航速、航向和船长。[4 月档](https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-04-03.zip) · [10 月档](https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-10-26.zip) · [主管部门的数据管理条款](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/)

在 145 个公开 ESA RFInject Level-0 母产品中，144 个有公开足迹。按丹麦及邻近水面包围盒筛选出上述两次。再用 ASF 一级产品目录核对同轨号、同次采集标识及相交的产品时间。SLC 是斜距复数聚焦图，GRD 是地距检测产品，二者的存在不能替代 Level-0 回波源和原实搜掩膜。本轮只查一级产品元数据，确切条目保存在汇总内。[公开 Level-0 目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [ASF 检索文档](https://docs.asf.alaska.edu/api/overview/) · [产品级别回执](availability.json)

## 四月实际报位时窗

在 128 MiB 压缩前缀上限内，按日档顺序以内存解码 **120,586,271 字节**，读取 3,167,806 条带时间行，未见时间倒退，截止 05:31:49 UTC，完整覆盖所需时窗。全程用公开母产品多边形。只将标为 Class A 或 B 且 AIS 类型可明确归为货、客、油、渔、拖、帆或游艇的记录纳入民用子集，按船舶键、时钟和报位去重。

| 母产品名义范围及时间读数 | 个数 |
|---|---:|
| 采集起终各扩 180 秒后的原始足迹内报位行 | 8,001 |
| 2024-04-03 05:24:34–05:25:07 期间的原始足迹内报位行 | 661 |
| 扩大时窗内去重的明确民用报位行／船 | 3,729／253 |
| 采集期间至少有一条足迹内明确报位的民船 | 123 |
| 母中点两侧各 30／60／120 秒均有明确足迹内报位的民船 | 88／100／151 |

双侧报位只表明可进行后续插值核验。123 船是母产品名义足迹和精确母采集时段内的广播数，涵盖范围大于已有十个实搜子域。其报位也可能与其他接收源出自同一船载广播。没有核对与实际脉冲段、有效 RD 海域或报警的逐目标重合，也没有把未广播对象当成非船。[四月匿名结果](april_official_window.json) · [内存流复算脚本](stream_official_april.py) · [原实搜边界说明](../interburst_coverage_audit/RESULT_ZH.md)

AIS 可以给同一观测时刻增加独立船舶正例，也能寻找经过另行确认的实体航标。官方文档明确区分实体和虚拟航标，须先证实航标确实在现场，才可作为明确非船参考。未广播、未接收、身份未决和未读到的记录仍无可计分身份。本轮只保存匿名汇总，数据条款限制与其他资料合并形成可识别个人的数据。[官方 AIS 分类及条款](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/)

## 高分辨率光学与独立到离港记录

| 来源 | 核实结果和边界 |
|---|---|
| Maxar/Vantor 开放光学灾害目录 | 匿名读取两份发布方目录，分别有 55 和 12 个事件。抽查 Maxar 的 Ian、Idalia、Helene、Milton 共四个事件集合，其名义空间包络与 144 个有足迹的 RFInject 产品均无正面积相交。结论限于四个集合。 [AWS 数据注册页](https://registry.opendata.aws/maxar-open-data/) · [原 Maxar 目录](https://maxar-opendata.s3.amazonaws.com/events/catalog.json) · [Vantor 目录](https://vantor-opendata.s3.amazonaws.com/events/catalog.json) |
| HOSS ReID，ICCV 2025 | 作者数据可匿名读 ZIP 范围。实读 320,984 字节，核实 2,557 个 TIFF 及唯一 2,139 字节的说明文件。说明文件未提供日期、时刻或 Sentinel 母产品键，未读 TIFF 内容。论文以跨传感器船身份重识别为目的，优先选锚泊船。可用于外观特征比较，本轮没有核实整景时间、位置或原始回波配对。 [作者论文](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Cross-modal_Ship_Re-Identification_via_Optical_and_SAR_Imagery_A_Novel_ICCV_2025_paper.html) · [作者数据](https://zenodo.org/records/15751352) |
| MOS-Ship，Remote Sensing 2026 | 作者描述主动安排亚米级光学与 SAR 近同步观测、配准及旋转框检测。数据声明没有提供可匿名核验的原始影像和逐景时差清单。 [论文及数据声明](https://www.mdpi.com/2072-4292/18/2/274#data-availability-statement) |
| 美国公开航摄影像 | NOAA 灾后拼接图可提供日期，但官方明确无法给出每块影像的单一拍摄时刻。USGS 加州 2022-03-02 航摄逐帧提供 EXIF，官方给出的时间精度为数分钟、相机定位通常在约 200 m 内。前者可核岸设施，后者只有取得更准的独立时钟与足迹并确认同一时段，才可作运动船正例。 [NOAA说明](https://oceanservice.noaa.gov/hazards/emergency-response-imagery.html) · [USGS逐帧元数据](https://cmgds.marine.usgs.gov/catalog/pcmsc/DataServices/rscc/pcmsc_planecam/SoCA_coastal_20220302_metadata.faq.html) |
| 加勒比港口记录 | 法国研究团队公开 2019 年 528 个港口及停靠时段、平均位置与泊位几何。按加勒比及周边粗略框查到的两次雷达过境均属 2023 年。公开文件是 AIS 导出的交通及停靠资料，粒度适合港靠假设，不能代表海面即时普查。 [作者存档](https://zenodo.org/records/10380638) · [数据论文](https://doi.org/10.1016/j.dib.2024.110617) |
| 台湾港口月报 | 主管部门有按月的国际商港船舶进出港档，主要字段为船类及实际到离港时间。本轮探测的直链在当前环境连接超时，现有目录的台湾粗略框也没有母产品相交。 [政府月度数据页](https://data.gov.tw/en/datasets/99641) |

本轮未下载整日 AIS 或光学影像，未读取雷达科学载荷，未计算检测分数。实搜域的船数与误警分母仍待实测。来源核验用 `python -B probe.py ORDINARY_PUBLIC_CATALOGUE`，四月报位核验用 `python -B stream_official_april.py ORDINARY_PUBLIC_CATALOGUE`。[来源核验脚本](probe.py)
