# 公开港区 SAR 独立视向与多通道数据核验

核实了两条能匿名访问、用途不同的路线。**Baltimore 有两颗独立卫星在同一个 3.4 秒窗口提供 CPHD**，但实算同时刻的水平视线只差 **0.554°**，用两路视线速度反解水平速度的条件数为 **206.8**。**Rotterdam 与 Durban 有公开 25 波段 SAR 视频和复数 SLC**，厂商记录全孔径转角分别为 **13.874° 和 17.095°**。视频是随时间推进的单卫星子孔径序列，可试验相对运动和复核运动线索。两个样本的独立秒级船位仍缺少已核验来源。[范围与几何回执](availability.json)

## 两颗卫星同时间照看 Baltimore

2024 年 3 月 28 日，Umbra-07 与 Umbra-08 都是单站、右视、独立采集。用公开 STAC 的采集起终时刻计算，共同窗口为 **3.400001 秒**。CPHD XML 的首末发射支持给出 **3.537765 秒**交集，二者是不同的时段字段。名义共覆盖约 24.05 km²，相当于较小足迹的 96.29%。两幅 CPHD 约为 3.38 GB 和 52.94 GB，只读文件头、XML 及每星两个区间共 **30,832 字节**的脉冲参数，未读取回波负载。[Umbra-07 STAC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/0d23a41d-6441-4800-b8b7-9f1997d5e7dc/2024-03-28-03-28-59_UMBRA-07/2024-03-28-03-28-59_UMBRA-07.stac.v2.json) · [Umbra-08 STAC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/0baf46cc-2755-45f0-ac7b-1402a8b0fc4c/2024-03-28-03-29-02_UMBRA-08/2024-03-28-03-29-02_UMBRA-08.stac.v2.json)

用两颗卫星实际相邻脉冲的发射和接收位置，把有效相位中心插值到同一重叠时刻，并对共同名义地面点求视线。基线约 **8.39 km**，三维视线夹角 **0.519°**，地平面投影夹角 **0.554°**。各自 CPHD 参考时刻与参考地面的方位角差为 1.746°，它不能代表同一时刻的视线差。以共同点计算两条视线在地平面上的雅可比，若两路视线速度各有独立、同为 1 m/s 的标准差，较弱水平分量放大至约 **193 m/s**。这是几何病态性的量级示例。本次未验证跨星相位同步，也未估计任何船速。关键工程价值是同时间双独立观测对照，速度反演仍需额外视角或其他运动参照。[脉冲参数和条件数](availability.json) · [厂商单站/多站元数据定义](https://docs.canopy.umbra.space/docs/collect-metadata)

## ICEYE 长驻留公开子孔径序列

| 公开样本与中心 UTC | 实际采集长 | 厂商全孔径转角 | 中心入射角 | 匿名文件与结构 |
|---|---:|---:|---:|---|
| [Rotterdam，2024-09-04 00:35:46.824](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/09/ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP.json) | 21.223 s | 13.874° | 31.655° | 25 波段视频 TIFF、MP4、三通道 CSI、双分量 SLC |
| [Durban，2024-03-05 10:55:28.820](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/03/ICEYE_KDWN1B_20240305T105517Z_3521349_X23_SLEDF.json) | 23.041 s | 17.095° | 21.448° | 同上 |
| [Houston，2024-05-16 08:00:50.690](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/05/ICEYE_9VK1MC_20240516T080040Z_4076767_X38_SLEDP.json) | 20.449 s | 13.732° | 24.499° | 同上 |

每个文件只匿名读 16,384 字节，均返回 HTTP 206。25／3／2 波段是直接从 TIFF 首目录复核的计数。三份视频产品元数据显示相邻方位子孔径频带重叠 9.47%，属性给了整次开始和结束时间及轨道，所查 JSON 没有逐帧 UTC 表。按视频均匀播放的节奏推定运动时间会混淆播放时钟与雷达时钟。三景的公开 STAC 提供聚焦 SLC，没有列原生脉冲 CPHD。Houston 样本主要覆盖城区和上游水道，商港航道覆盖范围需逐图确认。Rotterdam 和 Durban 可先在水域做相对位移及静物对照，对绝对速度的验证仍取决于逐帧时间、船位和波段间配准。[ICEYE 视频格式](https://sar.iceye.com/latest/productspecification/dataproducts/) · [ICEYE 元数据字段](https://sar.iceye.com/6.0.8/productFormats/metadata/) · [开放库许可](https://registry.opendata.aws/iceye-opendata/)

Baltimore 与 Houston 对应日期的 NOAA 日档各实读 16 字节，确认可匿名取 Zstandard 压缩文件。NOAA 发布的这一版 2024 AIS 按一分钟频率筛选，接近采集时间的具体报位和时序覆盖仍待核实。Rotterdam 港务局的作者存档只有一个 783 字节元数据 XML。尚未核到 Rotterdam 和 Durban 两个采集时段的公开逐船报位。[NOAA 2024 年数据精度和处理](https://www.fisheries.noaa.gov/inport/item/73064) · [Rotterdam 港务局存档](https://zenodo.org/records/19091478)

## 真多通道与其他来源

- **NASA/JPL AIRSAR。** 2000 年 9 月 30 日蔚山海岸的两条航线实际航向为 197° 与 107°。C／L 波段共发射 ATI 的物理基线分别为 1.93／19.8 m、等效复访约 4.4／45.5 ms。两条航线之间的 UTC 间隔未确认。论文的五艘船使用同景船尾迹位移辅助解缠校验，作者未给这些船独立的定位真值。JPL 另一组 Kohala 历史实验说明列出了多基线复干涉图和相关图，文件按六张 CD-ROM 申请获取。对现行 CMR 的 AIRSAR 汇集入口与 ASF ATI 浏览图入口均得到 HTTP 200、零条数据粒度，本轮未取得可匿名下载的复干涉图或原始回波。[蔚山原始论文及参数表](https://airsar.jpl.nasa.gov/documents/workshop2002/papers/O2.pdf) · [Kohala 官方发布方式](https://airsar.jpl.nasa.gov/news.htm) · [ATI 文件规格](https://airsar.jpl.nasa.gov/news/ati_files2.htm)
- **DLR DBFSAR、F-SAR 与 TanDEM-X。** 2019 年北海外场实测为一发六收，实体天线间距 0.2 m，并有机载 AIS；三个飞行例的名义航向及观测时长各异，原论文给了船舶速度汇总。2016 年 F-SAR 北海外场有同步 X、L 及 AIS，双波段并不自动提供足够分散的水平视线。此次实际读到两套公开目录，仍需提供方开通实验文件。TanDEM-X 的 CoSSC 是同次双星的配准斜距复数产品，官方入口按科研提案供给。公开 DEM 和示意资料无法代替这两类相位测量。[DBFSAR 外场 B.2](https://elib.dlr.de/191944/1/DLR_FB_2022_26_JOSHI.pdf#page=178) · [F-SAR 软件产品范围](https://geoservice.dlr.de/data-assets/flly3lyccu22.html) · [TanDEM-X CoSSC 入口](https://tandemx-science.dlr.de/cgi-bin/wcm.pl?page=Tdm-Science-Service-System)
- **NISAR 与 UAVSAR。** 丹麦真实 NISAR RRSD 和对应 RSLC 已得到两条公开 CMR 记录，文件需 Earthdata 登录，配对本身只是同一采集的处理链。NASA UAVSAR 加州 Santa Barbara 2021-10-28 的公共记录可读，具体 ASF 目录匿名请求返回 HTTP 302，官方页面说明档案文件需要登录。该飞线的极化分量和溢油航次可用于反射对照，未核到同艘船的同时间独立航线和公开轨迹。[NISAR 上一轮实测入场回执](../nisar_public_transfer/ALTERNATIVES_ZH.md) · [UAVSAR 飞线产品](https://uavsar.jpl.nasa.gov/cgi-bin/product.pl?jobName=santab_29503_21062_000_211028_L090_XX_01)

本次未下载雷达数据主体、未读取船位行或进行评分。近乎平行的同时间双星、单星长驻留序列、同平台多相位中心提供三种物理证据，足以筛选实验对象。要验证真实船速或真实地面位置，仍需同期独立船位与适当的几何条件。[复算脚本](probe.py)
