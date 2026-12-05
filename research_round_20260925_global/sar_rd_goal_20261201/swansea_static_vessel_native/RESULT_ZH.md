# Swansea 两个民用历史泊位与 82C1 原生回波的交叉核验

同一 Sentinel‑1A IW2 VV 过境有两个独立档案支持的静态泊位参考，位置在官方聚焦突发足迹内，附近可读到公开原始复回波。此次有可复现的泊位和原生采集对应关系。船体在过境秒级的可见状态、模型检出结果和海域分母均待核实。[官方 82C1 母景](https://cmr.earthdata.nasa.gov/search/concepts/G1974046750-ASF.html) · [同轨 IW2 VV 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3012741605-ASF.html)

## 独立泊位证据

Swansea Museum 把退役民用拖轮 Canning 和灯船 LV91 Helwick 列为浮水展品。官方船籍把 Canning 描述为固定浮水展品，港方 2019 年泊位图标出两艘船。受访馆方负责人说明，前一次入干船坞为 2013/14 年，此后新一轮干船坞计划在疫情期间搁置。两张实际照片的作者记录日期分别为 2021 年 6 月 20 日和 10 月 19 日，晚于雷达过境 199 天和 320 天。证据支持长期泊位及船只类型，2020 年 12 月 3 日 18:06:23 UTC 没有现场照片可以独立确认船体像素。Canning 使用照片作者标注的被摄对象点，LV91 使用照片条目在泊位一带的地理参考点，二者作为点位近似。[博物馆展品](https://www.swanseamuseum.co.uk/visit-swansea-museum/boats-and-ships-on-display/) · [官方船籍](https://www.nationalhistoricships.org.uk/register/4/canning) · [港方泊位图](https://www.swanseamarina.org.uk/wp-content/uploads/2019/01/Marina-Pontoon-maps.pdf#page=2) · [馆方访谈第 92 页](https://www.nationalhistoricships.org.uk/sites/default/files/2025-04/historic_ships_research.pdf#page=93) · [Canning 照片](https://www.geograph.org.uk/photo/7000005) · [LV91 照片](https://commons.wikimedia.org/wiki/File:Helwick_Light_Vessel_in_Swansea_Marina_-_geograph.org.uk_-_6879630.jpg)

Swansea Council 另记第三艘民用船 Seamark 约自 2013 年起滞留码头。官方船籍确认至少自 2020 年滞留，并记载 2026 年 6 月从 Helwick Pontoon 移走。过境时的具体点位仍待核实，因此此次空间结果只纳入上述两个参考点。[市议会报告](https://swansea.moderngov.co.uk/documents/g11949/Public%20reports%20pack%20Thursday%2016-Oct-2025%2009.00%20Cabinet.pdf?T=10#page=42) · [Seamark 船籍](https://www.nationalhistoricships.org.uk/register/2694/seamark)

## 实读原生回波的覆盖

NASA 目录在该港区返回同一 IW2 突发的 VV 和 VH 两个条目，时间均为 2020 年 12 月 3 日 18:06:23.100–18:06:26.208 UTC。两个参考点均落入 VV 名义足迹。公开 RFInject VV 第 8 组首包为 18:06:23.100975 UTC，与 VV 突发目录起时相差 0.975 ms。同源 ESA 精轨的 WGS84 零高度单站估算给出两个点的零多普勒时刻 18:06:23.679564 和 18:06:23.683943 UTC，斜距分别约 897,458.23 m 和 897,446.42 m。实际读取的 64 脉冲接收时刻为 18:06:23.657585–18:06:23.700981 UTC。按首包距离门参数估算，两个参考点都在已读分块快时间样本范围内。这一估算的生产链时延、绝对指向和泊位点高程仍待标定。[精轨文件目录](https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2020/12/) · [公开 VV 第 8 组](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr/burst_8)

最终公开分块传输 255,270 字节，解压得到有效复回波。截取 64 × 1,505 个 I/Q 点，经 Hann 加窗和方位向 FFT，得到 96,320 个有限且非零的快时间 × 方位多普勒点，能量误差在所用精度内为 0，多普勒查样间隔 22.68 Hz。此前的四块距离压缩尝试在混合精度下未通过独立数值核验。该输出止于未距压变换，两个泊位的船体信号归属、可分辨性和整景检测指标尚无结论。原始回波、光学照片和向量均未写入交付文件。[分块公开入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr/burst_8/echo/c/8/11)

同目录脚本可用工程中已发布的 Celtic 82C1 公共解析模块重放，默认复核目录、实读分块和方位 FFT，可选精轨重放。

