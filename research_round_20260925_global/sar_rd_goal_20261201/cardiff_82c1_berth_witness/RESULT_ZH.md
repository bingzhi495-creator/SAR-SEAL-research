# Cardiff 民船靠泊日期与 82C1 IW3 原生回波

Cardiff 港 2020 年 12 月档案记录一艘民用货船于 **12 月 2 日**靠 EMR 泊位，**12 月 4 日**离港。两项记录跨过 12 月 3 日 Sentinel‑1A 的过境日。现有记录精确到日期，未核实过境时刻的船位和中间有无移泊。12 月 3 日另有一艘民用船各一条抵、离记录，也只有日期。Cardiff 独立于既有 Swansea 静态展舰资料。EMR 位置代理点距已有 Swansea 250 m 条件性回波支持边界约 **65.838 km**，距离在 EPSG:6933 下计算，两处不能作为同一已掌握的评估水域。[历史港口日志](https://gryphonps.blogspot.com/2020/12/cardiff-fri-4th-december-2020.html) · [准入回执](admission.json)

## 固定泊位范围

- 港务局资料将 EMR 定为 Roath Dock 的 Dowlais Wharf，岸侧许可点为英国网格 **ST 20300 75200**（约 **−3.148828738°，51.470130845°**），只用于定位码头区域。半径 500 m 的码头代理圆全部进入官方 **G3012780248‑ASF** 名义突发足迹。按港图和公开 Roath Dock 水域图斑预定近泊位水点 **−3.147785544°，51.469296478°**，同港池对照点 **−3.147597804°，51.469116879°**。两点距已公布水域边缘约 29.63 和 29.33 m。点位是水域检验位置，船舶位置仍未知。[港务局泊位表](https://www.southwalesports.co.uk/media/owip45cx/ms0259-rec-20220127-abp-sw-pwmp-1.pdf#page=13) · [政府公开泊位图](https://www.orr.gov.uk/sites/default/files/om/abp-colas-south-wales-fac.pdf#page=35) · [公开水域矢量](https://www.openstreetmap.org/way/28278079) · [试验预锁](signal_prelock.json)
- Wayback 成功读取 ABP Live Shipping 的 **2020‑12‑02 06:43:43 UTC** 页面档案，页面含四类航运子页链接和 **0 行**实船明细。对四个子页和四个相关 XML 地址，12 月 1–5 日的指定公开索引查询均返回 HTTP 200 且记录数为 0。现时泊位和活动 XML 均可匿名实读，这只验证当前接口有效。第三方历史日志将交通记录来源合写为 ABP 和其他来源，不能逐行还原原始记录。[历史门户](https://web.archive.org/web/20201202064343id_/https://www.southwalesports.co.uk/live_shipping/) · [现行港务门户](https://www.southwalesports.co.uk/live_shipping/)

## 原生测量

ASF 记录的突发为 **18:06:18.662–18:06:21.780 UTC**。对应 RFInject 第 3 组真实首包 **18:06:18.662453 UTC**，差 **0.453 ms**。实际记录的 1410 行回波只到 **18:06:19.498253 UTC**。基于同采集 ESA 精轨，两个固定水点的 WGS84 零高度零多普勒时刻分别为 **18:06:19.981404** 与 **18:06:19.978174 UTC**，比最后实际脉冲晚 **0.48315 s** 和 **0.47992 s**。因此中心脉冲未被本公开组采到。地表高度 ±5 m 的几何控制改变零多普勒时刻仅约 1–2 μs。[ASF 精确突发](https://cmr.earthdata.nasa.gov/search/concepts/G3012780248-ASF.html) · [公开原始第 3 组](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr/burst_3)

按预锁取得最接近中心的可用 **64** 行，即 **18:06:19.460884–18:06:19.498253 UTC**。匿名解码 **2 块，663,568 B**。截取 **64×4932** 复 I/Q，经距离匹配、Hann 加窗及方位 FFT 得 **64×2428** 非零 RD 点，频率间隔 **26.3409 Hz**。距离直接内积相对差 **5.29×10⁻¹⁷**，Parseval 相对差 **0**。在两个包头时钟解释下，固定近泊位点的预测频率比同斜距镜像低 **20.15/20.39 dB**，同池对照点高 **2.52/2.55 dB**。计算使用包头采样起始与折叠频率，生产级绝对波束增益、码头点时变姿态及邻近散射体尚未校准。镜像响应和弱预测响应均无船体归属。这一回波试验为固定空间位置的回顾性观察，不产生检测或漏检判定。[回波回执](signal.json) · [距离和相位实现](measure_quay.py) · [独立复跑](verification.json)

另一进程重新从公共源读取，两个原生对象及全部科学值完全一致。OpenStreetMap 响应文本的摘要有所变化，两处水点边界距离一致。

本轮新增 **1 条有跨日靠港记录的独立民用候选，0 条具备同期逐点身份的参照，0 个整海域可评分窗口**。复现分别使用 `python -B probe.py <continuation_public> <普通母景目录> <准入输出>` 和 `python -B measure_quay.py <continuation_public> <回波回执>`，离线核验使用 `python -B verify.py`。不保存逐船时间轨迹及原始回波。
