# 威尔士西岸 Sentinel‑1 IW 82C1 独立采集准入核验

2026 年 12 月 5 日。已用匿名公开资料建立 2020 年 12 月 3 日 **18:06:16–18:06:48 UTC** 的新 Sentinel‑1A IW 候选。从该次真实 VV 原始回波读得两个短窗，各生成 **32 × 512** 斜距–方位多普勒矩阵，其中一窗所属官方突发具有较大制图海面。已读爱尔兰官方科考船航行记录在过境近时有实测点，点均在母景框外。当前可作为大范围独立采集的源数据候选，仍缺实际可搜海面与完整船舶参照，正式工程分数未计算。[NASA CMR 母景](https://cmr.earthdata.nasa.gov/search/concepts/G1974046750-ASF.html) · [ESA Φ‑lab 公开回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr)

## 原始回波验证

母产品为 `S1A_IW_RAW__0SDV_20201203T180616_20201203T180648_035525_04274E_82C1.SAFE`。公开 Zarr 目录共有 36 个 VV 组。实读的是 ESA Φ‑lab 基线 `echo`，即发布方已解码的实测 Level‑0 I/Q。成员内容未注入 RFI。第 0、12、25 组的 VV `echo/zarr.json` 均可读，对应 VH 路径均为 HTTP 404。原产品名仍标记双极化。本次只验证公开 VV 资产，尚无该采集的原生 VH 测量。[RFInject 数据组织和 `echo` 定义](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/README.md?code=true)

| 实测短窗 | 32 条连续回波包 UTC 首末 | 有限 I/Q 阵列 | RD 非零格 | 距离采样间隔 | 多普勒格间隔 |
| --- | --- | ---: | ---: | ---: | ---: |
| 第 12 组，IW3 | 18:06:26.937279–18:06:26.955666 | 32 × 3,016 | 16,384／16,384 | 3.194828 m | 52.681791 Hz |
| 第 25 组，IW1 | 18:06:38.818428–18:06:38.836479 | 32 × 3,883 | 16,384／16,384 | 2.329562 m | 53.660280 Hz |

两个 `burst_<n>/zarr.json` 均以 `bytes=0-109999` 读取，核对响应 `206` 和 `Content-Range`。再读两个数组元数据，实际共 221,334 B。基线 `echo/c/0/<列块>` 五个对象均完整实收 HTTP 200，共 1,261,544 B，单对象上限 1,200,000 B。按发布方 Zarr v3 数组声明先用 Zstandard 解压，再用小端 `complex64` 复原。保留前 32 行，各自自首列块取表中 I/Q 宽度。首 32 个包均通过同步、无错误、同波束、同距离参数和连续 PRI 编号校核。以包头初频、调频率和脉冲时长生成线性调频匹配参考，取距离压缩有效区的 512 格，再用 Hann 慢时间窗和单位范数中心化 FFT。距离直接内积抽查的峰值归一化误差不超过 7.48 × 10⁻¹⁶，Parseval 相对误差不超过 2.63 × 10⁻¹⁶。没有持久化回波或矩阵。

| 基线回波相对路径 | 实收（B） | 响应 SHA‑256 |
| --- | ---: | --- |
| `burst_12/echo/c/0/2` | 333,566 | `b679a1519bf8d58154dae791dfd655c21d69d613447b14313cb199e5005c7c44` |
| `burst_12/echo/c/0/3` | 339,960 | `07118b58f4a1152c92ab2eb0951227fab7ad540dc7fe3c2f1c18287713e684bf` |
| `burst_25/echo/c/0/6` | 195,045 | `32ac1381f19d5dbc23080dcff98c427055d2227a042bca6cebf72151c7f652cf` |
| `burst_25/echo/c/0/7` | 196,300 | `bf0eddbec6fa4b7a871bffd9c1905487ef4daf4a3c5b99d124b4a7bbbd7e3f46` |
| `burst_25/echo/c/0/8` | 196,673 | `bc205dcbce4a7c99ca76f2fb831583539d6ee3a88c1505be192e028b714da554` |

## 名义海面与实际搜索资格

NASA CMR 的原始产品名义足迹 **54,380.28 km²**，与 Natural Earth 1:10m 海面相交为 **32,717.85 km²**。官方版 Natural Earth Shapefile 和此前保存的 v5.1.2 海面 GeoJSON 分别计算父景海面，两者相差 0.003 km²。取 NASA CMR 同绝对轨道 `035525`、采集条带 `04274E`、VV 且 SLC 标称起止与原始母景时间重叠的 39 个聚焦突发。其多边形并集与原始母景及海面相交为 **31,329.72 km²**。边界在经纬度相交后按 0.025° 细分，采用 WGS84 全球等积投影 EPSG:6933 计量。同一景重叠部分只计一次。[NASA RAW 目录](https://cmr.earthdata.nasa.gov/search/concepts/G1974046750-ASF.html) · [NASA SLC burst 查询](https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2709161906-ASF&temporal=2020-12-03T18%3A06%3A10Z%2C2020-12-03T18%3A06%3A55Z&bounding_box=-7%2C50.6%2C-2.5%2C53.2&page_size=150) · [固定版本海面](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_10m_ocean.geojson)

对 36 个 `burst_<n>/zarr.json` 分别请求 `bytes=0-8191`，一轮首包读取合计 294,912 B。聚焦时间窗相邻重叠，直接按时间相交通常得到两个匹配。按同轨、同条带、同波束及首实测包 UTC 与 CMR `time_start` 绝对差选取最近者，使用 2 ms 准入容差。**35 个组**一对一通过，其中 IW1／IW2／IW3 分别为 12／12／11，最大时差 **0.984 ms**。首个 IW3 组有 1,017 行，较同景常规 IW3 的约 1,410 行短。其首包距最近 CMR 开始时间 **233.306 ms**，未纳入该严格交集。通过组中 29 个具有正的名义海面。它们与原始母景及海面的去重并集是 **29,053.59 km²**，比按母景时间重叠得到的 39 突发包络更紧。

其中第 12 组对上 `G3012741747-ASF`，首包差 0.279 ms，名义海面为零，可用作陆面短窗控制。第 25 组对上 `G3012742028-ASF`，首包差 0.428 ms，其名义海面为 **1,727.56 km²**。已实读的 I/Q 只有两个短矩形，实际雷达照射范围、完整慢时间支撑和 RD 搜索掩膜仍需沿几何模型复核。上述海面均为目录及制图交会值，尚未用于误警分母。[IW3 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3012741747-ASF.html) · [IW1 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3012742028-ASF.html)

## 独立船位实读

- 爱尔兰 Marine Institute 的科研船 `imipublicunderway` 从匿名 ERDDAP 实读。过境附近 **18:03–18:10 UTC** 的不设地域查询有 **2** 条真实航行位置，分别为 18:05 和 18:10。施加母景包围框（−6.7911° 至 −2.6718°、50.7580° 至 53.0014°）后，近时时窗及整 UTC 日均明确返回 `nRows=0`。两条近时观测还是五分钟间隔，原始服务未提供满足紧时序的场内船位。[Marine Institute 匿名 ERDDAP 元数据](https://erddap.marine.ie/erddap/info/imipublicunderway/index.html)
- OpenOceanNetwork 的公开 `/position` 对该面及近时时窗返回 HTTP 200、空数组。其文档样例日期的时间阳性对照也空，因此没有建立历史来源的实际覆盖。英国/爱尔兰同期区域点档仍缺。MMDEC 同类公开逐船资料的观测年月为 2023 年 7 月至 10 月，与本景不同时。[OpenOceanNetwork API](https://api.openoceannetwork.com/schema/scalar) · [MMDEC 发布](https://zenodo.org/records/17491518)
- 另一次独立复核完整读取了同日 ICOADS 船载气象五字段。精确母景多边形内全天有 56 条船舶平台报告，距过境中心最近为 392 秒，过境期间及中心前后 300 秒内均为零。该覆盖仅限于向此气象档案贡献数据的船舶。[ICOADS 独立核验与复算](../wales_icoads_reference/RESULT_ZH.md)

**工程资格**。这些来源未给出可评分的同期场内逐船参考，原始样点也未对应到已核验的全搜索水面。当前也缺无 AIS 船舶的系统核验。三项联合工作点所需的查准率、召回率和每 1,000 km² 的虚警密度均未评分。原定正式确认各采集仍保留。这里只保存公开来源、匿名合计和有限传输摘要。
