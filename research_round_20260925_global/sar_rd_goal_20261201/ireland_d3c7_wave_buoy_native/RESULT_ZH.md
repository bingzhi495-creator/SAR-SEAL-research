# 爱尔兰 D3C7 过境前后实测波况与原生 RD

爱尔兰 Marine Institute 的官方时序中，Mace Head 和 AMETS Berth B 在 2024 年 7 月 13 日 Sentinel‑1A 过境前后均有实际波况记录，两站的公布坐标分别落入 D3C7 两个不同的 IW1/VH 突发。各实读一个 64 脉冲原生 RD。名义距离下 Mace Head 固定点比局部同频背景强 **4.47–4.49 dB**，与西侧 800 m 水点接近。AMETS B 固定点低于局部同频背景 **2.27–2.28 dB**。两站在 ±50 m 距离原点控制间均改变正负。历史记录的经纬度是站位，未有逐包浮标 GPS 或同次船舶真值。 [源数据说明](https://erddap.marine.ie/erddap/info/IWaveBNetwork/index.html) · [登记](prelock.json) · [回波](signal.json)

## 独立站位及时间

`IWaveBNetwork` 匿名实读 18:12–18:34 UTC 的波况表。Mace Head 有 13 条、AMETS B 有 7 条站位一致且显著波高有限的实际观测。各站取包中心两侧最近的报告，限每侧 300 秒。四条波高报告的 QC 值均为 0，按发布者字段说明，该值表示未做质控。报告不能用于瞬时海面高度改正，统计中没有将波高或时间戳当作浮标 GPS 修正。 [站点与变量说明](https://erddap.marine.ie/erddap/info/IWaveBNetwork/index.html) · [有界请求与独立时间差](geometry.json)

| 站点与精确突发 | 64 个回波的 UTC 区间 | 前／后报告相对于窗中心 | 前／后显著波高 |
|---|---|---:|---:|
| Mace Head，IW1 第 11 组 | 18:23:35.515358–18:23:35.552040 | −35.534 s／+84.466 s | 34／34 cm |
| AMETS Berth B，IW1 第 26 组 | 18:23:49.540260–18:23:49.576958 | −49.559 s／+190.441 s | 119／118 cm |

AMETS B 采用实际观测行公布的名义站位。Data.gov.ie 同一部署项目的文字经度与观测库相差 **110.629 km**，该文字位置在母景外。该项目的 GeoJSON 位置距观测站 **1.136 km**，落在同一 ASF 突发。英国海道测量局 2025 年公告的航标位距观测站 **221 m**，也进入同一突发。三个外部位置用于对照。2025 年航标和部署 GeoJSON 不作为 2024 年在该时刻的实位。 [部署条目及 GeoJSON](https://data.gov.ie/dataset/wave-buoy-deployment-at-amets-b-from-july-2023-present) · [2025 年航标公告](https://msi.admiralty.co.uk/NoticesToMariners/DownloadFile?batchId=e8a55bd3-b17e-42f1-ae7a-00ccb928e4b0&fileName=43snii25.pdf&frequency=Weekly&mimeType=application%2Fpdf#page=18)

## 原始回波

两组实测首包分别晚于 ASF 突发起时 **0.242、0.639 ms**。两站及各自距站 800 m 的四个水点进入同次 RAW、各自的 ASF 突发及 350 m 内缩的 Natural Earth 海面。每站先用同次 GRD、生产 AUX 和精密轨道选择预测扫轴居中的连续 64 脉冲窗口，再读取回波。按 ±0.05° 偏置，所有测试分支在两站的最低模型增益分别为 **−3.54、−3.49 dB**。模型借已存包组中点定义绝对扫轴，未独立定标。Mace Head 的几何零多普勒时刻早于公开组首包约 **0.292 s**，AMETS B 的几何零多普勒落入该组存储区间。生产 AUX_INS 公布的发射锁存参数保留在回执。计算采用两种包头时钟及 ±50 m 距离原点敏感检查，未借固定站反求绝对时标。 [RAW 官方条目](https://cmr.earthdata.nasa.gov/search/concepts/G3157867652-ASF.html) · [第 11 组](https://cmr.earthdata.nasa.gov/search/concepts/G3157889352-ASF.html) · [第 26 组](https://cmr.earthdata.nasa.gov/search/concepts/G3157889339-ASF.html) · [同次生产清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/7/13/IW/DV/S1A_IW_GRDH_1SDV_20240713T182329_20240713T182354_054746_06AA71_4C65/manifest.safe)

实读 **12 个压缩块，2,337,185 B**，成功批次元数据 23,733,294 B。两站分别用 8、4 个块。各得到 64 × 5,952 复 I/Q，按包头线性调频匹配、Hann 窗及慢时间 FFT，得到各 **64 × 2,581** 非零 RD，频率格间隔均为 26.8301 Hz。距离内积相对误差最大 **4.85 × 10⁻¹⁶**，Parseval 最大相对误差 **1.96 × 10⁻¹⁶**。 [RFInject 公共 VH 数组](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20240713t182326-20240713t182358-054746-06aa71.zarr) · [原始回执与数值](signal.json)

| 固定比较 | Mace Head | AMETS B |
|---|---:|---:|
| 名义原点对同频距向背景，两种时钟 | +4.49／+4.47 dB | −2.27／−2.28 dB |
| 三种距离原点及两时钟，对同频距向背景 | −2.22 至 +4.49 dB | −2.28 至 +3.95 dB |
| 名义原点对符号镜像，两种时钟 | +1.80／+1.78 dB | −5.55／−5.49 dB |
| 四个附近对照点各自同频背景差 | −5.20 至 +4.44 dB | −8.63 至 +3.63 dB |

本轮新增两个由过境前后报告支持的运行站位，尚未独立确认哪一雷达回波来自浮标。邻水点未核实净空，没有评估整水域，也没有新增可评分船舶正例。以上固定点功率比较不进入检测查准率、召回率或误报密度。[离线核验](verification.json)

`python -B study.py --geometry geometry_new.json --signal signal_new.json` 可在独立进程中重新读取公开资料。`python -B verify.py` 核对发布文件，`python -B verify.py --replay geometry_new.json signal_new.json` 将另一次读数与公开收据比较。临时投影格、原始回波和 RD 矩阵不保留。[执行代码](study.py) · [核验代码](verify.py)
