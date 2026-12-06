# 威尔士 82C1 两处独立浮标站的原生 RD 实测

针对 2020 年 12 月 3 日威尔士 82C1 Sentinel‑1A 过境，实读另外两个原始 VV 突发，在 South Pembrokeshire 和 Scarweather 的公开固定站址分别形成 64 脉冲原生 RD。两站在校正后的名义站位仅比同频距向背景强约 **2.14–2.27 dB**，对 ±50 m 距离原点敏感。Scarweather 的两处 800 m 邻水对照还强于名义站位。两站尚无过境时刻的浮标实位和独立回波归属，新增可确认非船响应、船舶参照与整域可评分海面均为 **0**。 [预锁条件](prelock.json) · [几何](geometry.json) · [回波](signal.json)

Cefas 站点记录将 South Pembrokeshire 浮标 **30622** 的重新部署记为 2020 年 11 月 6 日，紧随的漂脱描述为 2022 年 10 月 25 日。本轮将这一部署顺序用于选择非船名义位置，历史档按出版者说明需登入，未读取 2020 年过境实位。Scarweather 采用 Natural Resources Wales 表 13 的静态站址，表中历史记录不足以确认 2020 年在位。两站及每站四个距名义点 800 m 的大地线方向对照，均进入各自同轨 VV 的 ASF 精确足迹及 350 m 内缩的公开海面。对照为名义水点，未核实无船。原 Cardiff G3 与已盲扫的 G19、G25 是不同原始组。 [Cefas 站点部署史](https://wavenet.cefas.co.uk/details/SPEMBROKWN/INT) · [Cefas 历史档流程](https://www.cefas.co.uk/data-and-publications/wavenet/data-download-procedure/) · [Scarweather 名义表](https://naturalresources.wales/media/686001/eng-report-162-advice-assessment-monitoring-coastal-and-estuarine-habitat-creation.pdf#page=52) · [前次地理检查](../wales_external_nonship_sites/RESULT_ZH.md)

| 固定站址 | ASF 与实测首包时间差 | 64 条连续包 UTC | 几何零多普勒在已存组内 | 原生 RD |
|---|---:|---|---|---:|
| South Pembrokeshire，IW1 第 7 组 | +0.776 ms | 18:06:22.826668–18:06:22.863365 | 否，晚于最后实测包 0.326641 s | 64 × 2,581 |
| Scarweather，IW2 第 5 组 | +0.705 ms | 18:06:20.817329–18:06:20.860725 | 是，18:06:20.702829 | 64 × 1,131 |

先用同次 GRD 清单与 AUX_INS、AUX_CAL、包头和 ESA 精密轨道固定孔径。按最小预测相对方位角选择行，不查看回波。固定误差控制为两个发射时钟解释、±50 m 距离原点和 ±0.05° 电子扫轴，使用公开 EGM96 近似平均海面高度。线性扫轴约定以每组已存包中点为中心。两站在三种扫轴偏置下最低模型增益分别为 **−3.58、−4.09 dB**。绝对扫轴、瞬时海面高程、浮标位置和实际散射未独立标定。模型增益与几何零多普勒是否实存分别记录。 [第 7 组 ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3012742048-ASF.html) · [第 5 组 ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3012741261-ASF.html) · [同景清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/12/3/IW/DV/S1A_IW_GRDH_1SDV_20201203T180619_20201203T180644_035525_04274E_6AF9/manifest.safe)

实际匿名读取 **11 个压缩回波块，共 2,194,360 B**，分别为 8 块及 3 块。成功批次的元数据为 23,985,902 B，报头前缀实际用每组 3.8 MB。按包头构造线性调频参考进行距离匹配，以 64 脉冲 Hann 窗及中心化方位 FFT 得表中有限非零矩阵，频率格间隔为 26.8301／22.6817 Hz。距离直接内积误差最大 1.10 × 10⁻¹⁵，Parseval 相对误差为 0。输出记录同频两边各 49 个距向背景点、频率符号镜像及 ±8 个频率格比较。 [公开原始数组](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr) · [测量与回执](measure.py)

| 固定点功率比较 | South Pembrokeshire | Scarweather |
|---|---:|---:|
| 名义距离原点，两种时钟，同频背景 | +2.14／+2.20 dB | +2.26／+2.27 dB |
| 三种距离原点及两时钟，同频背景 | −2.49 至 +3.46 dB | −1.28 至 +2.27 dB |
| 名义距离原点，频率符号镜像 | +9.05／+9.11 dB | +18.21／+18.92 dB |
| 名义距离原点，四近水对照各自同频背景范围 | −1.36 至 −0.73 dB | −4.33 至 +6.80 dB |

Scarweather 名义点的镜像差较大，但两个 ±50 m 原点控制的同频背景差均为负，固定的东、西对照则达到约 +5.27 至 +6.80 dB。Pembrokeshire 名义站优于固定近水对照，+50 m 分支降至背景之下，且 +8 格的对照频率比名义预测强约 1.11–1.16 dB。因此，两个站点的单一较强频率值均不足以独立归属于浮标。本试验未改动固定盲检器或阈值，三个工程指标均未评分。

从本目录运行 `python -B measure.py --geometry-out geometry_new.json --out signal_new.json` 可重读公开来源。另一个进程重新读取同一批源，核对全部科学数值与原始回波哈希。NASA 目录的动态响应与完整多边形、时钟、轨道和身份字段分别保留摘要。可用 `python -B verify.py --geometry-replay geometry_new.json --signal-replay signal_new.json` 比较新回执。源复数回波、RD 矩阵及临时网格不纳入交付。 [核验程序](verify.py) · [独立复验](verification.json)
