# 格丁尼亚 115F 过境的历史民用邮轮停靠与原生 RD

2023 年 6 月 15 日 Sentinel‑1A `115F` 的实读 VV 回波覆盖格丁尼亚法国码头相邻水点。港方公开预报及邮轮公司手册给出当天 **13:00–21:00 CEST／11:00–19:00 UTC** 的停靠计划。6 月 13 日同一航次有经核验的乘客事后记录，明确参加了 Gdynia 停靠活动，可作为本航次确实到访港口的旁证。雷达窗中点 **16:28:42.588 UTC** 位于计划区间内。现有记录无法确定实际到离港钟点、雷达过境期间船心位置或码头的同时在位状态。 [航运预报](https://www.naszbaltyk.com/aktualnosci/4648-port-gdynia-wycieczkowce-2023-lista-awizowanych-statkow) · [航司手册第 86 页](https://atccruises.be/images/Magazinepdf/NCL_Worldwide%20Cruising%20Guide%202022-24.pdf#page=86) · [同航次到访记录](https://cruiseline.com/ship/norwegian-dawn/review/557204)

固定水点的名义距离分支为 **+10.42／+10.52 dB** 相对同频距向背景。同码头平行方向 90 m 的对照水点也为 **+10.31／+10.32 dB**，另一个水点也达到 +8.43／+8.49 dB。预定 ±50 m 的两侧距离原点分析将主点降至 **+0.18–2.26 dB**。这些结果检验泊位附近原生回波的局部性和距离模型敏感性。回波仍无法可靠归属于邮轮，其它散射体或未标注船只也未排除。新增实际停靠航次旁证 **1**，秒级可评分船舶 **0**，可评分水面 **0 km²**。 [预锁](prelock.json) · [原生回波](signal.json)

## 试验范围和实际原生输入

- 北纬 54.5336841°、东经 18.5518007° 的国家地名登记是法国码头的制图参考点。将其投到开放海岸线，再沿唯一入水法线移 **26 m**。附加四个同港池对照点沿岸最远 ±90 m，距港池制图边界约 26 或 35 m。所用港池边界和码头线为 OpenStreetMap 现行版本，港务局早期资料另示法国码头的存在与位置。该主点只代表码头相邻水域。法国码头与两个早期长期系泊博物馆船的位置不同，本轮也未沿用 Cardiff 或浮标场试验。 [国家登记](https://pzgik.geoportal.gov.pl/prng/ObiektFizjograficzny/PL.PZGiK.204.PRNG.00000000-0000-0000-0000-000000229623-349969) · [港图第 11 页](https://www.port.gdynia.pl/wp-content/uploads/2021/09/csr_2019-1.pdf#page=11) · [港池](https://www.openstreetmap.org/way/351697361) · [码头](https://www.openstreetmap.org/way/227911420)
- `115F` 的 VV 第 **32** 组首包实际为 **16:28:42.195976 UTC**，比 ASF 精确突发 `G2711997975‑ASF` 起始晚 **0.976 ms**。主点及对照同时在母景及该突发内。真实数据行组截止 **16:28:43.015953 UTC**，其间含主点几何零多普勒 **16:28:42.520421 UTC**。同源 GRD `1480` 清单绑定本次 `115F`，相邻 `67B8` 清单则另指 `B717`，因此距离校正沿用 `1480` 的生产时延 **+96.020 m**。 [RAW 母产品](https://cmr.earthdata.nasa.gov/search/concepts/G2711966176-ASF.html) · [确切聚焦突发](https://cmr.earthdata.nasa.gov/search/concepts/G2711997975-ASF.html) · [1480 生产清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2023/6/15/IW/DV/S1A_IW_GRDH_1SDV_20230615T162817_20230615T162842_048999_05E471_1480/manifest.safe) · [原生数组](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20230615t162813-20230615t162846-048999-05e471.zarr/burst_32)
- 预定名义相对方位角最小的 64 行是 **16:28:42.569267–16:28:42.605949 UTC**，只实读 **4 块，1,019,596 B**。记录的科学元数据成功批次总量为 9,100,452 B。距离匹配和 64 脉冲 Hann 加窗 FFT 将 **64 × 5,952** 复 I/Q 转为 **64 × 2,581** 个有限非零原生 RD 格。频率格间隔 **26.8301 Hz**；距离直接内积相对误差 **8.44 × 10⁻¹⁷**，Parseval 误差 0。中心方位增益按三种指向偏差均高于模型 −6 dB，实际绝对指向仍未独立校准。 [几何与传输](geometry.json) · [测量实现](study.py)

| 主点功率比较 | 两种包头时钟 |
|---|---:|
| 名义原点对同频距向背景 | +10.42／+10.52 dB |
| 名义原点对符号镜像 | +18.61／+18.69 dB |
| 名义原点对 −8 格、+8 格多普勒对照 | +3.23／+3.25 dB，+8.64／+8.63 dB |
| 预定 ±50 m 对同频距向背景 | +0.18–2.26 dB |

另一进程重新匿名读取后，四份原生回波哈希和全部科学值一致。NASA 动态目录响应的原文哈希变化，科学字段哈希一致。两份 OpenStreetMap 响应文本也有变化，码头法线位置和所有水边距离的计算结果一致。`python -B study.py --geometry geometry_new.json --signal signal_new.json` 可重读公共资料，`python -B verify.py` 检查交付回执。复波形、RD 矩阵与临时复验副本均已清理。 [复验收据](verification.json) · [核验程序](verify.py)
