# Horten 311802 原始快时间与聚焦斜距注记核验

目标为 2026‑12‑06 Horten–Moss 的 IW1/VH 突发 311802。0C85 的三个连续目标包头与两个相邻时段的 IW2 包头均匿名实读通过，合计 344 B，含 ZIP 入口。24FB 同次 IW1、IW2 注记、清单和 ZIP 结构实读 1,922,065 B。生产清单明确输入母切片 379E，先前已核验 379E 与 0C85 的两段对应回波逐字节相同。 [一次切片复核](../horten_moss_exact_native_focus_access/RESULT_ZH.md) · [24FB 公共归档](https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/12/06/IW/S1D_IW_SLC__1SDV_20261206T165321_20261206T165348_005787_00B231_24FB.zip)

| 目标 IW1/VH 的量 | 实读或派生数值 |
| --- | ---: |
| rank、PRI 码、SWST 码 | 9、21859、4551 |
| PRI、SWST | 582.367437282 µs、121.247733523 µs |
| rank×PRI + SWST 的原点 | 5.362554669060 ms，803,826.722699 m |
| 包内首个已保留样本的 PDU 原点 | 5.363620348986 ms，803,986.464101 m |
| 生产名义距离校正原点 | 5.363193132877 ms，803,922.426017 m |
| 24FB 聚焦列 0 | 5.334642532870 ms，799,642.798740 m |
| 原生采样间距／SLC 注记间距 | 2.329562115 m／2.329562 m |

原始包第 0 列采用 **rank×PRI + SWST + 320/(8Fref)**，暂态抑制等效 **+159.741402 m、68.571429 原生列**。线性相关的 valid 输出第 k 列对应模板首样与原始第 k 列对齐，切窗时须加原始左端列。若再加参考半长，会平移 **3,926.477 m**。原 512 列的距压滞后为 9942–10453，PDU 范围 **827,146.971–828,337.377 m**。 [传输规范 §§3.2.5.9–12](https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf#page=40) · [原距压窗口](../horten_moss_311802_native_transform/RESULT_ZH.md)

24FB 生产 AUX_INS 的抑制时延为 1.065679925 µs，IW1/VH 的 SWST bias 为 −6.4576909 ns，注记 Nominal chirp／Extracted PG 参考脉冲时延为 0.4336738 µs。生产式的净距离改正为抑制时延减复制脉冲时延减 SWST bias，相对 rank×PRI + SWST 加 **0.638463816 µs／95.703318 m**。相对只用 PDU 的距离原点向近端移动 **64.038084 m**。同一个原 512 列窗在 SLC 名义对应为 **11779.095736–12290.095761 列**，PDU 名义参照为 **11806.585060–12317.585085 列**。该换算根据双程时标与采样间距，距离徙动校正、目标运动及实际像元对应仍需检验。SLC 第 0 行的地理格点用注记斜距式回算，最大内部差 **1.76×10⁻¹¹ s（2.64 mm）**。 [IPF 算法 §§4.2、6.1、9.23](https://sentiwiki.copernicus.eu/__attachments/1673968/DI-MPC-IPFDPM%20-%20Sentinel-1%20Level%201%20Detailed%20Algorithm%20Definition%202022%20-%202.5.pdf) · [生产 AUX_INS](https://sar-mpc.eu/download/4b116bf7-aed4-4498-8978-abb2e5225130/)

同一 SLC 突发的 sensingTime 为 16:53:46.466957，azimuthTime 为 16:53:45.319193，相差 1.147764 s。原始突发选择使用前者，SLC 行索引使用后者和方位像元间隔。生产 AUX_PP1 确认为 Coarse 双站时差，AUX_INS 的方位 bias 和锁存修正分别按慢时定义处理。IW2 原包为 rank 8、采样距 2.745555 m，聚焦 IW2 统一重采为 2.329562 m。生产 AUX_CAL 实读 619,676 B，经官方 MD5 验证，IW1/VH 表含 401 个方位增益系数，角间隔 0.005°。 [生产 AUX_PP1](https://sar-mpc.eu/download/8e2ea74f-50a5-4d80-842c-30b2b32a7a1f/) · [生产 AUX_CAL](https://sar-mpc.eu/download/d9b305d6-72af-4ee9-913c-4c11642a4516/)

本轮新读取限于包头、公开注记和辅助产品，未读科学波形或聚焦像元，未做逐船定位评分。执行 python -B study.py NEW_RESULTS.json 可匿名复算。 [聚合回执](results.json)
