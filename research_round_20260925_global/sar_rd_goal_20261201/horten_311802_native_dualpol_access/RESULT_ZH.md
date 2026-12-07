# 0C85 同一发射脉冲的 VV/VH 实读

2026-12-06 Horten–Moss 311802 IW1 旧 100 m 盲扫使用的 **239 个脉冲同时具有 VV 和 VH 的公开原始回波**，包含原尾窗。独立复算先重建旧几何计划，并逐字节重现旧 VH 读取的 SHA-256。两个极化在全部 1,409 条覆盖注解中对应 UTC 完全一致。选中的 239 对实包逐一核对了 PDU 时间戳、PRI 计数、天线方位地址、采样窗、发射波形、抽取和样本数。两个通道的实包时间与各自注解最大相差 1 µs。发射极化代码 7 表示发射 V，两接收通道取 H/V，`RXCHID=1` 为 VH，`RXCHID=0` 为 VV。 [Sentinel-1C/D PDU §3.2.2.5 与 §3.2.5.13.1.1](https://sentiwiki.copernicus.eu/__attachments/a_d518105eaac3171ec8a2908a7db7c0370eae31cadf74c14bef2bb6f6f3301d10/S1CD-IF-ASD-IF01-0005-Sentinel-1C-1D-SAR-Space-Packet-Protocol-Data-Unit-2.0.pdf)

各极化使用同一发射参考、独立 FDBAQ 解码，并计算有效距压。两个通道分别核验了 239 × 512 个有限复数值，区间为共用的零基 11779–12290 列。每脉冲 11,884 个数据四元组，对应 23,768 复采样，实际斜距步长约 2.329562 m，发射参考长度 3,372，满有效距压长度为 20,397 列。两路头部的接收衰减读数同为 −4 dB，模式同为 12。由此可共用采样坐标和发射参考。跨极化的绝对幅度、系统相位及波束增益仍需单独校准，局部同通道对比可继续沿用。 [此前 0C85 距离时钟核对](../horten_311802_range_clock_audit/results.json)

| 匿名读取 | 字节 | 说明 |
|---|---:|---|
| VH 实际测量包 | 3,697,000 | 与既有 239 包 SHA-256 完全一致 |
| VV 实际测量包 | 4,404,096 | 官方 ZIP 一个完整 HTTP 206 范围 |
| 档案元数据与两路线科学包 | 10,795,602 | 另行验证的 512 列直接使用同一批包得到 |

预定科学上限为 12 MiB，档案总上限为 21 MiB。原始和距压样本仅在内存使用。此项复算没有输入 AIS、候选分数或船舶身份，新增正式独立评分面积为 0 km²。 [MET Norway 公开档案](https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/12/06/IW/S1D_IW_RAW__0SDV_20261206T165344_20261206T165416_005787_00B231_0C85.zip) · [读取回执](results.json) · [旧 100 m 回执](../horten_311802_dense_blind_grid/results.json)

`probe.py` 的 `load_paired(raw_vh, vh_lookup)` 接收按物理 PRI 键控的旧 VH 内存字典和注解定位元组，返回 `(raw_vv, vv_lookup, receipt)`。两个字典的键相同，`lookup[-2]` 为 burst 内 UTC 注解顺序，可直接传入原盲扫距压器。另一次用这个接口重读时，VV 的读取量为 5,751,351 B（含本次 VV 档案元数据），实际包字节的 SHA-256 和解码摘要与上述回执相同。独立复算可运行 `python probe.py <新回执路径>`，需要可导入 `sentinel1decoder==1.1.1` 及原盲扫几何依赖。
