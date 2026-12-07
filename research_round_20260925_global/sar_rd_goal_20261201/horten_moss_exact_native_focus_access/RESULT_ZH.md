# Horten–Moss 两次渡轮过境的公开原生回波

从挪威气象研究所国家地面段（MET Norway NBS）匿名实读到两次 Sentinel‑1 海事采集的真实 Level‑0 回波。`A8BD` 和 `0C85` 各取 **32 个**连续原生 VH 回波包，分别与官方 `092712` 的 IW3、`311802` 的 IW1 时间窗和包头子波束一致。`379E` 相邻切片独立重读，与 `0C85` 的样本逐字节一致。三个文件共读 **1,414,308 B** 科学数据，去掉切片重复后为 **917,840 B**、两次采集。新增正式评分海域 **0 km²**。[S1C 国家地面段目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1C/2026/12/05/IW/catalog.xml) · [S1D 国家地面段目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1D/2026/12/06/IW/catalog.xml) · [先前独立渡轮运营记录](../horten_moss_entur_burst_backtest/RESULT_ZH.md)

## 原始测量与时窗

| RAW 母景 | 原生 VH 首末 UTC，子波束 | 外层 ZIP 字节范围，包含两端 | 科学字节 |
|---|---|---|---:|
| A8BD | 12‑05 17:01:46.142357–46.160744，IW3 | 522459484–522880855 | 421,372 |
| 0C85 | 12‑06 16:53:47.229271–47.247337，IW1 | 77067427–77563894 | 496,468 |
| 379E | 12‑06 16:53:47.229271–47.247337，IW1 | 716300375–716796842 | 496,468 |

源 ZIP 中三个母景的 VV/VH 测量、逐包辅助注释和索引均为存储成员，能够直接按字节范围读取。实测各 VH 文件的 53 个索引锚点均与辅助时钟和包长度相符。两期分别有 5,007 和 4,953 条辅助记录落入官方焦点 burst 时间窗，这些数包含其它子波束等包类型。样本用固定时点逐次读取 68 B 包头，选取距离官方时间窗中点最近且满足目标子波束的预设时点，再读相邻 32 个连续包。相同时间窗中点可能落到其它子波束。所选包检查了 CCSDS 边界、同步字、信号类型、接收极化、FDBAQ 方式、PRI 连续和无缺帧。其回波字节仅在内存中处理。[S1C/D 包格式](https://sentiwiki.copernicus.eu/__attachments/a_d518105eaac3171ec8a2908a7db7c0370eae31cadf74c14bef2bb6f6f3301d10/S1CD-IF-ASD-IF01-0005-Sentinel-1C-1D-SAR-Space-Packet-Protocol-Data-Unit-2.0.pdf#page=51) · [两期主回执](matched_native_receipt.json) · [重叠切片回执](second_slice_receipt.json)

NBS 的三份匹配 RAW 及三份 SLC ZIP 均实际返回 `206` 和真实 ZIP 文件头。同期 ASF 三条精确 Level‑0 正式下载链接及两景指定 burst 的四个 VV/VH 提取链接均返回 `401`。此前 CDSE 14 次科学 DAT 请求均为 `401`。实时复查 RFInject 根目录有 148 个对象、145 个 Zarr 母产品，没有这两个数据采集批次的 2026 年 12 月资产。[访问对照回执](focused_receipt.json) · [RFInject 实际公开桶](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## 同次聚焦参考

从 Earth Search 确认同轨同采集批次的 `BF06`、`FC59` GRDH，在固定渡轮航道中点以 GeoTIFF 地面控制点定位，匿名实读四份 VV/VH 裁片。每份 `17 × 17`，共 **1,156 个**非零强度像元，涉及 **6,716,586 B** 压缩图块。`BF06` 的官方 manifest 覆盖所选 IW3 聚焦 burst 的全部 **3.116223 s**。`FC59` 的 manifest 从 **16:53:47.804802 UTC** 开始，与所选 IW1 聚焦 burst 重叠 **1.747545 s**，不覆盖本次较早的 0C85 原生短窗。GRDH 聚焦幅度及 SLC ZIP 访问证明与原生 VH 包分开计数。中点裁片只核验公开聚焦有效像元，未从其分配任何船舶标签。[Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd) · [聚焦实读回执](focused_receipt.json)

回波来自两个已知有真实渡轮航次的海事采集。本实验验证公开访问、原生包时钟及子波束选择，尚未用其建立整片水域的独立真值，也未评估查准率、召回率或误报密度。可用 `python -B native.py --output matched_native_receipt.json`、`python -B native.py --products 379E --output second_slice_receipt.json` 和 `python -B focused.py` 复算。[原生测量脚本](native.py) · [聚焦实读脚本](focused.py)
