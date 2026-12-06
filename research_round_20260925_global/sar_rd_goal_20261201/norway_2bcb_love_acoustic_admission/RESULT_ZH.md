# 挪威 2BCB 新原生突发的实测复算及同期水听器核查

2019‑06‑10 的 Sentinel‑1A 原始采集 2BCB 覆盖 LoVe 海洋观测站 Node 1。NASA ASF 目录在站点处返回 **一个物理突发**及其 VH/VV 条目。此次从匿名开放的 RFInject 端实际读取此前未测的 VH 第 12 组，核对包头并计算真实的距离—多普勒数组。公开 LoVe 来源尚未提供这 3 秒对应的可读水听器波形或逐船事件，因此未增加已确认船舶和工程评分面积。 [原始母景](https://cmr.earthdata.nasa.gov/search/concepts/G1618034231-ASF.umm_json) · [VH 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3053869139-ASF.umm_json) · [开放原生数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20190610t052901-20190610t052933-027613-031dc6.zarr/burst_12)

| 2BCB 第 12 组 VH 指标 | 实读与计算 |
|---|---|
| 同次聚焦突发 | 066_140278_IW3，SLC 母景 72EE |
| 突发目录 UTC | 05:29:11.397475–05:29:14.530143 |
| 原始首回波 UTC | 05:29:11.397484，比目录起点晚 9 μs |
| 原始 Zarr 数组 | 1,410 × 19,618，complex64 |
| 实际读取 | 657,906 B 压缩回波，与包头及配置合计 754,573 B |
| 原生 RD 局部计算 | 16 条连续回波，512 个距离格，8,192 个系数均有限且非零 |
| 独立直接距离匹配核对 | 相对差 2.25 × 10⁻¹⁶ |

使用原包记录的发射参数做距离压缩，再经 Hann 窗沿慢时间作傅里叶变换。该 RD 控制窗取第 12 组开始的 16 个脉冲及预设中心距离。站位只经公开母景和突发多边形核定，尚未把站点定位至该控制窗的具体斜距格，也未确认该时段有船舶声事件。此次实测回波来自另一个物理突发，现有养殖调查的第 26、27 组为不同时间和射束。 [已有第 26、27 组](../norway_2bcb_aquaculture_raw_admission/RESULT_ZH.md)

## 独立声学参照的实际可用性

- **LoVe Node 1。** NMDC 官方目录可匿名读取，标注 CC BY 4.0，并链接 IMR 原生文件指南。指南列出 2017 年后水听器 1048，原波形 S3 交付需账户。官方旧门户 HTTPS 未通过证书验证。可找到使用 2019 年波形的文献，但没有取得本次 05:29 的水听器文件或逐船声学标注。 [NMDC 官方目录](https://metadata.nmdc.no/metadata-api/landingpage/9ba36b057256fc78a63cabcd59bb0c79) · [官方读取指南](https://ftp.nmdc.no/nmdc/IMR/Doc/S3-Node1.pdf) · [2018–2019 年水声研究](https://doi.org/10.1121/2.0001619)
- **Galway SmartBay。** 2024‑07‑13 的公开原始采集 D3C7 与官方水听器站位亦有空间交叠，匹配唯一物理 IW2 突发 074_157113_IW2，VH 目录 UTC 为 18:23:30.596881–18:23:33.700771。公开 WAV 档的 7 月索引从 15 日起，13 日子目录返回 404。两套官方 ERDDAP 数据在包含过境的 18:21:26–18:24:58 UTC 中均明确返回 0 行。覆盖对照实际读取了 15 日 09:36:54 文件的首 4,096 B，HTTP 206，文件头为单通道、2 kHz、24 位 PCM WAV，距原始采集结束 39 小时 12 分 56 秒。 [Marine Institute 数据与许可](https://data.gov.ie/dataset/smartbay-observatory-hydrophone-data-raw) · [实际 WAV 公开索引](https://smartbay.marine.ie/data/audio/ICListenRecordings/2024/07/) · [D3C7 同次 VH 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3157889287-ASF.umm_json)
- **DeuteroNoise 格式对照。** 作者预览实读了 Barcelona、Venice、Constanța 各 3 条声学事件表记录，并取得一份真实 RIFF/WAVE 文件首 4,096 B。该回执仅确认这些公开预览对象可读，没有把声学事件用于上述两景，也未重发布个体字段。 [作者固定预览](https://github.com/Ignasinou/deuteronoise-dataset-preview/tree/817d0f4f7ab28278fb62e5915090f72de9fec8dc)

运行 `python -B probe.py` 可复算。运行时只在内存读取科学样本、包头和少量声学对照。已确认新增船舶为 0，正式评分面积为 0 km²。 [聚合回执](receipt.json)
