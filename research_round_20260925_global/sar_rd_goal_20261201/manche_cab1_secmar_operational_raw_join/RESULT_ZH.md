# 英吉利海峡 CAB1 的独立海事记录和两个原始组

法国 CROSS 的公开 SECMAR 表返回 **3 条坐标进入母景、登记时段覆盖 `CAB1` 过境的独立事件**。用每个事件的内部编号精确关联公开浮体表，各取得 1 条「货运或服务船」分类。三个事件均登记为其他作业 `DIV`，其中一个在港口与进出通道，两项在领海。事件坐标代表作业所涉位置，表中没有卫星曝光时船体的独立位置。 [法国公开数据及许可](https://www.data.gouv.fr/datasets/operations-coordonnees-par-les-cross) · [事件时钟与浮体字段](https://mtes-mct.github.io/secmar-documentation/schema.html) · [匿名回执](receipt.json)

### 同次时空与原始数据

2020 年 12 月 27 日的 `CAB1` 母产品 UTC 时段为 **06:06:40–06:07:13**。公开地点和时段筛选取得 6 条外接框候选，按母景足迹核实后保留 3 条。实际名义突发有两个，距离对应事件接警分别约 **5 小时 42 分、14 小时 2 分和 16 小时 32 分**。接警和闭案时间无法推断船体在其间持续处于同一个位置。 [ASF 科学母产品](https://cmr.earthdata.nasa.gov/search/concepts/G1988015384-ASF.umm_json)

| 原始组、匹配 VH 突发 | 官方突发 UTC | 事件数 | 实读首脉冲时差 | 原生 RD |
|---|---|---:|---:|---:|
| 19，`008_015815_IW3` | 06:06:57.564945–06:07:00.699668 | 1 | +4 μs | 32 × 512 |
| 22，`008_015816_IW3` | 06:07:00.323222–06:07:03.457945 | 2 | +13 μs | 32 × 512 |

两组的包头、数组配置和原始回波共实读 **1,734,971 B**。各用 32 个连续包做基于脉冲参数的距离匹配和慢时间加窗 FFT。距离匹配与直接内积、Doppler FFT 与直接 DFT 的最大相对差为 **1.35 × 10⁻¹⁵**。低成本中心距离窗证实了真实波形可读，尚未建立事件点的有效波束范围和具体距离格。 [第 19 组同次 VH](https://cmr.earthdata.nasa.gov/search/concepts/G3010960119-ASF.umm_json) · [第 22 组同次 VH](https://cmr.earthdata.nasa.gov/search/concepts/G3010959775-ASF.umm_json) · [RFInject 公开母景](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1b-iw-raw-s-vh-20201227t060640-20201227t060713-024884-02f5f6.zarr)

另对十个普通公开母景按名义外接范围和前后一天的接警时间筛查，均为 HTTP 200 并返回 0 条。查询证明的范围是已登记的民用事件，不能为常规船流或没有上报的水域积累查全分母。三条浮体记录也无法核实为三个同步可见的独立船体。因此独立评分面积为 0，整景分数留空。 [公开表接口](https://www.data.gouv.fr/dataservices/api-tabulaire-data-gouv-fr-beta)

`python -B probe.py <普通产品元数据目录> receipt.json` 可重新读取独立行政记录与原生回波。`python -B verify.py` 离线校核匿名摘要。正式输出不保存事件坐标、编号、船舶识别字段或原始回波。 [复现](probe.py) · [验证](verify.py)
