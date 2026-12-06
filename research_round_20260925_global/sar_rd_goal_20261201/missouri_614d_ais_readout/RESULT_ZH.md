# Sentinel‑1 IW 与 NOAA 当日 AIS 的密苏里河对照

2025‑07‑08 UTC，Sentinel‑1A IW 母产品 614D 覆盖美国中西部的内陆区域，范围涉及密苏里河导航水系。本轮在该次观测中复算两个 VV 原生距离–多普勒短窗，并实际检查同日 NOAA AIS 压缩对象的定长前缀。两个短窗均取得复数实测回波。所读取的同期 AIS 前缀没有记录落入母产品四边形，整日船位覆盖仍未知。[ASF 科学母产品](https://cmr.earthdata.nasa.gov/search/concepts/G3601939993-ASF.umm_json) · [密苏里河导航资料](https://www.nwo.usace.army.mil/Missions/Dam-and-Lake-Projects/Missouri-River-Navigation/Navigation-Maps/) · [回执](receipt.json)

## 同次原生雷达短窗

| 原始组／子波束 | 32 包的首末 UTC | 同次聚焦突发 | 原始首包减目录起点 |
| --- | --- | --- | --- |
| 1／IW2 | 00:13:45.545128–00:13:45.566490 | [G3601860094-ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3601860094-ASF.umm_json) | +128 µs |
| 2／IW3 | 00:13:46.623177–00:13:46.641563 | [G3601860186-ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3601860186-ASF.umm_json) | +177 µs |

各取 32 个连续回波包，由包头参数生成参考啁啾信号，对中部距离段做匹配滤波。方位采用 Hann 窗和单位归一化 FFT，得到两段 32 × 512 矩阵。两个窗合计读取 1,754,489 字节雷达数据与元数据。每窗的三个既定坐标分别和直接相关、直接 DFT 核对。精确时钟关系和目录交叠存在，诊断窗口尚未求逐像元地理定位。[ESA Φ-lab 原始档](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20250708t001344-20250708t001424-059985-0773a9.zarr)

## NOAA 参考的实测覆盖

2025‑07‑08 的 NOAA 日档长 243,278,500 个压缩字节。本次对同一 ETag 检查前 8,388,608 字节，返回 HTTP 206，取出 285,709 条完整 UTC 报文。名义母产品时间为 00:13:44.853–00:14:24.113，直接时间窗有 3,186 条全国报文，前后各扩展 30 秒和 180 秒后分别有 7,873 和 34,088 条。整段前缀内，没有报文落入官方母产品名义足迹。两个聚焦突发足迹与母产品的交集也未取得报告。[NOAA 2025 数据说明](https://www.fisheries.noaa.gov/inport/item/77594) · [官方当日文件](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-07-08.csv.zst)

前缀时间最小值和最大值覆盖近全天，记录顺序有 106,949 次时间回退，而且压缩流尚未到达终止标志。全国报文提供成功解码和时间筛选的对照，不能确认扫描区域接收覆盖或推断该水域为空。此单元属于内陆技术复核，实际可搜索水面、民船分母和检测评分仍待确认。

复算可运行 python -B probe.py <新回执路径>。需 requests、pandas、shapely、zstandard 和之前发布的 [原生窗计算](../manche_cab1_timestamp_reference/probe.py)。读取与解压均在内存完成，留下聚合计数、官方出处与校验值。
