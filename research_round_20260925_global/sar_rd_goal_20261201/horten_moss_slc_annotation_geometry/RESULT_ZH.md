# Horten–Moss 的 S1D 311802 聚焦标注、几何支撑和辅助定标

从挪威气象研究所 NBS 的公共 ZIP 实读两份 S1D SLC 切片的 IW1 双极化 XML。**`24FB` 第 8 段（从 0 计）包含相对 ID `311802`、绝对 ID `12428263`**。`E59D` 的两种极化均从 `311803` 开始，至 `311811` 结束。NBS `24FB` XML 的编号、维度、附注的测量文件偏移和起始时钟与 ASF、CDSE 对应目录一致。该验证给出聚焦图的有效支撑及原生数据配准所用的独立参数，本轮无新增正式评分海域。[NBS 真实档案目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1D/2026/12/06/IW/catalog.xml) · [ASF VH 目录](https://cmr.earthdata.nasa.gov/search/concepts/G4442601200-ASF.umm_json) · [实读回执](receipt.json)

## 三种时钟与实际标注范围

| `311802` 字段 | 实读值 |
|---|---|
| SLC 的首个零多普勒行时刻 | 16:53:45.319193 UTC |
| SLC 输入首行时刻 | 16:53:46.466957 UTC |
| CDSE 目录区间 | 16:53:46.466957–47.341091 UTC |
| ASF 目录区间 | 16:53:46.466957–49.552347 UTC |
| 原生 VH 已实读短窗 | 16:53:47.229271–47.247337 UTC，落在两个目录区间内 |

两极化 SLC 每个 burst 有 1,501 行、23,019 个距离格，零多普勒行间隔 **0.0020555563 s**。XML 有效行索引从 **21 至 1,482**，共 1,462 行。各有效行的距离格从 **1,864 至 22,210**，每极化按有效掩膜标注 **29,747,314** 格。42 个地理定位网格点在该 burst 的行号内。上述有效样本计数由附注计算，本轮没有读取聚焦科学像元。目录终点相差 **2.211256 s**，首个零多普勒时刻、输入首行时刻和目录终点分别保留。[CDSE Burst 参数定义](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html) · [产品规范](https://sentiwiki.copernicus.eu/__attachments/a_5d8a355336074550216faed21c971c0c65afa039c4636b3e29bfd9f93298421a/S1-RS-MDA-52-7441-Sentinel-1Product-Specification-v3.17.1.pdf#page=188) · [原生短窗](../horten_moss_exact_native_focus_access/RESULT_ZH.md)

## 轨道、距离定标和复算

24FB manifest 记录的生产轨道为 `S1D_OPER_AUX_PREORB_OPOD_20261206T170756_V20261206T163735_20261206T231235.EOF`。24FB 标注有 17 个 Earth Fixed 轨道状态向量。按 ASF 的 `16:53:44.000000` 和 `16:53:54.000000` 标签与 XML 向量插值比较，位置分别相差 5,623.264 和 5,623.144 m。与最近的实际 XML 向量比较，时标差分别为 0.741128 和 0.741129 s，空间向量只差 0.01304 和 0.01314 m。该结果符合 ASF 向量时标的亚秒截断，几何复算采用 XML 的小数秒时标。

另外查询公开 RESORB 清单，19 条记录中有 4 条覆盖原生窗。选取最早生成的覆盖文件，匿名读取 **597,243 B**，得到 1,202 个向量。在原生短窗首末时刻，RESORB 和标注中的生产轨道位置相差 **0.01940／0.01939 m**，速度向量相差 **0.000844／0.000848 m/s**。以统一的 Earth Fixed 插值时钟比较，两份轨道来自同一任务的辅助产品，对照限于该短窗。[开放 RESORB 对象](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_RESORB/S1D_OPER_AUX_RESORB_OPOD_20261206T184759_V20261206T145845_20261206T181855.EOF)

24FB 的 IW1 VH 下传参数给出 **rank 9** 和 **PRI 0.0005823674372819869 s**，参考调频信号使用名义模型，其 `timeDelay` 为 **4.336738×10⁻⁷ s**。配套 AUX_INS 的 `swstBias` 为 **−6.4576909×10⁻⁹ s**，按处理器定义加到距离起点，对单程斜距等效约 **−0.968 m**。参考调频延迟和 SWST 偏置分别来自 SLC 标注和 manifest 指定的仪器辅助文件。[官方 AUX_INS](https://sar-mpc.eu/download/4b116bf7-aed4-4498-8978-abb2e5225130/) · [SWST 校正定义](https://sentiwiki.copernicus.eu/__attachments/1673968/DI-MPC-IPFDPM%20-%20Sentinel-1%20Level%201%20Detailed%20Algorithm%20Definition%202022%20-%202.5.pdf?inst-v=40689460-a3e3-4c04-ac68-8d50b7f44a8e#page=71)

运行 `python -B probe.py` 复算。源码函数提供内存中的 XML、轨道向量、有效区间和地理格点解析。一次有界复算共读取 **5,328,077 B** 公开附注、辅助文件和目录元数据。发布材料包括总量、校验和、公共出处及匿名时钟和支撑摘要，未写出原 XML、回波或影像。[脚本](probe.py)
