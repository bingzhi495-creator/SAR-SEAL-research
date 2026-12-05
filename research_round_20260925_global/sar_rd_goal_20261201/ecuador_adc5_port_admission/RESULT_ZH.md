# 厄瓜多尔 ADC5 原始回波与港口独立记录核验

2022‑07‑20 的 Sentinel‑1A 岸海母景 ADC5 已实读一块原始复数回波。NASA CMR 官方母足迹和同次 IW1 聚焦突发均覆盖 Puerto Bolívar 港口参考点，唯一与港口设施交会的聚焦突发有 VV、VH 两种极化。港口主管机构的同期公开文件只核验到发布目录，原始文件三条公开下载均返回 403。实际靠泊时刻及船位未知，因此没有新增可评分船只标签。 [规则](PROTOCOL_ZH.md) · [匿名回执](receipt.json)

## 原始与聚焦数据

| 核验项 | 实测结果 |
| --- | --- |
| 原始母景 | `S1A_IW_RAW__0SDV_20220720T233651_20220720T233724_044190_054649_ADC5` |
| 母景 UTC | 2022‑07‑20 23:36:51–23:37:24 |
| 按 UTC−05 表示 | 同日 18:36:51–18:37:24 |
| 港口空间覆盖 | 官方参照点距母边界 24.191 km，公开设施多边形全部在母足迹内 |
| 同次聚焦突发 | IW1 `038639`，VV 和 VH 各一条，23:37:02.618–23:37:05.679 UTC |
| 已下载原始块 | VV `burst_0/echo/c/0/0`，完整 318,392 B，60×2,981 |
| 块解码 | 178,860 个有限复数采样，全部非零，原始阵列目录 957×23,848 |

母景标识、时间和多边形在 CMR 返回的两个登记中一致。聚焦突发按同轨道、同数据条带、相交时间及官方设施多边形筛选。港口设施采用运营方公开环境报告的 WGS84 UTM 17S 范围。原始 VV 首块只说明此母景存在可公开解码的雷达采样，尚未把该块定位到港口。波形仅在内存解码，保留下载长度与 SHA‑256。 [CMR 原始产品](https://cmr.earthdata.nasa.gov/search/granules.json?provider=ASF&producer_granule_id=S1A_IW_RAW__0SDV_20220720T233651_20220720T233724_044190_054649_ADC5) · [ESA Φ‑lab 原始仓](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [港口官方位置](https://www.puertobolivar.gob.ec/la-institucion/ubicacion/) · [设施公开范围](https://www.dfc.gov/sites/default/files/esia/2022/yilport/Annexes/EnvironmentalSocialManagement/07_EmergencyPreparednessResponsePlan.pdf#page=18)

## 港口记录与可评分范围

Puerto Bolívar 港务局年度报告表 3 列出 **2022 年 7 月到港 28 艘次**。该月另有同一主管机构在国家开放数据平台发布的记录，目录登记 CSV 一份、ODS 两份，大小分别为 338、4,875、4,835 B，标注 Creative Commons Non-Commercial。AmeriGEOSS 元数据镜像本次匿名读取 6,055 B，能确认文件身份和目录描述。官方保存的三个实际文件均返回 HTTP 403，因此只收到有界错误响应，没有读取任何已发布数据行。只有新增合法可读的实际靠泊或航行记录，才能核查字段是否具备 7 月 20 日逐事件时间、时区、时间精度和船位范围。 [港务局年度报告第 30 页](https://www.puertobolivar.gob.ec/wp-content/uploads/2025/06/informe_de_rendicion_de_cuentas_2024_appb.pdf#page=30) · [国家公开登记](https://www.datosabiertos.gob.ec/dataset/reporte-movimiento-de-buques-julio) · [AmeriGEOSS 元数据镜像](https://data.amerigeoss.org/dataset/reporte-movimiento-de-buques-julio)

ADC5 当前可作公开原始信号入场和港区几何核验案例。过境时刻的船只数、完整可评水域、误警与漏检分母均未知。用 `python -B probe.py receipt.json` 可重放各官方公开请求和匿名统计，另需 NumPy、Requests、Shapely、pyproj 和 zstandard。 [程序](probe.py) · [回执](receipt.json)
