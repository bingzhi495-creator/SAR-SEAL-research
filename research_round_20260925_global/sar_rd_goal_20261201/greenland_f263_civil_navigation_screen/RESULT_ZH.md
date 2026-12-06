# 西格陵兰 F263 原始回波和独立船载定位的准入核查

西格陵兰 Sentinel‑1A IW 母景 F263 的采集窗为 **2024‑01‑16 20:46:34–20:47:07 UTC**。从 ESA Φ‑lab 官方公开链接实际读取 HH 第 0 个突发的一块压缩回波 **345,990 字节**，解码得到 **79 × 2,966** 个有限且非零的 `complex64` 样本。原始数组声明尺寸为 1,259 × 23,726。丹麦气象局的 Kapisillit 岸边参考点落在该原始母景名义足迹内，Nuuk 港的近似参考点距面边界 **58.922 km**。145 个普通公开母景均不覆盖 Longyearbyen 和 Ny‑Ålesund 两个候选站点。原始回波只核验了一个块，Kapisillit 尚缺突发级回波支持和当时观船证据。 [ESA 原始回波公开入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-hh-20240116t204634-20240116t204707-052137-064d52.zarr) · [DMI Kapisillit 参考站](https://www.dmi.dk/fileadmin/user_upload/Bruger_upload/Tidevand/2025/Kapisillit.pdf) · [Ny‑Ålesund 相机范围](https://nyalesundresearch.no/maps-and-webcams/) · [Longyearbyen 港相机](https://portlongyear.no/services/resources-and-links/)

爱尔兰海洋研究所船载导航数据库分别按 4 个原始母景的起止时刻和前后各 5 分钟查询，服务在 D3C7 和 4BEE 各返回 2 条真实位置。各景严格采集窗内都没有位置，扩展窗内的 4 条位置都在各自母景外。F263 和 1360 的查询取得服务端明确的零行响应。这批记录只能判断该公开数据库的样本覆盖。 [爱尔兰海洋研究所数据库](https://erddap.marine.ie/erddap/info/imipublicunderway/index.html)

瑞典 GEOEO 科研船的导航档按固定长度分块查找三个已列明的过境窗，实际读取 **553,872 字节**。三景均在严格窗内各有 1 条船载 GPS 记录，距对应名义足迹约 **2,777、10,103、2,366 km**。三个扩展窗内共有 31 条采样，入面数 0。原资料定义时钟为 UTC，距离估算以经纬度平面上的名义边界最近点计算球面距离。结果仅约束表列船载档和场景。 [瑞典国家研究数据目录](https://researchdata.se/en/catalogue/dataset/2024-645) · [GEOEO 仪器与 UTC 说明](https://doris.snd.se/api/file/2024-645/1/documentation?filePath=Parameterlist+ShipData+GEOEO+2024.pdf)

| 原始母景 | 导航档 | 严格时间窗记录 | 前后各 5 分钟记录 | 同时入面 |
| --- | --- | ---: | ---: | ---: |
| F263、1360 | 爱尔兰船载 | 各 0 | 各 0 | 各 0 |
| D3C7、4BEE | 爱尔兰船载 | 各 0 | 各 2 | 各 0 |
| FFF6、3AED、AD36 | GEOEO Oden | 各 1 | 10、11、10 | 各 0 |

新准入的同期船舶真值数及可评分海域均为 **0**。原回波和船位均只在内存中读解，目录仅保留源码和匿名聚合。使用 Python、Requests、NumPy、Zstandard、Shapely 和既有普通母景目录运行 `python -B probe.py ORDINARY_CATALOGUE NEW_RECEIPT.json`。 [回执](receipt.json) · [复算](probe.py)
