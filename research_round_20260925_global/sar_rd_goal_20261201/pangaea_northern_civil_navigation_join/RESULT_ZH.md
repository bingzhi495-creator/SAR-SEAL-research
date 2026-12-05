# PANGAEA 三艘科考船的实际导航与 Sentinel‑1 IW 同期核查

使用 PANGAEA 航次名录及其船载 Mastertrack 实测位置数据，独立于 AIS。对 145 个已核实匿名可读的 Sentinel‑1 IW L0 母景，按包含北欧及邻近北大西洋的经纬矩形预筛，29 个产品名义足迹进入该范围。用产品的完整 UTC 日期和航次日期筛选 Alkor、Elisabeth Mann Borgese 和 Heincke 三个航次名录。45 对航次与产品有日期交叠，其中 14 对未提供 Mastertrack 入口，2 对在匿名访问时返回 HTTP 401。其余 **29 对**读取并核验了 **26 张实际位置表，共 51,678 条**。位置表用 PANGAEA 的 UTC 规范解释，通常采样间隔为 600 秒。 [Alkor 航次](https://www.pangaea.de/expeditions/bybasis/Alkor%20%281990%29) · [Elisabeth Mann Borgese 航次](https://www.pangaea.de/expeditions/bybasis/Elisabeth%20Mann%20Borgese) · [Heincke 航次](https://www.pangaea.de/expeditions/bybasis/Heincke) · [日期与坐标规范](https://wiki.pangaea.de/wiki/Ticket_System)

## 两个空间阳性对照

| 航次与卫星母景 | 整航次在母景足迹内的位置 | 同一 UTC 日的位置 | 同日且在足迹内 | 足迹内最近点距产品窗 |
|---|---:|---:|---:|---:|
| EMB337／2024‑04‑03 C1E0 | 91 | 37 | 0 | 155,074 秒 |
| HE533／2019‑06‑10 2BCB | 462 | 144 | 0 | 241,921 秒 |

EMB337 的两条最接近产品起点的同日实测位置在起点前 274 秒和后 326 秒，与名义足迹的粗略距离分别为 131.5 km 与 133.6 km。HE533 有一个位置在扩大三分钟后的产品时间窗内，在名义足迹外。这个结果说明了整航次轨迹与母景相交时，仍需逐点对齐时钟。两个候选的原有高分辨率 ZIP 没有成功读取，发表记录保留为未核实。本轮 29 对完整公开位置表在同日、扩展三分钟和精确产品窗三种时标口径下，时空同时符合的样本均为 **0**。 [EMB337 官方位置表](https://doi.pangaea.de/10.1594/PANGAEA.988651) · [HE533 官方位置表](https://doi.pangaea.de/10.1594/PANGAEA.903528)

本轮新增 **0 个可进入突发级核实的同期船位**。范围限定于这三个名录和可解析的实测位置表，缺轨迹及未匿名交付的两对没有转为负样本。样本间隔不足以证明突发内局部海面没有船。按母景时空筛选未发现有必要读取原生回波的候选，未新增可评分水域。

用 `python -B probe.py <independent_pass_inventory/catalog_cache> <输出 JSON>` 可复核，依赖 Python 3.10+、requests、beautifulsoup4 和 Shapely。正式 31 个匿名响应共读取约 3.43 MB。仅保存源响应摘要、可复核查询及时间距离和计数，没有保存船位行、完整轨迹或波形。
