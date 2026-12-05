# 挪威 06685C 的同次聚焦图覆盖与独立影像核验

2024 年 3 月 11 日挪威 **06685C** 过境，在第 30、33 组的名义海面中，共 **19,508 个**等面积 250 米网格中心。两份同次 Sentinel‑1 VV 聚焦图实际解码，在 **19,303 个中心（98.95%）**取得至少一份非零幅度。同期 Sentinel‑2 和 Landsat 8/9 的相交产品为 **0**。已有四条同期 AIS 仍是稀疏广播参考，本次没有取得能够给出整幅海面船舶分母的独立标注。[实读回执](receipt.json) · [四条广播及实际原生窗口](../norway_06685c_ais_grid_membership/RESULTS_ZH.md)

## 同次成像复核覆盖

两份同轨同次 GRD `0C98` 和 `7FEE` 的 VV 测量对象各自锁定版本。从 TIFF 读取 **35 段**严格核验的 HTTP 206 字节范围，共 **7,691,821 B**。选用公有 TIFF 原生提供的四倍降采样层，标称间距约 **40 m**。以 ASF 目录组足迹与 Natural Earth 海面交集选取 EPSG:3035 网格中心，再由 TIFF 地理控制点反算幅度像元。组 30、33 分别有 **11,037/11,146** 与 **10,240/10,374** 个中心有非零样本，组间重叠去重后，按每格 0.0625 km² 加权为 **1,206.4375/1,219.25 km²**。其中 **1,095 个**中心在两份 GRD 中均有非零样本。[第 30 组 ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2893285837-ASF) · [第 33 组 ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2893286673-ASF) · [Natural Earth 海面图层](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/)

上述面积是以中心样本计量的目录覆盖。它为后续在同次成像域逐格查读提供范围，不等同于已验证原生 RD 物理覆盖，也不把幅度缺失、暗海面或亮点登记为船舶或背景真值。40 米降采样图对小船的识别范围仍未核定。此前计算的 **904.875 km²** 属第 30、33 组的特定短窗、海图、相位与指向模型条件。[原生条件海域](../norway_06685c_focused_clock_water/RESULTS_ZH.md)

## 独立资料的时空范围

在组 30、33 的联合轮廓上，以 **15:40:41–15:46:51 UTC** 查询公开 Earth Search 目录并读完结果。Sentinel‑2 L2A 与 Landsat 8/9 L2 均为零。放宽到同一 UTC 日后，取得 **4 个**与轮廓相交的 Sentinel‑2 产品，采集于 **10:20:58.635–10:21:17.891 UTC**，距雷达约 **5 小时 22 分**，其各自整幅瓦片云覆盖元数据为 **59.15%–90.44%**。同日无 Landsat L2 结果。同期同地的 GRD 对照实际返回 **2 个**，其测量字节也已核验。云覆盖百分比不代表雷达海面子区的实际云量。[Earth Search 目录](https://earth-search.aws.element84.com/v1/) · [源文件与各页校验值](receipt.json)

公开的挪威北部多传感器案例确实报告了 SAR、AIS 和独立卫星射频观测，表中列明的三个 Sentinel‑1 日期都在 **2022 年 11 月**。这组公开实验的图像点来自检测模型，不能用于 2024 年 3 月 11 日同次的独立人工标注。Kartverket 也列有 Varanger 2024 航空摄影计划，本次检查的年度计划页未给出 3 月 11 日同期海面影像。[多传感器研究表 II](https://backend.orbit.dtu.dk/ws/portalfiles/portal/390125979/Maritime_Surveillance_Finding_Dark_Ships_with_Satellites_and_Artificial_Intelligence.pdf) · [Kartverket 摄影计划](https://www.kartverket.no/geodataarbeid/program-for-omlopsfotografering)

本次仅保存数据来源、时空统计、像元可读性和字节校验值。复算使用普通公开目录缓存中的 Natural Earth 海面和既有 PyProj 依赖，以及 Python、NumPy、SciPy、Shapely、Requests 和 tifffile。[复算入口](probe_focused_coverage.py)
