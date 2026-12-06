# BODC OG1 的 2020 年威尔士和英吉利海峡准入

以已真实处理回波的威尔士 `82C1`（2020‑12‑03 18:06:16–18:06:48 UTC）和英吉利海峡 `CAB1`（2020‑12‑27 06:06:40–06:07:13 UTC）为固定回查目标。读取 BODC 公共 OG1 评估镜像的完整匿名目录，只查以部署日期命名、由 2020‑12‑27 或更早开始的条目。逐条读取目录及最近时序可用的 ERDDAP 历史 NetCDF 属性，按 `time_coverage_start` 和 `time_coverage_end` 与母景起止比较；两个时段皆固定前后各 24 小时的宽窗。若该时窗有交集，只记录待地理及表面 GPS 复核候选。仅访问索引与属性，小于 512 KB，不读取 NetCDF 或真实回波。

本回查仅针对 `Public_OG1_Data_001` 镜像公开产品，不能用于断言完整 UK Databank 或海面平台覆盖。数据由英国海洋数据中心提供，遵循英国 Open Government Licence。[公共 OG1 及许可](https://linkedsystems.uk/erddap/info/Public_OG1_Data_001/index.html) · [BODC 部署目录](https://platforms.bodc.ac.uk/deployment-catalogue/)
