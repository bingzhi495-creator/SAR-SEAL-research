# 鹿特丹高分辨率曝光索引核查

2026-12-05 实测。荷兰政府公布的 2025 年高分辨率航片曝光索引，在两个已实读的 Rotterdam 公开原生 CPHD 轮廓周边均有真实摄影中心，日期均晚于雷达。该检索未新增同期船舶标签。 [Beeldmateriaal 官方曝光索引入口](https://www.beeldmateriaal.nl/dataroom) [高分辨率影像规格](https://www.beeldmateriaal.nl/producten)

| 原生雷达中心 UTC | 轮廓内摄影中心 | 轮廓外扩 2 km 内摄影中心 | 相同日期摄影中心 | ±60 秒摄影中心 |
|---|---:|---:|---:|---:|
| 2025-01-29 10:39:14.700 | 87 | 287 | 0 | 0 |
| 2024-12-21 11:07:20.200 | 95 | 295 | 0 | 0 |

两个外扩区域合并得到 328 条独立索引记录。两处最近摄影日期均为 2025-03-16，最晚均为 2025-04-03。把记录时刻解释为 UTC 或荷兰民用时间，两个同日及同期计数保持为零。两处摄影中心最近日期分别晚约 45.8 天、84.8 天。结果覆盖两处真实公开相位历史的正式名义面和 2 km 环带，摄影中心与照片实际可见地表范围存在差异。未进行实际光学船只判读，也没有未覆盖船舶的缺席标签。 [2025-01-29 官方 STAC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Rotterdam%2C%20Netherlands/24fd85f0-d7ad-48db-8aa9-0b58f0b7b07d/2025-01-29-10-39-09_UMBRA-10/2025-01-29-10-39-09_UMBRA-10.stac.v2.json) [2024-12-21 官方 STAC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Rotterdam%2C%20Netherlands/f1269ee5-c759-4ffe-bfd8-776d0e854e92/2024-12-21-11-07-15_UMBRA-08/2024-12-21-11-07-15_UMBRA-08.stac.v2.json)

将公开 79,286,272 字节 GeoPackage 作为只读 SQLite 远程文件，先检索 EPSG:28992 的空间索引，再读取相符行的日期和位置。10 km 初探触及 1,638,400 字节读限，未得完整计数。2 km 完整查询收到 43 个 HTTP 206 小区间，共 704,512 字节，全程核对同一 ETag。没有保存航片或数据库本体。用 requests、APSW 3.53.2.0、pyproj、Shapely 2 和 IANA 时区数据执行 `python -B probe.py <鹿特丹前次核验的 receipt.json>` 可复现本步。 [官方 2025 年高分辨率索引](https://basisdata.nl/hwh-stereo/2025/Stereo/2025_beeldmiddenoverzicht.gpkg)

