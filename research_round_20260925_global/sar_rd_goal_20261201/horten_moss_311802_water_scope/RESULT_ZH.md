# Horten–Moss 311802 海面边界与航道外 AIS 证据

在 Sentinel‑1 双极化 burst 311802 的局部范围内，除已核实的三个渡轮航次，发现 **两个额外公开 AIS 匿名轨迹键**。一个有时窗内直接的轨迹顶点，另一个由相隔 10 s 的真实观测顶点包围，两条记录均通过官方近岸水面检查且在官方航道范围外。因此，仅用三个渡轮航次、仅在官方航道内评分，或把未标注近岸水面都计作无船，会排除现有观测。

## 边界与面积

- 雷达 UTC 为 2026-12-06 16:53:46.466957–16:53:49.552347，母景 S1D 0C85、379E。实读两个官方 VV/VH 多边形。研究矩形与既有同行程 AIS 请求一致，范围 41.367307 km²。其中双极化交集 30.865449 km²，进一步与 Kartverket N50 `Havflate` 相交后为 21.503885 km²。[NASA ASF Sentinel‑1 Burst](https://asf.alaska.edu/datasets/daac/sentinel-1/bursts/) · [Kartverket N50](https://nedlasting.geonorge.no/geonorge/ATOM-feeds/N50Kartdata_AtomFeedGML.xml)
- N50 海面向内收缩 25 m 后剩 20.954975 km²。25 m 是本次明确的近岸敏感性对照，未用来声称岸线误差。N50 海面与 Kystverket 官方航道分区交集为 14.674354 km²，航道外水面为 6.829531 km²。面积用 ETRS89 / UTM 32N（EPSG:25832）投影计算。航道 WFS 返回 692,260 B，用实际两个 GML 成员解码，其响应头部的 `numberReturned` 报 0。[Kystverket 航道面积 WFS](https://data.norge.no/en/data-services/0156a2ad-2eb2-33dc-895c-bd8431aa5979/hovedled-og-biled-wfs)
- 另实读 Horten 和 Moss 各 1 km × 1 km 的 Kartverket FKB 水面渲染，指定 1 m 地图像元采样。两份分别为 23,238 和 27,325 B，有明确的海水填充。该尺度用来独立检查近期船位落水，渲染像元尺寸不代表原始岸线定位精度。[公开 FKB WMS](https://wms.geonorge.no/skwms1/wms.fkb?service=wms&request=GetCapabilities)

## 持续运动与岸边对象

| 检查区域 | 已配渡轮，同窗直接／完整时窗两侧包围 | 其余公开 AIS 键，同窗直接／完整时窗两侧包围 |
| --- | --- | --- |
| 双极化与 N50 海面 | 0／3 | 1／1 |
| 再去除 25 m 岸边带 | 0／3 | 0／0 |
| 海面内官方航道 | 0／3 | 0／0 |
| 海面内官方航道外 | 0／0 | 1／1 |

去重以匿名 AIS 轨迹键为单位，直接窗内点和两侧包围两类互斥。两侧包围仅限观测相隔不超过 20 s、整段线段都在核查多边形内的记录。在这两个额外观测中，短间隔包围对象所属岸面小块的前、后顶点及中点均落在 FKB 水面填充中，另一对象的直接顶点也通过独立 FKB 水面填充。两个结果均落在 N50 岸线 25 m 缓冲带内。AIS 类型、独立物理船体和实际瞬时雷达支持没有在这里判读。Kystverket 实读返回 3,070 个轨迹顶点、19 个匿名键，其中 16 个在已知渡轮参照之外。匿名 AIS 不能穷尽不广播、受限制和未覆盖对象，因此新增完整独立可评分面积及可证明无广播船的面积均为 **0 km²**。以上面积是地理边界，原始脉冲有效支撑尚待与同链数据逐点核验。[Kystverket AIS 来源范围](https://www.kystverket.no/en/sea-transport-and-ports/ais/access-to-ais-data/)

`python -B probe.py receipt.review.json` 可重跑，依赖 `requests`、`shapely`、`numpy`、`Pillow` 和先前已发布的普通位置收据/接口。输出仅写面积、计数、服务摘要和固定公共研究范围，不保留任何逐船点、轨迹标识或岸图。
