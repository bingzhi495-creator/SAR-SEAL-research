# 旧金山湾两景的 USGS 水域核验

已用 USGS National Hydrography Dataset 大比例尺水域矢量复核 2024 年 12 月 5 日和 6 日两景的地图水面。按官方要素代码分列 SeaOcean 44500 和 Estuary 49300，并计算两者并集。按局部米制近似将并集边界向内缩 20 m 和 50 m，再裁到雷达共同覆盖内，用于检查参考数对地图边界的敏感度。水域向内缩在裁剪前执行。 [USGS Area 层](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/9) · [USGS Waterbody 层](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/12) · [USGS 要素代码定义](https://www.usgs.gov/ngp-standards-and-specifications/national-hydrography-dataset-nhd-data-dictionary-feature-domains)

| 景 | 水域掩膜 | 相交面积 km² | 严格并集民用参考 | 成像时段内报告 | 双侧各 ≤60 秒插值 |
|---|---|---:|---:|---:|---:|
| 12 月 5 日 | Estuary | 0.0000 | 0 | 0 | 0 |
| 12 月 5 日 | SeaOcean | 3.7015 | 7 | 2 | 6 |
| 12 月 5 日 | 并集内缩 0 m | 3.7015 | 7 | 2 | 6 |
| 12 月 5 日 | 并集内缩 20 m | 3.2830 | 5 | 2 | 4 |
| 12 月 5 日 | 并集内缩 50 m | 2.8371 | 4 | 1 | 3 |
| 12 月 6 日 | Estuary | 0.0000 | 0 | 0 | 0 |
| 12 月 6 日 | SeaOcean | 4.3861 | 5 | 3 | 5 |
| 12 月 6 日 | 并集内缩 0 m | 4.3861 | 5 | 3 | 5 |
| 12 月 6 日 | 并集内缩 20 m | 3.9709 | 1 | 1 | 1 |
| 12 月 6 日 | 并集内缩 50 m | 3.5298 | 1 | 1 | 1 |

- sf_dec05 的 CPHD、SICD 与 STAC 共同覆盖为 24.4728 km²。AIS 响应与先前记录字节一致。
- sf_dec06 的 CPHD、SICD 与 STAC 共同覆盖为 24.4414 km²。AIS 响应与先前记录字节一致。

严格并集按匿名去重，纳入成像时段实报、距中点 ±30 秒实报，或中点双侧各 60 秒内插值。民用类型及时间条件沿用相邻公开配对记录。两种地图类别允许重叠，面积和参考数按几何并集重算。表中面积来自查询时的水文图层，岸线精度、码头栅格遮挡、2024 年采集当时潮位、RD 坐标可搜索范围及雷达分辨率需独立验收。两景属于同一湾区。AIS 数量是可用参考的覆盖证据，整景检测、召回率和虚警率均未在本次核验计算。原始回波读取量为 0 字节，个体 AIS 位置、身份和水域原始响应均未落盘。

用本目录代码在相邻公开配对目录存在时重放。result.json 给出源请求、服务响应摘要及分掩膜的静态与运动参考汇总。
