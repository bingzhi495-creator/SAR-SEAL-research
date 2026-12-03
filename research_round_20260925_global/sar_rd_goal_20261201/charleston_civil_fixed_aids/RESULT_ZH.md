# 查尔斯顿午后观测的独立固定民用参照

在 2024-09-06 14:25 UTC 的查尔斯顿观测中，确认 **6 处有同期记录的固定民用航标** 落在 CPHD 与 GEC 的共同足迹内。共同足迹 42.619464 km²，六处距足迹边界最近的一个仍有 939.56 m 余量。它们可用于后续评估同一次观测的固定非船散射，是否落入当前算法的实际可评分格仍须单独检查。[场景时间和配准记录](../capella_civil_ais_intake/native_clock.json) · [聚合准入回执](admission.json)

| 固定结构 | 数量 |
|---|---:|
| 堤上标示航道边界的骨架塔灯 | 1 |
| 固定安装在堤体上的私设民用航标灯 | 3 |
| 以桩固定的两座导标骨架塔灯 | 2 |

NOAA ENC 海港尺度图层 1 与 3 给出这些点及早于观测的资料记录。独立核对 USCG 2024 年《Light List》卷三和 2025 年版卷三，同六行明确描述了堤体安装或桩基塔身，两版公开位置完全相同。每版与当前 NOAA 航图六点一对一比较，最大差 0.904 m。该值衡量公开登记位置的一致性，未给出采集秒内的位置精度。未纳入军方、混合作用、浮标及仅有采集后记录的设施。查尔斯顿外侧灯塔此前在足迹外，本次也未纳入。[NOAA 海港图层](https://gis.charttools.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer) · [USCG 2024 年卷三，第 82 个 PDF 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2024.pdf#page=82) · [USCG 2025 年卷三，第 22 个 PDF 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2025.pdf#page=22)

复用入口 `reference.py` 的 `read_eligible()`，只有两项传感器 STAC 及两项 NOAA 图层查询，实取 31,272 字节。返回内存位置与聚合回执，聚合文件不含逐点名称及坐标。六点最近一对相距 43.51 m。若报警匹配半径超过这段距离，应采用一对一匹配或按物理设施聚合，避免同一回波重复计数。本次未读波形，也未判定同一时刻这些局部响应是否在雷达中可辨识。[参照读取函数](reference.py)
