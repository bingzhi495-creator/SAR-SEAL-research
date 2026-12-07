# 基尔港 092683 的双目录时窗

在 2026 年 7 月 2 日同一次 Sentinel‑1C 过境上，Copernicus Data Space 与 ASF 两边对 VV/VH 都给出同一聚焦母产品 4641、同一 IW1 092683、同一首行零多普勒时刻 17:00:19.971175 UTC。两目录公布的时段均起始于 17:00:21.123062 UTC，结束时刻及覆盖有别。 [目录字段说明](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html) · [双目录实际读数](catalogue.json)

| 来源 | 停止 UTC | 时长（秒） | 将 19:00:22 按 CEST 转 UTC 后 |
| --- | --- | ---: | --- |
| ASF CMR | 17:00:24.208452 | 3.085390 | 标称秒落在范围内 |
| Copernicus Data Space | 17:00:21.997196 | 0.874134 | 标称秒晚 0.002804 秒 |

从 CDSE 时段倒推，实际曝光需要比画面标签早 0.002804 至 0.876938 秒才会在该时段内。标签精度只有整秒，相机快门和服务器取图的偏差尚未校准。这 2.804 毫秒差仅说明结果对目录字段和时钟假设敏感。正式可评分水域仍为 0 km²，原生接收包头交叉核查另行记录。 [原先岸机档案及局限](../kiel_july_daylight_camera_native_join/RESULT_ZH.md) · [ESA 聚焦与输入时刻字段](https://s1.pages.eopf.copernicus.eu/s1-l12-rp/main/pfs/level_1_product_specification.html)
