# Horten–Moss 有秒级时钟的独立数据入口核查

新查的挪威公路管理局 R19 相机虽然提供带秒的 EXIF，但公开地址返回当前一张图。对 A8BD、0C85 及 12 月 7 日新母景的历史目标时刻加参数请求，三个响应的完整 JPEG 与无参数对照完全相同。Horten VTS 的公开 API 文件只列事件类入口。此轮未获可独立穷尽船舶的同窗遥感，新增可评分面积 **0 km²**。

## R19、VTS 和另一光学目录

- Statens vegvesen DATEX 3.1 的 WFS 在研究框命中一台固定道路相机，朝向 Moss 市中心，发布频率 60 s，公开记录没有视频地址。测试了当前帧与三次采集时刻各一份 JPEG，实际文件像素为 800×600；字节摘要和实际 EXIF 二次对照见回执。相机公开帧与目标历史时刻的查询参数无关，使用该入口不能取得秒级历史曝光。没有把目录版本、HTTP 响应时间或更新频率当作真实历史曝光。[DATEX 相机文档](https://www.vegvesen.no/en/fag/technology/open-data/a-selection-of-open-data/what-is-datex/publications/webcams/) · [官方相机接口更新说明](https://webkamera.atlas.vegvesen.no/public/)
- 挪威海岸管理局的 Horten VTS 为沿岸船舶交通服务。官方说明中心使用雷达及视频等技术。本轮实读 Kystdatahuset OpenAPI，测试文档所示 NOR VTS 公开事件入口。它提供事件类公共数据，不是 Horten VTS 秒级岸基雷达或视频档案。在该公开目录中未发现可匿名读的目标观测窗口，也未从事件数推导船数。[Kystverket VTS 说明](https://www.kystverket.no/en/navigation-and-monitoring/vts---vessel-traffic-service/about-the-vessel-traffic-service-vts/) · [官方 OpenAPI](https://kystdatahuset.kystverket.no/ws/swagger/index.html)
- 直接查询 CDSE Sentinel‑2，2026-12-05 至 12-07、研究框内零条；NASA CMR 的 ISS 航天员照片在三个各 11–12 分钟的目标窗口内各零条。挪威流星网络实读到 Moss 站及公开相机角范围，其西向相机标称方位约 271°。本轮只取得相机元数据，没有历史曝光或可见海面边界。[CDSE 数据检索](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [NASA ISS 照片](https://eol.jsc.nasa.gov/) · [挪威流星网档案](https://norskmeteornettverk.no/data/)

## 12 月 7 日可复查的官方雷达时窗

CDSE 证明同次 Sentinel‑1C datatake 015545 在该框内已有两个 Level‑0 记录 `41A3`、`194F`。NASA CMR 两组 VV/VH 聚焦条目均处于 194F 的官方产品时窗内，并分别覆盖两个固定渡轮码头。Moss R19 固定点只落在第一组足迹内。这一几何关系不会把当前路面帧变成同步真值。[NASA ASF Burst 说明](https://asf.alaska.edu/datasets/daac/sentinel-1/bursts/) · [MET Norway NBS 官方档案](https://nbstds.met.no/thredds/catalog/nbsArchive/S1C/2026/12/07/IW/catalog.xml)

| S1C IW3 组 | 雷达时窗 UTC |
| --- | --- |
| 140335 | 2026-12-07 05:31:02.319945–05:31:05.454668 |
| 140336 | 2026-12-07 05:31:05.078222–05:31:08.212945 |

`python -B probe.py receipt.review.json` 可复算，依赖 `requests`、`Pillow`、`shapely`。普通回执不含图像或逐船资料。新母景查询仅验证官方产品及有界响应，本轮未读取科学测量包。
