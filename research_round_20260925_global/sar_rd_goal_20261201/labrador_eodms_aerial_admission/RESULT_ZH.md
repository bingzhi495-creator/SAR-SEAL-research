# 加拿大拉布拉多两景民用 IW Level‑0 与联邦航空照片索引核验

2026-12-07 完成。加拿大自然资源部地球观测管理系统（EODMS）的两套官方航空照片索引，在拉布拉多两个匿名可读 RFInject 母景的采集日均未返回候选。八个实际查询均应答 HTTP 200，返回 **0 条、无下一页**。本轮新增同期船舶参考 **0**，新增可评分水域 **0 km²**。

## 母景与查询范围

以 RFInject 的 1360 和 4BEE 为预定母景，分别实际核对 ASF CMR 的精确产品与多边形。ESA 原始回波组 0 的公开配置均能匿名取得，数组类型为 complex64，两景尺寸依次为 1,409 × 23,802 和 656 × 23,808。光学侧在 `NAPL` 与 `SGBAirPhotos` 各自的 STAC 公开要素入口查询母景多边形外接矩形，分别用原始目录区间两端各扩 180 秒和完整 UTC 日。名义母景产品时钟用于粗筛，本次未用雷达实测脉冲支持或近岸评分。 [EODMS STAC 使用说明](https://github.com/eodms-sgdot/eodms-website/wiki/Search-Service) · [ESA 匿名原始配置](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [源查询回执](receipt.json)

| RFInject 母景 | ASF 目录真实 UTC 起止 | NAPL 短窗／整日 | SGBAirPhotos 短窗／整日 |
|---|---|---:|---:|
| 1360 | 2022-09-12 10:13:17.000–10:13:49.000 | 0／0 | 0／0 |
| 4BEE | 2025-03-15 21:48:40.472–21:49:12.871 | 0／0 | 0／0 |

当前 NAPL **公开 STAC** 集合宣告的日期范围为 1920 至 2008 年。该范围约束本次接口查询，不外推国家影像资料库全部馆藏。SGBAirPhotos 集合起点为 2007-10-17，结束日开放，因此仍需实际日期与地理查询来判断。 [NAPL 公开 STAC](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/NAPL) · [SGBAirPhotos 公开 STAC](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/SGBAirPhotos) · [国家航空照片馆说明](https://natural-resources.canada.ca/maps-tools-publications/satellite-elevation-air-photos/what-national-air-photo-library)

## 地区历史对照和实际读数

在覆盖两母景外接框的联合包络内，SGBAirPhotos 的首次受限查询确实返回 2014-05-29 的三张 Saint-Augustin 航片，时钟分别为 **16:20:39、16:20:44、16:20:48 UTC**，仍有下一页。实际读取首项的完整元数据，官方列出 UltraCam X、地面像元间距 0.15 m 及逐片几何。该图幅与两个真实雷达多边形均无正面积交，距 4BEE 多边形边缘约 **26 km**。民用历史航片的缩略图实际返回 HTTP 206，读到前 **16,384 字节**，文件头尺寸 **391 × 600**。对应全分辨率归档的匿名前 32 字节请求返回 HTTP 401，未获得原图数据。 [历史航片官方条目](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/SGBAirPhotos/items/6014ad95-c37a-401e-852b-82b8e4b7686c) · [访问回执](receipt.json)

结果仅约束这两景和两套本轮所查联邦公开目录。运行 `python -B probe.py` 可复算，需要 Requests、Pillow、PyProj 和 Shapely。档案字节仅在内存读取，保存匿名查询回执，无完整原图、波形或船舶身份。
