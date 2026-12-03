# Rotterdam 与 Durban 的独立公开参考核查

两次 ICEYE 长驻留采集都可用于子孔径相对位移实验。此次核查为 Rotterdam 得到能实际读取的独立固定结构对照。两次采集均缺少在观测时刻已验证的公开逐船位置，现有资料还不能检验真实船速、船舶召回或整景误警率。[既有同景产品核查](../independent_look_availability/RESULT_ZH.md)

| 样本 | 视频名义采集 UTC | Sentinel-2 L2A／Landsat C2 L2 空间相交 |
|---|---|---|
| Rotterdam，2024-09-04 | 00:35:36.213–00:35:57.436 | ±30 分钟与 ±3 小时均为 0。±24 小时共 3 个，最近 Landsat 9 晚 9 小时 57 分 47 秒，整景云量 98.5% |
| Durban，2024-03-05 | 10:55:17.300–10:55:40.341 | ±30 分钟、±3 小时和 ±24 小时均为 0 |

按 ICEYE STAC 精确名义多边形核查两个公开光学目录，从包围盒查询并跟到末页，再检查实际足迹相交。未读取卫星光学影像或推断局部云况。时间窗口和零命中仅适用于所查目录。[Rotterdam ICEYE 条目](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/09/ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP.json) [Durban ICEYE 条目](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/03/ICEYE_KDWN1B_20240305T105517Z_3521349_X23_SLEDF.json) [Earth Search STAC](https://earth-search.aws.element84.com/v1) [最近 Rotterdam 光学条目](https://earth-search.aws.element84.com/v1/collections/landsat-c2-l2/items/LC09_L2SP_198024_20240904_02_T2)

## Rotterdam 固定物配准入口

对荷兰 PDOK 的历史 BGT 地理要素以 2024-09-04 00:35:46 UTC 为 `datetime` 查询。按 ICEYE 名义足迹筛选，得到 98 条水工设施线、100 个桥梁面和 243 个构筑物面。桥梁面和构筑物面的各自去重并集分别为 0.023286 与 0.071645 km²，名义足迹为 24.996524 km²。两类面可能重叠，不能直接合并计数。水体面在本次分页上限内读取 600 个，340 个与足迹相交，所得水体并集至少 9.047054 km²。查询仍有下一页，因此不能将剩余区域归为陆地。这些地理要素可限定已知固定物和岸线配准的范围，运动船叠在岸边时还需独立判别。[PDOK 历史 BGT 接口](https://api.pdok.nl/kadaster/bgt/ogc/v1/) [BGT 历史时点说明](https://www.pdok.nl/ogc-apis/-/article/basisregistratie-grootschalige-topografie-bgt-)

对 PDOK `2024_orthoHR` 的同名义场景包围盒请求得到完全有效的 512×512 RGB 覆盖，传输 95,538 字节，未保存图像。该层源为 2024 年 8 cm 正射镶嵌，本次请求应用到约 5 km 港区范围，因此输出像元更粗。它提供固定岸线的复核入口，无法判定过境时的泊位占用。优先比较 Maeslantkering 两岸的固定船坞形状、Nieuwe Waterweg 与 Calandkanaal 的夹岸和 Scheurhaven 凹口。闸门活动臂不作静态参照。Rijkswaterstaat 公告确认 2024 年例行关闭试验发生在 9 月 21 日。[PDOK 2024 影像说明](https://www.pdok.nl/-/nieuw-lage-resolutie-luchtfoto-2024-nu-beschikbaar-bij-pdok) [PDOK WMS](https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0) [Maeslantkering](https://www.rijkswaterstaat.nl/water/waterbeheer/bescherming-tegen-het-water/waterkeringen/deltawerken/maeslantkering) [2024 年实际闭闸公告](https://www.rijkswaterstaat.nl/nieuws/archief/2024/09/geslaagde-functioneringssluiting-maeslantkering)

两景视频 JSON 的 `proj:transform` 可按 GDAL 六参数顺序解释。用 Rotterdam 3,483×21,007、Durban 4,204×7,318 的图像边缘像素坐标回算，足迹包围盒最大轴向经纬度偏差分别约 1.35×10⁻⁵° 和 2.11×10⁻⁵°。此入口适合初始定位，精配准仍应利用 TIFF 内的 RPC／控制点和固定岸线检验误差。运动船自身的成像偏移需要单独处理。[Rotterdam 视频元数据](https://iceye-open-data-catalog.s3.amazonaws.com/data/dwell-precise/ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP/ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP_VID.json) [Durban 视频元数据](https://iceye-open-data-catalog.s3.amazonaws.com/data/dwell-fine/ICEYE_KDWN1B_20240305T105517Z_3521349_X23_SLEDF/ICEYE_KDWN1B_20240305T105517Z_3521349_X23_SLEDF_VID.json)

## 运营资料与直接先例

- Rotterdam 港务局的 Zenodo 存档实际列出一个 783 字节元数据 XML。未提供 00:35:46.824 UTC 的报位或可同步的历史泊位记录。主管部门的现行港图和公开泊位地图提供设施和运行背景。公告日期和任何港口调用都应与船舶的实际位置分别处理。[港务局数据目录](https://zenodo.org/records/19091478) [港务局港图](https://www.portofrotterdam.com/en/building-port/accessible-port/port-signposting)
- Durban 的 Transnet 港区航空地图随 2023-10-24 公开文件发布，早于 2024-03-05 的雷达采集，标明了码头、引航通道和防波堤，可用于固定物语义对照。本次市政 GIS 匿名请求遇到证书验证失败，两处历史 OSM 服务分别返回 HTTP 406 与 429，未取得同期的可配准地理要素。次日 SAAFF 通报为港口忙闲和锚泊类别汇总。按日聚合或近日期通报无法确认两三秒内某个回波的位置和身份。[Transnet 官方港图](https://www.etenders.gov.za/home/Download/?blobName=d35860dd-e69f-455d-b9f5-a0dc9ab5d089.pdf&downloadedFileName=TNPA+EOI+for+SM+Scale+LNG+Importation_revised.pdf#page=25) [市政 GIS](https://gis.durban.gov.za/server/rest/services/Hosted) [SAAFF 2024-03-06 通报](https://southafrica.savinodelbene.com/wp-content/uploads/2024/03/SAAFF-Supply-Chain-Movement-Report-06_03_2024.pdf)
- ESA Living Planet Symposium 2025 的 HEDP 报告第 14 页已有 Durban 同日期、同 Dwell Fine 模式的油船示例。它同时展示一幅船舶照片，未标注照片与过境同步，未给出可以公开复放的时间和轨迹。第 23 页给出 Rotterdam 同日期的 ISAR 重聚焦和 10 个子孔径共配准。该页写 Dwell Fine，本次公开产品写 Dwell Precise，两个示例也未列精确母产品标识。它们是直接相关先例，尚不足以证明与本次文件完全相同或者作为独立地面运动真值。[HEDP 原始会议报告](https://lps25.esa.int/lps25-presentations/presentations/1304/_1304.pdf)

本次未读取逐船轨迹、未保存公开报告中的船名或对象位置，也未读取原始雷达信号。涉及的地图和影像仅保留汇总及源链接，不据未标记水域判断误警。[测量回执](intake.json)
