# 厄勒海峡 IW2 第 33 组独立参照复核

2024-04-03 05:25:05.045288 UTC，Sentinel‑1A 厄勒海峡过境的 IW2 第 33 组共同支持区含 18 个 500 m 等积格，共 4.5 km²。本次新增五个独立影像目录复核，取得的同时段独立观测为 0 km²，新增独立船舶标签为 0。两个岸基来源确认了系统能力或实时影像入口，历史实际观测及区域完整性仍未知。一艘已知的 AIS 样本仍只用于原有的 AIS 条件验证，未知船只也不能写入误报或召回分母。[共同支持区和现有同次 GRD 证据](../denmark_april_iw2_focused_reference/RESULT_ZH.md) · [既有 Sentinel‑2、Landsat、水位和设施复核](../denmark_reference_completeness/RESULT_ZH.md)

## 独立光学影像

| 目录 | 与共同支持区相交且 UTC 在过境前后 180 秒内 | 与共同支持区相交且在 4 月 3 日 UTC 内 |
| --- | ---: | ---: |
| [DLR EnMAP L2A](https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/ENMAP_HSI_L2A) | 0 | 0 |
| [DLR DESIS L2A](https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/DESIS_HSI_L2A) | 0 | 0 |
| [NASA ASTER L1T](https://doi.org/10.5067/ASTER/AST_L1T.004) | 0 | 0 |
| [NASA EMIT L1B 辐亮度](https://doi.org/10.5067/EMIT/EMITL1BRAD.001) | 0 | 0 |
| [NASA 已配准宇航员照片 GIS 图层](https://eol.jsc.nasa.gov/ExplorePhotos/) | 0 | 0 |

前四个目录的目标和全球对照请求均返回 HTTP 200。各全球对照均返回一条含足迹的场景，目标时空请求均返回空目录页。该区域位于 NASA 标示的 EMIT 北界以北，其空回包也符合传感器目录范围。NASA ISS 检查覆盖区域所需的一个 Z7 瓦片，返回 HTTP 200、139 条要素，响应未达到大小上限。按 UTC 和公开足迹筛选，同日及前后 180 秒都没有命中。已知照片 ISS073-E-1020067 的可用多边形和秒级 UTC 与公开记录核对；GIS 自身覆盖已配准子集，瓦片有抽稀，非配准照片的卫星天底点无法代表足迹。此次没有下载影像像元。 [NASA GIS 技术说明](https://ntrs.nasa.gov/citations/20240004906) · [照片对照](https://eol.jsc.nasa.gov/SearchPhotos/photo.pl?mission=ISS073&roll=E&frame=1020067) · [NASA 摄影档案常见问题](https://eol.jsc.nasa.gov/faq/)

## 岸基参照及同次成像

- **岸基交通雷达。** IMO MSC.314(88) 附件 7.1.2、7.1.4 和 7.2 明确了 SOUNDREP 岸基雷达与 AIS 联用、航迹自动记录及回放。丹麦 VTS 指南 §8.1 对强制申报系统及通用 VTS 分别列出至少 90 天、30 天的保存周期，并说明向具名主管机关提供记录。瑞典海事管理局公开页面提供航运操作信息。当前尚无该过境时刻可读取的公开航迹、雷达实况、观测覆盖或历史文件仍被保留的证明。[IMO 决议](https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.314%2888%29.pdf#page=7) · [丹麦海事总局 VTS 指南](https://www.dma.dk/safety-at-sea/safety-of-navigation/mandatory-ship-reporting-systems-msrs-and-vessel-traffic-services-vts/guidelines-on-vessel-traffic-services-vts-in-danish-waters) · [瑞典海事管理局 SOUNDREP](https://sjofartsverket.se/en/services/maritime-traffic-information/soundrep/soundrep-information/)
- **桥塔相机与港口。** Øresundsbron 公开页面的两个桥塔画面每 10 秒更新，页面只发现东西向的实时接口。未取得采集日期可核对的 2024 年 4 月 3 日画面，也未确定这两路相机对共同支持区的实际海面覆盖。Copenhagen Malmö Port 发布的年度邮轮业务数字只能反映统计范围内的客运业务。[大桥相机](https://www.oresundsbron.com/en/pylon-camera) · [CMP 年度邮轮统计](https://news.cmport.com/pressreleases/strong-cruise-passenger-numbers-in-2024-and-ambitious-expectations-for-2025-3365599)
- **同次成像与证据范围。** 已验证 Sentinel‑1A 同轨 GRD B0C5 跨越第 33 组脉冲时窗，与生成 RD 的 C1E0 母片共享部分雷达观测。可通过同次成像结果独立于 RD 算法复核部分候选，相关观测误差和看不见的船仍可能相同。已有 0.6724 km² 四个裁片未覆盖唯一 AIS 样本。该结果目前只量化了裁片面积和可见强回波，独立真值有效面积仍为 0。[同次产品与固定窗口记录](../denmark_april_iw2_focused_reference/RESULT_ZH.md)
- **可复核的岸基替代实例。** Aarhus University 在不同时间、不同海域，以 Egå Marina 岸基雷达在 2025-06-30 至 2025-09-12 的观测验证 AIS 对小船的覆盖差异。研究展示了可采用雷达轨迹抽检、同步比较和人工复核来构建参照，研究区半径限定为 5 km。这些结果仅适用于该项目的观测对象和时段。[DCE 技术报告，第 3、5 节](https://dce.au.dk/fileadmin/dce.au.dk/Udgivelser/Notater_2026/N2026_06.pdf)

- **Global Fishing Watch 同传感器检测产品。** 公开逐日“未匹配 AIS”栅格的日期索引确认 2024 年 4 月 3 日 UTC 对应切片 1553。最高原生级别 7（0.01°）覆盖 18 个共同格的唯一瓦片返回 HTTP 404，同日粗分辨率查询也返回 404。未传入日期而返回的通用瓦片无法补证这个历史时刻。即使取得有效日级栅格，也需要逐景来源与单次采集时刻验证。GFW 公布的局限包括不分类距岸 1 km 内目标，以及漏掉大部分短于 15 m 的船，仍缺少完整性证据。[GFW 数据来源与覆盖](https://globalfishingwatch.org/platform-update/explore-global-fishing-watch-data-via-esris-arcgis-online/) · [数据局限](https://api-doc.globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/data-caveats#sar-vessel-detections-data-caveats) · [瓦片服务](https://tiledimageservices.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/sar_detection_daily_unmatched_v1/ImageServer) · [查询收据](gfw_daily.json)

## 复现

`python -B catalogue.py <continuation_public> <输出 JSON>` 仅访问小体积公开目录及瓦片，由已发布的固定网格在内存构建足迹，复用相邻目录的 `non_sar_catalogue_coastal_screen/screen.py` 与 `iss_optical_overlap_probe/`。依赖 `requests`、`pyproj` 和 `shapely`。收据保留查询状态、对象大小、目录摘要或数量、固定网格摘要与采集时刻。[查询收据](catalogue.json)

`node gfw_daily.mjs <固定网格 JSON> <输出 JSON>` 在已提供 Esri `lerc` 4.0.4 的 Node.js 环境中查询单一 UTC 日和最多四个目标瓦片，另查一个低分辨率服务对照。收据保留 UTC 日、切片号、分辨率和响应状态。若目标瓦片可用，脚本只保留与固定海面格相交的像元汇总，不保存原始瓦片或空间坐标。
