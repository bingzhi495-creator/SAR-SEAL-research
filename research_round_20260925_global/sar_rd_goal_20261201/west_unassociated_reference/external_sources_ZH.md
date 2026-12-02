# 西非两次过境的独立船位资料核查

根据已登记的普通 Sentinel‑1 开发产品清单，两个母产品的采集窗口分别为 2020‑08‑24 05:21:55–05:22:25 UTC 和 2020‑09‑10 05:30:04–05:30:34 UTC。原单相位确认输出 137 个已匹配船舶事件和 415 次基准额外报警。其中 203 次归入明确非船，211 次未关联，1 次重复。原匹配容差 200 米。本次检查公开资料能否提供相同时段的船位、独立图像或确切的观测范围，尚未取得符合该条件的逐船记录。未关联报警未获得新的身份标签。[原锁点与角色计数](../early_nonship_subtypes/RESULT_ZH.md) · [原匹配与岸带](../native_confirm_error_strata/RESULT_ZH.md)

| 数据路线 | 实际核查结果 | 可支持的判断范围 |
| --- | --- | --- |
| Statsat 全球逐条历史 AIS | 直接读取了作者在 Zenodo 的 2020 年 9 月原始记录网页，明确标记文件受限。2020 年全年 NMEA 原档也标成受限。 | 发布者说明有全球位置与 UTC 记录。未读取目标过境的数据文件，实际区域接收覆盖仍未知。[9 月记录](https://zenodo.org/records/7416098) · [全年记录](https://zenodo.org/records/7418694) |
| NOAA MarineCadastre 2020 AIS | 官方元数据列出 2020 年完整日期范围和美国接收网络空间范围。西非两次过境在其范围之外。 | 此资料可用于另行选取同次有原始相位历史的美国试验。此前萨凡纳已实读到孔径期间一个直接广播及另一个双侧插值参照，属于另一海域、另一采集和另一雷达。[NOAA 官方元数据](https://catalog.data.gov/dataset/ais-vessel-tracks-2020) · [萨凡纳已验证参考](../independent_us_port_reference/RESULT_ZH.md) |
| Global Fishing Watch 逐船 Sentinel‑1 检测 | 发布者提供自 2017 年起的逐船检测与覆盖足迹，包含匹配到 AIS 的属性。入口实际返回前端壳，官方规定下载前需免费注册并接受条款。本次未获得两次采集的导出。 | 使用同类卫星影像的独立算法可筛选待人工核查点。原论文剔除岸线 1 km 缓冲区，而当前未关联报警较多出现在近岸。对新产品版本需查行级采集标识和覆盖足迹。[检测与足迹说明](https://globalfishingwatch.org/platform-update/2024-may-data-download-portal-new-dataset-released-featuring-vessel-detections-from-sentinel-1-sar/) · [注册说明](https://globalfishingwatch.org/datasets-and-code/) · [论文方法](https://doi.org/10.1038/s41586-023-06825-8) |
| Global Fishing Watch AIS 存在分布 | 发布者称以每船每小时一个 AIS 位置统计船舶存在，ArcGIS 的 AIS 与船舶 SAR 发布为按日及更长时段的栅格。 | 对 200 米同次身份匹配，可使用带实际 UTC 和采集标识的记录验证，区域栅格主要用于描述背景活动。例如 10 节航行半小时约 9.26 km。[发布者 AIS 定义](https://globalfishingwatch.org/platform-update/global-ais-vessel-presence-dataset/) · [ArcGIS 产品口径](https://globalfishingwatch.org/platform-update/explore-global-fishing-watch-data-via-esris-arcgis-online/) |
| VIIRS 夜间船灯 | 作者将最终夜间数据许可为 CC BY 4.0。按作者的全球最终版公开目录路径，对两个确切日期的 CSV 各做无凭据 HEAD，两个均为 HTTP 302，并跳转 EOG 登录域。没有检查实际记录行。 | 这是独立传感器的亮光观测。NOAA 给出的 DNB 标称天底像元为 750 米，S‑NPP 夜间标称地方太阳时约 01:30。实际观测时差和质量只能按记录内时刻和标志核对。[EOG 产品与目录规则](https://eogdata.mines.edu/products/vbd/) · [NOAA 仪器与过境说明](https://vlab.noaa.gov/web/towr-s/viirs-img) |
| Sentinel‑2 光学与 ICOADS 气象船报 | ESA 给出光学任务的赤道降交时间约地方太阳时 10:30。没有取得这两次雷达窗口的光学同位证据。NOAA 的全球气象船报有独立时位，短试 NCEI 旧档索引超时，两个 UCAR 历史月文件路径未通过本机证书验证。 | S‑2 同日影像与雷达的标称采集时差为数小时量级，实际还需核对覆盖、云和船移。ICOADS 为不完整的气象观测样本，位置精度和平台类别还需逐记录核查。[ESA 光学任务](https://blogs.esa.int/eolaunches/2017/03/02/sentinel-2b-flight-dynamics-green-for-launch/) · [NOAA ICOADS](https://www.ncei.noaa.gov/products/international-comprehensive-ocean-atmosphere-data-set) |

EOG 测试路径可由发布者模板复算。两个日期分别替换 `D` 为 `20200824` 和 `20200910`。

```text
https://eogdata.mines.edu/wwwdata/viirs_products/vbd-pub/v23/global-saa/fnl/VBD_npp_dD_global-saa_noaa_ops_v23.csv
```

对于候选级核查，可先取得带过境时刻和真实覆盖的独立匹配记录，再用同一 200 米口径统计，并保存未知、参考船和明确非船三类计数。AIS 无接收或独立图像无检出都无法确认空海。[相同传感器参考的来源层次](../manual_review_coverage/RESULT_ZH.md)

本次只读取普通开发清单、公开说明页和 HTTP 响应头，没有保存 AIS 原始材料、对象标识、报警点位或逐船轨迹。三个正式确认采集未评分。
