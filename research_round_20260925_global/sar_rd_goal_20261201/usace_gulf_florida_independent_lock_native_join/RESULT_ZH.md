# 美国墨西哥湾与佛罗里达船闸的独立同步记录

将 USACE 官方船闸位置与项目中已验证匿名可读的 145 景 Sentinel‑1 IW Level‑0 科学母景逐对比较。USACE 地图服务实际返回 **234 个设施要素**，共核对 **33,930 对**。即使名义雷达足迹外扩 `0.003°`，也没有相交。已有普通 Level‑0 库没有给本条日常船闸观察路径提供交集。 [USACE 公共船闸地理服务](https://services7.arcgis.com/n1YM8pTrFmm7L4hs/ArcGIS/rest/services/Locks/FeatureServer/0) · [普通母景清单复用](../sarfish_holdout_honduras_reference/RESULT_ZH.md)

从公开过闸实录反向寻找秋季采集。在新奥尔良相邻的 Inner Harbor 与 Algiers 两闸，以及 Canaveral 民用航道船闸，取得 **5 个船闸–过境配对，涉及 3 次独立 Sentinel‑1D 采集**。实际过闸起止记录覆盖各母产品及精确闸区突发的完整目录时间。Brazos East Gate 在同等检验下无匹配。 [USACE 原始公共接口及字段](https://ndc.ops.usace.army.mil/ords/lpms/open-api-catalog/json/) · [查询回执](receipt.json)

| Level‑0 | 闸区物理突发 UTC | 同次有实际过闸区间的闸 | 同次 VH |
|---|---|---|---|
| `F160`，2026-11-14 | 00:01:42.063000–00:01:45.152501 | Inner Harbor、Algiers，各 1 条，分别登记 1 艘驳船 | [ASF 目录](https://cmr.earthdata.nasa.gov/search/concepts/G4411412522-ASF.umm_json) |
| `AC35`，2026-11-26 | 00:01:41.732052–00:01:44.821553 | Inner Harbor、Algiers，各 1 条，分别登记 1、2 艘驳船 | [ASF 目录](https://cmr.earthdata.nasa.gov/search/concepts/G4430121865-ASF.umm_json) |
| `D3B4`，2026-11-29 | 23:28:18.903168–23:28:22.000891 | Canaveral，1 条合并的休闲船记录，艘数未知 | [ASF 目录](https://cmr.earthdata.nasa.gov/search/concepts/G4432539993-ASF.umm_json) |

新奥尔良两站各有 7 景科学母产品通过公开站点筛查，四条同期运营记录跨两个日期。Canaveral 和 Brazos 分别有 11 和 15 景科学母产品。四个官方过闸窗口分别实读 655、1,015、434、871 行记录。第三方历史库用同一 USACE 上游扩展时窗，各站分别实读 1,672、3,213、1,407、2,115 行，供历史覆盖审计。一次航行跨相邻设施可能被两份日志记录，各闸表未做跨闸船舶识别。官方时间字段是过闸分钟，未提供瞬时船体坐标、AIS 未播报小艇数量或开放水域的全覆盖。 [第三方同源归档说明](https://lockwait.com/architecture.html) · [匿名聚合](receipt.json)

三份精确 Level‑0 的匿名字节请求均经 ASF 返回 `307 → 302`，后者指向 Earthdata 登录；没有取得科学波形。NOAA 公共年度点档索引实际返回 **181 天**，最晚 **2026-06-30**。请求三个 11 月目标日的精确对象均得到 404，6 月 30 日阳性对照返回 HTTP 206、128 B 并含真实 Zstandard 文件标识。缺日对象只约束本次实际查询的官方分发目录。 [NOAA 年度索引](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/index.html) · [NOAA 对应数据范围](https://www.fisheries.noaa.gov/inport/item/80362)

`python -B probe.py <普通公开产品元数据目录> receipt.json` 重算，滚动获取的报告行数可随日期变化。`python -B verify.py` 离线检查已保存回执。保存范围只含公开源、聚合和校验信息。此次取得的是同期闸区级运营参照，原生 RD 与独立整景评分均未新增。 [再现入口](probe.py) · [验证](verify.py)
