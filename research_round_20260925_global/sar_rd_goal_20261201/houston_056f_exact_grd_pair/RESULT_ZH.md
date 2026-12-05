# 休斯敦 056F 原始回波与同次 785E 聚焦图的配对准入

**2025 年 1 月 2 日的休斯敦 Sentinel‑1A IW 是已有公开资料中优先推进的整景候选。** 本轮实际读取公开 AWS 聚焦图清单，明确其中引用的原始产品就是 056F。Copernicus 匿名目录同时给出两极化原始测量、包索引和注记的逐文件长度。旧 NOAA 当日档前缀在同次目录内给出民船报位。现阶段具备直接复核的配对入口，实际回波交付和可评分海面仍待确认。 [匿名回执](receipt.json) · [既有 AIS 实读](../houston_public_reference/RESULT_ZH.md)

## 同次数据和访问状态

| 对象 | 本轮核查 |
| --- | --- |
| RAW 056F | `S1A_IW_RAW__0SDV_20250102T001849_20250102T001922_057258_070B29_056F.SAFE`。CDSE 目录及节点 HTTP 200，产品标记在线，目录时段为 00:18:49.762779–00:19:22.162346 UTC。旧 ASF 与 CDSE 匿名产品交付均为 401。本轮实读回波为零。 |
| GRD 785E | 同次 VV/VH 成像时段为 00:18:53.460600–00:19:18.459274 UTC。AWS `manifest.safe` 实读 24,539 字节，内含唯一原始产品名 056F。VV 云优化图的 HEAD 为 HTTP 200、667,868,491 字节。本轮实读聚焦像素为零。 |
| SLC E15D | 同轨同采集已有官方目录。Houston 粗筛查中 ASF 同数据采集号返回 28 条聚焦突发记录，IW1 为 16、IW2 为 12，含两种极化与相邻 SLC 切片。E15D 的 IW2/VV 示例目录时段为 00:18:54.618002–00:18:57.707503 UTC。具体脉冲和地面照射依然需要实测。 |
| NOAA AIS | 本轮只复核日对象 HEAD 为 HTTP 200。上次实读 4 MiB 压缩前缀，得到 148,687 条全国完整报位。固定粗筛与两目录足迹交集内，RAW 和 SLC 窗口分别有 100 和 85 艘民船直接报位。按 RAW 中点两侧各放宽 30、60、120 秒，双侧均有报位的船数分别为 0、152、275。NOAA 发布说明为约一分钟抽样。 |

[CDSE 原始目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(9f8e6030-2ccd-4354-a634-29890faf92c9)) · [AWS 聚焦清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/1/2/IW/DV/S1A_IW_GRDH_1SDV_20250102T001853_20250102T001918_057258_070B29_785E/manifest.safe) · [聚焦图入口](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20250102T001853_20250102T001918_057258_070B29) · [ASF 突发样例](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3356648178-ASF) · [NOAA 次年发布说明](https://www.fisheries.noaa.gov/inport/item/77594)

## 最小实测步骤

1. 经官方账户获取普通数据副本。第一步只需 `manifest.safe` 17,433 字节及 VV 的 `-index.dat` 1,944 字节、`-annot.dat` 1,354,574 字节，合计 **1,373,951 字节**。双极化这三类组件共 **2,730,469 字节**。VV 和 VH 的测量对象分别为 818,804,500 和 804,564,232 字节。按文件规格从公布长度推得每极化 54 个索引记录和 52,099 个注记记录。实际字节偏移、采样时间、子波束及缺包状态须由组件内容核对。官方 S3 访问须在已注册账户内授权，支持按单对象取件。 [官方 S3 入口](https://documentation.dataspace.copernicus.eu/APIs/S3.html) · [ESA Level‑0 规格](https://sentiwiki.copernicus.eu/__attachments/1673968/S1PD.SP.00110.ATSR%20-%20Sentinel-1%20Level-0%20Product%20Format%20Specifications%202023%20-%203.1.pdf#page=79)
2. 以公开聚焦图的固定地物和官方轨道检查几何，沿包索引挑定少量代表性 IW1、IW2 原生时段，按已固定的波束、完整窗和有效水面规则确认可搜范围。先核对单极化地面投影，再按实际任务增读 VH。当前面积保持未评分。 [ASF 聚焦突发定义](https://asf.alaska.edu/datasets/daac/sentinel-1-bursts/) · [先前实读轨道和原始点位接入](../independent_anonymous_raw_routes/RESULT_ZH.md)
3. 在候选和阈值冻结后计分。按每个真实突发重建独立 AIS 时间参照，保留不同时间口径各自的结果。同次聚焦图由独立阅图者覆盖预定评价水域补查未广播船，并复核每条未匹配报警。以完整有效海面为面积分母，采用预登记的一对一匹配和查准率、召回率及面积额外报警指标。对超出判读范围的船与报警保留未决状态。参照不足或面积不足时只交付局部配准、可见性和同期参考计数。 [工程验收口径](../ENGINEERING_READINESS_20261203_ZH.md)

本轮保存所列公开产品标识和匿名计数。未保存逐船位置、波形、聚焦像元或凭据。原有三个正式确认航过保持未评分。
