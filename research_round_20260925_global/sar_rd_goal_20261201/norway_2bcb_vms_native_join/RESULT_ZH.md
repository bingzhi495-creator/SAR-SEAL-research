# 挪威 2BCB 原生 RD 的独立 VMS 船位

2019 年 6 月 10 日的 Sentinel‑1A 采集 `2BCB` 获得了公开、独立于 AIS 的民用商用渔船实测位置。母景时间前后各扩 180 秒内有 6 个不同船舶呼号的有效船位，最近一条距母时窗 27 秒。LoVe Node 1 所在 VH 第 12 组的对应范围有 1 条实测船位，距约 3 秒的突发曝光窗 131.397475 秒，距 Node 1 约 47.478 公里。该船位也与最新 64 包原生 RD 接收窗 `05:29:11.570686–05:29:11.608055 UTC` 相差约 2 分 11 秒。其空间归属来自该突发的同次聚焦足迹，仍缺船舶至原始 RD 格的精确定位。 [母产品](https://cmr.earthdata.nasa.gov/search/concepts/G1618034231-ASF.umm_json) · [同次 VH 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3053869139-ASF.umm_json) · [既有第 12 组回波实读](../norway_2bcb_love_acoustic_admission/RESULT_ZH.md)

| 名义足迹 | UTC 产品／突发时窗 | 同日实测行／不同船键 | 时窗前后各扩 180 秒的实测行／不同船键 | 精确时窗的实测行 |
|---|---|---:|---:|---:|
| Level‑0 母景 | 05:29:01–05:29:33 | 783／36 | 6／6 | 0 |
| 第 12 组，IW3/VH | 05:29:11.397475–05:29:14.530143 | 46／3 | 1／1 | 0 |

以 NMDC 的 LoVe Node 1 正式站位为中心，5 和 10 公里内在 UTC 当日均无 VMS 位置。20 公里内当日有一艘船，离第 12 组曝光最近的实测位置仍差约 1,271 秒。同一船在曝光前后一小时内都曾在站点 20 公里内留下实测位置。扩展时间窗内离站点最近的公开 VMS 位置约 27.463 公里。球面距离用于这个站点邻域诊断，结果未采用航迹插值。 [NMDC 站点](https://metadata.nmdc.no/metadata-api/landingpage/9ba36b057256fc78a63cabcd59bb0c79) · [匿名回执](receipt.json)

官方年度压缩表实际读取 **44,673,846 B**。内存流处理 3,741,753 行，其中目标 UTC 日期 10,644 行，可验证经纬和 UTC 的去重位置 10,408 行。按船上生成的 UTC 时间筛选位置消息，去重时使用的位置消息编号和船舶呼号均在内存中使用。发布源的 2019 年档通常每小时报告一次，一些船型更密，官方说明沿岸漏传和设备停机会减少覆盖。公开范围主要为 15 米及以上的挪威渔船。精确时窗 0 条仅表示这份公开表的测位结果，水域船舶数量仍未知。 [开放档案与许可](https://www.fiskeridir.no/statistikk-tall-og-analyse/data-og-statistikk-om-yrkesfiske/apne-data-posisjonsrapportering-vms) · [官方字段与采样说明](https://www.fiskeridir.no/statistikk-tall-og-analyse/data-og-statistikk-om-yrkesfiske/apne-data-posisjonsrapportering-vms/dokumentasjon-fiskerisporing)

本次实测可以作为后续配准的独立正候选来源。尚无精确曝光时的同景位置、整区巡查船舶分母、原生 RD 可搜索面积或新的整景分数。`python -B probe.py receipt.json` 可用公开入口复算，依赖 `requests` 和 `shapely`。`python -B verify.py` 离线检验汇总及范围。原始 ZIP 和单船身份、轨迹未保存。 [复算脚本](probe.py) · [离线核验](verify.py)
