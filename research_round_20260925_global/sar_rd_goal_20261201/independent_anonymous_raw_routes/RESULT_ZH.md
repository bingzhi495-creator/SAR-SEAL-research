# 波罗的海新过境的匿名复数回波准入

2025 年 7 月 24 日波罗的海 Sentinel‑1A 公开样本已实际读到复数回波。选用原始产品 `s1a-iw-raw-s-vv-20250724t045956-20250724t050028-060221-077bcd.zarr` 的第 10 组基线 `echo`。从两个压缩块匿名读取 663,282 字节，在总计 873,949 字节内核实头和科学数据。连续 32 个原生 IW3/VV 脉冲的时段为 05:00:05.013344–05:00:05.031731 UTC。经距离匹配和慢时间 FFT 得到 **32×512 的斜距 × 方位多普勒读数**，频格 52.68179 Hz。直接复数相关与直接离散傅里叶变换的最大相对误差为 9.14×10⁻¹⁶ 和 1.19×10⁻¹⁵。[源数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20250724t045956-20250724t050028-060221-077bcd.zarr) · [匿名数值回执](poland_echo.json)

NASA CMR 的 ASF VV 聚焦突发目录中，同轨及采集标识 `060221/077BCD` 的 `S1_264935_IW3_20250724T050003_VV_F02A-BURST` 起时为 05:00:05.013 UTC，与该实测组首脉冲相差 0.344 毫秒。该聚焦突发属于 `S1A_IW_SLC__1SDV_20250724T045958_20250724T050026_060221_077BCD_F02A`。只核对了目录与到达时钟，尚未生成 RD 地面格或读取聚焦像素。[NASA CMR 定向查询](https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C2709161906-ASF&temporal=2025-07-24T04%3A59%3A50Z%2C2025-07-24T05%3A00%3A36Z&bounding_box=14%2C53%2C22%2C57&page_size=150)

此前几何复核显示，同一母产品与波兰海面名义交集约 **14,378.47 km²**。这一面积包含尚未验证的回波和背景支撑。本次只验证了第 10 组的小窗，未获得实际搜索面积。丹麦官方同日档已核实为一个约 789 MB 的 Deflate 单成员，暂无可直接定位该过境时间的索引。波兰主管部门介绍了 AIS-PL 接收网络，尚无此时段已匿名实读的逐船记录。当前没有合格船舶分母或正式独立评分。[既有面积口径](../independent_public_coastal_pairs/coast_screen.json) · [AIS 档案核查](../dense_harbor_reference_audit/RESULT_ZH.md) · [波兰主管机构的 AIS-PL 系统](https://www.umgdy.gov.pl/bezpieczenstwo-morskie/vts-zatoka-gdanska/systemy-wspomagajace-vts-zatoka-gdanska/)

`python -B check_baltic_echo.py` 复取有限公开范围并重建匿名结果。单次应用层读取上限 1,650,000 字节，未保存实际回波阵列、待评船位或访问凭据。另一轮独立匿名取件的范围、脉冲时间和数值汇总逐项一致。[复读核验](verification.json)

## 双极化与休斯敦替代入口

波罗的海母产品的 NASA CMR 标准标识为 `S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996`，命名的 DV 对应 VV/VH。RFInject 的这份发布条目为 VV。同一采集标识和第 10 组的对应 VH 回波数组元数据请求返回 **404**，未读 VH 回波。现有复算仅覆盖 VV。 [Sentinel‑1 官方产品定义](https://sentiwiki.copernicus.eu/web/s1-products)

休斯敦的 NASA CMR 原始产品 `G3356398816-ASF` 另有明确的官方 S3 键。新核实的 AWS 路径式和全局虚拟主机式请求均返回 **403**，区域虚拟主机式出现 TLS 错误，未读到原始测量。ASF 场景轨道入口另返回 **200**，实读精密轨道文件的 32,768 字节前缀。其有效期为 2025-01-01 22:59:42 至 2025-01-03 00:59:42 UTC，包含同次雷达采集。轨道为后续地面投影提供可匿名复取的配套信息，休斯敦回波本体仍待官方可读副本。 [NASA CMR 原始记录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3356398816-ASF) · [ASF 官方轨道入口](https://s1-orbits.asf.alaska.edu/scene/S1A_IW_SLC__1SDV_20250102T001852_20250102T001919_057258_070B29_E15D) · [匿名访问回执](transport_checks.json)
