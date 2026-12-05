# Labrador 2022 同轨船载导航数据与近时固定气象核查

在 145 个公开 RFInject 母产品的快照中筛选北美沿海，BC 检索框没有交集。美国西海岸及邻内陆检索框唯一命中为内陆 Nevada／东加州的 2021 年 1 月 12 日 Sentinel‑1B 轨道 025115。所列 Alaska 西半球、Hawaii、美国东岸、Gulf 和 Puerto Rico／美属维尔京群岛的检索框没有命中。Atlantic Canada 有两景，其中 2025 年 3 月 Labrador 已另行核查。本轮使用 144 条 NASA CMR 面足迹和一个 CDSE 面足迹，与 ESA 存储桶 145 个目录按平台、采集时段、轨道和数据批次逐项匹配。矩形边界及产品清单见回执，范围只限这一公开合集。ONC 确有 BC 海岸雷达和水下相机观测，API 按其说明需要账号令牌，本轮依据母景地理失配关闭该配对。 [ESA 存储桶](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [ONC 海岸雷达](https://www.oceannetworks.ca/data/data-dashboards/real-time-surface-currents-data/) · [ONC API 使用说明](https://github.com/OceanNetworksCanada/api-python-client)

## Labrador 2022 年 9 月 12 日

Sentinel‑1A 轨道 044970、产品 1360 的 CMR 科学产品 G2449179392-ASF 给出 10:13:17–10:13:49 UTC。G2449184352-ASF 是同一产品的元数据条目。ESA Φ-lab 的对应 HV 第 0 个突发数组元数据可匿名读取，声明 1409 × 23802 个 complex64 样本，回执保留 JSON 的字节数和哈希。 [NASA 科学产品](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2449179392-ASF) · [NASA 元数据条目](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2449184352-ASF) · [ESA HV 目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-hv-20220912t101317-20220912t101349-044970-055f55.zarr)

- **船载定位实测。** 加拿大科研船独立导航档按 UTC 和三列取数，匿名返回 27,654 字节。母景首尾各扩 5 分钟共 633 个连续秒级位置，严格采集段有 33 个。两个时窗内均有 0 个位置落入官方产品面。严格采集段最近约 141.02 km，扩展窗最近约 139.36 km，距离按母景中心纬度的局部平面近似。这个结果排除了该船充当本景配对正例。定位来源为科研航次配备的船载导航仪器，档案说明涵盖 POS‑MV 和 C‑Nav DGNSS。 [Amundsen Science 导航数据说明](https://erddap.amundsenscience.com/erddap/info/amundsen12447/index.html) · [导航档 DOI](https://doi.org/10.5884/12447)
- **近时固定气象。** SmartAtlantic / Queen’s University 的 Rigolet 及 North West River 站位于母景内。最近的 North West River 观测在 10:16:00 UTC，距母景采集末尾 **131 秒**，记录风速约 0.89 m/s、气温 13.3 °C。Rigolet 最近观测在 09:52 UTC，距起点 21 分 17 秒，记录 3.25 m/s 和 7.1 °C。Black Tickle 有同日读数，站点在母景外。站点记录可用于核查局地环境背景，无法判定船舶出现、水域全覆盖或漏检。 [Queen’s University 站点网络](https://www.labradorgeolab.ca/weather) · [North West River 档案](https://www.smartatlantic.ca/erddap/tabledap/sma_negl_north_west_river_nlqu0007.html) · [Rigolet 档案](https://www.smartatlantic.ca/erddap/tabledap/sma_negl_rigolet_nlqu0002.html)
- **水位实测。** 加拿大水文局水位 API 的 Rigolet 01280 和 Jordans Point 01267 在前后各一小时内各返回 0 条官方观测水位。此次归档查询不产生水位真值。 [CHS 数据系列说明](https://www.tides.gc.ca/en/web-services-offered-canadian-hydrographic-service)

本轮将独立导航档的单船排除和固定气象背景登记为母景范围证据。新准入船舶真值点为 0，RD 检测与工程评分继续待验证。复核脚本只需现有普通公开母产品目录缓存及匿名档案；回执保留逐请求响应字节数、哈希和聚合统计。发布文件不含源轨迹、逐船位置或影像。
