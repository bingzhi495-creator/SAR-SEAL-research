# 10 月 26 日 IW2 独立过境的海面覆盖与参照

2024 年 10 月 26 日 Sentinel‑1A 过境提供了 4 月 3 日之外的丹麦区域公开 Level‑0 回波目录。沿用 11 个 IW2 组的逐组核查，核对原始包头、同轨聚焦目录配对与海域条件。只有第 3 组在丹麦管辖海面有约 **11 km²** 的名义交集。截至已读同日官方 AIS 时间窗，第 3 组该名义海面内有 **0 艘** 满足明确民船类别与前后各 30 秒的条件，其他十组无丹麦名义海面交集。这次未核验 RD 实际可搜索面积或新增合格参照。[聚合回执](receipt.json) · [公开 RAW 目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr)

## 数据与时间

绝对轨道 056269，采集标识 06E3F0，母产品时间为 05:08:38–05:09:10 UTC。匿名读取第 3、6、9、12、15、18、21、24、27、30、33 组的公开逐组首个实测包头及 `echo/zarr.json`。11 组子条带号一致为 11（IW2），极化 VV，阵列均为 1548 × 24,072 的 complex64。分别匹配 ASF 突发编号 045851–045861，公开目录的开始时间和真实首脉冲之差绝对值不超过 **0.934 ms**。第 3 组实际开始于 **05:08:40.326378 UTC**，对应 `S1_045851_IW2_20241026T050839_VV_7531-BURST`。只读目录和包头元数据，波形读取量为 0 B。[第 3 组目录](https://cmr.earthdata.nasa.gov/search/concepts/G3275917284-ASF.html) · [公开波形结构](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr/burst_3/echo)

将每个 ASF 分组多边形与 Marine Regions 丹麦海域和 Natural Earth 海面相交。面积为局部近似，仅用于评估候选接入范围。以包头首脉冲及 PRI 所确定的名义中央脉冲窗为时点，对此前取得且已和官方档案核对的本地日档只读解压。读取到 05:09:45 UTC 之后，覆盖所有组的前后 30 秒。仅在相交海域内统计类别明确的民用 Class A/B 记录。公开结果不含报位、船舶标识、原始波形和空间足迹。[丹麦官方日档](https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-10-26.zip) · [既有档案核验](../denmark_official_october_window/RESULT_ZH.md) · [Marine Regions](https://www.marineregions.org/eez.php) · [Natural Earth 海面](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_10m_ocean.geojson)

## 对已有十月结果的约束

十月同一母采集的公开档在名义母足迹给出 **10 艘** 具备中点前后各 30 秒报位的民船。此前七段实测 **IW3** 范围给出 **14 艘**，母足迹与实测几何为不同口径。此次 IW2 的 0 条参照只适用于丹麦海面交集和明确定义的广播窗口。十月采集已有开发用途。当前未获得可直接用于 4 月规则跨采集复核的十月 IW2 船舶分母，也没有关于全部实船数量或误报率的证据。[十月实测 IW3 与官方 AIS](../denmark_measured_center_ais/RESULT_ZH.md) · [4 月 IW2 固定覆盖规则](../denmark_april_iw2_geometry/RESULT_ZH.md)

`python -B check.py <continuation_public> <普通公开目录缓存> <现有官方 AIS ZIP> <输出 JSON>` 使用公开 CMR/RFInject 包头和既有普通缓存中的 `ocean.json`、`vliz.json`，需 `requests` 和 `shapely`。程序只写汇总。
