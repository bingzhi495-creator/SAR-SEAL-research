# DD75 圣托里尼独立同期船舶记录核查

**八条公开来源线均未提供 2022 年 10 月 25 日 16:15:27–16:15:59 UTC 的独立逐船清单。** Fira 旧港附近的同次 IW1 突发对应更窄的 **16:15:27.650–16:15:30.738 UTC**。核对依据为 ASF 官方足迹及成像时钟。本轮读取的气象记录、港务聚合和光学目录有各自的地理时间范围。 [DD75 母景](https://cmr.earthdata.nasa.gov/search/concepts/G2525061474-ASF.umm_json) · [Fira 突发](https://cmr.earthdata.nasa.gov/search/concepts/G2967381592-ASF.umm_json) · [匿名回执](receipt.json)

| 公开来源 | 实测范围和结论 |
|---|---|
| NOAA ICOADS 逐平台气象档 | 读取 **4,880,870 B**，解析 **178,440** 条当日观测。DD75 精确足迹内有 **3** 条船载报告，过境中点 ±180 秒 **0**，最近 **2,657 秒**。以记录精度半步 ±18 秒解释，零条与母景时段重叠。Fira 精确突发足迹当日 **0** 条。此产品只覆盖参加气象上报的平台。 |
| IMF PortWatch 日表 | 读取该日希腊 **23** 个港口日行，**0** 个港口点进入精确母景。圣托里尼、Paros、Naxos、Mykonos、Syros 均无该日行。Lavrion 日计数为 0，港点在名义足迹外。字段只有港点、日期、船型计数及货量。 |
| 历史公共岸机索引 | 实读 2022 年 AREADNE 目录，确认当地 Heliotopos、Skyline 和 IPCamLive 源。对 Heliotopos 固定图片、Skyline 固定图片及播放器三个精确 URL，10 月 24–26 日 Internet Archive 索引均返回 HTTP 200 和空数组，未取得原拍摄时间或帧。 |
| Sentinel‑2 L2A | 全 DD75 外接框过境近窗 **15:45–16:45 UTC** 返回 0 景。同日全天也为 0。 |
| Landsat Collection 2 L2 | 过境近窗 0 景。同日有 **3** 景与精确足迹相交，最近早约 **7 小时 15 分 45 秒**，未读取其像元。 |
| Piraeus 公开 AIS | 发布元数据确认 **2017-05-09 至 2019-12-26**，覆盖 Piraeus 周边。 |
| AegeaNET 通用档案 | 运营实验室页面公开说明历史档自 **2025 年 1 月**起。此前另行发布的 Syros 2024 样本已核过。 |
| EMODnet 欧洲船流 | 欧盟说明密度产品的逐船 AIS 输入受商业许可。公开密度图的时空聚合无法还原目标秒的完整船舶清单。 |

[NOAA 数据与时间精度](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01687) · [PortWatch 日表](https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Ports_Data/FeatureServer/0) · [2022 年岸机目录](https://areadne.org/2022/webcams.html) · [Earth Search 数据目录](https://earth-search.aws.element84.com/v1/collections) · [Piraeus 逐船 AIS](https://zenodo.org/records/6323416) · [AegeaNET 档案](https://smartmove.aegean.gr/software/) · [EMODnet 许可与范围](https://emodnet.ec.europa.eu/en/frequently-asked-questions-faq)

新增独立曝光船心 **0**，新增有查全范围的可评分水域 **0 km²**。船载报告的零命中、光学目录空项和港口日统计都不能判定同期水域无船。用 `python -B probe.py <普通目录缓存> receipt.json` 可复算，异环境读取 HDF5 可用 `--hdf-python <路径>`。 `python -B verify.py` 可离线检验回执。未保存原始船位、相机图像或雷达波形。 [复算](probe.py) · [核验](verify.py)
