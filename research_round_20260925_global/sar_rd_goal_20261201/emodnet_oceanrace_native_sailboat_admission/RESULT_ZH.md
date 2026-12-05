# EMODnet Ocean Race 船载记录与公开原生 Sentinel‑1 的时空筛选

通过 EMODnet Physics 直接读取《The Ocean Race》随船科学档案，逐点比较 145 个已核实的 RFInject 原始母景。**7 景**与帆船记录同一 UTC 日，其中 **1 景**与 3 条报位的公布时钟重合，所有同期报位都在对应母景足迹之外。本轮新增实测船位和独立可评分水域均为 **0**。[EMODnet Physics 官方档案](https://erddap.emodnet-physics.eu/erddap/info/OCEANRACE/index.html) · [赛事科学项目](https://www.theoceanrace.com/en/racing-for-the-ocean/science) · [公开原始雷达数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## 实际取得的民用船载观测

匿名读取发布方完整的 FB 船载行，仅请求 UTC、经纬、平台类型、时钟质控和内存去重所需匿名键。响应 522,156 B，包含来自 **5 个参赛帆船平台**的 **7,357 条**有效去重记录，时钟质控均为 1。船载记录涵盖 2023 年 2 月 9 日 10:00 至 6 月 29 日 16:00 UTC 的 **105 个日期**。实际输出都在整点，同平台不同报位之间的最短和中位间隔均为 **3,600 秒**。目录整体时间范围延长到 2025 年 6 月 20 日；该日实际返回的唯一记录类型为漂流浮标，已排除。EMODnet 目录把此源标注为 Creative Commons Attribution Share‑Alike。只保存匿名计数和来源指纹。[字段与许可](https://erddap.emodnet-physics.eu/erddap/info/OCEANRACE/index.html) · [联合国海洋观测系统对船载观测的说明](https://goosocean.org/news/sport-and-science-how-the-ocean-race-helps-advance-ocean-and-climate-knowledge/)

## 同时刻母景与补充边界

3 条整点报位均为 2023 年 5 月 2 日 01:00 UTC，位于 CBB8 的标称时间区间 00:59:55–01:00:28 UTC。与 CMR 名义多边形边界的球面距离经加密边界近似为 **9,123–17,259 km**。该景可匿名读取确切 VH 数组说明，声明为 1,353 × 24,168 复数阵列。本次仅查验数组说明。其余同日母景最近的船载报告距雷达采集窗 **731–6,175 秒**，逐日也无足迹内报告。对跨整点的时间重合按实际发布时标计算，未在小时级位置之间填补轨迹。[CBB8 公开 VH 数组](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20230502t005955-20230502t010028-048348-05d091.zarr) · [NASA 原始目录接口](https://cmr.earthdata.nasa.gov/search/site/docs/search/api.html)

历史 2017–18 年赛段的官方 EMODnet 观测结束于 2018 年 6 月 24 日，早于当前 RFInject 母景快照最早时间。2025 欧洲赛段按组织方 8 月 10 日至 9 月 21 日的公开赛期有 6 个原始母景落在时段内。以 −15° 至 22°E、33° 至 58°N 对公布路线做保守区域筛选，6 景均与此区域不相交。此项筛查使用公开赛程和区域，不使用该期实际航迹。项目中的原始观测水域和工程检测分母仍待与同一采集时段的外部观测配对。参赛艇的船载数据覆盖有限的已知平台，无法确认其它船只在场与否。[历史 EMODnet 档](https://erddap.emodnet-physics.eu/erddap/info/Volvo_OceanRace_17_18/index.html) · [2025 官方航线](https://www.theoceanrace.com/en/news/14905_The-Ocean-Race-Europe-will-showcase-an-innovative-new-race-tracker-developed-with-PredictWind) · [2025 赛事起止日期](https://www.theoceanrace.com/en/news/14806_The-Ocean-Race-Europe-to-make-historic-stop-in-Nice-France)

同目录脚本接收既有普通 CMR 与 CDSE 目录缓存。逐航迹位置及平台键仅在内存使用。与雷达出图或人工逐目标标注有关的指标此次未计算。

