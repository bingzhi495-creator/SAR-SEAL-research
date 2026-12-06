# 希腊渡轮及公共样例目录的同链 IW 准入

本次在 145 个已经核实的公开 RFInject 母采集上，查找无需账号、可验证 UTC 与海面位置的民用独立参考。希腊 R‑BAD 使用发布方固定 DOI 记录，限定每次 ZIP 字节读取 ≤1.1 MB，单 CSV 解码 ≤8 MB。先完整读取 ZIP64 中央目录。对所有涉及的港名，筛选距母景名义足迹 10 km 内的港口。对地理候选的每港选体积最小的进港记录；同时纳入 Astipalea。检查完整 CSV CRC、时间字段、绝对日期及地理字段。港名近似位置及 ZIP 修改时间只用于检索，不作为轨迹和 UTC 真值。

另读取 EOPF 公共浏览器配置指向的集合目录和 GTFS Realtime 归档的发布方完整库存。EOPF 只在有 Sentinel‑1 IW L0 产品集合时继续检查回波。在 GTFS 只纳入名称明确含 ferry、类型为 vehicle_positions 的发布源；时间无交时不下载个别船位。保留资料准入状态及回执，不产生检测、查全、查准或误报评分。未访问冻结资料或账号凭据。

[EOPF 浏览器配置](https://stac.browser.user.eopf.eodc.eu/config.js) · [EOPF 公开集合](https://stac.core.eopf.eodc.eu/collections) · [GTFS 归档](https://gtfsrt.io/) · [R-BAD 发布](https://zenodo.org/records/16936465) · [R-BAD 时间来源说明](https://www.mdpi.com/2079-9292/14/20/4065#sec3dot5) · [公开原生回波](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)
