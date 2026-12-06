# ESA 无压缩 Sentinel‑1C／1D 原始数据的 IW 准入

实读 Azcueta 等作者论文表 A1 的完整 XML，共 **65 个** Level‑0 产品，观测日期从 2025 年 4 月 7 日到 2026 年 4 月 13 日。S1C 有 29 件，S1D 有 36 件。工作模式为 **EW 29、S2 10、S4 8、S6 18，IW 为 0**。论文中用来说明近岸船散射的英吉利海峡和孟加拉海岸两个案例也属于条带模式。凭完整源表确认，这版数据不能增加当前 Sentinel‑1 IW 验收的原始母景。 [作者附录 A](https://www.mdpi.com/2072-4292/18/21/3682#app1-remotesensing-18-03682) · [复算回执](receipt.json)

Copernicus 公开说明可匿名读取，明确要求注册账户与有效 S3 凭据。本轮匿名目录请求返回 **403**，原始波形读取 **0 字节**。对 EW 或条带做实测原生检测可作为独立的外部模式研究，当前统计不将它们加入 IW 的船舶或面积分母。运行 `python -B screen.py NEW_RECEIPT_JSON` 可重算模式分布和访问状态。 [官方发布通知](https://dataspace.copernicus.eu/news/2026-11-3-copernicus-sentinel-1-sar-dataset-acquired-without-onboard-fdbaq-compression) · [复算源码](screen.py)
