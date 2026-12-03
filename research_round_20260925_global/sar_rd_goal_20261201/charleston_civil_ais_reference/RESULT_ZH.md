# Charleston 公开 AIS 参考生成

实际读取的 Charleston 下午场景有 **4 艘不同民船可用于低速船位复验**。其中 1 艘在采集中心前后 30 秒内直接报位，报告航速低于 1 kn。另 3 艘可由两侧各 120 秒内报位插值，端点精确船型代码一致，AIS 报告航速与插值弦速通过一致性检查，弦速均低于 1 kn。实际发射区间内直接报位和两侧各 60 秒内插值均为 0。单次执行读取 1,598,391 B，包含 7 次公开范围读请求。[匿名聚合回执](reference_receipt.json)

参考海域固定为 Charleston 2024-09-06 下午同次 CPHD 与 GEC 的足迹交集，共 42.619464 km²。实际发射时段 14:25:01.110229459–14:25:19.074133525 UTC，使用中央 PVP 的对齐时间 14:25:10.092262428 UTC 作为参考中心。读取发布方两份 STAC 并核对采集身份、交集面积。AIS 端通过匿名 HTTP206 只读年档中的 9 月 6 日 Parquet 成员，校验成员 CRC、记录数与 NOAA 来源日。[Capella 数据条目](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2024/capella-open-data-2024-09/capella-open-data-2024-09-06/CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519/CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519.json) · [时钟核验回执](../capella_civil_ais_intake/native_clock.json) · [AIS 发布档](https://zenodo.org/records/22169952)

每艘船在直接报位时段内选最近中心的一条。±30 秒直接报位沿用同一规则，等距时选择较早报告。±60 和 ±120 秒插值分别要求同一船在中心两侧均有窗内报位，并从紧邻的两条报告计算 WGS84 测地线上的中央时刻位置。只使用货船或油轮的一致大类，排除同时刻位置冲突及超过 50 kn 的插值弦速。分别记录精确船型代码一致性、可同时比较的两端 AIS 对地航速及插值弦速。两者偏差不超过 3 kn 或端点平均报告航速的 50%（取较大者）计为方向无关的航速一致。弦速和两端 SOG 均至少 1 kn 时单独列为运动支持。SOG 缺测保持未知。[AIS 报文定义与 SOG](https://navcen.uscg.gov/ais-class-a-reports) · [复现代码](ais_reference.py)

调用 `load_reference()` 返回四组仅在内存中存在的参考点，以及无船舶身份和精确船位的聚合字典。不同窗口的匿名编号可在单次调用中去重。直接报位和插值均有船位时间偏差与轨迹形状的不确定性，现有档案只覆盖被保留的货船和油轮报位。这个检查提供有限范围的阳性参考，整景召回与误警仍缺独立分母。程序以脚本运行时只输出聚合字典。
