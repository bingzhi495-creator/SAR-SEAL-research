# 目录设施旁证覆盖部分剩余非船，固定排除也会漏船

强 RD 加早期一日目录的 34 次剩余明确非船里，**14 次位于有实测覆盖的高置信油气设施 50 m 内，2 次在 20 m 内**。还有 3 艘已匹配船也在 50 m 内，全在九月。七月选定的 20 m 排除门到晚日从 **133／165 艘、264 次计费**变为 **131／165 艘、262 次计费**。两次少报都是八月明确非船，两艘损失都是九月的原匹配船。结果比 132 艘门槛少 1 艘，仍留 32 次明确非船、229 次未关联及 1 次重复。正式独立验收未评分。[事前规则](FACILITY_PROTOCOL_ZH.md) · [七月锁](facility_lock.json) · [匿名回放](facility_results.json)

| 强 RD 加原历史目录之后 | 七月船／计费 | 晚日船／计费 | 晚日明确非船 | 晚日未关联 |
| --- | ---: | ---: | ---: | ---: |
| 原混合工作点 | 71／230 | 133／264 | 34 | 229 |
| 油气设施 20 m，七月选中 | 71／229 | 131／262 | 32 | 229 |
| 油气设施 50 m，七月丢船 | 70／229 | 130／247 | 20 | 226 |
| 设施向东移 600 m 后用 50 m | 71／230 | 133／263 | 34 | 228 |

八、九月实测水域内分别有 94 和 92 处符合条件的目录设施。50 m 以内的明确非船分月为 13 和 1。剩余 20 次位于这些设施 50 m 以外，现有核实的 2019 年航海通告及旧复现非船也都与整个剩余队列无交集。50 m 门同时去掉三艘已匹配船，说明需要更细的同次设施和邻船区分。目录基于 Sentinel‑1／2 等影像构建，已知记录时段跨过原采集日两侧至少 90 天，所用在线版本晚于原采集。距离描述邻域，当前物体身份仍以原参考为准。[目录发布者](https://globalfishingwatch.org/platform-update/2024-june-data-download-portal-global-dataset-release-fixed-infrastructure-detections-from-sentinel-1-and-sentinel-2/) · [ArcGIS 实际查询层](https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/Global_Fixed_Offshore_Infrastructure/FeatureServer/0) · [较小独立设施及复现旁证](RESULT_ZH.md)

只在内存中查询 ASF 原产品名义范围与有日期字段的 GFW 设施，一次匿名响应最多 2 MiB。候选中心与设施中心都经过既有普通实测掩膜核查，已发布强 RD 与一日目录工作点逐项重现。运行 `python -B facility.py PROJECT DATA` 可复算。没有落盘位置、标识或回波。[复算入口](facility.py)
