# 长滩固定 RD 报警与历史海图的独立匹配

**固定 z≥4 的 3 条真实 RD 报警，在 200 m 内没有匹配到本次核实的历史固定设施。报警身份仍为 3 条未决。** 本轮从公开 X 波段 CPHD 重读 1,048,576 B，复现原 64 脉冲窗口与匿名候选和掩膜哈希，实际共同支持为 **11.446088 km²、19,881 格**。孔径实测时间为 2025-02-02 17:10:12.217372051–17:10:12.226404856 UTC，长滩当地星期日约 09:10。原 NOAA AIS 的各有效组在该工作点均无关联。 [历史工作点](../long_beach_feb02_static_rd_blind_replay/RESULT_ZH.md) · [数据和方法记录](PROTOCOL_ZH.md) · [本轮运行收据](receipt.json)

以相邻两年份 USCG 固定民用设施位置和描述一致、且 NOAA ENC 确认来源日期不迟于观测日为条件，在实测海域找到 2 项，扩至原产品名义场景共 3 项。下表为 15、24、50、120、200 m 每个阈值的一对一匹配，加入第 3 个边界设施后结果相同。按东、西、北、南将报警平移 120 m 的图幅内敏感性也是零匹配。表中平移后的分母随方向变化，零分母不提供排除证据。 [2024 USCG Light List](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V6_2024.pdf) · [2025 USCG Light List](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V6_2025.pdf) · [NOAA 港湾 ENC 服务](https://gis.charttools.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer)

| 工作点保持 z≥4 | 原报警数 | 每个阈值匹配数 | 东、西、北、南平移后有效报警数 |
| --- | ---: | ---: | --- |
| 真实 RD | 3 | 0 | 3、0、0、1 |
| 多普勒反号 | 2 | 0 | 1、1、0、1 |
| 错移 16 格 | 1 | 0 | 1、1、0、0 |

同次公开 Umbra 聚焦影像实际读取 256 KiB GeoTIFF 头与 **31** 个压缩块（**4,850,789 B**）。3／2／1 条报警的 20 m 峰值邻域和 40–70 m 比较环全部有像素。局部峰值／背景环中位数的显示 DN 比值，真实组 **62–255**、反号组 **226–255**、错频组 **76**。三组都可落在同次图像亮响应附近，故这种局部图像响应未显示真实频率特异性。比值使用 8 位显示 DN，受拉伸和饱和影响。同次雷达产品共享观测来源，不能承担独立的船舶归因。 [同次公开 GEC](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/2619f454-5271-4a4a-ad15-a79d301e88f4/2025-02-02-17-10-12_UMBRA-05/2025-02-02-17-10-12_UMBRA-05_GEC.tif)

这排除了所查的 2 项已登记固定设施的近邻解释，也检查了名义图幅的第 3 项。海图类别和几何覆盖有明确边界，AIS 亦可能漏报。仅在这 3 条已观测报警上，当前确认非船数下界为 **0**，把未知全部按非船考虑算术上界为 **3**，对应这次实测范围内 **0–262.10 条/1,000 km²** 的归因辨识区间。该区间没有统计置信度，无法验收跨场景预算。新增可用于正式评分的独立船位和评分面积均为 0。

核查了港务局年度集装箱交通报告。官方说明仅工作日公布快报，2 月观测时点为星期日。年度表的搜索索引有 8 月 15 日港口汇总的正对照，但直接读取在两个官方主机上返回 502／503。本轮未获 2 月报表的直接内容。年度汇总按日列示洛杉矶港集装箱船活动，无法定位长滩视域内指定时刻的民船。Marine Exchange 的可定位历史记录由订阅账户提供，本轮没有调用。 [洛杉矶港官方说明](https://portoflosangeles.org/business/operations) · [2025 年度汇总](https://kentico.portoflosangeles.org/getmedia/3c02dc3f-01d1-4944-8d4d-40aaedf973a5/Port-of-Los-Angeles-Container-Vessel-Activity-Summary-2025#page=6) · [Marine Exchange 服务范围](https://mxsocal.org/mx-reporting/)

保留运行源及匿名收据，未写入原始回波、像素、设施位置、候选位置或船位。使用既有公开关键文件和包含 `pyproj`、`pyshp` 的项目依赖路径，执行 `python -B study.py`。本轮未进行训练或正式验收。
