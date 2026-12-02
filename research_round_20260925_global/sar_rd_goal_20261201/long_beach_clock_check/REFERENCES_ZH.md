# 独立参考与时间配准的证据边界

长滩 2025 年 1 月 28 日的逐船参考使用 NOAA 的独立历史 AIS。公开点档约一分钟抽稀，本次重复的两个货船时间都按整秒记录。它们可用于选择短窗并固定匹配，不能给出船端 GPS 和回波之间的毫秒级时钟误差，也不能覆盖未广播、未接收到或错报类别的实体。[NOAA AIS 数据说明](https://www.fisheries.noaa.gov/inport/item/77594) · [筛选子档及来源](https://zenodo.org/records/22169952)

以当前产品的目录足迹和 UTC 日期查询 Earth Search Sentinel‑2 L2A、Sentinel‑1 GRD、Landsat 及 ASF Sentinel‑1 GRD，未核到在这一图幅和同日的另一公开图。NOAA 发布的高分辨率长滩正射图来自 2 月 1 日，晚四天，可核水岸和永久设施。长滩引航机构网页能列公开近期靠离泊及作业时间，但没有查到 1 月 28 日历史明细供同次复验。同次 GEC 则与 CPHD 同源，其报警是同采集对照。此轮没有独立的全体船舶图像真值。[Earth Search STAC](https://earth-search.aws.element84.com/v1/) · [ASF 搜索](https://search.asf.alaska.edu/) · [NOAA 航空正射资料](https://www.fisheries.noaa.gov/inport/item/75459) · [引航公开日表](https://dl.jacobsenpilot.com/dailydispatch/dailyloglist.aspx)

引入 AIS 时间估计以关联 SAR 船舶已有港口研究，仁川和东京的先例从 AIS 外推目标位置并结合距离等信息。Solent 研究比较了位置外推、方位位移和一对一关联。这次在公开 CPHD 上改变被实际读取的 64 个脉冲，同时保留同次聚焦图和反频对照，检验在已知报位完整的极小子集上，信号对应条件如何影响已封存报警。先前萨凡纳的同类窗口实验已经遇到错频报警比真 RD 离参照更近的个案。[港口 SAR 与 AIS 先例](https://doi.org/10.1017/S0373463311000749) · [Solent 研究](https://doi.org/10.3390/rs13010104) · [本项目萨凡纳时钟对照](../savannah_time_alignment/RESULT_ZH.md)
