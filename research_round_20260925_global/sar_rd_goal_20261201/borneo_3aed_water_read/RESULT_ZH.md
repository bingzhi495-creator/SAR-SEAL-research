# Borneo 3AED 近岸海域实测 Level‑0 到原生 RD

这次从公开 Sentinel‑1A Level‑0 产品实际读取荷载，验证了一个由海域几何预先选定的斜距 × 方位多普勒窗口。结果覆盖 **64 个连续脉冲 × 10,186 个斜距单元**。所读窗口覆盖约 **796.94 km²** 的名义海面距离几何，其中 40 个海面网格中心的轨道投影零多普勒时刻落在所读脉冲内。两项统计对应不同筛选条件。整体证据仍限于局部窗口和距离几何，可用于实际波形复核和后续匹配窗口规划。

| 项目 | 实测或计算结果 |
|---|---|
| Level‑0 | Sentinel‑1A 轨道 055200，数据获取 06BA72，产品 3AED，RFInject group 28，IW2 VH |
| 同次目录配对 | ASF SLC `S1_005342_IW2_20240813T220622_VH_A15F-BURST`，`G3196269247-ASF` |
| 64 个实读脉冲 | 2024-08-13 22:06:23.684700–22:06:23.728096 UTC，最大片内时钟残差 8.36 µs |
| 地理距离筛选 | 0.005° 完整海面网格，距海岸及名义外框至少约 0.003°，增加 402 m 网格角点界和 1,000 m 未校准距离余量 |
| 海面几何 | 5,744 个预选完整海面网格，2,583 个的全脉冲距离窗口和发射脉冲长度均落入所读范围 |
| 公开波形源读取 | 首个慢时间块中的 9 个完整距离分块的 Zstandard 压缩对象，原始对象传输 1,944,807 B，完成运行的全部应用响应体 3,077,864 B |
| 原生 RD | 64 × 10,186，斜距采样间距约 2.746 m，多普勒频率间距约 22.682 Hz，651,904 个有限非零单元 |
| 计算交叉核验 | 直接匹配滤波相对差 1.81e−16，直接 DFT 9.03e−17，窗后 Parseval 相对差 2.22e−16 |
| 独立相对方 | 官方航海通告去重后的 5 处固定设施都位于同次 SLC 名义外框和粗海面掩膜内。5 处中 0 处具有此次波形窗的完整距离支持，0 处同时满足距离与所读脉冲零多普勒时段。未对设施取信号或打分。 |

首先以 POEORB 的实读地固坐标和速度对逐脉冲时刻插值，验证 88 个完整轨道状态的连续 10 s 节拍。对名义 SLC 外框和公开 Natural Earth 海面掩膜内的完整网格，计算逐脉冲斜距上下界，同时预留完整的 3,385 点发射线性调频匹配卷积范围。距离窗只根据水域几何、公开的存储布局和时钟选出。方案以精确脉冲时段内的投影零多普勒海面网格中心数优先，然后以近零多普勒网格数、距离支持海面网格数及字节成本打破平局。设施通告在完成此选窗并通过 RD 核验后才读取。

距离起点采用分组中的 rank、PRI 及 SWST，未作仪器延迟或天线校准。地面假设高程为零。海面面积为对应经纬网格的纬度修正近似和，仍缺正式方位方向天线照射、增益和完整检测搜索掩膜。固定航海设施由官方历史通告提供候选坐标，采集时设施状态与回波可见性未经验证，与活动船舶独立标签属于不同证据。此次输出不含模型指标，可评分的有效搜索面积仍待核验。

复现使用 `python -B probe.py --ocean /path/to/ne_10m_ocean.geojson`，依赖 NumPy、SciPy、Shapely 2、Requests、Zstandard 和 pypdf。直接复用已有公共海面文件；所用自然地球文件与官方仓库 Git blob `7f5c93c471dc99e34976ed760593f8e91c330226` 一致，文件 SHA-256 和各响应摘要在收据中。原始波形及通告的设施坐标只在内存用于此次核验，保留物包括源代码、聚合审计结果和白名单。

- 公共原始波形由 ESA Φ-lab 的 RFInject 通道提供，目录配对来自 NASA CMR/ASF。[RFInject 官方项目数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [精确 ASF SLC 条目](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3196269247-ASF)
- Sentinel‑1A 精密轨道来自开放 POEORB 产品，SAR 时序定义可参照官方 Level‑1 处理说明。[实读 POEORB](https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20240902T070630_V20240812T225942_20240814T005942.EOF) · [官方时序与成像处理说明](https://sentiwiki.copernicus.eu/web/s1-processing)
- 海面几何使用 Natural Earth 1:10m Ocean，固定设施使用马来西亚国家水文中心 170/2015 航海通告。[Natural Earth 官方固定提交](https://github.com/nvkelso/natural-earth-vector/blob/ca96624a56bd078437bca8184e78163e5039ad19/geojson/ne_10m_ocean.geojson) · [国家水文中心公开航海通告](https://hydro.gov.my/index.php/list-of-jd-download?catid=218&id=84&m=0&task=download.send)
