# 澳大利亚 AMSA 逐船记录与 Port Phillip 同期 IW Level‑0 准入核查

2025 年 10 月，名义足迹覆盖 Port Phillip 查询锚点的 3 个 Sentinel‑1A IW Level‑0 母景中，有 1 景在名义过境期间记录到民船 AIS 报位。三个母景均未从测试入口取得匿名原始回波。当前新增可评分原生 RD 场景为 **0**，可评分水域为 **0 km²**。

## AIS 数据与时间分辨率

从 AMSA 公开 AIS 出发，以发布者标明的完整 UTC 月份和 Melbourne Port Phillip 单一锚点反查雷达目录。AODN 月 Parquet 对象元数据有 1,848,677 行，`craftID` 为匿名船舶键，`eventDate` 为 UTC 时间，存在原始点经纬度字段。脚本只实读两行组的匿名船舶键、UTC 秒时戳、H3 网格和类型。11 次 HTTP 206 读取共 10,426,226 字节，低于 11 MiB 上限。该档案维持逐船报位，H3 用于索引。数据来自澳大利亚海事安全局和澳大利亚综合海洋观测系统 IMOS，IMOS 由 NCRIS 支持，目录列示 CC BY‑NC 4.0。[AODN 数据说明与许可](https://researchdata.edu.au/australian-search-rescue-59-imos/4014869) · [IMOS 发布说明](https://imos.org.au/news/mapping-vessel-traffic-across-australias-oceans) · [AMSA 月档](https://www.operations.amsa.gov.au/spatial/DataServices/DigitalData)

将客船、货船、油轮、帆船、游艇、渔船和拖船对应的明确类型前缀纳入后，共 1,473,761 条，涉及 10,184 个匿名船舶键。所有保留时戳都落在 UTC 整秒。1,463,577 个同船相邻报位间隔的最短值为 **3,600 秒**，中位值为 **3,897 秒**，低于一小时的间隔为零。实测结果与 AMSA 历史文档列出的一小时抽稀一致。较密的 Bass Strait 子区域产品另刊，本次未测试该子产品。[AMSA 历史处理说明](https://www.operations.amsa.gov.au/spatial/File/DownloadFile?attachmentId=644&fileName=cts_monthly_dataset_03_2014_meta.pdf&tempId=116ae994-5265-44c3-a19d-4932f95b9200#page=3) · [AMSA 子区域档](https://www.operations.amsa.gov.au/spatial/DataServices/DigitalData)

## 逐景时间和空间重叠

以下统计只计 H3 四级网格边界整体被名义目录幅宽覆盖的记录。Port Phillip 锚点只用于选母景，统计范围为这些母景的名义幅宽内完整 H3 网格，包含港湾以外水域。单个方位 burst 的水域支持和具体采样时钟尚未查证。最大时间窗 ±900 秒的总宽只有 1,800 秒，小于最短同船间隔 3,600 秒，因此三个母景均无法在该窗内取得同船过境前后双侧观测。各时间窗中报位数与涉及的船舶键数相同。

| 母景 UTC 日期及尾码 | 母景中点附近 ±60 秒 | ±120 秒 | ±300 秒 | ±900 秒 | 母景名义采集区间内 | 离母景中点最近 |
|---|---:|---:|---:|---:|---:|---:|
| 2025-10-03 · 610A | 0 | 2 | 6 | 20 | 0 | 73.704 秒 |
| 2025-10-15 · C57E | 2 | 2 | 6 | 19 | 0 | 28.687 秒 |
| 2025-10-27 · 5A44 | 2 | 4 | 9 | 22 | 1 | 9.397 秒 |

## 匿名原始回波读取

- 欧洲 CDSE 和 NASA ASF CMR 对三景分别给出可查询的精确 Level‑0 元数据。CDSE 的三个 4 KiB 请求均返回 HTTP 401。ASF 对三个官方档案链接均返回 HTTP 307，随后返回 HTTP 302 至 Earthdata 登录。两条路径均得到 0 字节原始回波。[CDSE Sentinel‑1 访问说明](https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html) · [NASA ASF RAW 数据目录](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html)
- 澳大拉西亚区域目录对三个精确产品前缀均返回零结果，通用 `S1A_IW_RAW` 前缀也返回零结果，`S1A_IW_GRD` 阳性对照返回一条。该区域门户说明产品下载需注册。[Copernicus Australasia 数据访问](https://copernicus.gov.au/data-access)

5A44 可作为日后检查局部正样本的候选，条件是取得该母景原始回波并确认所在位置的 burst 采集时间和有效支撑。AIS 覆盖局限于该档案可收到、发布并被分到所选类型的信号，且抽稀严格。三景皆缺整景独立船表，难以核算漏检、面积误报率或无报位船。

## 复算

安装 `requests`、`numpy`、`pyarrow`、`h3`、`shapely` 后运行 `python probe.py --output receipt.json`。收据仅存公开产品信息、列读取预算和聚合结果。
