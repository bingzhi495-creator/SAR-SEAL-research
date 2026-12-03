# Barcelona 已核验同次 Level‑0 和密集民船参照

独立候选为 Barcelona 商港上空的 Sentinel‑1A 2024-12-31 采集。首选 IW1 VV 子孔径（`S1_234953_IW1_20241231T060149_VV_0F40-BURST`）在 ASF 所列 06:01:50–06:01:53 UTC 内，有 7 艘已辨明民用类别的船直接报位。按同次 RAW 与该子孔径目录足迹交集裁剪，较紧参照并集去重得到 41 艘，其中 3 艘有至少 1 节的运动证据。该港区样本通过本轮至少 3 艘较紧参照的普通研究准入。原始数据从匿名端实读和实际 RD 可搜水域仍待验证。 [ASF Sentinel‑1 Burst 目录说明](https://asf.alaska.edu/datasets/daac/sentinel-1-bursts/) · [加泰罗尼亚理工大学 AIS 存档](https://doi.org/10.34810/DATA2026)

## 足迹与时间

| 同次 IW1 VV 目录 UTC | 民船孔径内直接报位 | 民船 ±30 秒最近报位 | 民船双侧各 ≤60 秒插值 | 民船较紧并集 | 有运动证据 | 船类未知较紧并集 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 06:01:47–06:01:50 | 2 | 20 | 6 | 20 | 0 | 1 |
| 06:01:50–06:01:53 | 7 | 41 | 20 | 41 | 3 | 2 |

民船并集按船舶去重，三种参考组和相邻子孔径存在潜在重叠，表中不相加。首选子孔径的 38 艘其它较紧参照未建立运动证据，包含低速和速度证据不足两种可能。船类未知组独立保留，首选子孔径其中 1 艘在目录时间窗内直接报位。两子孔径在预设外海框内的计数均为零。首选子孔径与 RAW 的几何交集在港区框内为 198.551 km²，在外海框内为 78.883 km²。面积采用 UTM 31N 的目录多边形计算，包含港区框内陆地，只作目录覆盖说明。 [ASF 目录检索接口](https://api.daac.asf.alaska.edu/services/search/param) · [Natural Earth 陆地矢量](https://www.naturalearthdata.com/downloads/50m-physical-vectors/50m-land/)

`...057232_070A23_7391` RAW 与 `...057232_070A23_0F40` SLC 的绝对轨道及采集号一致。双极化目录项按同一 Burst 去重，只留 VV。完整 RAW 目录时段为 06:01:34–06:02:06 UTC。表中直接报位按 ASF 秒级目录子孔径时间统计，AIS 使用岸站接收时间。船位不对应已经核实的脉冲级对齐。 [Copernicus 数据目录](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [AIS 字段和时钟说明](https://dataverse.csuc.cat/api/access/datafile/557419)

## AIS 证据与读取范围

公开 UPC ZIP 请求 `111627286–114946681` 的七个 206 区间共 3,319,396 压缩字节，校验 CRC32 `f7e7c9d8` 后得到 325,163 条完整日发布记录。第一遍只按动态报位自身的船类字段筛选，会漏掉船类留空的动态消息。修定后在同一日档内，把 5、19、24 型且包含有效类别的静态消息与定位消息关联，保留类别一致的记录，另行汇总未知类。动态时标携带 UTC 偏移，按欧洲马德里冬季时间对齐，12 月 31 日本地 07:01:50 为 06:01:50 UTC。两次完整读取均在内存中完成，原始 AIS、逐船身份和船位未留存。保守累计 AIS 区间字节上界 12,496,243，低于本轮 12 MiB 限额。 [UPC 日成员所在档案](https://dataverse.csuc.cat/api/access/datafile/224710)

ASF 匿名 HEAD 返回 403，另一条匿名范围请求返回 307 并指向 ASF Sentinel‑1 数据主机，该主机连接超时。雷达影像和回波正文读取量为零。目录参照只用于配对准入，整景漏检和海域误警仍待按实际 RD 水域计分。 [ASF RAW 对象入口](https://datapool.asf.alaska.edu/RAW/SA/S1A_IW_RAW__0SDV_20241231T060134_20241231T060206_057232_070A23_7391.zip)

## 官方包的单极化读数入口

匿名 CDSE 产品目录、SAFE 根及子节点均返回 HTTP 200。核验到 VV 数据对象 810,394,300 字节、VH 数据对象 798,790,964 字节，各有 1,908 字节的包索引及 1,350,466 字节的注记。只检查匿名产品交付请求的响应头，范围头为首字节，返回 HTTP 401，关闭连接时没有读取正文。官方说明区分开放节点清单与授权下载。取得同产品的普通官方数据副本后，可先用 VV 注记和包索引定位同一孔径，再核实可按范围读出哪些脉冲。现阶段未把目录或 AIS 足迹当作实际搜索海域或检测成绩。[CDSE 产品目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(13eb4ce9-18bc-45f3-bcc6-0b960c3428bd)) · [官方节点及交付协议](https://documentation.dataspace.copernicus.eu/APIs/OData.html#listing-product-nodes) · [本次节点与匿名交付记录](raw_nodes.json)
