# 匿名同次相位历史和船舶广播的入场筛查

在此前未评分的长滩 **2025-12-19** 采集，公开货船和油轮子档有 **3 艘在发布方名义采集时段内直接报位，1 艘在中心前后各 60 秒内均有报位**。同一规则下，2025-05-02 的另一景有 1 艘直接报位和 1 艘双侧报位。两景均有公开 CPHD、SICD。前者还核验了同次 GEC。在前两个月独立来源稀疏的基础上，这两景可以挑选少量同期正例做锁定后对照。当前数据没有足够参照衡量整景漏检或误警。[发布方开放数据和许可](https://registry.opendata.aws/umbra-open-data/) · [货船和油轮衍生数据及许可](https://zenodo.org/records/22169952) · [逐景来源与回执](coverage.json)

| 港区、UTC 日期 | 名义孔径直接报位 | 中心 ±30 秒直接报位 | 前后各 60 秒可插值 | 前后各 120 秒可插值 |
|---|---:|---:|---:|---:|
| 长滩 2025-12-19 | 3 | 5 | 1 | 4 |
| 长滩 2025-05-02 | 1 | 6 | 1 | 6 |
| 休斯敦航道 2025-12-23 | 0 | 0 | 0 | 1 |
| 波士顿 2025-12-04 | 0 | 0 | 0 | 0 |
| 波士顿 2025-09-11 | 0 | 0 | 0 | 0 |

预检用发布方 STAC 多边形和名义 UTC 区间，记录前后各 180 秒、外接框扩展 0.018° 的源点。按同一匿名标识、类别一致、同秒无矛盾位置清洗。直接组要求原始报位在多边形内，夹持组要求中心两侧各一条时间合格的报位、线性内插后在多边形内。±30 秒夹持组各景都为 0。直接和夹持组可以包含同一艘船。只有货船和油轮进入该子档，表中数量发生在公开名义范围。原生脉冲时钟、制图水面和实际可搜域均需要单独固定后检验。此次无模型评分，无雷达科学数据读取，无原始坐标、船号或逐船时刻留存。

五个完整日分区均通过 ZIP 成员 CRC，合计读 **6,776,373 B**、23 次 HTTP 206，未读 NOAA 官方整日档。长滩 12 月 19 日名义发射区间是 18:07:24–18:07:39.400 UTC，中心为 18:07:31.700 UTC。同次 CPHD、SICD、GEC 文件经匿名 HEAD 分别为 28,801,533,120、6,520,441,284、208,065,319 字节。原始 NOAA 日档也可匿名访问，HEAD 记录 257,128,157 字节。目录旁路使用空间搜索索引定位，然后以发布方 S3 实际键列表和匿名 HEAD 为准。个别 STAC 资产指向发行业务桶或使用不同的时间戳命名，用公开桶同目录实际存在的 CPHD、SICD 对象核验，避免仅根据社区产品标签判定。[长滩官方目录](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/60d7f3dd-87e7-473d-a843-682b0aa85e4b/2025-12-19-18-07-31_UMBRA-07/2025-12-19-18-07-31_UMBRA-07.stac.v2.json) · [NOAA 原始日档](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-12-19.csv.zst) · [公开空间检索方式](https://umbra-py.space/replace-crawler/)

两景旧金山湾候选（2024-12-03、12-13）同样在公开桶确认 CPHD、SICD。NOAA PMEL 按当天各景名义中心前后 180 秒、足迹外接矩形再扩 0.018° 取时空子集，分别得到 1 条和 0 条。前者的船类字段未满足筛选，两个子集均无合格民船。该结果约束 PMEL 的这一小范围访问，与 NOAA 官方全日档是否有合格点是不同问题。[PMEL 年度档案定义](https://data.pmel.noaa.gov/pmel/erddap/info/AIS2024_AIS/index.html) · [公开时空子集查询](https://data.pmel.noaa.gov/pmel/erddap/rest.html)

目录名不能保证实际区域。系列名带 Sydney International Airport 的 2023 年 8 月 9 景均位于悉尼西部内陆，已按发布方多边形核验，未读其同期 AIS。另一空间筛查给出 2025-05-08 和 2025-05-26 两景悉尼内港候选，仅用于定位。南加州近海 Capella 的 2026 年 11 月 9、12、15 日虽有公开 CPHD，同日 NOAA 日档 HEAD 三次均 404。NOAA AccessAIS 官方定界导出需要使用者填写邮箱提交订单。上述候选尚未形成可评分的同期独立参照。[Umbra 官方开放地图](https://umbra.space/open-data/) · [Capella 海事目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-use-case/capella-open-data-maritime/collection.json) · [NOAA 2026 年档案](https://www.fisheries.noaa.gov/inport/item/80362) · [定界导出规则](https://coast.noaa.gov/data/marinecadastre/ais/accessais-help.pdf)

