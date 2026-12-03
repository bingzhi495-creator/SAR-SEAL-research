# 波罗的海 2025-07-24 同期 AIS 的替代来源核验

**还没有取得这次过境前后 30 或 60 秒内的独立报位。** NASA CMR 两条 ASF 记录的轮廓和起止 UTC 一致。RFInject 母产品 `S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996` 的名义足迹在 17.2365°E 至 21.7298°E，采集时段为 04:59:56.146–05:00:28.546 UTC。名义足迹只用于覆盖排除，实际 RD 的评分面积另行确定。 [NASA CMR 复核查询](https://cmr.earthdata.nasa.gov/search/granules.umm_json?provider=ASF&producer_granule_id=S1A_IW_RAW__0SDV_20250724T045956_20250724T050028_060221_077BCD_5996&page_size=2) · [匿名机器回执](access.json)

| 来源 | 实际核验到的范围 | 本过境用途 |
| --- | --- | --- |
| 丹麦同日公开档 | 精确 HTTP 206 阅读起始 262,144 字节，解码 15,937 条完整记录，其中 15,035 条经纬度在合法范围。报时只到 00:01:07。这一小段中没有报位落入名义足迹。 | 只确认文件头和记录结构可读。精确时窗超出已读范围，完整成员未做 CRC，不能据零行推断过境无船。[发布方历史档案](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) |
| 丹麦技术大学 CRHT | 作者用到从 2025-07-24 开始的档案，但实验轨迹限定在 5–17°E，且重采样间隔 5 分钟。公开作者仓库提供实现。 | 处理后的轨迹与母产品足迹无交集。日期吻合不能补足空间和秒级覆盖。[原文 §II](https://arxiv.org/html/2608.10256v1#S2) · [作者代码](https://github.com/alexander9908/AIS-MDA) |
| 波兰统计局 TranStat 和港口归档 | TranStat 的公开接口给出基于 AIS 的流量、运输量和排放统计。波兰开放目录的港口归档说明是船舶到达和出发，匿名资源目录请求在 10 秒连接期限内未完成。 | 公开说明没有给出逐秒经纬度报位。港口事件可描述靠离泊，不能把它当作这一卫星足迹的同期船位。[TranStat 官方说明](https://api.stat.gov.pl/Home/TranStatApi?lang=en) · [港口归档目录](https://dane.gov.pl/en/dataset/1468) |
| HELCOM 与挪威 HAIS | OpenRisk II 确认区域交换在 2025 年 3 月切换到 20 秒级。HELCOM 历史逐点资料有访问规则。挪威面向公众的 HAIS 历史出口只覆盖本国经济区及 Jan Mayen、Svalbard 保护区。 | HELCOM 时间粒度有潜力，取得这次实际时空资料仍有赖获准访问。HAIS 公开出口无本景地理覆盖。[区域时间粒度](https://interreg-baltic.eu/project-posts/openrisk-ii/from-six-minutes-to-twenty-seconds-regional-ais-exchange-in-the-baltic-sea-and-the-openrisk-ii-project/) · [HELCOM 访问规则](https://helcom.fi/wp-content/uploads/2022/08/Rec-33-1-Rev.2.pdf) · [挪威公开范围](https://data.norge.no/en/data-services/b5803b8b-967d-3040-9ab3-59a9e5fc918a/skipsposisjoner-fra-ais-historisk-ais-hais) |

同一前缀重读复现了 15,937 条完整记录，15,936 组相邻报时没有发现倒序，仅证明这一前缀非递减。丹麦主管部门的公开下载说明和数据管理政策未声明全日记录按报时全局排序。因此未把字节偏移外推到 05:00，也未以时间顺序推断未读取的记录。 [顺序复核](order_check.json) · [丹麦主管部门说明](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/) · [数据管理政策](https://www.dma.dk/safety-at-sea/navigational-information/ais-data/ais-data-management-policy)

本轮只匿名读取公开目录和有界 ZIP 前缀，未取完整压缩成员、雷达波形或逐船发布记录。前缀数是成功解码的完整行，包含不同报文类型和可能重复的报位。正式独立评分仍未完成。可用 `python -B access.py --output PATH` 复读摘要。 [代码](access.py)

