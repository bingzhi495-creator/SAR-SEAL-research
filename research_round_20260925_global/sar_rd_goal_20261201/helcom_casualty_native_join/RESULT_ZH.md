# HELCOM 船舶事故与 Sentinel‑1 IW Level‑0 配对

HELCOM 独立事故记录中没有找到可与现有 145 个 Sentinel‑1 IW RAW 产品配对的事件。匿名机器接口实读 2019–2024 年 **2,247** 条记录，其中碰撞 **225** 条、触碰 **500** 条、搁浅 **385** 条。记录查询与独立计数查询一致，响应共 **411,288 B**，没有保存下载的事件表。本轮未读取新回波。 [HELCOM 事故图层](https://maps.helcom.fi/arcgis/rest/services/MADS/Shipping/MapServer/325) · [官方元数据](https://metadata.helcom.fi/geonetwork/srv/search?keyword=shipping+accident) · [实读回执](receipt.json)

完整记录表的日期、经纬和时钟字段均可解析。按事故名义日期与产品开始日相同匹配得到 **133** 对候选，放宽到前后一天得到 **373** 对、**348** 条独立事故。两档均无事故点落入产品名义足迹。事故图层字段说明只给出时钟格式，未找到适用于各国记录的统一时区约定。将事故时钟分别解释为 UTC、UTC+1、UTC+2、UTC+3，并在采集区间两端各宽限 **5 分钟**，共有 **7 对**在任一解释下满足时钟条件，时空同时成立仍为 **0 对**。前后一天的空间筛选也不依赖具体时区。 [官方字段和报告说明](https://helcom.fi/wp-content/uploads/2022/01/Helcom-report-on-Shipping-accidents-in-the-Baltic-Sea-2020-1.pdf#page=32) · [配对代码](probe.py)

最近是 2021 年 9 月 22 日芬兰场景 **EB0C**。同一名义日的最近事故点距产品边界约 **62.86 km**，四种时钟解释中最小时间差仍有 **10,488 秒**。距离用经纬平面上最近的足迹边界点作球面距离近似。该母景曾实读 IW1/VV 原始回波，但缺少与本档案事故相关联的坐标和时刻，因此本轮没有增加有效评价范围。 [EB0C 既有原生回波实测](../finland_eb0c_partial_native_blind/RESULT_ZH.md) · [实读回执](receipt.json)

本次筛查只评价已发布的 2019–2024 年事故记录和指定产品集合间的配对条件。事故档案围绕符合报送规则的事件，无法给出同期正常航行船舶清单；零配对不能用作无船条件，不能计算查准率、召回率或误报。复算使用既有独立产品清单缓存，输出仅保留数量、查询、响应摘要和最近差距。 [HELCOM 事故报告与报送范围](https://helcom.fi/wp-content/uploads/2022/01/Helcom-report-on-Shipping-accidents-in-the-Baltic-Sea-2020-1.pdf#page=32)

```powershell
python -B probe.py --cache D:/SAR_PUBLIC_RD_CONTINUATION_20261201/independent_pass_inventory/catalog_cache
```
