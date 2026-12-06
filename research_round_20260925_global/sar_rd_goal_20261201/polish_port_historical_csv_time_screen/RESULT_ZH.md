# 波兰四港船舶进出档与原生 IW 实测窗口

实际读取波兰交通部门 **10 份船舶进出港 CSV** 的末段或完整小文件，均返回 HTTP 206，共 **1,085,327 B**。公开历史档案实读到的最晚记录为 2020 年，早于格丁尼亚 **115F（2023-06-15）**及格丁尼亚／格但斯克 **44A7／103D（2024-10-26）**。这两个雷达采集已有可匿名读取的原生回波和局部泊位研究。本轮未取得雷达过境秒级在位清单或可独立释读的完整港池图像。 [正式港调档](https://dane.gov.pl/en/dataset/1468) · [44A7 实测](../gdansk_gdynia_native_geometry/RESULT_ZH.md) · [115F 实测](../gdynia_115f_cruise_call_native/RESULT_ZH.md)

| 港口 | 进港样段最新日期 | 出港样段最新日期 |
| --- | --- | --- |
| Gdynia | 2020-06-30 | 2020-06-30 |
| Gdańsk 北港及新港 | 2020-06-30 | 2020-06-30 |
| Ustka | 2020-06-28 | 2020-06-27 |
| Darłowo | 2020-09-23 | 2020-09-25 |

历史及实时资源两目录均完整返回 18 项。实时目录提供上述关心港口中的 Gdynia、Gdańsk 北港和新港的在港、离港和预报九个固定 XML 链接，未列指定采集日期的快照。格但斯克湾海事机构说明运行系统可记载到港、离港、泊位和挪泊时间。此项查证只涉及开放发布的资源与实际读取日期。 [实时公开目录](https://dane.gov.pl/en/dataset/762) · [海事局 VTS 记录说明](https://www.umgdy.gov.pl/en/marine-safety/vts-zatoka-gdanska-en/supporting-systems-of-vts-zatoka-gdanska/)

另以两个 44A7 固定泊位及 115F 法国码头为查询中心，实测 Wikimedia Commons 的 800 m 空间条件和采集日期字符串精确条件。三次请求均为 HTTP 200、零候选。本查询按索引文本检索日期，不覆盖所有影像元数据，也未读取图像。没有新增正式评分对象或面积。 [Commons 索引说明](https://commons.wikimedia.org/wiki/Commons:Searching) · [实际取样回执](receipt.json)

使用 `python -B study.py NEW_RECEIPT_JSON` 复跑，依赖 Requests。只保留数据源、聚合时段、HTTP 状态与摘要。 [复现代码](study.py)

