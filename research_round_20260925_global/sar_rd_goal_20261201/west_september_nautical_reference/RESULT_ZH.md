# 西非九月官方海事记录可覆盖多少未关联报警

**156 条未关联报警中，本轮新增独立身份 0 条。** 尼日利亚港务局 2020 年划定的现行 Lagos 锚地在实际搜域中仅覆盖 **1 条未关联报警、2 艘原匹配船**。同面积比较中，原位未关联数不高于东移或南移。三个当年公布的港内转向区均无该工作点报警，只有一个具备实际雷达搜索覆盖。 [现行锚地 01/2020](https://nigerianports.gov.ng/wp-content/uploads/2020/01/LAGOS-PILOTAGE-DISTRICT-NOTICE-01-OF-2020.pdf#page=1) · [转向区 07/2020](https://nigerianports.gov.ng/wp-content/uploads/2020/06/Notice-07-of-2020.pdf#page=1) · [匿名聚合](results.json)

| 官方公布范围 | 几何面积 km² | 原位实际搜索 km² | 已匹配船 | 未关联 |
| --- | ---: | ---: | ---: | ---: |
| 现行 Lagos 锚地 | 61.3164 | 8.3812 | 2 | 1 |
| 已撤销旧锚地 | 67.2360 | 47.0192 | 14 | 0 |
| Meridian 转向区 | 0.5180 | 0.1456 | 0 | 0 |
| Apapa 转向区 | 0.2040 | 0 | 0 | 0 |
| Tin Can 转向区 | 0.1192 | 0 | 0 | 0 |

面积以 20 m 格中心和原有效掩膜计算。现行锚地与东移 6 km 的共同实测面积 6.0104 km²，未关联数原位 1、东移 2，已匹配船原位 2、东移 8。与南移的共同实测面积 2.2736 km²，原位与南移各 1 条未关联。北移与西移的共同区均无未关联报警，五臂共同实测面积为零。已撤销区仍有 14 艘已匹配船，说明行政边界对当时实际船分布的约束有限。 [各臂覆盖](results.json) · [规则](PROTOCOL_ZH.md)

IMO 2020 年 9 月报告的三页中只有一个尼日利亚事件，记录一艘冷藏货轮在 9 月 8 日 05:30 UTC 的位置。该点在 9 月 10 日 Sentinel‑1 名义母景内，但比雷达采集开始早 **172,804.918 秒**，点位 200 m 圆内 317 个几何格中无实际搜索格。公告仅交代船驶往一处未给坐标的安全锚地。这个事件无法把船号或运动状态延续到两天后的雷达报警。 [IMO 9 月原报告](https://wwwcdn.imo.org/localresources/en/OurWork/Security/Documents/Piracy%20monthly%20report%20September%202020.pdf#page=1) · [NASA ASF 采集元数据](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G1939428191-ASF)

港务局 2020 年 9 月媒体索引返回 13 份文件，船期或船舶运动日志标题为零。同一方法查询 2019 年 9 月，31 份文件中有 17 份命中船期标题。2020 年当年的 02 号公开通告仅含应急联络，07 号是航道和转向区，替代 03 号。可公开读到的当期档案只能给覆盖或地点背景。若补到当日的船期，应逐船保留实际靠泊和离泊记录、泊位几何及 UTC 换算，区分预计到港；实际有效域之外的靠泊船不能补评分。对其余 155 条锚地外的未关联报警，仍需有时钟和位置的独立同次观测。 [媒体索引双年对照](media_verification.json) · [官方船期样例](https://nigerianports.gov.ng/wp-content/uploads/2019/05/SHIPPING-POSITION-COPY-Copy-Copy-2-1.pdf#page=1)

本轮实读六个官网数据响应共 **1,569,198 B**，另用 9,089 B 复核双年媒体索引，普通强点回放的既有相干读取 31,656,628 B。新增 SAR/VH 回波、训练和正式评分面积均为零。原两日工作点保持 **133／165 艘、207 条计费**；九月基线仍有 156 条未关联。输出未保存候选坐标或下载原件。 [来源与覆盖聚合](results.json) · [独立聚合验算](verification.json) · [主程序](study.py)

```text
python -B study.py PROJECT DATA
python -B media_positive_control.py
python -B verify_aggregate.py
```
