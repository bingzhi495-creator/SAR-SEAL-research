# 黄海 3244 与英吉利海峡 CAB1 的独立同期船位核验

已实测的黄海 `3244` 和英吉利海峡 `CAB1`，均未从公开夜光或船载气象档案取得新同期民船参照。两景同一标准下的水域实扫分别为 531.75 和 630.875 km²。本轮先用更大的官方原始母片作上界，两个资料源都未提供达到主时空门槛的船舶记录，因而没有把非同期观测投入原盲报警配对。[固定入场规则](PROTOCOL_ZH.md) · [完整查询回执](receipt.json) · [3244 实扫](../deepowt_3244_blind_fixed_controls/RESULT_ZH.md) · [CAB1 实扫](../cab1_independent_water_blind/RESULT_ZH.md)

|目标过境|ICOADS 全日有效时位记录|母片内全日明确船报|母片内原起止外扩 ±180 秒明确船报|最近明确船报距原末端或首端|
|---|---:|---:|---:|---:|
|黄海 `3244`，2021-12-14|166,774|1|0|79,531 秒|
|海峡 `CAB1`，2020-12-27|166,923|53|0|400 秒|

实读两个官方完整日档二进制，五列合计 **8,009,272 字节**。逐列检查记录长度、终止位置、UTC 与日内小时的相互一致。明确船报为 ICOADS 的 PT 5。`CAB1` 的 ±180 秒里只有 1 条 PT 6 系泊浮标记录。两侧扩为 30 分钟有 3 条明确船报与 2 条浮标记录；这 3 条船报的时刻都不符合主窗。母片范围的同日记录并不代表同一时刻的船数或实扫地面目标。[ICOADS 官方产品](https://www.ncei.noaa.gov/products/international-comprehensive-ocean-atmosphere-data-set) · [平台类别说明](https://rda.ucar.edu/OS/web/datasets/d548001/docs/R3.0-stat_trim.pdf#page=13)

|场景|NOAA‑20 同日母片相交条目|Suomi NPP 同日母片相交条目|两星 ±180 秒相交|同日最近名义条目距原过境|
|---|---:|---:|---:|---:|
|`3244`|4|3|0 / 0|10,771 秒|
|`CAB1`|5|4|0 / 0|8,320 秒|

两星四个固定时窗的地理定位目录都完整返回，近时条目为零。同日相交条目是档案覆盖正对照，未用它们的非同期像素确认船舶。另按发布方格式匿名请求 4 个同日夜间船灯 CSV 地址，全部返回 HTTP 302 并跳往 `eogauth.mines.edu`，未读取标签行。具体夜光产品记录及精确可见范围仍未知。观测资料缺席无法证明无船，工程查准率、召回率及误报率未评分。[NASA CMR 夜光地理定位](https://cmr.earthdata.nasa.gov/search/granules.json?short_name=VNP03DNB&page_size=1) · [EOG 夜间船灯说明](https://eogdata.mines.edu/products/vbd/) · [档案回应](receipt.json)

运行 `python -B study.py <普通公开目录缓存>` 可复算两个日档和目录范围。代码只保留聚合计数、公开目录号与哈希，不存船号、逐点位置、原始科学档案或波形。[执行程序](study.py)
