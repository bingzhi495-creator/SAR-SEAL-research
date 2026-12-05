# 鹿特丹航片与加州民用泊位的独立覆盖核查

2026-12-05 实测。两个真正有公开记录的独立来源经时空核对后，未新增可给整片水域评分的船舶标签。成果是可复核的排除依据，分别来自荷兰政府逐张航片曝光时刻与美国城市的完整民用泊位几何。

## 鹿特丹逐张航空照片索引

Beeldmateriaal Nederland 的 2025 年 25 厘米航片曝光位置索引实读 4,239,360 字节。EPSG:28992 几何、曝光日期、记录时刻和分辨率字段齐备的记录有 15,809 条，分布于 2025-04-27 至 2025-06-21 的九个采集日。该索引提供摄影中心和时刻。航片边界、船舶可见性与航片实际拍到的物体仍需逐张核验。公布的全国高分辨率索引约 79.3 MB，不在本轮限读范围。 [荷兰政府航空数据目录](https://www.beeldmateriaal.nl/dataroom) [25 厘米数据说明](https://data.overheid.nl/en/dataset/80585-luchtfoto-beeldmateriaal-2025-25cm-rgb-open-data)

从 Umbra 官方的 Rotterdam 地点目录实际列举 54 个任务目录、55 个产品，并实读 55 份标准 STAC。按目录场景中心与航片日期比较，只有两个雷达产品的日期在该航空索引中出现。其中心分别为 2025-05-10 21:15:41.600 UTC 和 2025-05-20 22:10:02 UTC。两者的名义轮廓内及外扩 10 公里筛查范围内，同日摄影中心都是零。将航片记录时刻分别解释为 UTC 和荷兰当地民用时间时，两个 ±60 秒交集均为零。该结果限于此 25 厘米索引与此 Umbra 地点公开目录。 [Umbra 开放目录](https://registry.opendata.aws/umbra-open-data/)

同一批鹿特丹雷达轮廓中，覆盖长期停泊的民用博物馆船地理标记的产品为 0，最近边距 9,363.381 米。Umbra 标准 STAC 中的产品引用与实际公开文件是两种证据。整个地点目录实际列出两景公开 CPHD，分别采于 2025-01-29 10:39:14.700 UTC 和 2024-12-21 11:07:20.200 UTC。两景原生头、XML 和中心复数片段均已匿名限读，各得到 128 个有限非零 CF8 对。两天均超出本批航空索引的日期范围。 [船方永久泊位记录](https://ssrotterdam.com/) [博物馆船历史](https://ssrotterdam.com/who-are-we/history/)

## Oceanside 独立泊位图层与真实原生文件

Oceanside 市政府计数接口和完整几何接口都返回 952 个公开泊位面。Capella 2026 年 11 月 9、12、15 日三景 C13 HH Stripmap CPHD 的正式 STAC 与实际字节段均可匿名读取，每份原生对象实读 1,024 B 并识别出 CPHD 文件头。用 UTM 11N 逐景求交，名义雷达轮廓和泊位面共 0 个交集。三景到最近泊位的边到边距离依次为 1,419.11、1,336.94、757.50 米。航海协会与游艇会的现场摄像头覆盖民用港区域，三个雷达轮廓的空间限制已先判定，摄像记录未进入船舶配对。 [城市官方泊位图层](https://gis.oceansideca.org/gis/rest/services/TrakIT_GIS/TrakIT_viewer/MapServer/190) [Capella 开放目录](https://capella-open-data.s3.us-west-2.amazonaws.com/index.html) [摄像设备运行说明](https://americasboatingcluboceanside.org/webcam/)

## Long Beach 辅助对照

对 Umbra Long Beach 地点目录的 51 个已读 STAC，长期固定的民用客轮公开地理标记均未落入名义轮廓，最近边距为 873.238 米。NOAA 独立航空正射档案有 2025-02-01 日期与 0.25 米像元。额外打开的公开雷达近景中心是 2025-02-02 17:10:12.299998 UTC，以档案报告的采集日期作为条件时不能为该场景的运动船舶建立同期对应。官方公开范围是地理范围边界，实拍覆盖还需核对原始正射瓦片。 [市方固定船体检查](https://longbeach.gov/globalassets/city-manager/media-library/documents/memos-to-the-mayor-tabbed-file-list-folders/2024/january-10--2024---queen-mary-update#page=13) [NOAA 公开影像说明](https://www.fisheries.noaa.gov/inport/item/75459)

使用 Python 3.10+、requests、pyproj、Shapely 2 和 IANA 时区数据执行 `python -B probe.py` 可复现。曝光索引在受限临时目录打开，数据库连接关闭后清理。存档仅保留公开来源、聚合数值和限读响应哈希。工程检测 precision、recall 和非 AIS 船舶覆盖继续待验证。


