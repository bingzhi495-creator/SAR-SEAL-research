# NISAR 同轨海事数据匿名字节读取核验

2026-12-03 北京时间 06:19:45 开始核验，对两组真实 NISAR 的每个科学文件各执行一次匿名 HTTP GET 范围请求。四个文件均在 NASA Earthdata Login 返回 HTTP 401，`Content-Range` 缺失，实际读取的雷达科学数据为 0 字节。应急响应目录内抽查的一份 [RRSD](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4435181365-ASF) 结果相同。ASF 的公开数据说明明确要求登录才能下载或流式读取。 [ASF 访问说明](https://nisar-docs.asf.alaska.edu/access-overview/) · [ASF 流式读取说明](https://nisar-docs.asf.alaska.edu/earthaccess/)

| UTC 过境日期与区域 | 官方 RRSD · RSLC | CMR 标称采集时段重叠（UTC） | 匿名科学文件结果 |
| --- | --- | --- | --- |
| 2026-10-23 丹麦西部，VALIDATED | [G4403991710-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4403991710-ASF) · [G4409802646-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4409802646-ASF) | 18:56:44–18:56:56.774151，12.774151 秒 | 两个文件均为 401 |
| 2026-06-20 路易斯安那，PROVISIONAL | [G4241017414-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4241017414-ASF) · [G4243807046-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4243807046-ASF) | 00:54:05–00:54:25.645908，20.645908 秒 | 两个文件均为 401 |

从各 CMR 的 `RelatedUrls` 选择 ASF `GET DATA` 科学 `.h5` 对象，排除 `_QA_STATS.h5`。请求发送 `Range: bytes=0-15` 和 `Accept-Encoding: identity`，正常追踪 HTTP 跳转，只在返回 206 时最多读取 16 字节。401 响应只记录终点域名 `urs.earthdata.nasa.gov`、状态码及范围响应头，不读取响应正文。标称重叠由两份 CMR 元数据时段取交集，精确时间和汇总响应见 [核验 JSON](range_access_check.json)。本次只核验了所列文件的匿名入口，未使用凭据、未下载整景，也未读取冻结内容。

## 民用 AIS 档案

- 丹麦政府 [2026-10-23 日 ZIP](http://aisdata.ais.dk/aisdk-2026-10-23.zip) 的末尾 2,048 字节返回 206。中央目录显示压缩包共 610,068,829 字节，内含一个 Deflate CSV，其压缩后为 610,068,639 字节，未压缩为 3,062,901,052 字节。该测试只证明档案支持匿名字节范围，尚未获得可单独提取过境时段的索引。 [历史 AIS 官方说明](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/)
- NOAA [2026-06-20 日 Zstandard 档](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-2026-06-20.csv.zst) 的前 16 字节返回 206，并确认压缩格式。档案共 272,751,638 字节。该产品按一分钟抽样，过境时刻的轨迹覆盖和插值误差仍需核验。 [NOAA 数据目录](https://catalog.data.gov/dataset/nationwide-automatic-identification-system-2026)

## 最小科学读取验证

优先使用丹麦西部验证级产品。通过官方已授权的 HTTPS 流式入口或已有数据副本，先确认 HDF5 切片布局和极化，再预算一个 RRSD 同极化复数条带和物理位置匹配的 RSLC 小块。切片前按实际传输量设累计上限，纳入 HDF5 元数据和数据分块的读取开销。ASF 示例采用 16 MB 的预读块，8 MiB 试验预算需要另设较小块和累计上限。 [ASF 流式读取说明](https://nisar-docs.asf.alaska.edu/earthaccess/)

读取 RRSD 的脉冲时间、斜距采样、啁啾参数、有效子条带和轨道信息。先验证斜距压缩与时间采样，遇到非等间隔脉冲时按实测时间轴构建多普勒表示。配准时使用 RSLC 斜距和零多普勒方位时间。该 RSLC 是已聚焦复数影像，研究所需中间量的另一轴是方位多普勒频率。成功配准只验证该条带的成像链映射，独立船舶标注覆盖和整景检测精度仍待检验。 [NISAR 科学产品说明](https://nisar-docs.asf.alaska.edu/products-overview/) · [ISCE3 RRSD 读取器](https://raw.githubusercontent.com/isce-framework/isce3/develop/python/packages/nisar/products/readers/Raw/Raw.py) · [复数解码实现](https://raw.githubusercontent.com/isce-framework/isce3/develop/python/packages/nisar/products/readers/Raw/DataDecoder.py)
