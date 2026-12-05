# NOAA／IHO 船载回声测深档与公网 Sentinel‑1 过境交叉

**36 景公开原始母产品的同期与整日官方航线索引均没有命中。** IHO 和 NOAA 的公开众包测深使用船载卫星定位接收机及回声测深仪，提供位置、深度和采集时刻。它可以为提交船只提供独立位置来源。此次通过官方公开 CSB Lines 服务核对航线级时空元数据，选择 145 景 RFInject 已核实母产品中与简化 Natural Earth 海面近似相交至少 800 km² 的 36 景，其中 13 景母景中心纬度的绝对值大于 56°。按 CMR/CDSE 的母片多边形与索引航线几何实际求交，时间使用母产品下载名称的 UTC 秒级起止。108 次主查询全部返回 HTTP 200，另有 2 次阳性对照、9 次同年检查和 1 次航线总时间核验。[NOAA／IHO 数据和测量来源](https://www.ncei.noaa.gov/iho-data-centre-digital-bathymetry) · [官方航线图层](https://gis.ngdc.noaa.gov/arcgis/rest/services/csb/MapServer/1) · [RFInject 母产品入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

| 查询 | 场景或区域数 | 在位置和时间两项均通过的档案航线 |
| --- | ---: | ---: |
| 母产品采集起止时间 | 36 | 0 |
| 采集起止各扩 180 秒 | 36 | 0 |
| 同 UTC 日期 00:00:00–23:59:59 | 36 | 0 |
| 2023 年 Gulf of Maine 和挪威海岸阳性对照 | 2 | 181、161 |
| 九个优先过境的母产品范围和采集自然年 | 9 | 共 1 条 |

唯一同年航线来自丹麦 C1E0 母景面内的档案项。只请求该记录的起始、结束两个时间字段。官方范围是 **2024 年 4 月 12 日 00:00:05–05:59:58 UTC**，比 4 月 3 日母产品结束晚 8 天 18 小时 34 分 58 秒。该条记录提供母景区域内可用数据的阳性对照。具体测点何时进入雷达面仍需逐测点源文件，该航线完整时间范围已足以排除同次重合。 [公开航线字段](https://gis.ngdc.noaa.gov/arcgis/rest/services/csb/MapServer/1) · [回执](receipt.json)

结果只描述官方航线索引中已公开的船载测深提交记录。没有测点层面的同期船位或海域完整性证明，未提交远程数据订单，新增可评分真值 0，未计算检测指标。复算命令为 `python -B screen.py CMR_CACHE receipt.json`，目录依赖既有普通 CMR/CDSE 面及 Natural Earth 海面缓存。输出保留查询、字节、哈希和计数。
