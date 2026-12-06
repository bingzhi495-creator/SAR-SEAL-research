# HAXR 岸基观测与公开 Sentinel‑1 IW 原始采集的配对核查

HAXR 的岸基 X 波段雷达和同小时 AIS 可以匿名读取。在 RFInject 目前列出的 145 件 Sentinel‑1 IW 原始产品中，有 15 件时间落入 HAXR 公布的 UTC 小时，15 件的公开雷达足迹均与汉堡港宽范围无交集。同步独立参考对数和新增工程评分面积均为 0。 [DLR 数据说明](https://www.dlr.de/en/kn/about-us/departments/nautical-systems/real-world-marine-radar-datasets-for-target-tracking) · [HAXR v1.1.0](https://zenodo.org/records/19824555) · [RFInject](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree)

## HAXR 的实读与时空约束

实读公开发布元数据、完整的 17,731 字节 manifest 和 319 字节站表。目录共 82 文件，manifest 为 13 个站点各列 UTC 08、09、11 点三个分块，合计 39 项。站表字段为站点名和相对平面坐标 (x,y)。从 Altona 08:00 UTC 两个文件各匿名精确取得首 4,096 字节，HDF5 数据具有预期文件头，AIS 表字段是日内时间、匿名船键、站心距离和方位角。manifest 与抽样表没有公历观测日期或 WGS84 局地坐标原点，HDF5 的时间含义依据发布说明为 UTC 日内时间。首段读取用于验证传输和格式，未解码雷达测量张量，也未保存 AIS 行。 [HAXR 发布索引](https://zenodo.org/api/records/19824555) · [公开客户端](https://github.com/DLR-KN/haxr)

以港务局港界和已命名站点为依据，本轮使用更宽的地理筛查框（东经 9.3°–10.6°、北纬 53.2°–53.95°）。把三小时应用于所有公开 RAW 日期，含可能不属于实际 HAXR 采集年份的切片。15 个余项都以同星、采集起止、绝对轨号和 datatake 精确核对目录名义足迹，其中 14 个来自 NASA ASF CMR，另 1 个独立按 CDSE 公开 GeoFootprint 核对。与宽筛框交会为 0。框只用于排除相距甚远的卫星足迹，未表示站点标定范围。岸基雷达观测的物理量为距离—方位幅度，若有同期卫星回波，只适用于提供独立目标观测。 [汉堡港港界与设施](https://www.hamburg-port-authority.de/fileadmin/user_upload/HPA_PIG_2023.pdf#page=35) · [第 15 项 CDSE 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products%289484cbcc-c1d0-48d8-0de6-01075648256d%29)

## 另三个有日期的民用参考

- 挪威港区 Maritime Urban Tracking 的 2024-07-17 和 2024-07-19，及 MIT Boston Harbor 的 2022-11-07，有公开采集日期。145 件 RFInject 中这三个 UTC 日期均为 0，日期筛查已排除此公开回波清单中的同期配对。 [挪威数据论文](https://www.nature.com/articles/s41597-026-07488-6) · [MIT 发布页](https://seagrant.mit.edu/auvlab-datasets-marine-perception-2-3/)
- St Andrews 的 11 港 AIS 数据覆盖 2023 年 10 月。RFInject 当月只有 10 月 3 日一件，ASF 足迹外包框东经 41.5765°–45.9159°、北纬 52.9438°–55.1939°，在俄罗斯内陆，未进入所列 11 港。 [St Andrews 发布页](https://research-portal.st-andrews.ac.uk/p/en/datasets/ais-data-from-11-ports-around-the-globe) · [ASF 原始产品](https://cmr.earthdata.nasa.gov/search/concepts/G2776620810-ASF.umm_json)

运行 `python -B probe.py` 复算。新增 Sentinel‑1 原始回波读取为 0 字节，成果不含第三方原始数据。 [聚合回执](receipt.json)
