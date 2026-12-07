# JRC SUMO 两幅整景示例的原始回波与独立参照核验

锁定 JRC 原文公开的 **2 幅完整 Sentinel‑1 IW GRDH 产品**。西班牙 `965A` 在 CDSE 和 ASF 均找到 **3 个**同轨、同数据采集批次且目录时段相交的 L0 产品。覆盖完整 GRD 时间的 `CEA9` 具有 **90.17%** 的名义场景几何重合，三产品的名义覆盖并集为 **90.87%**。对三个母产品的 **9 次**匿名 32 B 前缀实读均返回 `401`，科学回波 **0 B**。北海 `FA6D` 在这两项具体目录查询中未检得同批次 L0。两个日期和采集号均不在已核对的 145 个 RFInject 母产品中。本轮新增可正式评分海域 **0 km²**、整景 **0 幅**。[SUMO 论文](https://www.mdpi.com/2072-4292/9/3/246) · [JRC 北海图例](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC92666/lbna27031enn.pdf#page=32) · [实读回执](receipt.json)

## 同次回波

| 聚焦产品 | 精确 UTC | 同批 L0 核验 |
|---|---|---|
| 965A，Valencia–Tarragona | 2016‑07‑04 17:54:21.893138–17:54:46.891762 | `54ED` 重叠 3.699 s，`CEA9` 重叠 24.999 s，`9979` 重叠 3.700 s。CDSE `download` 与 `zipper` 各三次均返回 401，ASF 三个正式下载链接也均返回 401。 |
| FA6D，北海 | 2014‑10‑16 17:33:06.272482–17:33:35.193695 | CDSE 在预设五分钟内按 `0033AF` 查询，返回五条记录，同轨同批次 IW 双极化 L0 为零。ASF 按同一绝对轨道和采集号的精确名称通配查询，返回零条。 |

965A 的官方名义足迹为 **44,071.136 km²**，含陆地。对相交多边形用 WGS84 椭球面积计算比例。目录时段和场景坐标仍需原始包与波束支撑复核，面积不进入海上误报率分母。ASF 两个集合分别报告 18 项，包括同一产品的科学归档与对应 `METADATA_RAW` 条目。两集合内时钟重叠的记录共六条，对应三个物理 L0 候选。[965A 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(497083eb-b63b-5af5-8c09-767f3d2d1e1c)) · [CEA9 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(8ccfaf1b-beab-5d27-8b7d-32574ab1342d)) · [RFInject 公开清单](https://huggingface.co/datasets/RFInject/v1/blob/main/RFInject.csv)

## 船舶观察的范围

- **965A。** 作者在整幅聚焦图上获得 230 个报警。其中 82 个低可靠度报警在融合前被移出，148 个进入比较。海岸掩膜以外发布了 32 个经时间插值的 AIS 报位，25 个与 SAR 报警关联，7 个未关联。7 个中有 3 个小船报位和 4 个超过一小时的长时间插值。25/32 只度量这组报位与报警的关联。未关联的 123 个报警里，作者结合影像判读、地物核查和重访影像，将 72 个疑似归为非船，另有 51 个仍为可能船舶。AIS 来源独立于雷达，但缺少无 AIS 船舶的同步普查，部分港内船舶还被陆地掩膜排除。[原文 §5 及表 4](https://www.mdpi.com/2072-4292/9/3/246)
- **FA6D。** 技术报告图 4.1 公布 614 个自动报警。图 4.2 报告人工复核同幅 SAR 后保留 507 个。报告在这些图中未给独立同期参照或补标漏检目标。此例用于定位同图人工复核的适用边界。[JRC 报告图 4.1–4.2](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC92666/lbna27031enn.pdf#page=32)
- **对象级发布。** 原文提供图和聚合统计。读取 JRC SUMO 固定提交的完整目录树，共 1,480 个文件，按两聚焦产品尾号和采集号均未匹配文件。目录树仅见坐标系统用 `egm96.csv`，未发现 `GeoJSON` 或 Shapefile。JRC 技术报告发布页未列配套逐目标数据文件。核查范围限于这两份出版资料及固定代码版本。[固定代码目录](https://github.com/ec-europa/sumo/tree/1a0a151d31ac048f568ac6e01ad937042eee581d) · [JRC 发布页](https://publications.jrc.ec.europa.eu/repository/handle/JRC92666)

复算使用 `python probe.py --output receipt.json`，依赖 `requests`、`pyproj`、`shapely`。回执中的一次复算读取 **1,196,696 B** 公共目录、发布页和访问状态响应。两篇原文以公开网页独立核对。只保留产品标识、覆盖比例、聚合数和访问信息。[脚本](probe.py) · [匿名聚合回执](receipt.json)
