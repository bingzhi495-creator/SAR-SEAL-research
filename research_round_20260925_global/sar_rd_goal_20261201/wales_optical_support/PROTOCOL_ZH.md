# 威尔士 82C1 的独立光学同次准入

沿用实读过的 Sentinel‑1A IW 82C1 名义母景，先锁定 NASA ASF 原始采集多边形、开始和结束时刻。按相交的 NASA JSC 已配准公开地图矢量瓦片核对光学照片的时刻及图幅。使用已知官方照片校验地图时间字段。另独立查询 Sentinel‑2 L2A 和 USGS Landsat Collection 2 一级档案。对每个元数据条目按真实多边形与雷达母景求交，报告雷达开始前和结束后各 180 秒内的重叠，以及一天内的最近图幅。查询时间与元数据读取范围固定，不根据检出候选或船位选择数据。

NASA GIS 图层是公开配准子集，Sentinel‑2 和 Landsat 命中以公开 STAC 目录为限。时空交会只用于入场，合格后还需要精确照射时间、海面实际可见性和可判读标签。无同期条目不能推断船舶不存在。该轮不读取光学像素或回波，不计算正式船检分数。[既有雷达回波准入](../celtic_82c1_iw_admission/RESULT_ZH.md) · [NASA JSC 公开地图](https://eol.jsc.nasa.gov/ExplorePhotos/) · [USGS Landsat STAC](https://landsatlook.usgs.gov/stac-server/) · [Sentinel‑2 Earth Search](https://registry.opendata.aws/sentinel-2-l2a-cogs/)
