# 威尔士 82C1 的同期光学目录和夜光数据核查

按同一 Sentinel‑1A IW 母景切片的公开多边形与采集秒，核查四类公开外部图幅。本次 **未取得在雷达时段前后 180 秒内并与母景相交的图幅**。Sentinel‑2 在前后一天目录范围内有 24 个相交条目，最近的产品早约 6 小时 29 分钟。它们不能用作过境期间的逐船参照。 [固定范围](PROTOCOL_ZH.md) · [逐源回执](results.json) · [夜光对照](viirs.json)

| 发布目录 | 雷达窗前后各 180 秒相交 | 前后各一天相交 |
| --- | ---: | ---: |
| NASA JSC 已配准宇航员照片 | 0 | 0 |
| Sentinel‑2 L2A Earth Search | 0 | 24 个图幅条目 |
| USGS Landsat Collection 2 一级 | 0 | 0 |
| Suomi NPP 与 NOAA‑20 VIIRS 夜光定位 | 0／0 | 本次只筛查近时窗 |

NASA JSC 实读全部 5 个相交 GIS 瓦片。另用一张公开照片的有效多边形和官方单片时间检查该图层。两套 VIIRS 地理定位目录分别有可读的实际条目阳性对照。STAC 共返回 26 个 Sentinel‑2 外接框候选，其中 24 个产品多边形实际相交；统计不将重复产品条目解释成 24 次独立过境。最近产品的影像云量属于整幅元数据，不能用来判断局部海域的可见性。NASA 图层包含部分已配准相片，结论不外推至完整未配准相册。 [NASA JSC 地图](https://eol.jsc.nasa.gov/ExplorePhotos/) · [Sentinel‑2 开放目录](https://registry.opendata.aws/sentinel-2-l2a-cogs/) · [Landsat STAC](https://landsatlook.usgs.gov/stac-server/) · [VIIRS 夜光产品说明](https://www.star.nesdis.noaa.gov/JPSS/documents/UserGuides/VIIRS_Imagery_EDR_Users_Guide_TR_NESDIS_150.pdf)

未读取光学像素或雷达回波。海上船舶的存在与数量、实际可搜范围和正式工程得分均未由这些结果判定。使用 `python -B screen.py` 和 `python -B viirs.py` 可复取限定范围。 [复算核验](verification.json)
