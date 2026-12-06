# Harmaja 岸基摄影与公开 Sentinel‑1 IW 原始数据的时空交会

芬兰 Harmaja 的 VTT、Finnpilot 四路岸基高清摄影与配套 AIS 档案，是与卫星雷达分开的实测来源。按 Fairdata 正式拍摄日期和 **168.406 km²** 的发布方名义南向区域，Copernicus 和 ASF 官方目录共同检出 **15 个相交 Sentinel‑1A IW RAW 切片、13 次不同过境**，其中 **4 个切片在几何日间**。3 个日间切片的目录足迹覆盖全部名义摄影区域。实际视频曝光、画面和独立船位尚待合规核验。[VTT 岸基视频档案](https://cris.vtt.fi/en/datasets/harmaja-offshore-vessel-video-dataset/) · [Fairdata 正式元数据](https://metax.fairdata.fi/rest/v2/datasets/71932a21-a194-4b47-8521-ddfca93c3f1b) · [目录交会回执](receipt.json)

|日间 Level‑0 切片|起时 UTC|母片交集内发布方名义区域|太阳几何高度范围|
|---|---|---:|---:|
|`7586`|2023-03-15 15:56:57.743752|168.406 km²|1.927°–2.170°|
|`9C49`|2023-03-20 04:50:34.222984|168.406 km²|2.117°–2.322°|
|`BB7C`|2023-03-20 16:05:17.382805|168.406 km²|2.443°–2.677°|
|`E774`|2023-03-22 04:34:09.736885|35.572 km²|0.824°–1.036°|

Fairdata 数据记录给出 2023 年 2 月 23 日到 3 月 23 日、约 200.1 GB 和 CC BY 4.0。访问字段同时明确要求 Fairdata 登录及科研合同。匿名仅实读元数据，未取得实际视频及船位文件。元数据 WKT 外环少了末尾闭合点，本轮只补首点闭合。太阳高度由固定日期和名义区域顶点估算，保障识别前必须另有正式曝光时刻和实拍画面。[Fairdata 权限说明及目录](https://etsin.fairdata.fi/dataset/71932a21-a194-4b47-8521-ddfca93c3f1b) · [NOAA 太阳角公式](https://gml.noaa.gov/grad/solcalc/solareqns.PDF)

4 个日间母片的 ASF 聚焦目录分别有 **4、2、2、3 个** `VH` 突发与名义摄影视区和原始母片观测时间相交。优先候选 `7586` 的 `IW1` 突发 `G2960223967-ASF` 对应 **2023 年 3 月 15 日 15:57:14.557–15:57:17.646 UTC**，其目录足迹、RAW 母片足迹及名义摄影视区的三重交集为 **168.406 km²**。这是后续索取特定分钟视频的依据，仍需检查画面、光照、岸基实际视场和原始脉冲支持。四个 RAW 母片在 CDSE 目录均标为在线，官方裸字节范围请求全部返回 HTTP 401，实读数据体 0 B。[ASF 突发目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2960223967-ASF) · [Copernicus 下载接口](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [逐产品回执](receipt.json)

对现有 **145 景**匿名已核实 RFInject 母片逐一求交，名义摄影区域与既有母片没有地理交集，芬兰 `EB0C` 也不覆盖该区域。对上述 15 个官方候选的 `VV`／`VH` 根 Zarr 做 **30 个**匿名对象元数据探针，全部 HTTP 404。已知 `EB0C` 阳性控制返回 HTTP 206 与有效根元数据。此次未读相机文件或回波，未产生同期独立船位和实际整水域标签。[固定准入规则](PROTOCOL_ZH.md) · [原 EB0C 实测](../finland_eb0c_partial_native_blind/RESULT_ZH.md)

使用原有普通公开目录缓存，可运行 `python -B check.py <公开目录缓存路径>` 复查。运行需要项目现有公开目录工具及 `requests`、`pyproj` 和 Shapely 2。[检查代码](check.py)
