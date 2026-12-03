# 查尔斯顿海面掩膜的 USGS 官方获取备选

在 NOAA 海图路线出现网络与解析失败时，另用 USGS The National Map 的 NHDPlus HR 面要素服务验证了可查询的水域几何。检索框为 WGS84 经度 −80.13 至 −79.72、纬度 32.66 至 32.95。先取得相交对象清单，再核对各页要素身份。类别 445 海域 13 个，类别 460 河流面 35 个。实际几何页共读取 3,610,138 字节，所有页均未报告截断。操作只保留匿名统计，没有输出要素坐标或下载雷达、AIS。 [USGS 官方水系服务](https://www.usgs.gov/national-hydrography/access-national-hydrography-products) · [面要素层](https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/8) · [聚合回执](result.json)

本次仅筛海域和河流面的官方分类。瓦片内各要素先裁到指定框，再求并集，按 WGS84 / UTM 17N 计算面积。并集为 251.298 km²，内缩 20 m 为 223.489 km²。请求以 0.00003° 为几何简化参数，约 3 m，用作预筛尺度。最初请求未简化的几何时，单页超过预定传输上限；已用六对象分组、服务端简化解决。当地真实雷达视场交集、AIS 参照和可评分水域仍待独立检查。 [Esri 服务参数](https://developers.arcgis.com/rest/services-reference/enterprise/query-map-service-layer/) · [复查源码](water_access.py) · [二次核对](verification.json)
