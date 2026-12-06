# 两个 VIIRS 几何候选的匿名像元交付检查

以 NASA CMR 的正面目录候选逐粒度查询官方 `data#` NetCDF 链接和 OPeNDAP 服务链接。对每个 NetCDF 请求 `Range: bytes=0-0`，沿公开重定向跟随至服务终点。NOAA‑20 在 2019-06-10 与 RFInject 2BCB 的候选、Suomi NPP 在 2021-04-02 与 RFInject 8E49 的候选均为 **302 → 401**，终点是 NASA Earthdata 登录服务，没有 Content-Range。将各自官方 OPeNDAP 表单换成同端点的 `.dds` 描述请求，两条链均为 **302 → 302 → 200**，终点仍是 Earthdata 登录服务，内容类型均为 HTML。没有取得 NetCDF 科学字节或 OPeNDAP 数据集描述。后续读取需要产品发布方正常授权或另一个合法公开入口。 [地理候选清单](RESULT_ZH.md) · [NOAA‑20 原始记录](https://cmr.earthdata.nasa.gov/search/concepts/G2123607335-LAADS.html) · [Suomi NPP 原始记录](https://cmr.earthdata.nasa.gov/search/concepts/G2127687029-LAADS.html)

| RAW 后缀 | 地理定位粒度 | NetCDF 路径的匿名状态 | OPeNDAP 描述的匿名状态 |
| --- | --- | --- | --- |
| 2BCB | VJ103DNB.A2019161.0524.021.2021049110548.nc | 302／401 | 302／302／200，HTML |
| 8E49 | VNP03DNB.A2021092.0424.002.2021127064235.nc | 302／401 | 302／302／200，HTML |

未读取影像像元或逐行观测时间。两个候选仍仅表示卫星目录多边形和时间包络相交，新增正式评分海面 **0 km²**。
