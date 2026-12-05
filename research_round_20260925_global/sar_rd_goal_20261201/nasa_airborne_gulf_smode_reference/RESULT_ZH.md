# NASA 民用机载雷达与独立光学的同期性核查

2026-12-05 实测。墨西哥湾环境任务有真实公开的雷达与光学条带元数据和少量浏览图，最近的空间相交仍相隔 9.70 天。NASA S-MODE 有两个散射计与独立相机的名义同期窗口，官方科学文件要求登录。本轮没有得到可逐船确认的同期图像。Sentinel-1 IW 的整水域评价继续按原验收规则执行。

## 墨西哥湾 UAVSAR 与 AVIRIS

- NASA CMR 在 2010-06-20 至 06-26、经纬范围 95°W–85°W、27°N–31°N 的限定查询中完整返回 39 条 UAVSAR PolSAR 产品。产品记录的日期为 06-22、06-23、06-24，按飞行、数据次序及日期合并有 24 个物理采集。JPL 的 2010 年 AVIRIS KML 实际返回 558 个条目，区域内有 344 条带标称 UTC 和条带轮廓的记录。目录时间为分钟级。解析时有 9 条目录显示分钟为 60，程序滚动至下一小时并保留这个计数。分析范围始终依据条带与雷达足迹的空间关系。 [NASA/JPL 墨西哥湾任务](https://gulfoilspill.jpl.nasa.gov/) [JPL AVIRIS 历史入口](https://aviris.jpl.nasa.gov/dataportal/) [NASA 官方 PolSAR 目录](https://cmr.earthdata.nasa.gov/search/concepts/C4261555796-ASF.html)
- 按正式名义多边形求交，有 2,358 个雷达产品与光学条带的面积交集，按雷达物理采集合并后为 1,152 对。两种计数都没有同一 UTC 日期配对。最近一对标称重叠 21.39929 km²，相差 837,916 秒。雷达目录时间为 2010-06-23 22:37:44 UTC，光学为 2010-07-03 15:23 UTC。该 AVIRIS RGB 浏览图从 JPL 公开服务精确限读 4,096 字节，状态为 HTTP 206，解析出 828 × 4,751 像素的 JPEG。 [最接近的 UAVSAR 产品页](https://uavsar.jpl.nasa.gov/cgi-bin/product.pl?jobName=LAmrsh_22202_10054_002_100623_L090_CX_02) [对应光学条带的公开浏览图](https://aviris.jpl.nasa.gov/aviris_locator/y10_RGB/f100703t01p00r02_sc01_RGB.jpeg)
- 数值雷达 MLC 的公开链接收到 HTTP 302，指向 Earthdata 登录，科学字节读取为零。JPL 数据说明将 MLC、GRD、校准聚焦 SLC 与其他派生文件定义为标准发布产品。目录另列出 39 个 .dat 下载，官方规格将其定义为压缩 Stokes 矩阵。此取样范围内未找到公开的未聚焦回波。对取自同一成像链的复数数据，保留聚焦程度和坐标域的区别。 [UAVSAR PolSAR 格式](https://uavsar.jpl.nasa.gov/science/documents/polsar-format.html) [JPL SLC 分发说明](https://uavsar.jpl.nasa.gov/science/documents/request-SLC.html)

## S-MODE DopplerScatt 和独立 MASS 相机

NASA CMR 在 2021-10-22 19:03–20:05 UTC 返回 154 块 DopplerScatt L1B。按时间每 12 块取一，针对 13 个实际时间窗及其目录外包框查询同任务另一架飞机的 MASS 可见光。两个窗分别返回 110 条和 21 条帧元数据，雷达窗起点为 19:26:57 和 19:31:08 UTC。查询是名义外包框与时间交会，实测有效海面仍需传感器逐像元核验。对两个阳性窗口，每窗各取一个雷达科学文件与一个相机科学文件进行匿名字节段请求，四个请求均为 HTTP 302，止于官方登录跳转，未取得像元或相机画面。 [NASA S-MODE 任务](https://impact.earthdata.nasa.gov/casei/campaign/S-MODE) [DopplerScatt L1B 官方记录](https://podaac.jpl.nasa.gov/dataset/SMODE_L1_DOPPLERSCATT_V1) [MASS 可见光官方记录](https://podaac.jpl.nasa.gov/dataset/SMODE_L1_MASS_VISIBLE_V1)

DopplerScatt 是 Ka 波段海面散射计。其公开 L1B 产品记录地理定位的径向速度和后向散射量。这两个交会可以作为多传感器入场检索的阳性对照。实际帧的清晰度、船体身份、船舶数量与全覆盖程度均未核验。

使用 requests、Pillow、Shapely 2、pyproj 运行 `python -B probe.py` 可重测。记录保留公开来源、发回范围和哈希。没有存储原始图像、科学雷达阵列、船位或任何登录信息。


