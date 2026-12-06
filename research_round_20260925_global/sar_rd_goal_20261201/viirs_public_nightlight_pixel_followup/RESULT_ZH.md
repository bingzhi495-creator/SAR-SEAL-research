# 8E49 的公开 VIIRS 科学像元与 2BCB 的可用性复核

世界银行 Light Every Night 在公开 S3 提供 Suomi NPP 的逐轨段辐亮度、掩膜与 COG 地理参考。2021 年 4 月 2 日 8E49 对应轨道 48859 的重网格产品时段为 **04:22:18.9–04:27:57.5 UTC**，与 Sentinel‑1B RAW 目录时段 **04:23:14–04:23:46 UTC** 重合。影像侧边数据的公开几何覆盖 RAW 名义海面。相邻同轨段也读到真实 TIFF，公开多边形与此次 RAW 无交会。World Bank 产品不同于先前 NASA CMR 的 04:24 六分钟分块，此次读取使用世界银行发布的重网格产品。 [World Bank 产品及质量位说明](https://worldbank.github.io/OpenNightLights/wb-light-every-night-readme.html) · [既有 NASA 目录交会](../rfinject_viirs_dnb_nominal_admission/RESULT_ZH.md)

两层各以 **5 个**全分辨率瓦片完成 HTTP 206 精确字节读取和 LZW 解码。对同一 COG 网格上位于名义 RAW 海面内的 **51,636 个**格点中心，**3,376 个**有有效辐亮度且无 No Data 标记，全部是官方 `VIIRS_DAY_NIGHT_TERM=0`（白天）。**48,260 个**有 No Data 标记，不能使用其照明码。有效夜间格点为 **0**。因此实读部分的白天观测不能提供 VBD 夜间船灯候选，未覆盖处仍未知。科学读取量为三个 131,072 B TIFF 前缀和 269,945 B 压缩瓦片，共 **663,161 B**。未恢复逐行时间，未提取船舶观测，新增正式可评分海面 **0 km²**。 [实际读取和逐瓦片匿名校验](receipt.json)

世界银行完整根目录公开列出 NOAA‑20 的月前缀自 **2023‑06** 起，2019‑06 的 NOAA‑20 同版本路径匿名列出零条。本次服务器覆盖记录仅针对该世界银行公开桶。EOG 标注最终版的官方说明是 CC BY 4.0，本次两个目标日、官方示例和发射前日的匿名最终版路径都被导向登录表单，未取得任何原始或处理后 VBD 行。由于文件请求在登录层截获，不能确认示例或目标文件在后台是否存在。 [EOG VBD 产品与取得方式](https://eogdata.mines.edu/products/vbd/) · [既有官方读取状态](../rfinject_viirs_dnb_nominal_admission/DATA_ACCESS_ZH.md)

`python -B study.py ORDINARY_CATALOGUE_CACHE receipt.json` 需要 curl、NumPy、Shapely、tifffile 及 LZW 解码支持的 imagecodecs。限长读取只用公开普通目录，不输出单个像元或坐标。 [复算代码](study.py) · [聚合回执](receipt.json)
