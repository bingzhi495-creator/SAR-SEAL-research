# NOAA OMAO 逐秒船端定位与三个美国 IW 母片的交会核查

从 NOAA NCEI 的 OMAO 每日仪器档实读取 Nancy Foster 和 Pisces 的原始 `GPGGA` 记录。实际收到 **656,317 B**，两船各 3 次匿名精确 HTTP 206，每船内 ETag 一致。读取用于覆盖过境和前移五分钟对照，分别在 Houston 有 338 条、Savannah 有 363 条有效定位。有效记录的 NMEA 校验和通过，仪器与数据服务器时间差不超过 2 秒。匹配按 ASF 名义母片的公开开始、结束 UTC 和足迹。距足迹用母多边形的经纬度最近点近似，再换算为 WGS84 地表距离，适合判别数百公里的排除。[NOAA Nancy Foster 日档](https://www.ncei.noaa.gov/data/oceans/omao/DAILY/NF/2024/10/03/) · [NOAA Pisces 日档](https://www.ncei.noaa.gov/data/oceans/omao/DAILY/PI/2025/01/02/) · [逐项回执](receipt.json)

|母片与船端档|实际过境有效定位|落入母片|最近约距|前移五分钟有效定位／落入|
|---|---:|---:|---:|---:|
|Savannah F81F，2024‑10‑03，Nancy Foster|32|0|965.175 km|32／0|
|Savannah 6F0B，2024‑10‑03，同一船舶|32|0|868.868 km|32／0|
|Houston 056F，2025‑01‑02，Pisces|32|0|2,271.552 km|32／0|

这两艘 NOAA 民用科研船在雷达过境时都存在有效的自治导航记录，位置远离相应母片。两片 Savannah 属于同次过境，两港既有证据仍只有官方卫星目录与独立船位核查。本轮读取卫星回波 0 B，未建立船舶阳性、漏检或水域误报分母。未保存逐点位置。可通过 `python -B check.py` 重跑。[Savannah 母片核查](../us_2024_iw_point_admission/RESULT_ZH.md) · [Houston 母片核查](../houston_056f_exact_grd_pair/RESULT_ZH.md) · [准入协议](PROTOCOL_ZH.md) · [复现代码](check.py)
