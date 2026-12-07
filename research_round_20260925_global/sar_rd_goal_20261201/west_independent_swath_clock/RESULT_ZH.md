# 西非未关联报警的独立光学、夜光和热红外时钟核验

对西非 2020 年 8 月 24 日和 9 月 10 日的两次开发过境，新增核对 NASA 约翰逊航天中心配准照片、Suomi NPP／NOAA‑20 VIIRS 夜光、Terra／Aqua MODIS、Sentinel‑3 OLCI／SLSTR 的实际目录。雷达时段向前后各扩 15 分钟，**两个母景均没有可配对的 VIIRS、MODIS 或 Sentinel‑3 图幅**。NASA 配准照片子集在两次雷达时段前后 24 小时内也没有精确名义足迹相交。本轮没有为任何未关联报警新增身份。 [NASA CMR 源母景](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G1939428191-ASF) · [匿名回执](receipt.json)

| 雷达母景 | 原 133／207 点未关联 | 同 UTC 日正面积叠合的独立产品条目 | 最近图幅的目录时间差 | 近时正面积叠合 |
| --- | ---: | ---: | --- | ---: |
| 8 月 24 日，05:21:55.218–05:22:25.032 UTC | 21 | 14 | NOAA‑20 夜光早 14,275.218 秒 | 0 |
| 9 月 10 日，05:30:04.918–05:30:34.736 UTC | 156 | 18 | Suomi NPP 夜光早 12,964.918 秒 | 0 |

整日对照共返回 34 个目录条目，32 个通过官方母足迹正面积交验。NASA 的配准照片查询跨两区共读 5 个地图瓦片，均完整返回，包括分区交界的空瓦片。光学日内观测、夜光或热红外目录足迹不能代替逐位置曝光时钟、清晰像元和逐船查全。该通道尤其不能用无光点判定空海。登记的 177 个未关联报警仍保留原身份状态。 [NASA 公开照片地图](https://eol.jsc.nasa.gov/ExplorePhotos/) · [LAADS 夜光与热红外产品入口](https://cmr.earthdata.nasa.gov/search/site/collections/directory/LAADS/gov.nasa.eosdis) · [Copernicus Sentinel‑3 产品说明](https://documentation.dataspace.copernicus.eu/Data/Sentinel3.html)

原报警位置可在普通发布复算路径中只在内存重建。由于此次没有合格同期外证，代码只读取公开母景和匿名旧角色计数，未重建或输出逐报警位置。NASA 和 Copernicus 目录、航天员照片瓦片总实读 **112,211 B**。无科学像元、无新增原始回波、无正式评分面积。`python -B study.py OUTPUT_JSON` 可复算，回执保留完整产品编号、计数及响应指纹。 [位置复现的既有证明](../west_september_nautical_reference/RESULT_ZH.md) · [源码](study.py)
