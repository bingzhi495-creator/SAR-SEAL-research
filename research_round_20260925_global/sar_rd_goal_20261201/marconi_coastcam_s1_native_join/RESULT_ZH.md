# Cape Cod Marconi 岸机实拍首帧与 Sentinel‑1 RAW 同期核查

USGS CACO‑02 的正式档案实际可读。完整读取 9,101,359 B 的影像 UTC 索引，共 81,250 行，从中解析出两台相机在 2021、2023、2024 年的 16,212 条首帧记录。文件名 Unix 时间与表内 UTC 均逐条核对一致，官方另行提供的两张 2024‑06‑12 14:12:00 UTC 首帧 JPEG 均完整解码为 2,448×2,048。公开校准清单分别列有相机内参和外参测量文件。 [USGS 数据发布](https://doi.org/10.5066/P17OF3UP) · [影像清单](https://www.sciencebase.gov/catalog/item/67a4c1c8d34e63325c2b7a01) · [标定清单](https://www.sciencebase.gov/catalog/item/67a4c0c3d34e63325c2b79fa)

| 年份 | C1 首帧 | C2 首帧 | 覆盖岸机参考点的 ASF IW RAW |
| --- | ---: | ---: | ---: |
| 2021 | 1,735 | 1,744 | 30（S1A 10、S1B 20） |
| 2023 | 3,149 | 3,147 | 15（S1A） |
| 2024 | 3,225 | 3,212 | 21（S1A） |

全部 66 条同区域 IW 原始产品在 UTC 采集首尾各扩 180 秒后，均无 USGS 首帧落入。其中最近的是 2021‑03‑30 `6A3A` 和 2021‑04‑11 `1A8B`，各距同日 22:30:00 UTC 首帧 298 秒。实际匿名范围读取两条 RAW 的官方下载路径，均经 307、302 到达 Earthdata 的 401 响应，末端只有 27 B 文本，已读原始测量 0 字节。 [6A3A 官方元数据](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2028375321-ASF) · [1A8B 官方元数据](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2033189010-ASF) · [聚合回执](receipt.json)

USGS 说明通常一次录制 17 分钟。首次曝光的偏差不能用于排除录制期内存在共时帧，但已检索的资料只确认快照及由录制计算的时间产品，未取得这两次过境时刻的逐帧原视频。时间平均及亮度极值图无法确定相关时刻的船位。此次未做岸机水域投影或注释船舶，新增正式评分面积和同期逐船参考均为 0。 [USGS 影像元数据](https://cmgds.marine.usgs.gov/catalog/whcmsc/SB_data_release/DR_P17OF3UP/CACO02_imagery_metadata.html)

`python -B verify.py` 检查固定回执。`python -B study.py` 通过开放目录复算，读取 CSV 与两张对照 JPEG 后只输出范围和聚合值。本目录不保存源图及逐帧档。 [复算源码](study.py)
