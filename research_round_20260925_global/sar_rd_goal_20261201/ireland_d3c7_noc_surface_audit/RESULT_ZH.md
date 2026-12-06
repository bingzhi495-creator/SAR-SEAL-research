# 爱尔兰西岸 D3C7 的独立海洋平台位置复核

读取英国国家海洋中心的真实航行观测，核对 2024‑07‑13 Sentinel‑1 IW 科学母产品 D3C7。ASF 名义时间为 **18:23:26.092–18:23:58.491 UTC**。两项有当日数据的民用研究平台共返回 6,565 条观测，有 6,148 条标准位置有效，零条落入母产品足迹。直接采集时段内仅 Eltanin 有数据，六条位置均在场外且未带配套 GPS 字段记录。当前没有形成同期独立船舶标注。[ASF 科学母产品](https://cmr.earthdata.nasa.gov/search/concepts/G3157867652-ASF.umm_json) · [原始回波既有实读](../ireland_d3c7_reference/RESULT_ZH.md) · [匿名回执](receipt.json)

| 英国国家海洋中心公开对象 | 母时窗／两端各扩 180 秒／UTC 当日的实读数 | 在母足迹内的有效标准位置 | 数据范围 |
| --- | --- | --- | --- |
| ALR 4，BIO-Carbon | 0／2／808 | 0 | latitude、longitude 与 TIME_GPS 可读。经纬有值且有效的当日记录 405 条，当前字段不足以把它们逐条认定为重新测得的水面 GPS 位置。[发布方字段](https://linkedsystems.uk/erddap/info/ALR_4_649_R/index.html) |
| Eltanin，AtlantiS | 6／69／5,757 | 0 | 当日 5,743 条标准位置有效，另有 14 条记录同时带 GPS 时间和坐标，均在场外。较短两个时间窗内没有完整 GPS 字段记录。[发布方字段](https://linkedsystems.uk/erddap/info/Eltanin_660_R/index.html) |
| ALR 6，BIO-Carbon | 未知，两个查询均返回通用 404 页面 | 未知 | 发布方数据覆盖止于 2024‑06‑21 19:40:28 UTC，早于目标日期。通用 404 保留为访问结果。[发布方字段](https://linkedsystems.uk/erddap/info/ALR_6_650_R/index.html) |

对有记录的两组响应分别核对母时窗 UTC 和 CMR 名义足迹。GPS 计数要求同行具有 GPS 时间与有效经纬度。另保留 0–0.5 dbar 压力筛选计数作为近表层诊断。上述两个当日可读响应中没有满足该压力条件的记录。露出水面的状态和可探测尺寸仍需独立核验。

两个小型 ALR NetCDF 公开对象共读取 6,295,376 字节，核验 HDF5 文件标识与 SHA‑256。计算只留匿名计数与来源摘要，原始响应和逐行位置均在内存用毕。[BODC 公开文件索引与许可](https://linkedsystems.uk/erddap/info/Public_OG1_Data_001/index.html) · [复算代码](probe.py)

运行 python -B probe.py <新回执路径> 可复算官方位置接口。附加 --verify-hdf5 可重放两个 NetCDF 对象的完整范围核验。依赖 requests 和 shapely。此次未取得同次水面船舶参考、已测 RD 可搜索面积或检测成绩。
