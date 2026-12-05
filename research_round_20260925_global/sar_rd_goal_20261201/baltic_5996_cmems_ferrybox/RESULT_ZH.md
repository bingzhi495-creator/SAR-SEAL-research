# 波罗的海 5996 的 Copernicus Marine 船载观测核验

匿名实读 Copernicus Marine 发布的 **2025 年 7 月 34 个完整 FerryBox 月档**，核验同月 **290,715 条**有效时空记录。2025 年 7 月 24 日，5996 的第 25、31 组 ASF 目录轮廓内各有 **15、10 条**同日的合格实测定位，说明船载记录实际覆盖过两个海域。距离雷达采集最近的轮廓内记录却分别相差 **4 小时 10 分 19 秒**和 **8 小时 49 分 35 秒**。各组在实测脉冲时段内和前后扩 30、60、180 秒后，轮廓内均为 **0 条**。[Copernicus Marine 波罗的海现场观测，DOI 10.48670/moi-00032](https://doi.org/10.48670/moi-00032) · [原始回波时钟与条件范围](../baltic_5996_whole_water_steering/RESULTS_ZH.md) · [实读回执](receipt.json)

| 核验项 | 第 25 组 | 第 31 组 |
|---|---:|---:|
| 原始首末包时段 UTC | 05:00:18.804710 至 05:00:19.640511 | 05:00:24.321266 至 05:00:25.157066 |
| 当月轮廓内有效记录 | 420 | 290 |
| 当日轮廓内时刻、位置质量标志均为 1 或 2 的记录 | 15 | 10 |
| 首末包前后各 30 秒，档内有效记录／轮廓内 | 34／0 | 34／0 |
| 首末包前后各 60 秒，档内有效记录／轮廓内 | 37／0 | 38／0 |
| 首末包前后各 180 秒，档内有效记录／轮廓内 | 53／0 | 53／0 |
| 扩 180 秒时合格记录距轮廓的最小距离 | 119.79 km | 122.77 km |

卷宗目录在 `monthly/FB/202507/` 返回 34 个 NetCDF 对象，未分页。实收文件共 **6,657,209 B**，逐一核验目录声明长度，以 17 位有效数字导出浮点值并解析时间与经纬度，同时解析时间和位置质量标志。当天有 33 个文件给出 **10,071 条**有效时间和坐标，其中 **9,883 条**通过双质量标志。每组独立按首末包与 ASF 目录轮廓求交，近邻距离为局地平面近似。表中计数为观测记录，可以包含同一平台不同仪器的重复观测。[公开月目录元数据](https://stac.marine.copernicus.eu/metadata/INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032/cmems_obs-ins_bal_phybgcwav_mynrt_na_irr_202311--ext--monthly/dataset.stac.json) · [ASF 第 25 组](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3621647798-ASF) · [ASF 第 31 组](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3621643842-ASF)

此次检验覆盖这个官方发布路径下的整个月度 FerryBox 档。该档仅能说明配备相应传感器的平台及已发布的测量位置。它没有给出两组海面上实际船舶总数，3,153.75 km² 仍为条件搜索范围，正式独立评分保持空值。源数据署名为 EU Copernicus Marine Service Information。复算需要 Python、NumPy、Requests、Shapely 与 HDF5 `h5dump`。脚本临时读取 NetCDF 并删除对应临时文件，保存的只有公开出处、聚合数值和文件校验摘要。[产品许可及引用说明](https://data.marine.copernicus.eu/product/INSITU_BAL_PHYBGCWAV_DISCRETE_MYNRT_013_032/description) · [复算入口](read_cmems_ferrybox.py)
