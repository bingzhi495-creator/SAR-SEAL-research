# BA1E 同校准量的行偏移消融

使用完全相同的 5 个校准裁片、4 个连续拟合参数和 6 个留验裁片后，加入预先固定的 −50 像素方位行偏移，使 5 个可匹配裁片的配准误差中位数从 **419.3 米降至 22.6 米**。5 个裁片的误差逐一降低，另 1 个保持无有效参考匹配。距离以同次 RTC 的双极化匹配中心为参照。 [DSSDD 数据论文](https://doi.org/10.3390/s21248478) · [同次 RTC 目录](https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/S1A_IW_GRDH_1SDV_20210326T095454_20210326T095519_037168_046065_rtc)

| BA1E 留验裁片 | 大裁块行 | 同 5 控制、无阶跃 | 同 5 控制、固定 −50 px |
|---|---:|---:|---:|
| 000347 | 1 | 59.1 m | 16.2 m |
| 000337 | 0 | 无有效参考匹配 | 无有效参考匹配 |
| 000351 | 1 | 310.8 m | 22.6 m |
| 000362 | 2 | 419.3 m | 15.3 m |
| 000365 | 3 | 872.6 m | 24.2 m |
| 000390 | 5 | 2,613.3 m | 64.5 m |
| 5 个可匹配裁片的中位数 | | 419.3 m | 22.6 m |

两模型以相同的 5 个双极化中心拟合斜距与零多普勒时间，分别各有两项连续系数。阶跃值来自此前探索集，留验前已固定。此次复用已通过匹配的参考中心，专门比较定位变换，因此不用于估计各模型搜图的召回率。此前的 712.2 米中位数采用 2 个控制点，研究阶跃的增益应采用本表同 5 个控制点的结果。5 个匹配成功的留验裁片全部位于首个大裁块行之后，首行的匹配失败仍限制相关结论。 [ASF 公开精密轨道](https://s1-orbits.s3.us-west-2.amazonaws.com/README.html) · [Sentinel‑1 地理编码指南](https://sentinels.copernicus.eu/documents/247904/1653442/Guide-to-Sentinel-1-Geocoding.pdf)

## 同次 RAW 的公开数据匹配

NASA CMR 在相同绝对轨道 37168 和 datatake 046065 下的三个 Level‑0 科学产品与 BA1E 的时间区间分别重叠 5、27、5 秒，后缀为 02B4、7EF8、A021。按 NASA 产品的确切起止时间、轨道、datatake 和两种极化，直接查 ESA Φ-lab RFInject 桶的六个目录前缀，均返回 HTTP 200 与空列表。作者示例中已发布的一景作为阳性对照，同一目录接口返回 37 项，包括根 zarr.json。此公开桶中无法取得这三段的同次波形。本轮新下载的影像和波形均为零，新计入原生 RD 评分的面积为零。 [NASA CMR 科学产品目录](https://cmr.earthdata.nasa.gov/search/granules.json) · [ESA Φ-lab RFInject 数据桶](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [作者的桶目录接口说明](https://github.com/sirbastiano/rfinject-utils#bucket-native-data-access)

## 复现

```text
python -B equal_control_compare.py PREVIOUS_MASKED_CONTROL_JSON SHARED_GEOMETRY_RESULT_DIRECTORY equal_control_compare.json
python -B check_exact_rfinject.py check_exact_rfinject.json
```

第一个命令复用上一轮的 dssdd_crop_geo_tiepoints/refined_masked.json 和 dssdd_third_geo_control 目录，使用同一公开轨道并核查原阶跃结果可以复现。第二个命令只查 NASA 和 ESA 的公开目录。结果 JSON 包含普通证据的哈希和数值摘要。

