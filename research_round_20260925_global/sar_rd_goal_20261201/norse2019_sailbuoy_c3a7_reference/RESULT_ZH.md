# NORSE2019 独立帆航观测艇与 Sentinel‑1 IW 原始母景核查

后续复核已精确到 IW3 第 15753 号突发。两套目录的该突发观测时窗内均无足迹内实测 GPS。下文的目录级 RAW 交集保留为产品查找依据。 [突发级复核与同源 GRD 实读](../norse2019_iw3_burst_followup/RESULT_ZH.md)

## 同期记录

挪威气象研究所公开的 NORSE2019 试验归档含自主帆航海洋观测艇 SailBuoy 的实测 GPS。匿名实读完整 `GPRMC2.txt`，775,094 字节，共解析 11,820 条数值记录，8,460 条落在用于校验解析的北海检索框内。源表的半球字段为空，按论文北海试验地理位置采用北纬、东经，度分换算为 WGS84。用 GPRMC 的日期和时刻列组合为 UTC。未使用同档案所涉其他漂流标记、油膜掩膜或 AIS 作为船舶标注。 [MET Norway 原始定位档案，CC BY 4.0](https://zenodo.org/records/3898556) · [试验论文图 1–4](https://doi.org/10.1029/2020JC016499)

**2019‑06‑12 06:03:36.100 UTC** 的一条独立艇位落在科学 RAW 产品 C3A7 的起止时刻和 NASA ASF、Copernicus 两套目录的名义足迹内。该点晚于 Copernicus RAW 产品起始 **0.668 秒**，早于产品结束 **31.731 秒**，距名义产品边界约 **12.9 km**。在此完整产品时间段前后各扩两分钟，同一名义足迹中有 60 个不同的 GPS 时刻，均来自同一平台。这里检验的是产品目录起止时间和二维地理范围。还没有核实所在方位突发或像素的真实照射时刻、斜距距离门、空间误差及 RD 响应。12.9 km 只表示局部度制换算后的名义足迹边界距离。 [Copernicus 科学 RAW 产品](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(660b7135-397e-52b1-b037-7e443d88f23d)) · [ASF 科学 RAW 元数据](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G1618568750-ASF)

## 处理链和交付

ASF 的科学 RAW C3A7、SLC 5C2B 与 GRD EEAF 同属卫星 S1B、绝对轨道 016659、datatake 01F5A8。艇位在两种 Level‑1 产品的名义空间足迹内。已匹配的 RAW 窗内 GPS 时刻早于 SLC 目录起时约 1.9 秒，不能据此认定 SLC 像素与独立艇位同期。 [SLC 科学产品](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G1618581577-ASF) · [GRD 科学产品](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G1618578056-ASF)

| C3A7 匿名读取路径 | 实际结果 |
|---|---|
| Copernicus OData 文件 | HTTP 401 |
| ASF DataPool 科学 ZIP | HTTP 307 至官方 Sentinel‑1 交付域，未跟随 |
| ESA RFInject 同次采集 VV Zarr 元数据 | HTTP 404 |

三个请求都未取得原始 ZIP 或测量字节。归档实测确立了一个真实的独立单艇和母景目录重叠候选。该艇是否产生可见雷达回波、是否可在原生 RD 中定位，均未验证。未新增可评分的原生 RD 海域，其他船舶及无船水域没有可用真值。

用 `python -B probe.py <输出 JSON>` 可重复上述有限匿名读取，依赖 Python 3.10+、requests 和 Shapely。公开产物保留数据哈希、两套目录的产品标识、时间差及聚合统计，未保存 GPS 位置行、图像、回波或重定向完整地址。
