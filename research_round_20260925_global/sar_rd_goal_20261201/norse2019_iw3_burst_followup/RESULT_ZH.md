# NORSE2019 C3A7 的突发时刻及同源影像复核

## 原始回波和复数 SLC 交付

C3A7 的 ASF 科学 ZIP 入口对匿名小范围 GET 返回 307，转到 ASF Sentinel‑1 正式交付域。该域相同的小范围 GET 返回 302 至 NASA Earthdata 登录入口。HEAD 返回 303 至对象分发域。记录只保留主机与 HTTP 状态，未跟随 HEAD 的分发地址。没有收到 ZIP 或测量内容。 [ASF C3A7 科学产品](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G1618568750-ASF)

针对同次 SLC 5C2B 的 IW3 VV 第 6 个索引（零起算），ASF 突发 XML 和 TIFF 请求均返回 307 至 ASF 认证入口。Copernicus 上从同一突发元数据定位到的 SLC XML，按正式 OData 节点文件地址读取返回 401，公开对象网关读取返回 403。原生 RD、复数 SLC 像元及逐像素 SLC 标注尚未读取。 [ASF 突发文件 API 及登录要求](https://sentinel1-burst-documentation.asf.alaska.edu/#authorization) · [CDSE 产品节点与数据交付](https://documentation.dataspace.copernicus.eu/APIs/OData.html#listing-product-nodes)

## 独立 GPS 与子幅目录观测时窗

ASF 的窄时间地理查询共返回 84 条突发目录记录。按 VV 与上一轮独立 GPS 点的地理覆盖筛选，只得到 **IW3、相对突发 15753**。Copernicus 对同一 SLC、同一突发号、VV 的查询返回 IW1、IW2、IW3 三条，只有 IW3 的地理足迹包含该点。CDSE 条目的平台字段和原始 SLC 文件名均标为 S1B；条目展示名开头的 S1A 未用于产品绑定。

| 时标 | UTC |
|---|---|
| 上一轮产品窗内的独立 GPS | 06:03:36.100000 |
| ASF、CDSE 聚焦零多普勒首行 | 06:03:54.875086 |
| CDSE 突发观测区间 | 06:03:56.036000–06:03:56.940605 |
| ASF 突发目录区间 | 06:03:56.036–06:03:59.170 |
| 同一名义足迹内下一条独立 GPS | 06:12:22.200000 |

重读作者完整 GPS 文件，两种突发时窗内均有 **0 条**足迹内的独立 GPS。最近前一条早于 CDSE 观测起点 **19.936 秒**，后一条晚于观测结束 **505.259395 秒**，前后定位记录相距 526.100 秒。两个目录的突发观测起点和聚焦首行相符，结束字段不同。这里比较的是公开突发级目录时标，具体像元的零多普勒时刻和原生距离门仍待核验。 [ASF 突发 G3053716978](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3053716978-ASF) · [CDSE IW3 突发记录](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts(de671dc4-6312-4b39-b3c2-9413cd517c1a)) · [MET Norway GPS 原档案](https://zenodo.org/records/3898556)

## 同源公开聚焦强度实测

匿名实读 GRD EEAF 的 SAFE 清单，生产来源明确列出 C3A7 原始母产品。按公开 GeoTIFF 控制点把较早的 GPS 位置近似投到原分辨率 VV 强度图，读取该处 21×21 的固定窗口。两个 TIFF 块和文件头共读 **1,983,603 字节**，441 个像元均有有效的实测非零值。窗口定位只用地理控制点插值，未做独立配准或同期船体判读。GRD 强度可复核，观测时刻的船位与回波对应仍缺证据。 [GRD EEAF 生产清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2019/6/12/IW/DV/S1B_IW_GRDH_1SDV_20190612T060339_20190612T060404_016659_01F5A8_EEAF/manifest.safe)

此次确认了同源公开 GRD 聚焦强度的可读性，并将此前产品级独立定位候选的适用范围限定为目录上下文。新增 **0 条突发同期船位、0 个可评分原生 RD 区域**。

复现用 `python -B probe.py <输出 JSON>`，需要 Python 3.10+、requests、NumPy、SciPy、Shapely 和 tifffile。脚本复用前一归档的公开 GPS 解析。正式运行读取约 3.01 MB，未保存船位行、像素、原始回波或完整重定向地址。
