# Houston 056F 官方原始归档的打包形式和匿名读取

Copernicus 通过精确产品名及 `$expand=Locations` 返回在线的 **056F**。发布记录是 2025‑01‑02 05:00:56.625775 UTC。返回两个位置条目，格式均为 **Extracted**，指向同一官方 SAFE 路径。该产品此次没有公布 **Compressed** 位置。官方说明确立了原生压缩包在目录发布后滚动保留一个月的机制。现有同次 785E 公开聚焦图、E15D SLC 和 NOAA 船位继续各自提供配准与参照信息。 [Copernicus RAW 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(9f8e6030-2ccd-4354-a634-29890faf92c9)) · [压缩归档说明](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1) · [同次数据链](../houston_056f_exact_grd_pair/RESULT_ZH.md)

| 官方读取路径 | 实测结果 |
|---|---|
| Copernicus 正式 `$zip` | HTTP 401 |
| CREODIAS 正式 `$zip` | HTTP 301 至普通官方 zipper 地址，再返回 401 |
| EO‑Lab 正式 `$zip` | 代理连接失败，未取得服务 HTTP 状态 |
| ESA RFInject 精确 056F VV Zarr 元数据 | HTTP 404 |
| ESA RFInject 精确 056F VH Zarr 元数据 | HTTP 404 |
| RFInject 已公开丹麦 C1E0 目录对照 | HTTP 200，列有回波 Zarr 元数据 |

RFInject 的两个精确路径本次都返回了可判定状态，补足此前连接超时的检查。请求限制为 256 字节范围。记录保留 HTTP 状态和实际读到的有界响应摘要。请求未继续进入登录入口，未取得 056F 原生回波。已知 Copernicus SAFE 文件成员及其长度可用于授权副本的后续核验。当前新增可评分原生 RD 海域 **0 km²**，整景目标尚未评分。 [CDSE 原始打包接口](https://documentation.dataspace.copernicus.eu/APIs/OData.html#compressed-product-download) · [CREODIAS 打包接口](https://creodias.docs.cloudferro.com/en/latest/eodata/EOData-Catalogue-API-Manual-on-Creodias.html) · [ESA RFInject](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

使用 `python -B probe.py <输出 JSON>` 可复核，需要 Python 3.10+ 和 requests。未保存原始文件、单船位置、图像或完整跳转地址。
