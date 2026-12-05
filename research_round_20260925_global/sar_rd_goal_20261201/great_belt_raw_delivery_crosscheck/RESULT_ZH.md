# 大贝尔特 01CF 的原始档案身份和匿名交付核验

2025 年 11 月 22 日晚间过境的主片 `01CF` 与后续片 `92CD` 均有独立的 NASA 科学数据和 ISO XML 目录记录。主片已取得按相机文件时刻对齐的候选，后续实读发现相机曝光同步仍待核验。这次从该主片的 NASA、CREODIAS 及 ESA Φ-lab 发布入口核对科学原件、按文件读取和公开镜像，实读原始回波为 **0 B**。CREODIAS 公共目录已给出正常授权后可先获取的三个小组件，合计 **1,372,385 B**。[候选图像时钟复核](../great_belt_camera_frame_validation/RESULT_ZH.md) · [本次响应收据](receipt.json)

## 产品身份和交付方式

| 切片 | Sentinel‑1A 采集 UTC | NASA ASF 科学 RAW ZIP | NASA ASF ISO XML |
| --- | --- | --- | --- |
| 01CF | 16:53:11–16:53:43 | [G3876521720‑ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3876521720-ASF.html) | [G3876531610‑ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3876531610-ASF.html) |
| 92CD | 16:53:36–16:54:08 | [G3876500033‑ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3876500033-ASF.html) | [G3876507332‑ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3876507332-ASF.html) |

两条科学记录归属 `C1214470561-ASF`，两条 ISO XML 归属 `C1214470532-ASF`。在 CMR 以两个精确 `producer_granule_id` 分别匿名查询，每次得到一对科学和元数据条目。01CF 科学 ZIP 的匿名请求返回 ASF HTTP 307，再由 Sentinel 下载服务 HTTP 302 指向 NASA Earthdata 登录。其配套 ASF S3 HTTPS 无账号请求返回 HTTP 403。92CD 只核对目录身份。[NASA ASF 馆藏与产品级别](https://cmr.earthdata.nasa.gov/search/site/collections/directory/ASF/gov.nasa.eosdis) · [ASF 正常数据访问](https://docs.asf.alaska.edu/api/basics/)

CREODIAS 01CF 的公开记录 ID 是 `ececc5b1-24e1-49ba-afbe-2acdf0c43ed7`，与 CDSE 一致。目录给出唯一的 `Extracted` 位置，状态在线，标示 **1,656,421,345 B**，`Assets` 列表为空。整包请求经其公共地址 HTTP 301 跳转后返回 401。匿名列根节点和文件名都成功，实际读各组件的匿名请求同样返回 401。[CREODIAS 目录及节点规范](https://creodias.docs.cloudferro.com/en/latest/eodata/EOData-Catalogue-API-Manual-on-Creodias.html) · [CDSE 正常下载](https://documentation.dataspace.copernicus.eu/APIs/OData.html#product-download)

| 文件 | 目录字节数 | 匿名 64 字节请求 |
| --- | ---: | --- |
| `manifest.safe` | 17,427 | HTTP 401 |
| VV `-index.dat` | 1,944 | HTTP 401 |
| VV `-annot.dat` | 1,353,014 | HTTP 401 |
| VV 测量 `.dat` | 807,221,560 | HTTP 401 |

按 ESA 格式规定，目录长度分别相当于 54 条 36 B 索引记录、52,039 条 26 B 注释记录。获取前三个组件后可用包索引和逐包注释缩小同期岸基图像附近的实测字节范围。实际读包、子波束和配准仍待完成。归档目录提供的校验为 MD5 `a766ed3560acb5a50f7ce0a08e86ecf2` 和 BLAKE3 `6332c1c93b6b44e74cd4bf51300c37bfd95a948af068d3980ed2b8d70665555e`。收据里的 SHA‑256 仅对应本次匿名 API 响应的小体积字节。[ESA Level‑0 格式规范](https://sentiwiki.copernicus.eu/__attachments/1673968/S1PD.SP.00110.ATSR%20-%20Sentinel-1%20Level-0%20Product%20Format%20Specifications%202023%20-%203.1.pdf#page=79)

## 公开发布范围

ESA Φ-lab RFInject 的在线根目录返回 HTTP 200，完整单页共有 148 个条目及 **145 个 Zarr 父产品**。145 个名称与已登记的历史公开清单逐一相同。最新采集日期为 2025 年 8 月 25 日，本次查询范围内没有 2025 年 11 月 22 日或轨道 061993。EODC 的公共 STAC 集合也未列出 Sentinel‑1 Level‑0／RAW 集合。EODC 文档列出欧洲原始资料的 7 天滚动保留及凭据型下载，较早时段的资料可按其规定请求。[RFInject 公开桶](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [EODC 公共 STAC](https://stac.eodc.eu/api/v1/collections) · [EODC Sentinel 访问](https://www.docs.eodc.eu/how-to/sentinel-data-access.html)

`python -B check.py <原公开父产品名称 JSON> <输出 JSON>` 可复算。保留产品编号、公共路径、匿名响应状态、字节数和摘要。影像、波形、身份和报位均未落盘。
