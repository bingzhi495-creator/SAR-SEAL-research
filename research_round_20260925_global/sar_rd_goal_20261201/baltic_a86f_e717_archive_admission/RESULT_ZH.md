# A86F 原始切片与 E717 聚焦图的配对及匿名读取

E717 的公开生产清单实读为 HTTP 200，共 24,532 字节，明确列出 Level‑0 原始切片 A86F。两者同为 Sentinel‑1A IW、绝对轨道 056269、数据带 06E3F0。CDSE 记录 A86F 的 UTC 范围为 05:08:13.229271–05:08:45.629204，E717 为 05:08:16.927968–05:08:41.926336，E717 的整个产品时段落在 A86F 内。ASF 的毫秒记录重叠 24.999 秒。相邻 44A7 与 E717 的 CDSE 产品时段重叠约 3.697 秒。生产清单确立 A86F 与 E717 的切片级配对。 [E717 生产清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/S1A_IW_GRDH_1SDV_20241026T050816_20241026T050841_056269_06E3F0_E717/manifest.safe) · [ASF A86F 目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3275890808-ASF) · [ASF E717 目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3275932788-ASF)

| 匿名实测入口 | A86F 结果 |
| --- | --- |
| ESA Φ-lab RFInject | 桶根返回 145 个 Zarr，只列出同日期或数据带的 44A7 VV。A86F 两种极化的具体目录都为空，两个 burst_0 回波头均为 HTTP 404。44A7 VV 回波头经公开重定向为 200，数组形状 588 × 24,072，类型为 complex64。 |
| ASF | A86F 的 ZIP 和 ISO 元数据入口先返回 307 至 ASF，随后都返回 302 至 NASA Earthdata 登录。未跟进入登录页。 |
| Copernicus Data Space | 产品及 SAFE 文件目录可匿名返回 200，明确列出 VV 与 VH 各自的 DAT、索引、注记。匿名产品下载、ZIP 与两个极化 DAT 的单字节范围请求均返回 401。 |

因此 A86F 与 E717 具备更直接的原始切片谱系，现有匿名入口未取得 A86F 回波。44A7 与 E717 的局部对照仍按原空间范围和钟差记录。此次未读取回波或生成 RD，逐脉冲与聚焦像元的对应关系待验证，新增可评分面积为 0 km²。 [匿名请求回执](receipt.json) · [RFInject 桶接口说明](https://github.com/sirbastiano/rfinject-utils#bucket-native-data-access) · [CDSE 档案说明](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1)

运行 `python -B verify.py` 可离线检查结论与回执的一致性。安装 requests 后运行 `python -B probe.py` 可在同一目录重新发起限量匿名请求。大文件仅请求 HTTP 首部，网关状态随档案配置变化。