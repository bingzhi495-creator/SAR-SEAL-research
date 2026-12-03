# Barcelona Level‑0 匿名交付与分文件入口

Barcelona 2024-12-31 的同次 Sentinel‑1A Level‑0 产品在 Copernicus、CREODIAS 和 NASA ASF 均有可核验的公开目录记录。本次没有找到能匿名交付该景相位数据的已验证入口。上一轮确定的港区民船参考仍可用于该景后续样本配对，首选 IW1 子孔径有 41 艘去重的较紧参考，目录 UTC 窗内直接报位 7 艘。 [已核验的 AIS 结果](../expanded_independent_barcelona/RESULT_ZH.md)

| 来源 | 本轮核查结果 |
| --- | --- |
| Copernicus CDSE OData | HTTP 200。`Locations` 两条均为同一 UUID、同一路径、同一交付链接的 `Extracted` 记录，标记在线，长度 1,611,962,707 字节。默认 S3 与公开文档列出的 Amsterdam S3 对同一个 VV 包索引均 HEAD 403。原整包匿名交付为 401。 |
| CREODIAS OData | HTTP 200。UUID 和归档路径与 CDSE 一致，两条 `Extracted` 记录对应同一交付链接。CloudFerro 对同一 VV 包索引 HEAD 403。 |
| NASA ASF CMR | HTTP 200。按精确源产品号查到 RAW `G3353591962-ASF` 和独立 ISO 元数据 `G3353594509-ASF`。RAW 指向 ASF HTTPS 与 NASA S3 入口。该 ISO 文件的匿名 HEAD 返回 403，公开 CMR JSON 仍可取。 |
| ESA Φ-lab RFInject | 已核验的本地公开目录快照共 145 个父产品。同日、同轨道和采集号均无匹配。实时目录树查验连接超时。 |
| AWS Sentinel‑1 及 CDSE STAC | 前者公开目录为 GRD，后者文档列出的 Sentinel‑1 集合为拼接、GRD 和 SLC。此景 Level‑0 的身份来自 OData/CMR。 |

[CDSE 归档及文件级访问](https://documentation.dataspace.copernicus.eu/APIs/S3.html) · [CREODIAS 归档访问](https://creodias.eu/eobased-services/data-access/) · [ASF 登录和交付](https://asf.alaska.edu/services/) · [RFInject 公开范围](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [AWS Sentinel‑1 产品定义](https://registry.opendata.aws/sentinel-1/) · [CDSE STAC 集合](https://documentation.dataspace.copernicus.eu/APIs/STAC.html)

## 正式访问后的最小组件

用官方 CDSE S3 对应 UUID `13eb4ce9-18bc-45f3-bcc6-0b960c3428bd` 的已解包目录，先取得 `manifest.safe`、VV `-index.dat` 和 VV `-annot.dat`。三个文件的官方目录长度合计 **1,369,800 B**。相应 VV 测量对象为 810,394,300 B，后续可根据实得索引确认需要的范围。浏览器可以通过文件级入口核对组件，S3 可用于受权的单对象访问。 [本景官方文件清单](../expanded_independent_barcelona/raw_nodes.json) · [CDSE Browser 文件级访问说明](https://documentation.dataspace.copernicus.eu/Applications/Browser.html)

ESA 格式规范 §3.3.1.1.3 和 §3.3.1.1.4 分别规定 26 B 注释记录和 36 B 块索引记录，采用大端二进制。索引含块起始采样 UTC、时间和长度字段、包序号偏移、绝对字节偏移及可变长度标志。注释按源包顺序给出采样时间、下传时间、包长度字段和缺帧及 CRC 状态。按目录长度整除推算，本景 VV 应有 53 份索引记录和 51,941 份注释记录。正式读取后，以索引锚点和包头核对注释长度口径、极化、IW1 子波束、精确时钟和缺包状态，再把目标时间窗落实为测量对象的字节区间。当前仅确立组件及其格式，实际交付、单次子孔径可读宽度和真实 RD 可搜水域均未测。 [ESA Level‑0 格式规范](https://sentiwiki.copernicus.eu/__attachments/1673968/S1PD.SP.00110.ATSR%20-%20Sentinel-1%20Level-0%20Product%20Format%20Specifications%202023%20-%203.1.pdf#page=79) · [SentiWiki Level‑0 字节序](https://sentiwiki.copernicus.eu/web/s1-products)

若先行核对同链处理，可沿用尚未评分的 Newark 2025-09-21 CPHD。官方对象 HEAD 200，长度 22,941,443,720 B，并标明 `Accept-Ranges: bytes`。已有元数据方案预计中央 64 条相位历史各取 2,048 点，合计 1 MiB。此前名义港区参考只有 1 艘中心前后 30 秒报位，适合限定流量的管线核对，尚未达密集参照准入。 [Newark 元数据及参考回执](../unscored_short_cphd_reference/RESULT_ZH.md) · [Umbra 官方条目](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/98e6efff-2fe1-4603-848d-7fb4599cd8d9/2025-09-21-02-56-57_UMBRA-08/2025-09-21-02-56-57_UMBRA-08.stac.v2.json)
