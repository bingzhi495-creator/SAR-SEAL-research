# 拉韦纳两景 Sentinel‑1C 原始产品的实际访问和局部时间

2026 年 12 月 5 日的 Sentinel‑1C IW 产品 **D584** 和 **2BBA** 都有可匿名查询的官方原始产品目录、双极化文件名和声明体积。按官方节点做 256 字节有界请求，两景均实得 **0 字节科学回波**。NASA ASF 同次聚焦突发目录进一步约束了港区位置和时刻。本次未得到过境日的独立实到事件，新增正式可评分海面 **0 km²**。 [Copernicus 原始产品说明](https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html) · [D584 官方 CMR](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4440918625-ASF) · [2BBA 官方 CMR](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4440923701-ASF)

## 同次聚焦突发和两个原始母景

两景均为绝对轨道 010642、数据条带 015480。精确检查 NASA ASF 足迹后，**092624 IW1 的 VV、VH** 都覆盖 Porto Corsini 客运码头和前港入口两个固定代表点，公开聚焦时间完全相同，为 **16:57:40.733786–16:57:43.819176 UTC**。整个时间段落在两个原始母景的重叠时间内。两景不得重复作为两个独立事件。邻接 092625 的 VV、VH 返回于较宽区域查询，直接多边形校验发现该突发均不覆盖两个港点。未把聚焦突发时间当成某个船位的原始脉冲支持。 [IW1 VV](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4440976304-ASF) · [IW1 VH](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4440976299-ASF)

| CDSE 产品 | 官方声明的原生 VV / VH 文件字节 | 压缩产品声明字节 | 声明的压缩形式保留期终点 UTC |
| --- | ---: | ---: | --- |
| D584，eaadbcf6-1484-483b-a29c-cd7de0ce189c | 964,090,868 / 808,961,476 | 1,754,674,924 | 2027-01-04 17:32:48.572321 |
| 2BBA，cb54e83c-8ecd-4feb-b67f-6067e551bae7 | 864,758,704 / 859,616,740 | 1,694,104,435 | 2027-01-04 17:34:22.950806 |

两景的 CDSE、CREODIAS、EODC、ASF 和 SAFE 节点目录均返回 HTTP 200。CDSE 与 CREODIAS 给出相同 UUID 和对象目录。计入两个突发查询范围的同批目录及计划条带查询，合计 56,496 B 目录。三类实际文件访问结果如下。 [逐项回执](receipt.json)

- **CDSE。** 两景的 ZIP、VV、VH 共六次均返回 HTTP 401，各 96 B。
- **EODC。** 从准确 STAC 条目取两景的 VV、VH 资产地址，四次均返回 HTTP 401，各 53 B。
- **NASA ASF。** 两条正式 ZIP 从数据平台分别 HTTP 307 至公开文件主机，再各返回 HTTP 302 至 NASA Earthdata 的授权入口。重定向阶段均读到 0 B 未跟进授权地址。

因此共获得 788 B 访问错误正文与 0 B 科学对象。最近的前瞻条带 015641 在 2026 年 12 月 9 日 05:15:49–05:24:33 UTC 计划经过，CDSE 精确条带名查询 HTTP 200、50 B，返回 0 个已发 RAW 行。计划条带的总时段只用来定位下一次实际查询。 [既有计划复核](../ravenna_december_iw_prospective_join/RESULT_ZH.md)

## 同期行政参照和可行访问途径

公开 MNSW 按 ITRAN 港码查 12 月 5 日的实际到离港，两端均 HTTP 400、0 B，符合该接口实测短窗口。若 12 月 9 日计划产生实际局部采集，应在采集当日或次日完成对应日期请求。分钟级实际到离港和地点可给行政旁证，海面完整查全、实际泊位占用与原生支持仍分别需要核验。 [实际到离港服务说明及回看实测](../italy_mnsw_public_actual_port_call/RESULT_ZH.md)

CDSE 官方授权优先可按 SAFE 已发布的单文件入口读取一极化，或在目录给出的有效期前用标准 `$zip` 形式。授权下载和服务器是否支持小字节区间待实际验证。此轮没有排队下载或使用登录。复查运行 `python -B probe.py new_receipt.json`。仅保存目录、请求状态、长度、摘要和固定港口参考点。 [CDSE 单文件与压缩下载文档](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [ESA 原生打包保留说明](https://sentinels.copernicus.eu/web/sentinel/-/access-to-original-compressed-zipped-products-within-copernicus-data-space-ecosystem)
