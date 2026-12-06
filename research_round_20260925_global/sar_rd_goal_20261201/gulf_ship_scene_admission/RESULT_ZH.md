# 墨西哥湾 SAR Ship Gulf 的同链原始回波准入

实读固定公开发布版的 **194 个聚焦 GRD 产品目录**，分布在 **67 个 UTC 日期、90 个轨道与 datatake 组合**。规则预先取排序五等距产品，在 NASA ASF 目录都核到时段重叠 25–28 秒的同次 Sentinel‑1A IW 双极化 RAW。五个原始对象的 256 B 匿名请求均转至 Earthdata 登录并返回 401，**取得的原始波形为零**。对应五日的 NOAA GeoParquet 均返回 206 并实读正确的 PAR1 文件头。未读船位行，未确定紧时间窗参考或可搜索面积。[公开聚焦资料](https://zenodo.org/records/21000650) · [NASA 原始产品目录](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html) · [NOAA 2024](https://www.fisheries.noaa.gov/inport/item/73064)

| 分层样例 UTC 日期 | ASF Level-0 尾号 | 名义重叠 | 匿名波形 | NOAA 当日文件头 |
| --- | --- | ---: | --- | --- |
| 2024-08-11 | E02A | 25 s | 登录 | 206／PAR1 |
| 2024-09-16 | D801 | 28 s | 登录 | 206／PAR1 |
| 2024-10-22 | 3179 | 25 s | 登录 | 206／PAR1 |
| 2024-11-22 | 7A4E | 25 s | 登录 | 206／PAR1 |
| 2024-12-26 | 03BF | 25 s | 登录 | 206／PAR1 |

完整 RFInject 目录唯一共用 datatake 是 056879／06FC24。三张聚焦图最后一景结束于 00:35:19，公开原始切片从 00:40:40 起，最近仍差 **321 秒**。三对时段均不重叠。这也复现了该 RFInject 公开切片落在北部内陆的原核验，不能为墨西哥湾这一配对提供真实回波。[实时公开回波库](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [此前内陆位置核查](../us_2024_iw_point_admission/RESULT_ZH.md)

作者裁片以距采集前后最多 10 分钟的 AIS 报位为中心。它提供筛景信息和船型资料，未直接确认整景的同期船位分母、未报位的民船或真实误报。五个分层样例确认了存在官方目录入口和 NOAA 存储入口，匿名 RAW 端限制只直接实测于这五件。两次匿名实读回执逐字节一致，未下载 12.9 GB 图件归档，也未保存任一船位行或凭据。正式项目独立确认未评分。[预设规则](PROTOCOL_ZH.md) · [实读和产品标识](receipt.json) · [复核](verification.json) · [复算](probe.py)
