# 英吉利海峡 CAB1 的原生 RD 和同期船位档案核验

Sentinel‑1B IW 母产品 CAB1 覆盖 2020‑12‑27 06:06:40–06:07:13 UTC。两个 VH 原始回波短窗成功匿名复算，分别属于 IW3 和 IW1。实测首脉冲时刻与同一次数据采集的 ASF 聚焦突发相差约 0.30 和 0.32 毫秒。数据来源包括 ESA Φ-lab 的原始复数回波和 NASA CMR 收录的 ASF 科学产品、聚焦突发目录。[RFInject 原始数据入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [科学母产品](https://cmr.earthdata.nasa.gov/search/concepts/G1988015384-ASF.umm_json) · [聚合回执](receipt.json)

| 原始组与子波束 | 首脉冲 UTC | 同时序聚焦突发 | 短窗 RD |
| --- | --- | --- | --- |
| 1，IW3 | 06:06:41.015297 | [G3010928038-ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3010928038-ASF.umm_json) | 32 × 512 |
| 2，IW1 | 06:06:41.863319 | [G3010928336-ASF](https://cmr.earthdata.nasa.gov/search/concepts/G3010928336-ASF.umm_json) | 32 × 512 |

每窗固定 32 个连续回波包，根据数据包里的发射调频率、起始频率和接收采样率做距离匹配滤波。对方位加 Hann 窗并做单位归一化 FFT。三个既定坐标分别用直接距离相关和直接 DFT 核对数值。距离片段取相应回波数组的中部，当前几何范围仅确认目录级同轨同次与突发时钟关系。短窗没有独立的像元地理定位，聚焦突发目录也没有提供船舶标注。此前 CAB1 的测试记录了首组原始对象字节，本轮补充另外两组的复数运算与官方聚焦时序关系。[既有首组与船载导航范围](../iberian_open_fleet_admission/RESULT_ZH.md)

## 独立船舶参考

| 来源 | 时间、内容与实测访问 |
| --- | --- |
| Statsat AS / T-SAR，全球 AIS | 发布者的 2020 年 12 月记录含逐日压缩归档，字段有 UTC 时间和位置。匿名记录 API 返回 HTTP 200、零个可见文件，文件列表 API 返回 HTTP 403。目标日报文及海峡覆盖未知。[发布记录](https://zenodo.org/records/7416118) |
| Cerema 年度海事交通 | 2020 年目录 API 返回两个资源。发布说明描述的是全年统计的角分网格船舶密度，角分属于空间单位，缺少过境时刻的逐船位置。[年度统计档](https://www.data.gouv.fr/datasets/trafic-maritime-2020-tous-navires-navires-de-peche-de-passagers-cargos-yachts-et-tankers-1) |
| OFB 法国本土逐船位置 | 目录明载 2024 年与内部发布。匿名 API 返回零个公开资源。年份超出目标时窗。[发布元数据](https://www.data.gouv.fr/datasets/trafic-maritime-en-france-metropolitaine-positions-ais-2024-1) |
| Cerema 和 SenX 活动档案 | Ocean Hackathon 2020 的官方指南给出 Cerema 样本年份 2019，需活动分配的登录。SenX 2022 提供的日期范围包含目标日，作者说明通过项目资格分配访问令牌。本轮核对了公开说明，逐船观测未提供匿名入口。[Cerema 活动指南](https://www.campusmer.fr/files/3367/OH5_Data_General_Tutorial.pdf#page=14) · [SenX 发布说明](https://blog.senx.io/an-ais-data-set-for-the-2022-ocean-hackathon/) |
| HAROPA 港口公开 GIS | 检查了发布方 FeatureServer 目录，图层含港区、规则和水域等地理资料，目录中没有历史逐船位置或相应交通观测表。此结论限于该公开服务。[港务公开服务](https://sig.havre-port.net/server/rest/services/interface_opendata_01/FeatureServer) |

本次未建立可独立确认的同一突发船位，搜索区域内船舶数量和参考覆盖率未知。保留短窗作为同链 RD 可复算性证据。整域检测评分仍缺少定义清楚的可搜索水域、独立目标与逐警复核。

以 Python 3.9 或更新版本运行 `python -B probe.py <新回执路径>`，依赖 `requests`、`numpy`、`scipy`、`zstandard` 和已发布的相邻 [匿名回波读取器](../independent_anonymous_raw_routes/check_baltic_echo.py)。复算在内存处理有界科学字节，留下源对象、时窗与匿名汇总。
