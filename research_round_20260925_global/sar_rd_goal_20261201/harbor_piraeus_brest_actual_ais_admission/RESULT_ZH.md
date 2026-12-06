# Piraeus 两次过境的岸基 AIS 可读性与原始雷达运输

**Piraeus 两次独立雷达采集的同期岸基 AIS 已实读。** 2019 年 12 月 3 日和 9 日在各自原始雷达名义足迹与固定港口区的交集中，分别有 **49 和 34 个匿名船舶键**在采集期间直接报告位置。采集中点前后各 30 秒都实报的分别有 **31 和 26 个**。两件原始雷达产品在 Copernicus 目录显示在线，科学 ZIP 32 字节试读均返回 401。ASF 将同两件产品的范围读取转到 Earthdata 登录。当前两处还不能做正式检测评分。 [实际 AIS 计数](actual_ais.json) · [原始雷达访问回执](catalogue.json)

| 官方母景时间（UTC） | 采集期间 AIS 报告 | 采集期间不同船舶键 | 中点 ±60 秒不同船舶键 | 中点两侧各 30 秒均有实报 | 中点两侧各 60 秒均有实报 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 月 3 日 04:31:29–04:32:01 | 109 | 49 | 81 | 31 | 41 |
| 12 月 9 日 16:23:20–16:23:52 | 76 | 34 | 75 | 26 | 29 |

全月表通过 **75 次 HTTP 206** 回收 **145,138,194 B**，其中科学压缩体 **145,136,747 B**。完整解码 **956,427,660 B、7,814,516 条数据行**并核对 ZIP CRC。原行序出现 525 次时间回退，因此全月解码才能排除选定时窗后的迟到行。两天可能有相同的船舶键，表内按日分别去重。 [分景时空账本](actual_ais.json)

| 档案与预先固定范围 | ASF IW RAW 小片 | 不同采集 | 145 件 RFInject 原始母景中的时间及空间交会 |
| --- | ---: | ---: | ---: |
| Brest 港，2016 年 3 月 1–24 日目录窗 | 7 | 6 | 0 |
| Piraeus 港，2019 年 12 月 1–25 日目录窗 | 8 | 4 | 0 |
| Rotterdam 港，2021 年 1 月 1–15 日目录窗 | 6 | 6 | 0 |

最后一列在各 AIS 来源的完整公布期间和预设区域包络上检查。Piraeus 包络用于宽筛，所查 2017–2019 年内共有 5 件 RFInject，均在区外。VesselAI 2021 年 1 月的覆盖区有 3 件同月 RFInject，均在区外。Brest 没有同一 AIS 发布期间的 RFInject 母景。Brest ZIP 匿名 4 次范围读回 873 B，明确含逐船动态表和另一个航标报位表。VesselAI 两份 7z 各匿名 206，均返回 32 B 真归档头，尚未读逐行。 [NASA ASF RAW 目录](https://data.nasa.gov/dataset/sentinel-1a-raw) · [Brest 原数据](https://zenodo.org/records/1167595) · [VesselAI 原数据](https://zenodo.org/records/7102043) · [ESA RFInject 归档](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree)

OFB 2021、2022、2023、2024 年的法国本土 Cerema 原始 AIS 目录记录均可公开读取，均已归档且各有 **0 个外发资源**。元数据确有 UTC 时间、经纬度、匿名船舶号和航行状态，也记录日文件名按 Europe/Paris 分割。法国这一来源如能本地合法取得数据，可按 UTC 跨日读件。当前公开目录本身没有逐船记录。 [OFB 2024 说明](https://www.data.gouv.fr/datasets/trafic-maritime-en-france-metropolitaine-positions-ais-2024-1) · [四年官方 API 回执](catalogue.json)

### 逐船范围与使用条件

在 Piraeus 只读作者归档 2019 年 12 月的一个月表。作者 ZIP 内 README 确认 WGS84、时间为 Unix 毫秒，且具体 AIS 数据声明 CC BY‑NC‑SA 4.0。两景只统计港口固定矩形与各自原雷达名义多边形的交区。所读动态表仅有匿名键、时位、航向和速度，身份分类没有静态船表佐证。岸基 AIS 对已广播并被接收的船提供独立时位，仍缺无广播船舶的查全。若雷达原始数据可按权限取得，先用真实脉冲包将两侧报位限制到有效 RD 海格，再按锁定门计数。当前新增正式评分面积 **0 km²**。 [作者数据归档](https://zenodo.org/records/6323416) · [字段及许可实读](piraeus_field_metadata.json) · [固定范围](PROTOCOL_ZH.md)

```text
python -B catalogue.py ORDINARY_CATALOGUE_CACHE
python -B witness_readme.py
python -B stream.py
python -B verify.py
```
