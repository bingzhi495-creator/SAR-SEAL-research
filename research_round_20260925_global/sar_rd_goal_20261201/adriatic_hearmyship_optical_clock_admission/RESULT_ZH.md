# 克罗地亚近岸船舶光学观测与公开原始 IW 的核查

实际读取 HearMyShip 的公开批量数据，得到 **1,149 条不同的 UTC 过船时刻**，覆盖 23 个有记录日期，从 2023‑08‑02 08:59:55 至 2023‑09‑06 09:35:54 UTC。与 145 个已核定可读原始 Sentinel‑1 IW 母景逐一对时，两个母景与档案同日，全部事件与雷达采集区间的最小间隔为 **7,251 秒**，放宽至前后 180 秒仍无交集。该海道公开测量点也未落入任何一个母景名义足迹。正式评分新增同期可确认船 **0 艘**、水域 **0 km²**。[研究原文](https://www.nature.com/articles/s41597-025-04584-x) · [公开数据服务](https://hearmyship.fer.hr/) · [原生回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

HearMyShip 通过岸基相机和水听器观测 Šibenik 的约 130 m 宽航道，包含渡轮、渔船和许多未配备 AIS 的小艇。科学论文报告 1,148 艘次，实际批量接口返回 1,149 条事件，保留各自口径。全部导出记录有秒级 UTC 字段，未见可用于定位单船的经纬度字段值。论文给出的固定水听器位置可用于航道级筛查。研究另说明，原始光学部分按一小时录像及关联 CSV 发布，事件时刻用于记录航道通行，不能提供相邻海区的同时可见范围。DataCite 的原始档案许可为 CC0 1.0。本轮只读取事件元数据，未取得或复审视频中的船只。[论文方法及数据组织](https://www.nature.com/articles/s41597-025-04584-x) · [原始数据 DOI](https://doi.org/10.57760/sciencedb.13099) · [许可元数据](https://api.datacite.org/dois/10.57760/sciencedb.13099)

同时读取了 Split 港高校岸机数据发布页。论文给出了岸机位置及 2020 年 2 月至 2022 年 12 月的取样期，公开页有档案入口。该岸机也在全部 145 个母景的名义范围之外。Šibenik、Split 按平面经纬度查得最近母景相同，分别相距约 1.371°、1.548°。度数用于距离粗筛，不换算海上可见面积或单船定位精度。三个发布方公开响应合计 **1,070,681 B**，未下载视频、音频或雷达数据。结果仅覆盖所查公开母景与发布版本。[Split 原论文](https://www.mdpi.com/2077-1312/11/3/578) · [官方发布页](https://labs.pfst.hr/maritime-dataset/) · [聚合回执](receipt.json)

```text
python -B probe.py --cache <ordinary-public-catalogue-cache> --out receipt.json
```
