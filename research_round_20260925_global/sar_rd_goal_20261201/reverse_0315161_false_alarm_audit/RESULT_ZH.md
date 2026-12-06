# NOAA 2025 年船载观测与四次公开 Sentinel‑1 原始过境

对 NOAA PMEL 的三个 2025 年民用船载科学航次文件进行有界读取后，四次 RFInject 原始过境均没有合格的同景船舶对应。4BEE 有一条实际定位落在母景采集的 32 秒窗内，距母景名义足迹约 6,255.54 公里。这是一例经过实测的时间重合、空间不重合。 [NOAA NCEI 0315161 官方档](https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0315161/) · [船载仪器说明](https://sciencerocs.org/data-access/) · [RFInject 公开数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

| RAW 后缀 | 距母景窗最近的记录时差 | 该记录距母景约距 | 实际窗内记录 | 前后 15 分钟内、且在母景内 |
|---|---:|---:|---:|---:|
| 71AA | 49 秒 | 10,092.71 km | 0 | 0 |
| 0F5E | 3 秒 | 5,230.57 km | 0 | 0 |
| F3F6 | 186 秒 | 4,161.67 km | 0 | 0 |
| 4BEE | 0 秒 | 6,255.54 km | 1 | 0 |

读 3 个公开航次文件的表头和 4 段覆盖各目标窗前后 15 分钟的 CSV 范围。正式复算读取 51,072 字节，7 个 HTTP 206 的 ETag 与对应同文件表头一致，4 个区间共核对 323 条有效定位。距离用于判断数千公里级错场，按名义母景多边形最近点近似。脚本和回执仅保存来源、查询范围和匿名汇总，不包含轨迹坐标、卫星波形或原生 RD 评分面积。

## 现行误报口径的复算

现行门槛仍是查准 90%、召回 80%、每千平方公里至多 1 次误报。用已有普通汇总复算，同一母景 44A7 的两组条件搜索有 14.9375 km² 重叠。以其 604.5625 km² 条件并集假设零误报，齐次泊松单侧 95% 上限为 4.96 次／千 km²。用未去重的 619.50 km² 则得到 4.84，为偏乐观的演示值。波兰 5996 的 3,153.75 km² 也只有在全部获得评分资格且实际零误报时，上限才约为 0.95。丹麦与波兰用了不同的固定规则，无法合并成同一验收暴露面积。正式面积仍为 0，正式点估计无定义。 [此前实扫面积记录](../baltic_engineering_exposure_update/RESULT_ZH.md) · [泊松计数置信区间说明](https://fingertips.phe.org.uk/static-reports/public-health-technical-guidance/Basic_statistics/Counts.html)

历史西非例子的共用支撑共有 615 个可测候选，其中一个固定规则产生 115 个明确非船报警。115 除以 615 得到候选比例 18.70%。用其 3,207.8956 km² 历史开发面积作为分母，则为每千平方公里 35.85 次，仅明确非船已超过该面积最多 3 次的整数预算。这些历史诊断数值没有扩大正式验收范围。 [历史实测与候选角色记录](../west_cfar_engineering_bound/RESULT_ZH.md)

用 `python -B verify_2025_and_area.py ORDINARY_RFINJECT_CMR_CACHE PUBLIC_CONTINUATION_DIRECTORY receipt.json` 复算。输出中的置信界样本量是统计充分性诊断，沿用现有指标。

