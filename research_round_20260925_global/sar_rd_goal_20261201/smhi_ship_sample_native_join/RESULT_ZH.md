# 瑞典 SHARK 船载采样与公开 Sentinel‑1 原始母景

从瑞典气象水文研究所的公开海洋档案 SHARK 实读并核验 **13,400 条**物理化学参数记录，合并同一时刻和位置的重复参数及深度后得到 **103 个**采样时空点。丹麦南部及厄勒海峡的 44A7、C1E0 合计 **4 个**同月采样点落入各自名义雷达足迹，但间隔数天。三份有样本的月档均无样本与对应母景同一 UTC 日。第四景 5996 对应的 2025 年 7 月，在所查物理化学档案中未返回数据。没有新增可与实际 RD 窗口配对的独立船舶记录。 [SMHI SHARK 开放接口与 CC0](https://shark.smhi.se/api/docs/) · [官方字段与 UTC 约定](https://www.smhi.se/oceanografi/oce_info_data/shark_web_info/data_fields.html) · [实读匿名回执](receipt.json)

| 母景 | 查询 UTC 月份 | 参数行 | 去重采样时空点 | 月内落入足迹 | 最近足迹内采样距采集区间 |
| --- | --- | ---: | ---: | ---: | ---: |
| 44A7 | 2024-10 | 4,188 | 29 | 1 | 377,318 秒 |
| C1E0 | 2024-04 | 3,897 | 28 | 3 | 522,293 秒 |
| 2AE9 | 2024-12 | 5,315 | 46 | 0 | 无 |
| 5996 | 2025-07 | 0 | 未核定 | 未核定 | 未核定 |

每月通过数据集列表、服务端独立计数和完整 TSV 导出核对行数和来源。成功响应共 **7,311,003 B**。只用采样原始时间、经纬及元数据，没有保存逐点坐标、轨迹或环境测量值。时钟字段按 SMHI 的 UTC 定义解析，对仅有分钟精度的记录额外放宽 59 秒，同时检查母景两端各扩 180 秒。已发布的采样与产品范围没有时空同时成立的点，因此没有新读雷达波形。 [公开回波母景来源](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [独立母景目录用法](../sarfish_holdout_honduras_reference/RESULT_ZH.md)

SMHI 的 Svea 报告确认 2024 年 4、10、12 月存在相应海上采样调查。下载的档案包括不同项目，采样时空点不能全部归到同一艘船。取水或 CTD 点只反映采样事件，无法给出采样之间的连续船位或同时航行的其他船舶。SMHI 报告还记载 2025 年 7 月 14–20 日实际出海，因此 5996 的空回包仅说明当前公开档案查询未给出记录。没有把任何采样空白记作无船或误报。新增可评分面积 **0 km²**，正式工程指标保持未评分。 [4 月航次](https://www.smhi.se/publikationer-fran-smhi/sok-publikationer/2024-05-15-rapport-fran-havet-med-r-v-svea-vecka-15-16-2024---) · [10 月航次](https://www.smhi.se/publikationer-fran-smhi/sok-publikationer/2025-02-20-rapport-fran-havet-med-r-v-svea-vecka-42-43-2024) · [12 月航次](https://www.smhi.se/publikationer-fran-smhi/sok-publikationer/2025-02-20-rapport-fran-havet-med-r-v-svea-vecka-49-51-2024) · [2025 年 7 月航次](https://www.smhi.se/publikationer-fran-smhi/sok-publikationer/2025-08-05-rapport-fran-havet-med-r-v-svea-vecka-29-2025)

```powershell
python -B probe.py D:/SAR_PUBLIC_RD_CONTINUATION_20261201/independent_pass_inventory/catalog_cache receipt.json
python -B verify.py
```
