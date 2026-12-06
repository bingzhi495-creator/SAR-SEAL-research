# 新公开船舶标注与 145 个 RFInject 母景的来源核查

本轮实读了 HRSID 作者发布包中涵盖全部 5,604 张图的训练和测试标注，以及 400 张纯背景裁片的文件目录。HRSID 原文记载 99 个 Sentinel‑1B 母景使用 S3 StripMap，另外 37 个母景来自 TerraSAR‑X 或 TanDEM‑X。已核对的 145 个 RFInject 母产品全部为 Sentinel‑1 IW。按采集模式逐景比较，无共同母景。发布包也没有提供可恢复逐景时空的标识。结果没有增加可评分的同链 RD 船舶或海面范围。 [HRSID 原论文](https://doi.org/10.1109/ACCESS.2020.3005861) · [作者仓库固定版](https://github.com/chaozhong2010/HRSID/tree/2d682fe0c023df03a8fe1b1bf2e2ac76811e43b5) · [RFInject](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## 实读范围

| 数据 | 实测结果 | 对同链 RD 的结论 |
| --- | --- | --- |
| HRSID 近岸／外海更新版 | 对 614,069,765 B ZIP 仅取目录和训练、测试 COCO，9 次 HTTP 206，共 5,247,453 B。训练 3,642 图、11,047 标注行，测试 1,962 图、5,922 标注行。两个 `date_captured` 和 `url` 字段全部为空。图名与 JSON 字段均无完整 ESA 产品号。 | 5,604 个图名分属 137 个作者匿名前缀，136 个前缀同时出现在训练和测试。原论文统计与当前 ZIP 版本的标注行有差别。前缀共用提示依赖，不能把前缀直接认作不同官方母景。 |
| HRSID 纯背景对照与示例 | 对 415,131,915 B ZIP 读取目录 50,728 B，含 400 图、19 个匿名前缀，无元数据成员。另实读作者 4,001 B 的实例掩膜示例，PNG 只有 `IHDR`、`IDAT`、`IEND`。 | 纯背景有图像域对照价值，当前无法定位为 145 景的原生海域阴性标签。 |
| DenseSARShip-v1 出版方补充材料 | HTTP 200 实读 6 页、1,527,446 B。论文表 1 统计 500 个作者自采自标 Sentinel‑1 裁片、18,403 船实例。公开补充 PDF 可提取文本中的完整 ESA ID 和明确日期码均为 0。 | 未取得原归档的逐景标签和时间。作者仓库只提供需提取码的网盘入口，是否含合格母景尚未知。 |
| Zenodo Sentinel‑1 海陆掩膜 | 实读 240,965 B 清单。792 条记录、393 个不同 UTC 秒。与 145 景共比对 114,840 对，在进入空间筛选前 ±180 秒已是 0，对任何一对的最小时差为 984 秒。 | 提供海岸水陆标签，部分由人工修正。本次零近时匹配，且其语义没有船舶标注。 |

[HRSID 作者标注 ZIP](https://drive.google.com/file/d/1NY3ovgc-woDlNoQdyqzRB3t9McOBH5Ms/view) · [HRSID 作者背景 ZIP](https://drive.google.com/file/d/1U0Sj1SHoq-2VjXXUKwpXae6rBI3YjyDP/view) · [DenseSARShip 原论文](https://doi.org/10.1016/j.jag.2026.105569) · [实际公开补充 PDF](https://ars.els-cdn.com/content/image/1-s2.0-S1569843226004851-mmc1.pdf) · [Zenodo 清单](https://zenodo.org/records/21695436)

## 其他定向候选

- `ShipRSImageNet` 的作者 README 已实读，3,435 张图来自高分辨率光学传感器或其他光学数据集。`SRSDD-v1.0` 的作者 README 已实读，666 张图全部来自 GF‑3 Spotlight。`HiSea` 如指 `MSAR-1.0`，出版方公开说明的 28,449 裁片只来自 HISEA‑1 和 GF‑3。2026 年另一个含 HISEA‑1 的研究中，610 张 Sentinel‑1 是算法检测与 AIS 关联的分类样本，论文仅给出联系作者获取的方式。 [ShipRSImageNet 作者库](https://github.com/zzndream/ShipRSImageNet) · [SRSDD 作者库](https://github.com/HeuristicLU/SRSDD-V1.0) · [MSAR 官方发布](https://www.radars.ac.cn/web/data/getData?dataType=MSAR_en&pageType=en) · [2026 年分类研究](https://doi.org/10.3390/rs18132223)
- 未定位名为 `SARD` 的可核查 Sentinel‑1 船舶发布。另实读易混淆的 `SARDet-100K` 作者说明，116,598 图的多类合并项目含此前已核查来源，包括 Wang 等 `SAR-Ship-Dataset`；没有从合并说明得到新的母景名册。 [SARDet-100K 作者库](https://github.com/zcablii/SARDet_100K) · [本项目已有来源核验](../sar_ship_public_source_lineage/RESULT_ZH.md)

使用 `python -B probe.py ../rfinject_full_optical_catalogue_join/earth_search.json receipt.json` 复算。依赖 `requests` 和 `pymupdf`。全量标注、出版社 PDF、背景图和雷达载荷未保存，本地成果只保留公开来源和统计。 [复算程序](probe.py) · [实读回执](receipt.json)
