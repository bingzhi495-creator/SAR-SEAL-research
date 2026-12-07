# OpenSAR 低误报警序比较的留区标签核查

**2228 是优先候选测试采集。** OpenSAR 作者训练与验证的全部裁片多边形，与这景 405 个测试裁片至少相距 25 km。由源检测编号去重后，其中有 578 个高／中置信明确非船和 159 个船舶记录，同时具有发布的距压框与 L0/L1 突发索引。现有匿名短读没有取得 2228 或另一留区候选 1D44 的距压阵列。本次取得的是标签、坐标支持与来源清单，新增正式评分海域为 **0 km²**。 [固定数据版](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a) · [原作者源标签](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv) · [本次回执](receipt.json)

| 测试采集 | 训练／验证裁片与测试裁片的几何重合占比 | 距离严格大于 25 km 的裁片 | 高／中置信、带距压框和双索引的不同源 ID，船／明确非船 | 再要求作者 VH 可见性清单，船／明确非船 |
| --- | ---: | ---: | ---: | ---: |
| 2020-01-26 · 4681 | 86.14% | 0／343 | 0／0 | 0／0 |
| 2020-02-14 · 1D44 | 0.89% | 231／317 | 80／33 | 15／3 |
| 2020-09-28 · 2228 | 0.00% | 405／405 | 159／578 | 39／1 |

读取作者原版 4,047 份 XML，几何重合以等面积投影的并集相交计算。距离用以每景为中心的方位等距投影，比较每片边界与作者全部训练、验证裁片的并集。25 km 是本次地点隔离检查的固定距离，同时给出不相交和 10 km 的读数。隔离结论适用于作者的有据裁片。如果拟合还用其他源，需把该源的训练和校准裁片加入地理检查。4681 是新母采集，曾用于本项目多个回顾试验，且其裁片不满足本次留区条件。 [本次几何和隔离收据](receipt.json) · [母景足迹与旧 4681 复核](../west_rd_held_acquisition_and_location_audit/RESULT_ZH.md)

在 2228，584 个非船 XML 对象记录对应 582 个可精确接回的不同源检测编号，2 条未通过子波束、坐标七位小数、类别和置信度的共同核对。217 个船 XML 对象记录对应 215 个不同源编号。1D44 的留区 86 船和 33 条非船记录分别可核到同数的不同源编号。2228 的非船记录来自 **50 个含非船的裁片**，同一物理设施和邻近杂波可产生多个上游检测编号。实际试验需按源 ID 去重、按相邻裁片地理块分层统计，且在读取实际非零支持前将这些计数视为入场上限。作者 VH 可见性名单包含 2228 的 29 个和 1D44 的 10 个留区双索引裁片，明确非船分别仅 1 个和 3 个源 ID，不足以独立校验低误警排序。 [发布者的裁片可见性说明](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset#manual-review-for-higher-quality-subset) · [作者筛选程序](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/large_model/scripts/filter_dataset.py)

## 获得实际回波后的最小比较

可用的单文件获取路径是固定版本的 **4,226,758,338 B 测试距压归档**。需有合适带宽时流式从头解压，按 TAR 成员和发布 XML 核对目标母景及 VH、只保留指定候选窗的瞬时数据、处理完即删除临时缓存。可以优先在已有 DGX Spark 存储上执行。此前实读约 94.5 MiB 仍只解出 4681 的前 45 个成员，且没有验证出可跳转的成员索引。此次未启动顺序下载，2228 文件偏移与实际非零采样尚待获得。 [固定匿名单文件入口](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/resolve/e90a0c0465cfb8484b4f356ef968d976054f453a/test/test_range_compressed_rescaled.tar.zst) · [既有归档传输实查](../opensar_test_archive_seek_admission/RESULT_ZH.md)

短窗实验沿用同一个初级取警和原点。训练只在作者训练母景上运行，在等模型容量、真实窗口、正例曝光、步数和种子下，对比常规抽样、分日期／子波束的明确非船难例排序，以及能匹配同一功率和近岸梯度的均衡抽样。上游空框只作背景分布的独立无标签读数，已知目标附近的训练护带剔除并报告。重复裁片与同址固定目标分组后，一个组只能进入一个分区。验证母景冻结门槛后，对 2228 和 1D44 的同一候选分别给出命中和各类误报，在已知非船 **1、3、5%** 的固定开发表征范围对照部分 ROC，并逐景报告绝对数及未判报警。实际候选通过 L0/L1 时标、距压框和真实复数窗资格审核后才进入比较。公开标注框仅限定这次局部对象诊断，部署取警没有该输入。若改模型或阈值，需要新的未见母采集完成工程验证。 [CV 难例采样先例](https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html) · [低误警部分 ROC 的训练先例](https://proceedings.mlr.press/v28/narasimhan13.html) · [RD 海杂波取样先例](https://elib.dlr.de/127280/)

西非纯 RD 当前开发点为 136／165 艘和 427 条计费额外，其中 189 条明确非船、237 条未关联、1 条重复。即使已知非船全部撤回，仍余 238 条计费报警，因此不同标签来源须分别评分。已做局部尾部损失实验未改善历史高召录取，在低预算下仅两少数采集子域局部改善。已有弱背景学习曾把无登记窗口告警由 170 减到 9，但已知船命中由 160 降到 126。留区方案的新增证据是对实际新地点上的明确非船和弱船同时测量，正式面积误报警仍需独立完整水域。 [西非身份分解](../west_rd_confirmed_nonship_evidence_bounds/RESULT_ZH.md) · [现有尾部学习结果](../rd_low_false_rank/RESULT_ZH.md) · [现有弱背景实验](../native_rd_empty_training/RESULT_ZH.md)

运行 `python -B study.py PATH_TO_PUBLIC_SLCVALIDATION_CSV --verify` 核验现有收据。程序只读取普通公开源表及四份公档元数据，处理对象关联和几何后仅保存计数。两次重新读取与复算的收据逐字节一致，SHA-256 `0fca8ac1aca10e10f881c4e397bb046780c0d8fa096ca38e1ab04a1e1b5be116`。未保存逐船标签或回波，未训练。 [独立复算](study.py)
