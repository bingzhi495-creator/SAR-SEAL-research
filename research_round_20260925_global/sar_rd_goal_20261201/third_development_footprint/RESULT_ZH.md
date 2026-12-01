# 四个地理隔离开发航过的入场、海域与参考质量

2020 年 5 月 11 日是按时间排序的首个合格航过，覆盖全部 204 张发布裁片。八个候选中共有四个满足事先固定的空间规则。在首景盲检得分产生前，扩展登记了其余三个符合相同条件的完整航过。共 991 张图。经三个分波束的 SAFE 地理网格外缘复核，四个新产品分别与原 94 张训练图所属的两次 4 月整景、两个既有开发整景以及五张功率投影定标图均无交叠。四个新产品两两之间的六对整景也均无交叠。[初选记录](admission.json) · [扩展清单](expanded_admission.json) · [整景核对](geographic_audit.json)

| 采集日期 | xView3 场景 | 发布图数 | SAFE 有效窗为空 | 两岸线有海图数 NE / GSHHG | 两岸线可搜索海面 km² | 两岸线中高置信参考船 |
|---|---|---:|---:|---:|---:|---:|
| 5 月 11 日 | 6a2b6ddecd398c6fv | 204 | 102 | 100 / 101 | 981.94 / 936.80 | 73 / 69 |
| 5 月 14 日 | 0d8ed29b0760dc59v | 355 | 54 | 270 / 275 | 2,638.69 / 2,626.30 | 108 / 108 |
| 7 月 6 日 | cdc04ca397865356v | 68 | 0 | 61 / 61 | 724.04 / 713.40 | 24 / 23 |
| 7 月 19 日 | 2e80028071b89173v | 364 | 166 | 177 / 182 | 1,553.63 / 1,451.89 | 146 / 145 |
| 合计 | 四景 | **991** | **322** | **608 / 619** | **5,898.30 / 5,728.39** | **351 / 345** |

保留全部 991 张用于盲检，在实测原生脉冲行数、512 距离采样和 SAFE 标记的有效样本内，求可放置原滑窗中心的地理足迹。四景全部原生信号形状与归档头独立复读一致，SAFE 计算的脉冲行数逐图完全一致。322 张空足迹逐图核对后，整张 512×512 聚焦网格均落在 SAFE 有效样本范围以外。其余 669 张有物理搜索支撑，海岸线裁剪进一步将贡献海面的图数降至表中数量。未计分的位置不能用来增加无误警航行面积。

四个产品在 OpenSAR 中属于训练划分，在 SARFish 配对表及 ESA 公布的 SLC 参考表中都对应 xView3 验证划分。只允许用 94 张早期裁片训练的模型与无本地适配对照在此作开发外推。以前利用十个 OpenSAR 训练航过拟合的模型已接触这些来源。团队也用过这一官方训练数据池，此次隔离的四景无法替代封存的独立最终评估。[OpenSAR 发布数据](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset) · [SARFish 固定版产品映射](https://github.com/DIUx-xView/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv) · [ESA 上游 SLC 参考](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv)

按产品和原检测 ID 合并跨波束参考，Natural Earth 海面含高置信船 130 艘、中置信船 221 艘、明确非船 301 个和低置信目标 84 个。GSHHG Full 含高置信船 128 艘、中置信船 217 艘、明确非船 341 个和低置信目标 100 个。主海面全部 736 个参考对象中，472 个只有人工记录，262 个人工与 AIS 均有记录，2 个只有 AIS 记录。两套岸线的参考构成及面积均不同，需各自计分。xView3 通过人工与自动分析整理参考，在小船、近岸和低对比条件下可能漏记。与上游参考均未匹配的告警应单列，不能由 AIS 缺报断定实际海面为空。[xView3 数据论文](https://papers.nips.cc/paper/2022/hash/f4d4a021f9051a6c18183b059117e8b5-Abstract-Datasets_and_Benchmarks.html) · [分景与合计](geographic_audit.json)

四景 969 个 XML 目标行均在相同产品及波束找到上游地理对应。5 月 11 日的 XML 有 5 行把上游未提供的船型真值写为 False，首景及 7 月 19 日还各有一个应落入某裁片的上游对象未列入该图 XML。计分直接使用覆盖地理并集的上游整景参考，保留未知及低置信状态。对已标目标，用聚焦裁片中心位置和四角插值重算地理坐标，与上游位置的中位差逐景为 44.7、49.0、69.5、40.4 m，各景第 95 百分位为 76.7、63.2、98.9、95.2 m。全体最大差为 102.7 m。这是地理配准诊断，200 m 目标关联还受到检测器的定位偏差影响。

本地计分接口分别位于本目录及 `additional/YYYYMMDD`。每处的 `private/selection.json` 含完整产品和全部裁片 ID，`private/searchable.geojson` 保留逐图物理搜索范围及空几何，`private/water_ne.geojson` 和 `private/water_gshhg.geojson` 给出可搜索海面，`private/source.csv` 只含该产品上游参考。公开摘要同时记录从整星产品、发布裁片并集、物理搜索范围到海域的参考数量。[首景](reference.json) · [5 月 14 日](additional/20200514/reference.json) · [7 月 6 日](additional/20200706/reference.json) · [7 月 19 日](additional/20200719/reference.json)

复算顺序为 `admit.py`、`extend.py`、按四个清单目录分别运行 `search_area.py --output <目录>`，最后运行 `audit_coverage.py`。所需普通输入是公开训练和验证裁片的 XML、早期训练成员及定标记录、训练 VH 数组形状、SAFE 注记、两套海岸线及上游 SLC 表。在审计阶段另核对独立解包的四份原生形状表。地理计算依赖 pyproj、Shapely 与 pyshp。[预先方案](PLAN_ZH.md)
