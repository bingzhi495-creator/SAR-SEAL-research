# SEAL：公共 SAR 船舶实例分割研究
## 主动光照缺陷分割实测（2026-12-28）

[10 页研究报告](docs/active_light_20261228/Active-Light-Study.pdf) · [源码、调研与结果](docs/active_light_20261228/README.md)。在 CSEM-MISD 实拍垫圈和螺钉上完成 36 次分割器训练。固定双灯比首帧定位更准，逐件选灯的配对区间跨零，螺钉报警召回下降。追加的保守选灯也未通过预设要求。实跑设备为 RTX 3090 Ti。保留固定灯作基准，暂缓硬件制作和部署。

## DGX Spark 青创赛工程预研（2026-12-27）

[八题手册与代码导航](docs/spark_youth_20261227/README.md) · [19 页 PDF](docs/spark_youth_20261227/DGX-Spark-Youth.pdf) · [赛事规则与获奖案例](docs/spark_youth_20261227/evidence.md)。四方向侧光检测台已有图纸，合成回放中学习选灯未胜固定双灯。机器人触发后诊断在 UCI 公开数据上完成 CPU 对照、ONNX 和主机 C 一致性检查。尚无 DGX Spark、端板和实物验证。仅供导师预研和学生自主选题参考。

## SAR 舰船结构图 V3（2026-12-24）

[论文版](sar_figures_v3_20261224_122620/out/atlas_paper.pdf) · [组会版](sar_figures_v3_20261224_122620/out/atlas_deck.pdf) · [矢量图源与构建说明](sar_figures_v3_20261224_122620/README.md) · [逐图检查](sar_figures_v3_20261224_122620/out/checks/report.md)。16 张结构示意图覆盖 speed、extra、七档配置和分模块数据流。图 11 的 plain 阈值按实际分派复核为 0.50。未新增实验或性能结论。

[MiniMax 双参考绘图提示词与核验说明](docs/sar_figure_prompts_20261227/README.md)（2026-12-27）覆盖全部 16 张图。每张附中文分区画法、英文提示词与源码行号。已逐组核验生成帧，含 HRSID 影像的素材与图件仅保留在本地。


## TG-ShipNet 中文论文修订稿（2026-12-24）

[正文、三张跨模型主表和审阅记录](docs/tgship_paper_20261224/README.md)统一网络及模块名称，明确分支对照与独立重复范围。HRSID 首组增设大船分支后，检出大目标由 4 增至 50，整体 AP 增加 0.404 点，虚警增加 32 次。另列两个目标域的独立训练结果。三张主表已逐行标明对比方法来源，公开数值另列出处。可查看[表内文献与链接](docs/tgship_paper_20261224/tables/references.csv)和[独立排版的比较表](docs/tgship_paper_20261224/tables_only.tex)。

## TG-ShipNet 中文注释版网络（2026-12-24）

[独立网络源码、权重清单与单步训练检查](docs/sar_network_zh_20261224/README.md)覆盖通用主路与大船分支。第一组权重在 1962 张历史测试图上的 49401 项输出与原记录一致。公开版不含数据、预测或权重。

## SAR 舰船实例分割网络结构图册（2026-12-24）

[16 页矢量图册](docs/sar_architecture_20261224/SAR-architecture.pdf) · [分图与可编辑源](docs/sar_architecture_20261224/README.md) · [图注与代码索引](docs/sar_architecture_20261224/CODE_MAP.md)。按推理入口核对 50.83 M 主路、101.47 M speed 与 171.11 M extra，另列 balance 和 PSeg-SSDD 的使用范围。已用 CPU 零输入检查张量与参数量，未新增精度或测速结果。

## SAR 舰船实例分割中文论文工作稿（2026-12-24）

[稿件与复核说明](docs/sar_paper_20261224/README.md) · [算法推导](docs/sar_paper_20261224/methods.tex) · [外部对照](docs/sar_paper_20261224/external.tex) · [分支和效率消融](docs/sar_paper_20261224/ablation.tex)。本机带图稿共 28 页、14 张表、11 幅图。新增 HRSID 主配置首组去大船分支复评及三组固定预测的配对区间。已核对本机源码包重编译后的逐页文本与渲染。含数据集像素的结果图与完整版 PDF 仅在本机交付。

## HRSID 轻量卷积与推理加速（2026-12-24）

[实验与适用范围](docs/sar_light_20261224/README.md) · [192 图在线复测](docs/sar_light_20261224/results/stream.json) · [推理与复核](docs/sar_light_20261224/REPLAY.md)。同轮 dual2 从 4.72 提升到 5.34 FPS，三组历史测试汇总指标保持一致。保留独立大船掩膜头，双旋转加筛选为 5.96 FPS、64.818 AP，按纹理切换为 6.31 FPS、64.742 AP。三种短预算轻量学生未达到预设验证精度要求。

## HRSID 精度与效率的取舍（2026-12-24）

[实测和适用范围](docs/sar_priority_20261224/balance/README.md) · [四档延迟](docs/sar_priority_20261224/balance/results/time.json)。固定大船分支与融合，同图测速。按验证容差选择的单路全视角为 65.115 AP、3.25 FPS，单路半视角为 64.993 AP、4.65 FPS，后者近岸漏警较双路增加。复用三组已训练权重。

## HRSID 大船尺度、等检出虚警与速度档（2026-12-24）

[实验计划](docs/sar_priority_20261224/refine-logs/EXPERIMENT_PLAN.md) · [分阶段结果](docs/sar_priority_20261224/README.md) · [推理入口](docs/sar_priority_20261224/REPRODUCE.md)。沿用三组权重。质量重排在测试失利。追加整图尺度探索得到大目标 AP 45.286、整体 AP 65.318。单路速度档为 101.47 M、3.16 FPS、65.071 AP。近岸虚警在相同检出量下仍高于原方案，轮廓补全轻微减少缺失但提高外溢。

## 大船分支、三种子消融与 SAR 专项复训（2026-12-24）

[结果与限制](docs/sar_hull_20261224/README.md) · [大船复测](docs/sar_hull_20261224/HRSID.md) · [第一组消融](docs/sar_hull_20261224/INITIAL.md) · [DACF-Net](docs/sar_hull_20261224/DACF_RESULT.md) · [LFG-Net](docs/sar_hull_20261224/LFG_RESULT.md) · [复现说明](docs/sar_hull_20261224/REPRODUCE.md)。HRSID 固定双路并重复训练新增分支后，大目标 AP 从 18.755 升到 40.984 ± 0.343，整体 AP 增加 0.314，近岸虚警和外溢增加。SSDD 验证选定的弱对比模型为 66.143 ± 0.084，三项组合消融为 66.385 ± 0.140。两套开源模型在 SSDD 跑完 12 轮，预训练与训练成本不同。

## 三种子复训、采集景隔离与开源对照（2026-12-24）

[训练结果与分组误差](docs/sar_repeat_20261223/README.md) · [隔离方案](docs/sar_repeat_20261223/SCENES.md) · [同图等量复训](docs/sar_repeat_20261223/SIZE_RESULT.md) · [执行审查](docs/sar_repeat_20261223/EXPERIMENT_AUDIT.md)。PSeg-SSDD、Instance-RSDD 公开名单、RSDD 按景隔离分别获得 65.79 ± 0.07、71.48 ± 0.18、70.52 ± 0.11 Mask AP。目标域优化时间逐组匹配，四视图相对 CAT 分别高 11.71、5.43、6.24 点。另列标准 Mask R-CNN 单组及 CAT 完整遍历检查。按景隔离后同图等量对照平均下降 0.83 点，区间含零。各模型训练量和预训练不同，排名只适用于本轮预算。

## 分数据集独立训练的 SAR 舰船实例分割（2026-12-23）

[训练、消融与误差分析](docs/sar_domain_train_20261223/README.md) · [直接迁移对照及开源方法差距](docs/sar_transfer_20261223/README.md)。两套模型分别从 HRSID 初始化，在各自训练集微调检测与掩膜网络。原尺度单路 50.83 M，PSeg-SSDD 测试 Mask AP 65.71、11.28 FPS，Instance-RSDD 71.29、16.48 FPS。相同网络相对直接推理增加 29.03 和 15.07 点。各域仅一个训练种子组合，RSDD 训练与测试共享采集组，未做同预算外部模型重训。

## HRSID 舰船检测精度、参数量与推理速度（2026-12-23）

[精度与速度](docs/sar_efficiency_20261223/README.md) · [验证消融](docs/sar_efficiency_20261223/VALIDATION.md) · [离线交互表](docs/sar_efficiency_20261223/results/comparison.html) · [复现步骤](docs/sar_efficiency_20261223/REPRODUCE.md)

历史测试集上双路校准版 64.981 AP、120.466 M、1.815 FPS，单路校准版 64.695 AP、50.831 M、3.862 FPS。双路校准版较上轮推荐版高 0.114 AP，固定虚警预算下没有观察到检出率提高。双路验证首选为未校准版，测试 64.801 AP。

## SAR 舰船虚警、漏警与无 RF 消融（2026-12-23）

[研究总结](docs/sar_rebuild_20261223/README.md) · [12 页工作簿](docs/sar_rebuild_20261223/results/SAR_Ablations.xlsx) · [独立推理](docs/sar_rebuild_20261223/online.py) · [专用方法](docs/sar_rebuild_20261223/SAR_MODELS.md) · [定性图与核验](docs/sar_rebuild_20261223/refine-logs/EXPERIMENT_TRACKER.md)

无 RF 的查询加尺度校准方案和完整组合在历史 HRSID JPG 测试集分别为 64.867 和 64.889 mask AP。完整组合相对原自研组合提高 0.405 点，仍低于含 RF 扩展的 65.189。近岸大目标缺失和并泊粘连仍待改善。

## HRSID 模型对照（2026-12-23）

[11 个本机配置与 23 项公开成绩](docs/sar_compare_20261223/README.md) · [Excel 对照表](docs/sar_compare_20261223/results/HRSID_Model_Comparison.xlsx) · [同图分析与邻船核验](docs/sar_compare_20261223/FIGURE_QA.md) · [全链路速度及存档复算](docs/sar_compare_20261223/SPEED.md)

RTX 3090 Ti，单图在线执行，自研单路、组合和含 RF 扩展分别达到 3.327、1.630 和 1.026 FPS。完整测速与历史测试 AP 的拼批方式不同。已复评 CAT 两套公开权重。834 对邻船在六档分数、两档 IoU 下的全量匹配数已逐项复核。

## HRSID 自研模型优化（2026-12-23）

[官方测试复评](docs/sar_gain_20261223/README.md) · [离线交互表](docs/sar_gain_20261223/comparison.html) · [81 行验证台账](docs/sar_gain_20261223/results/validation.csv) · [终检记录](docs/sar_gain_20261223/refine-logs/FINAL_AUDIT.md) · [三组冻结清单](docs/sar_gain_20261223/LOCK.md) · [候选来源对照](docs/sar_gain_20261223/SOURCES.md) · [选型规则与轮廓验证](docs/sar_gain_20261223/SELECTION.md) · [切块与逐船匹配](docs/sar_gain_20261223/DENSITY.md) · [轮廓、采样与排序](docs/sar_gain_20261223/INTERIM.md) · [检测与边界交叉](docs/sar_gain_20261223/CROSS.md) · [误差分解](docs/sar_gain_20261223/DIAGNOSTIC.md) · [计划](docs/sar_gain_20261223/refine-logs/EXPERIMENT_PLAN.md)

在 552 张验证图上选型并于推理前锁定三套方案。HRSID JPG 原有 1,962 张官方测试图复评的 mask AP 为自研单路 **64.287**、自研组合 **64.483** 和含 RF 的扩展 **65.189**。相对历史预定主输出分别提高 2.117、2.313、1.796 点。六个新读出与两个历史主值均通过标准 COCO 文件读回复核。先前使用过该测试集，未同协议复现外部方法。

## HRSID 舰船分割夜间实验（2026-12-23）

[架构与开源模型对照](docs/sar_night_20261223/COMPARISON.md) · [离线交互表](docs/sar_night_20261223/comparison.html) · [晨报与结构结论](docs/sar_night_20261223/MORNING.md) · [64 项验证明细](docs/sar_night_20261223/results/validation.csv) · [完整复核](docs/sar_night_20261223/refine-logs/FINAL_AUDIT.md) · [结构与复现](docs/sar_night_20261223/README.md) · [开源方法核查](docs/sar_night_20261223/RELATED.md)

已完成 32 次分支训练和 64 项主评分的 COCO 文件读回复核。HRSID 552 图验证集上，自研单路 63.361 mask AP（+1.951），自研组合 63.609（+2.199），含 RF-DETR 的扩展 64.137（+1.782）。差值均相对同组同评分参照。原图边界方向配对三次均有提升，平均 +0.151。0 项运行失败，2 项因磁盘预留跳过。本轮未测官方测试集，不能据此判定外部排名。

阶段记录见[三个种子对照](docs/sar_night_20261223/THREE_SEEDS.md) · [两个种子对照](docs/sar_night_20261223/TWO_SEEDS.md) · [首轮组合结果](docs/sar_night_20261223/FIRST_MIX.md) · [检测长训练对照](docs/sar_night_20261223/DETECTOR_BASELINE.md) · [验证计划](docs/sar_night_20261223/refine-logs/EXPERIMENT_PLAN.md) · [首批复算](docs/sar_night_20261223/results/initial_checks.json)

## HRSID JPG 自研检测与双栅格舰船分割（2026-12-23）

[完整结果和公开方法对照](docs/sar_design_20261222/README.md) · [交互表](docs/sar_design_20261222/index.html) · [模型及误差分析](docs/sar_design_20261222/METHOD.md) · [训练与验证](docs/sar_design_20261222/REPLAY.md) · [复算](docs/sar_design_20261222/REPLAY_TEST.md) · [执行核验](docs/sar_design_20261222/refine-logs/EXPERIMENT_AUDIT.md)

本轮仅研究舰船实例分割。官方历史测试 1,962 图，自研检测和分割主模型 62.170 mask AP，加入 RF-DETR 检测分支后 63.392，均未使用 RSI4EO 训练权重或输出。单掩膜同框原图细化和合成改动为主模型带来 0.570 点。两套主结果均经独立 COCO 文件读回，仍低于作者报告的 68.68 和 68.51。

## HRSID JPG 公开权重与自训轮廓对照（2026-12-22）

[测试结果和公开代码对手](docs/rfdetr_prompt_20261222/README.md) · [离线交互表](docs/rfdetr_prompt_20261222/index.html) · [两种子验证](docs/rfdetr_prompt_20261222/DEV.md) · [执行核验](docs/rfdetr_prompt_20261222/refine-logs/EXPERIMENT_AUDIT.md) · [复算](docs/rfdetr_prompt_20261222/REPLAY.md)

官方 JPG 历史测试 1,962 图上，本机 RSI4EO 部分公开权重参照为 68.293 mask AP，预先锁定的增强版为 68.140，均低于作者发布检查点的 68.51 和原系统的 68.68。方向备选在增强配方内增加 0.078 点，验证集上的融合收益未在测试复现。两种子的等参数对照没有显示空间对比输入的额外优势。旧 RF-DETR 和新系统的训练划分存在交叉，分开记录。

## RF-DETR 原图边界修正、视角配准与官方划分复评（2026-12-22）

[结论与外部比较](docs/rfdetr_native_20261222/README.md) · [离线交互表](docs/rfdetr_native_20261222/index.html) · [官方分数](docs/rfdetr_native_20261222/results/official.json) · [核验记录](docs/rfdetr_native_20261222/refine-logs/EXPERIMENT_AUDIT.md) · [方法](docs/rfdetr_native_20261222/METHOD.md) · [开发集追试](docs/rfdetr_native_20261222/FOLLOWUP.md)

HRSID PNG 官方历史划分 1,962 图、5,922 个原始标注。冻结上轮联合模型，加入 80×80 局部边界头后，单次检测的双基座均值从 55.667 提至 57.244 mask AP，局部八方向为 57.426。锁定的双基座四视角融合在 DEV705 为 63.130，官方历史复评为 60.374，较同一官方划分上的联合模型均值高 4.706 点。AP95 有回落。开发集含对照共 149 项去重结果。该划分历史上已使用，外部条件不统一，未达到已核实的高位公开参照。

## RF-DETR 全主路径解冻、DINO 接入与 LIE 边界读出（2026-12-22）

[实验结论](docs/rfdetr_dino_20261222/README.md) · [离线总表](docs/rfdetr_dino_20261222/index.html) · [位置与配方](docs/rfdetr_dino_20261222/DETAIL.md) · [核验记录](docs/rfdetr_dino_20261222/refine-logs/EXPERIMENT_AUDIT.md) · [推理入口](docs/rfdetr_dino_20261222/predict.py)

HRSID DEV705 上，624 输入、LIE 细节读出、查询质量头与联合微调将单次前向的双基座平均掩膜 AP 从 57.815 提至 58.854。完整一遍 FIT 后，在相同读出下，第 9 块有无新分支仅差 0.0008 点。历史四次前向候选结合两份 624 预测重排达到 60.073，原候选和掩膜不变。36 次有效训练，四份单模型逐图复验通过。AP90 和外部子集未同步提升。开发集用于选型，未使用官方 TEST。

## RF-DETR 主网络融合与验证（2026-12-22）

[主报告与前向代价](docs/rfdetr_main_20261222/README.md) · [离线交互结果](docs/rfdetr_main_20261222/index.html) · [分割与质量头](docs/rfdetr_main_20261222/HEADS.md) · [核验记录](docs/rfdetr_main_20261222/refine-logs/EXPERIMENT_AUDIT.md) · [复现入口](docs/rfdetr_main_20261222/REPLAY.md)

HRSID DEV705 上，LIE 高分辨率读出和查询质量头将两份单模型的平均掩膜 AP 从 55.993 提到 57.787。第二层普通卷积偏移达到 57.815，额外增益的配对区间跨零。复用上轮单视角 NORA 候选再评分为 57.914，四次前向精修融合为 59.753，较先前 59.633 增加 0.120。已核对 92 份分支参数、422 条开发集评分和 100 条外部子集评分。开发集参与选型，未用官方 TEST。

## RF-DETR 旧算子、采样与检测头对照（2026-12-22）

[实验结论](docs/rfdetr_ops_20261222/README.md) · [逐项评分](docs/rfdetr_ops_20261222/scores.csv) · [离线交互表](docs/rfdetr_ops_20261222/results.html) · [旧算子来源](docs/rfdetr_ops_20261222/OPERATORS.md) · [UNet++ 源码核查](docs/rfdetr_ops_20261222/SOURCE_MAP.md) · [原融合方案复现](docs/rfdetr_ops_20261222/REPLAY.md) · [UNet++ 实测](docs/rfdetr_ops_20261222/SOURCE_TRIALS.md) · [追加评分](docs/rfdetr_ops_20261222/source_scores.csv)

追加 16 次候选头训练、324 条评分。组合头只改排序，DEV705 最高 59.633 AP，相对原融合结果 +0.023 点，配对区间跨零。固定核 LIE 加到原模型后双头平均 56.809，较普通卷积头多 0.038 点，尚不能确认独立优势。

HRSID DEV705 上，两个中心对齐 E24 原模型的平均掩膜 AP 为 55.993。单模型一次前向接原图监督、NORA 与重排平均为 57.772，单模型两次前向为 58.463。两个检测器共享原图与水平翻转的四次前向，再精修和合并，最高 59.610 AP、71.243 AP75。开发集参与选型，尚未运行正式 TEST。Instance-RSDD 留存 74 图只复核了部分分支。


## RF-DETR 末层接入 GeoField（2026-12-21）

[接入位置与实验证据](docs/rfdetr_geofield_20261221/RFDETR_旧算子接入方案.md) · [可选适配器](docs/rfdetr_geofield_20261221/rf_geofield.py) · [分割头检查](docs/rfdetr_geofield_20261221/check_head.py) · [合成结果](docs/rfdetr_geofield_20261221/synthetic_checks.json)。[真实数据实验](docs/rfdetr_geofield_20261221/real/README.md) · [指标汇总](docs/rfdetr_geofield_20261221/real/results.json)。在共同监督 5202、5203 上各做一轮冻结读出训练，DEV705 上 local 相对原模型的掩膜 AP 分别变化 +0.059、−0.041 点，单独微调原末块分别为 +0.389、+0.309 点。5202 的三个冻结 NORA 点头加上 local 后，平均 AP 与原流程相差 +0.00025 点。已做 Instance-RSDD 74 图迁移，结论限于该预算和已有评估集。

## NORA 算法与实验详解（2026-12-21）

[同行讲义 PDF](docs/nora_explained_20261221/NORA_算法与实验详解.pdf) · [含公式和原始代码索引的文本](docs/nora_explained_20261221/NORA_算法与实验详解.md) · [可运行的核心代码](docs/nora_explained_20261221/nora_core.py) · [讲义排版源文件](docs/nora_explained_20261221/render_guide.py)。从逐船位移与搭档特征两条探索记录讲起，推导残差占据率、等面积修改与限距重配。第 15 页区分 NORA 掩膜修正、已有插值和早期 GeoField、GeoKernel、PSConv 等设计。教学代码已通过合成检查，未新增真实训练或评测，未修改审阅稿。

## SAR 舰船边界误差与 NORA 论文整合（2026-12-21）

[中文摘要、证据与实验方案](docs/experiment_atlas_20261221/SAR_论文融合方案.md) · [对齐与等量编辑图](docs/experiment_atlas_20261221/SAR_对齐与边界证据.png) · [绘图脚本](docs/experiment_atlas_20261221/render_alignment_evidence.py)。共同监督 RF-DETR 5202 在 HRSID DEV705 上的旧采样、中心对齐、对齐后自然计数精修依次为 51.434、56.072、56.865 AP。等量独立选点相对距离配对 +0.906 AP。旧采样接同一冻结点头尚缺，未判定交互。本次重绘历史汇总，未新增模型实验或改动审阅稿。

## 两个工作区的 SAR 实验总账（2026-12-21）

[分项目总结与比较边界](docs/experiment_atlas_20261221/SAR_项目与贡献总结.md) · [65 项贡献、对照与反例](docs/experiment_atlas_20261221/SAR_贡献分类.csv) · [重点对照工作簿](docs/experiment_atlas_20261221/SAR_重点对照.xlsx)。整理 16 个专题，补齐学位工作、跨盘复测、U57 终评、采样对齐、NORA 和成像前 RD 的历史证据。未新增训练。不同标注、选点、预算及子集分别解释。

## NORA 中文审阅稿（2026-12-21）

[中文正文](research_round_20260925_global/paper_boundary_refinement_20261120/zh_review_20261221/NORA_ZH.pdf) · [配套实验记录](research_round_20260925_global/paper_boundary_refinement_20261120/zh_review_20261221/NORA_ZH_Evidence.pdf) · [源稿、实测依据与图件](research_round_20260925_global/paper_boundary_refinement_20261120/zh_review_20261221/README.md)。中文正文 15 页、7 图、7 表，分别检验占据率评分、增删位置与固定总数分配。配套记录 2 页，保留组内正负实例、跨数据集迁移、不同更新规则和评分状态。原英文正文、补充材料及复现记录继续保留。Umbra U12 与 U24 独立评分待完成。


## NORA 作者审阅稿（2026-11-27）

[当前正文、补充材料及图件](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md) · [逐图及证据核验](research_round_20260925_global/paper_boundary_refinement_20261120/design/NORA_OBSERVED_FIGURES_20261127.md) · [全文修订记录](research_round_20260925_global/paper_boundary_refinement_20261120/design/NORA_FULLTEXT_REVISION_20261127.md)。正文 14 页、10 图，独立补材 28 页。原生正负案例展示新增和删除位置对标注交集的各自贡献，公开版保留同例聚合几何。图 1 展示真实 SAR 输入。Umbra 独立评分仍待完成。



## SAR 成像–RD 共享表征（2026-11-30）

[文献综述与试验设计](research_round_20260925_global/sar_rd_20261130/REVIEW_AND_DESIGN_ZH.md) · [来源矩阵](research_round_20260925_global/sar_rd_20261130/SOURCES_ZH.md)。已核查同源复数物理桥、少标注 RD 迁移和独立海面 RD 的适用范围。公布简化谱域数值核验，现阶段无真实 RD 模型效用结论。

[SAR–RD 小窗首轮实测（2026-12-01）](research_round_20260925_global/sar_rd_pilot_20261130/ACTUAL_ZH.md)。公开 Maya4 同源复数数据和 STREAM 独立海事雷达回波已生成 RD。完成粗位置、时间窗与坐标核验。船舶逐实例配准和跨域训练待验证。

### SAR–RD 船舶检测与高精度验收（2026-12-01）

- [模型设计](research_round_20260925_global/sar_rd_detector_20261201/MODEL_DESIGN_ZH.md) · [验证方案](research_round_20260925_global/sar_rd_detector_20261201/VALIDATION_ZH.md)。已完成候选级跨域迁移与低虚警评估设计。真实 RD 船舶关联仍待核验，检测训练与独立评分未执行。

### SAR–RD 的 CV 检测器训练与实测 RD 自监督（2026-12-01）

- [实测、训练方法与范围](research_round_20260925_global/sar_rd_cv_training_20261201/ACTUAL_ZH.md) · [逐种子分数](research_round_20260925_global/sar_rd_cv_training_20261201/results.json)。Faster R-CNN / RetinaNet 各完成 3 次成像 SAR 短训，按锁定阈值的平均召回率为 75.6% / 73.8%。Maya4 和 OpenSAR 实测 RD 完成两项遮挡恢复实验，保留频率统计对照。真实 RD 船舶监督训练和精度未出。

<!-- SAR_RD_GOAL_20261201 -->
## 从聚焦 SAR 到同链 RD 的公开海面研究

[通俗图解与数据入口](research_round_20260925_global/sar_rd_goal_20261201/PLAIN_GUIDE_ZH.md) · [文献与实测对照](research_round_20260925_global/sar_rd_goal_20261201/RESEARCH_AND_EVIDENCE_ZH.md) · [工程指标](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_ZH.md) · [状态与结果索引](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md) · [复现入口](research_round_20260925_global/sar_rd_goal_20261201/REPRODUCIBILITY_ZH.md)。

三景同轨 VH 在西非 39 条缺测报警中复现五景同轨门。保住原 133 艘，计费 207→189，明确非船 29→26，实际公开读取从 167.77 MB 降到 110.61 MB。两景的进一步减报均为未关联，独立评分仍为零。 [历史回放](./research_round_20260925_global/sar_rd_goal_20261201/west_mixed_three_look_replay/RESULT_ZH.md) · [独立航片查核](./research_round_20260925_global/sar_rd_goal_20261201/labrador_eodms_aerial_admission/RESULT_ZH.md)

比雷埃夫斯改用与主要港区突发完整同时间窗的 12 月 3 日相邻 RAW。两次主突发的局部空间和时间内实读 10／4 个直接报告的 AIS 键，中心两侧各 30 秒实报 29／24 个，完整月表 CRC 验证通过。匿名 RAW 仍无回波，独立评分面积仍为零。 [比雷埃夫斯实际配对](./research_round_20260925_global/sar_rd_goal_20261201/harbor_piraeus_burst_pairing/RESULT_ZH.md) · [丹麦独立光学核查](./research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_independent_optical_support/RESULT_ZH.md)

西非纯 RD 的七月双侧门保持 136 艘并把固定名单计费从 439 降至 430，与原峰门联合为 136／427。联合比原峰门再少的五条均未关联。三个早期名册未重现旧全谱的四艘错删，双侧也未减少已知非船。历史计费查准 24.16%，正式独立整景仍未评分。 [实测与限制](./research_round_20260925_global/sar_rd_goal_20261201/west_adaptive_two_flank_transfer/RESULT_ZH.md)

比雷埃夫斯覆盖图层与时段内五个公开 RFInject 精确母景无交集，CEDA 四天 540 个归档不含对应的两片或同 datatake 切片。瑞典 SHARK 实读 13,400 行和 103 个时空采样点，三景无同日采样，第四景所查月档为空。独立评分面积未增加。 [精确 AIS 覆盖](./research_round_20260925_global/sar_rd_goal_20261201/harbor_piraeus_public_raw_catalogue/RESULT_ZH.md) · [SHARK 实测](./research_round_20260925_global/sar_rd_goal_20261201/smhi_ship_sample_native_join/RESULT_ZH.md)

澳大利亚 Port Phillip 查询锚点的三个 2025 年 10 月 RAW 母景中，5A44 名义采集期间有一条民船 AIS 实报。全月 1,473,761 条民船记录的同船相邻间隔最短一小时，无法用作过境双侧连续见证。三个原始档案均无匿名回波，独立评分面积仍为零。 [实读与评分状态](./research_round_20260925_global/sar_rd_goal_20261201/aodn_amsa_australasia_iw_admission/RESULT_ZH.md)

在同一批 592 个原生波形候选上，同侧、异侧和功率平衡控制均未通过七月保船减报门。原合并近轨联合点 136／427 精确复现。中心分支多去 1 条明确非船并漏 1 艘原船。 [纯 RD 复算](./research_round_20260925_global/sar_rd_goal_20261201/west_directional_flank_holdout/RESULT_ZH.md) · [民用独立参照筛查](./research_round_20260925_global/sar_rd_goal_20261201/haxr_utc_native_iw_admission/RESULT_ZH.md)

巴斯海峡 2025 年 10 月官方 PDF 记载 512,595 条逐船报位及 15 分钟抽稀。与 5A44 名义足迹约 44,325 km² 几何相交，并实际读到同批次聚焦 VH 的 TIFF 首段。实际 AIS 行及可用原始回波未获得，正式评分面积未增加。 [公开数据核对](./research_round_20260925_global/sar_rd_goal_20261201/amsa_bass_strait_subarea_admission/RESULT_ZH.md)

三组公开海事数据实读。新加坡重建 18 景官方 Sentinel‑1 身份，15 景候选均无匿名 RAW 同次；DARTIS 的 1,063 个 IW 产品无同条带且标签是油膜；MaCVi 船摄有 1,136 个实船框，公开帧索引缺 UTC/GNSS。独立工程评分保持未评分。 [复现入口](./research_round_20260925_global/sar_rd_goal_20261201/dartis_macvi_acquisition_label_join/RESULT_ZH.md)

纯 RD 同一波形最多 64 脉冲时双侧仍 136／430，旧两门联合变为 135／426。最多 32 脉冲联合变 98／404，沿用原阈会少 38 艘。要求最长与短窗同时支持复现 136／427，正式整景仍未评分。 [实测与冻结口径](./research_round_20260925_global/sar_rd_goal_20261201/west_pooled_ridge_nested_aperture/RESULT_ZH.md)

PANGAEA 三艘新增科研船的 21 张导航表实际读取 109,512 条位置。12 条近时均景外，54 条景内最接近也距过境 5.19 天。荷兰 Pelagia 公开站位未增加同期船位，独立整景未评分。 [来源与覆盖](./research_round_20260925_global/sar_rd_goal_20261201/pangaea_large_research_vessel_native_join/RESULT_ZH.md)

挪威 2BCB LoVe 站匹配一物理 IW3 突发。第 12 组真实首包与官方突发相差 9 μs，实读 657,906 B 压缩回波并计算 16×512 原生 RD。站位目前只建立名义足迹对应，LoVe 与 SmartBay 均未取得同期可读声学文件，正式仍未评分。 [公开回波复读](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_love_acoustic_admission/RESULT_ZH.md)

CSIRO 的独立船载 5 秒 GPS 与三次澳洲过境、五个名义母切片匹配，按 UTC 去重 29 条。8603 同批 IW1 的局部时窗由相邻 GPS 夹逼，实读同批聚焦 VH 9,409 个像元。局部未定标功率对比 11.068 dB，尚未作亮点身份匹配。原始回波匿名 0 字节，正式面积仍为零。 [澳洲独立候选](./research_round_20260925_global/sar_rd_goal_20261201/csiro_public_ownship_iw_admission/RESULT_ZH.md)

LoVe 官方站位较整分坐标差约 887 米。第 12 组实测定出站上方 64 脉冲窗口，六种条件的峰均低于同窗最高对照；2016 年建成 Hovden 航标同突发另测 64×183，同样未确认亮点身份。 [原生读数](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_love_surface_geometry/RESULT_ZH.md) · [科考船跨景结果](./research_round_20260925_global/sar_rd_goal_20261201/csiro_cross_take_focused_control/RESULT_ZH.md)

挪威渔业局公开 VMS 实读 3,741,753 行。2BCB 母窗前后各 180 秒有 6 艘，第 12 组有 1 艘但与实测 64 包相差约 2 分 11 秒、距 LoVe 站 47.48 km，精确时窗零记录。VMS 仅覆盖档案所收对象，正式评分面积仍为零。 [独立位置实读](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_vms_native_join/RESULT_ZH.md) · [历史固定物](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_hovden_fixed_aids/RESULT_ZH.md)

挪威 2BCB 七艘 VMS 有真实前后报位，但两边各在 180 秒内的为零。两艘推算落第 12 组，其约一小时端点间隔的同日插值经验只有 58.5% 在 200 米内，未做原生命中判定。 [挪威时空诊断](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_vms_bracket_geometry/RESULT_ZH.md) · [CSIRO 新航次](./research_round_20260925_global/sar_rd_goal_20261201/csiro_hobart_additional_ownship/RESULT_ZH.md)

2BCB 养殖调查的历史聚焦定位程序将影像行数当作海面高度，局部取样中心偏移约 19.02 km。已修复并实读校正像元，原 +3.79/+7.54 dB 替换为 +9.89/+11.88 dB；原生 RD 未走该函数。 [公开更正](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_hovden_focused_controls/HEIGHT_CORRECTION_ZH.md) · [新相机实读](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_lillevik_camera_native_join/RESULT_ZH.md)

Hovden 固定航标附近实读同期 VV/VH 两极化科学像元。比水对照最强峰，目标邻域 VH/VV 高 6.02/7.35 dB；比陆对照最强峰分别低 4.64、高 4.44 dB。背景和极化会改变固定位置相对亮度，尚未确认独立散射体，正式整景仍未评分。 [原像元与对照](./research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_hovden_focused_controls/RESULT_ZH.md)

[SAR→RD 分支脉冲窗长实测](research_round_20260925_global/sar_rd_goal_20261201/west_branch_specific_native_apertures/RESULT_ZH.md) 在相同阈值下复现 136 艘、427 条计费报警，双侧输入脉冲减少 47.0%。 [独立船位来源核查](research_round_20260925_global/sar_rd_goal_20261201/amundsen_second_navigation_iw_roster/RESULT_ZH.md) · [挪威航管及科研拖采](research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_ices_norvts_independent_join/RESULT_ZH.md)

[民用船位独立证据筛查](research_round_20260925_global/sar_rd_goal_20261201/civil_lidar_rfinject_admission/RESULT_ZH.md)，复核舟山、泰晤士和 Solent 与公开 RAW 的同期可用范围，未新增评分面积。

[SAR→RD 历史误报身份分层](research_round_20260925_global/sar_rd_goal_20261201/west_rd_confirmed_nonship_evidence_bounds/RESULT_ZH.md) 量化明确非船稳定性、外部同址旁证及乐观查准上界。

[SAR→RD 独立船舶同期参照](research_round_20260925_global/sar_rd_goal_20261201/ballard_lock_operational_native_candidate/RESULT_ZH.md) 为西雅图过闸实录与同次 IW，另有 [Valencia 港声学参照](research_round_20260925_global/sar_rd_goal_20261201/portia_valencia_public_raw_admission/RESULT_ZH.md)。两条路线尚待可读同期原始回波。

[SAR→RD 同频谱峰的真回波对照](research_round_20260925_global/sar_rd_goal_20261201/west_native_flank_spectral_specificity/RESULT_ZH.md) 未通过七月预锁保船与减非船条件，保留晚日同删错频的负结果。

[Ballard 同次双极化聚焦实读](research_round_20260925_global/sar_rd_goal_20261201/ballard_lock_coincident_grd_tiles/RESULT_ZH.md) 并 [核实 AIS 和公开摄像范围](research_round_20260925_global/sar_rd_goal_20261201/ballard_lock_independent_visibility/RESULT_ZH.md)。当前尚缺同次原始回波与逐船完整真值。

[Valencia 三景局部声学同期](research_round_20260925_global/sar_rd_goal_20261201/portia_valencia_all_iw_sources/RESULT_ZH.md) 与 [中心减近轨的频峰歧义](research_round_20260925_global/sar_rd_goal_20261201/west_rd_reciprocal_peak_phase_evidence/RESULT_ZH.md) 补充 RD 参照来源和可复算物理反例。

[SAR→RD 邻轨谱峰漂移实测](research_round_20260925_global/sar_rd_goal_20261201/west_local_peak_drift_control/RESULT_ZH.md) 保留真时间、错序和背景控制的冻结负结果。

[墨西哥湾及佛罗里达独立过闸记录](research_round_20260925_global/sar_rd_goal_20261201/usace_gulf_florida_independent_lock_native_join/RESULT_ZH.md) 和 [Valencia 同期聚焦像元实读](research_round_20260925_global/sar_rd_goal_20261201/portia_valencia_public_grd_tiles/RESULT_ZH.md) 补充时间、候选及回波可用范围。

[美国同期闸区 VV／VH 科学像元](research_round_20260925_global/sar_rd_goal_20261201/usace_gulf_florida_grd_lock_tiles/RESULT_ZH.md) 已真实解码，保留设施位置与船体身份的证据边界。

[特隆赫姆港独立相机时标实读](research_round_20260925_global/sar_rd_goal_20261201/trondheim_mut_native_clock_admission/RESULT_ZH.md) 给出实际像元和与原始雷达母景的同日对照。

[SAR→RD 航海固定物与同次回波复验](research_round_20260925_global/sar_rd_goal_20261201/west_chart_asof_current_gate/RESULT_ZH.md) 记录当前点的一次历史非船撤回、无可锁七月样本和原正式规则。

[西非过境前固定设施资料](research_round_20260925_global/sar_rd_goal_20261201/west_predated_facility_nosdra_coverage/RESULT_ZH.md) 对监管事故资料的时间、实际覆盖和附加归因进行了核对。

[英吉利海峡公开原生 RD 和民用同期事件](research_round_20260925_global/sar_rd_goal_20261201/manche_cab1_secmar_operational_raw_join/RESULT_ZH.md) 提供两个真实窗口、事件时钟和船位证据边界。

[英吉利海峡事件地点与原生斜距格](research_round_20260925_global/sar_rd_goal_20261201/manche_cab1_secmar_point_geometry/RESULT_ZH.md) 核对了三个静态地理点与既有原生距离窗口。

[英吉利海峡三个事件地点斜距窗实读](research_round_20260925_global/sar_rd_goal_20261201/manche_cab1_secmar_event_columns/RESULT_ZH.md) 补足旧距离窗无交的实际原生 RD 读数。

[英吉利海峡两处有效波束的原生回波](research_round_20260925_global/sar_rd_goal_20261201/manche_cab1_secmar_beam_support/RESULT_ZH.md) 区分了原距离补读与真实空间照射。

[海峡跨块的真实波束窗](research_round_20260925_global/sar_rd_goal_20261201/manche_cab1_secmar_cross_chunk_support/RESULT_ZH.md) 与 [独立同期船位核查](research_round_20260925_global/sar_rd_goal_20261201/manche_cab1_independent_exposure/RESULT_ZH.md) 记录三处地理支撑及船位边界。

[格但斯克同日岸拍与雷达曝光](research_round_20260925_global/sar_rd_goal_20261201/gdansk_115f_shore_photo_clock/RESULT_ZH.md) 核对两个商用船观察与同次雷达窗的时差。

[RD 留出采集、地点与候选覆盖复核](research_round_20260925_global/sar_rd_goal_20261201/west_rd_held_acquisition_and_location_audit/RESULT_ZH.md) 给出外部三段小头的训练复用与北欧候选几何改进量。

[SAR→RD 当前实测成效与验收差距](./research_round_20260925_global/sar_rd_goal_20261201/RD_EFFECTIVENESS_20261207_ZH.md)。同源共享斜距表征已有实证；丹麦真实回波筛查和西非历史重放均减少报警，独立整景仍未评分。

丹麦同母景的宽域复算区分了候选覆盖、报警预算和跨突发限制。塞图巴尔找到了实际覆盖港区的同轨原始切片，公开入口尚未取得回波，邻段已实测。 [宽域预算](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_wide_candidate_budgets/RESULT_ZH.md) · [塞图巴尔覆盖](research_round_20260925_global/sar_rd_goal_20261201/setubal_f2a8_port_clock_boundary/RESULT_ZH.md)

Klaipėda 同次原始场景取得四条官方港务泊位旁证，时间和双极化足迹可核验。过境船心与正式评分水域仍缺。 [官方港务与雷达时窗](research_round_20260925_global/sar_rd_goal_20261201/baltic_klaipeda_actual_port_clock/RESULT_ZH.md)

丹麦真实细格选窗在前 280 条、200 m 的主读仍只对应 1／14 艘，窗长和错周期对照均已实测。 [细格回波复算](research_round_20260925_global/sar_rd_goal_20261201/october_subcell_window_gate/RESULT_ZH.md)

Klaipėda 公开原生回波已在四处同期登记泊位附近实读四个有支持的局部窗，曝光船心与完整水域仍待核验。 [四窗实测](research_round_20260925_global/sar_rd_goal_20261201/klaipeda_5996_iw1_berth_echo/RESULT_ZH.md)

Klaipėda 同次 VV/VH 实测确认三处较大强散射块与岸线邻域连通，曝光船心仍待独立核验。 [港区岸线对照](research_round_20260925_global/sar_rd_goal_20261201/klaipeda_5996_focused_berth_reference/RESULT_ZH.md)

圣托里尼 DD75 取得同次科学回波和该日民用邮轮的独立到访旁证，尚无秒级地面位置供计分。 [原始回波与时钟对照](research_round_20260925_global/sar_rd_goal_20261201/aegean_dd75_santorini_civil_clock/RESULT_ZH.md)

丹麦两组固定原生报警的亚格精轨重定位未改善 120／200／240 m 历史地面匹配。公开回波及配对口径已复算。 [亚格位置验证](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_fixed_alarm_subbin/RESULT_ZH.md)

真实配对裁片的偏轴尾迹搜索在三幅样本的留出段均未复现，聚焦尾迹还未具备作原生 RD 定位附加约束的证据。 [旋转及横移对照](research_round_20260925_global/sar_rd_goal_20261201/wake_axis_crosscheck/RESULT_ZH.md)

圣托里尼 DD75 八类实际公开资料查验未获得同秒完整逐船清单。 [独立评估资料边界](research_round_20260925_global/sar_rd_goal_20261201/aegean_dd75_independent_census_frontier/RESULT_ZH.md)

Fira 旧港固定锚点实读同次 DD75 原生 64 脉冲窗，生产绑定、波束模型和实际波形均有回执。 [定址回波](research_round_20260925_global/sar_rd_goal_20261201/aegean_dd75_fira_native/RESULT_ZH.md)

丹麦 44A7 G10 在 14 条固定报警上实读同次双极化，尚无报警能同时满足原生斜距与完整的尾迹对照条件。 [实际支持核验](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_g10_wake_inputs/RESULT_ZH.md)

西非固定纯 RD 136／427 点的四邻距复预测未通过七月保船减明确非船门，晚日保留原输出。 [真实复回波对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_flank_complex_prediction/RESULT_ZH.md)

MSSWD 光学标注可恢复的 42 个母产品与 145 个公开 IW 原始母景没有同期同地候选。 [目录与足迹实查](research_round_20260925_global/sar_rd_goal_20261201/msswd_native_clock_geo/RESULT_ZH.md)

芬兰 Oulu 取得两个不同船舶登记的泊位同期旁证及同次原生突发真实回波，正式评分仍待独立定址。 [港务与回波](research_round_20260925_global/sar_rd_goal_20261201/oulu_eb0c_portnet_presence/RESULT_ZH.md)

西非原生频距谱连通又保留了 136／427 父点，历史诊断未建立可上线的减误报收益。 [谱峰连接验证](research_round_20260925_global/sar_rd_goal_20261201/west_native_rd_peak_connectivity/RESULT_ZH.md)

Oulu 港区代表点所在格与既有 EB0C 严格海域没有交叠，新港务旁证和旧实扫范围保持各自口径。 [海面分母审计](research_round_20260925_global/sar_rd_goal_20261201/oulu_eb0c_legacy_water_scope/RESULT_ZH.md)

Oulu 两处同期登记泊位附近实读真实原生 RD，OR/102 在固定 64 脉冲实际窗口有双侧同期报位。完整港池仍未正式评分。 [回波和几何](research_round_20260925_global/sar_rd_goal_20261201/oulu_eb0c_berth_native_windows/RESULT_ZH.md) · [报位时钟](research_round_20260925_global/sar_rd_goal_20261201/oulu_eb0c_ais_berth_reference/RESULT_ZH.md)

Oulu 港务图与市政历史正射配准已核验两个泊位参考岸段。 [岸线复算](research_round_20260925_global/sar_rd_goal_20261201/oulu_eb0c_berth_georeference/RESULT_ZH.md)

OR/102 同期 AIS 天线在真实原生 RD 内有可复算的局部回波，岸侧固定点更亮，船体归属仍未独立核验。 [同窗对照](research_round_20260925_global/sar_rd_goal_20261201/oulu_eb0c_ais_native_support/RESULT_ZH.md)

OR/102 查得公开申报的船体尺度及 AIS 天线偏置，另时光学仍不能核验目标身份。 [尺度与光学对照](research_round_20260925_global/sar_rd_goal_20261201/oulu_eb0c_or102_hull_geometry/RESULT_ZH.md)

Oulu 聚焦覆盖核验已区分 EB0C 产品 4E82 和同轨邻切片 6093，邻片主亮区连岸。 [同轨双极化数据](research_round_20260925_global/sar_rd_goal_20261201/oulu_focused_grd_boundary/receipt.json)

Oulu 申报船轴、同频和两个同支撑水侧偏移已在同一真实 VV 窗核验。 [局部受控比较](research_round_20260925_global/sar_rd_goal_20261201/oulu_or102_hull_axis_rd_comparison/RESULT_ZH.md)

[SAR→RD 新留区标签与同轨实读](research_round_20260925_global/sar_rd_goal_20261201/opensar_region_heldout_nonship_intake/RESULT_ZH.md) 已核定 OpenSAR 2228 标签池，尚无距压阵列。 [Oulu 同轨对照](research_round_20260925_global/sar_rd_goal_20261201/oulu_6c9d_adjacent_revisit/RESULT_ZH.md) 已完成聚焦局部实读，独立整景仍未评分。

[SAR→RD 实际 1D44 回波入场](research_round_20260925_global/sar_rd_goal_20261201/opensar_streaming_evaluation_intake/RESULT_ZH.md) 已从公开包流式读取并验证 8 张新母景 VH 阵列，未写原始数据，独立评分仍待。

[SAR→RD 外部设施方向对照](research_round_20260925_global/sar_rd_goal_20261201/deepowt_look_side_negative/RESULT_ZH.md) 和 [Marconi 岸机同步核查](research_round_20260925_global/sar_rd_goal_20261201/marconi_coastcam_s1_native_join/RESULT_ZH.md) 已提供实际读数与范围，两条均未新增正式评分海域。

[SAR→RD 1D44 留区亮度复验](research_round_20260925_global/sar_rd_goal_20261201/opensar_2228_targeted_intake/RESULT_ZH.md) 已取得 55 船和 26 明确非船实测窗，固定读出未形成可靠排序。

[SAR→RD 2228 与 1D44 固定模型实测](research_round_20260925_global/sar_rd_goal_20261201/opensar_2228_targeted_intake/FROZEN_RESULT_ZH.md) 已解码 220 张留区裁片，平均谱在 2228 条件对象测试上改善，1D44 未复现。

[SAR→RD 44A7 夜间独立搜证](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_night_reference_frontier/RESULT_ZH.md) 已核实外部可见性及剩余 95 条待判告警，独立整景仍未评分。

[SAR→RD 难负例与等预算对照](research_round_20260925_global/sar_rd_goal_20261201/opensar_spectral_tail_holdout/PROTOCOL_ZH.md) 已完成验证锁定，并补记 [Marconi 录制期证据](research_round_20260925_global/sar_rd_goal_20261201/marconi_coastcam_s1_native_join/RECORDING_FOLLOWUP_ZH.md)。

[SAR→RD 44A7 加拿大与欧盟官方文件](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_eodms_emsa_reference/RESULT_ZH.md) 已复核实际目录与年度事件表对同期船舶真值的覆盖。

[SAR→RD 低误报难负例交叉检验](research_round_20260925_global/sar_rd_goal_20261201/opensar_spectral_tail_holdout/RESULT_ZH.md) 六个同预算小头已完成实际训练和两母景复验，跨场收益未建立。

[SAR→RD Kattegat 档案范围复核](research_round_20260925_global/sar_rd_goal_20261201/kattegat_public_reference_raw_join/ARCHIVE_SCOPE_FOLLOWUP_ZH.md) 已查作者两个补充索引，与当前可读原始母景仍无同期交集。

[SAR→RD 斜距谱邻接控制](research_round_20260925_global/sar_rd_goal_20261201/opensar_range_adjacency/PROTOCOL_ZH.md) 已完成等容量训练和验证锁定，留区回放已启动。

[SAR→RD 民用航拍名单与原始母景](research_round_20260925_global/sar_rd_goal_20261201/civil_aerial_boat_census_admission/RESULT_ZH.md) 追加了加拿大和法国公开航拍的实际可用性核验。

[SAR→RD 假设核查：相邻斜距功率](research_round_20260925_global/sar_rd_goal_20261201/opensar_range_adjacency/RESULT_ZH.md) 等容量控制的留区回放已完成，未建立保船减误报收益。

[SAR→RD Iffezheim 公共短窗入场](research_round_20260925_global/sar_rd_goal_20261201/iffezheim_rhine_closed_reach_native/ECHO_INTAKE_ZH.md) 两个不同母景已取得实际复波形，完整占用状态未评分。

[SAR→RD Iffezheim 两个公共窗的可复现时钟](research_round_20260925_global/sar_rd_goal_20261201/iffezheim_rhine_closed_reach_native/RESULT_ZH.md) 已补官方突发及实际包时、原始数据读数和停航范围。

[SAR→RD 聚焦教师对难负例的实际纠错](research_round_20260925_global/sar_rd_goal_20261201/opensar_teacher_hard_pair_audit/RESULT_ZH.md) 完成严格地点入场及错配分析，未启用学生蒸馏。

[SAR→RD E642 补齐22处固定设施](research_round_20260925_global/sar_rd_goal_20261201/adriatic_e642_fixed_support_extension/RESULT_ZH.md) 已完成真实短窗与频率符号对照，并保留无正式计分状态。

[SAR→RD Iffezheim 闸室斜距核查](research_round_20260925_global/sar_rd_goal_20261201/iffezheim_lock_geolocation/RANGE_CHECK_ZH.md) 两个旧读窗已证实不覆盖闸室名义斜距。

[SAR→RD Iffezheim 闸室名义斜距真实回波](research_round_20260925_global/sar_rd_goal_20261201/iffezheim_targeted_native_windows/RESULT_ZH.md) 两个公共短窗已实读，未判占用与整景误报。

[SAR→RD Iffezheim 公开同期图像核查](research_round_20260925_global/sar_rd_goal_20261201/iffezheim_independent_witness/RESULT_ZH.md) 追加真实媒体读取和局部洪水掩膜缺测统计。

[SAR→RD Iffezheim 生产距离修正实测](research_round_20260925_global/sar_rd_goal_20261201/iffezheim_production_range_recheck/RESULT_ZH.md) 已复算同一原始回波的真实读数并保留占用未判状态。

[OpenSAR 子波束低误报对照](research_round_20260925_global/sar_rd_goal_20261201/opensar_swath_false_budget/PROTOCOL_ZH.md) 已在作者验证区锁定三读出阈值；历史两景实读及排序边界待核。

[公开 SAR→RD 阶段成效](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 汇总共享距离带、历史检测、误报预算及对齐训练长度，独立整景尚未评分。

[OpenSAR 子波束低误报实测](research_round_20260925_global/sar_rd_goal_20261201/opensar_swath_false_budget/RESULT_ZH.md) 完成两留区 220 裁片真实回放，子波束校准未取得主档稳定收益，保留对象排序上限。

[OpenSAR 周期多普勒和 IW3 训练对照](research_round_20260925_global/sar_rd_goal_20261201/opensar_cyclic_doppler/PROTOCOL_ZH.md) 已登记小型等预算实测。

[OpenSAR 新增 IW3 强负例与四臂验证](research_round_20260925_global/sar_rd_goal_20261201/opensar_cyclic_doppler/calibration.json) 已完成验证锁阈，留区外推回放待核验。

[OpenSAR 128 个实测 IW3 非船准入](research_round_20260925_global/sar_rd_goal_20261201/opensar_train_iw3_nonship_intake/RESULT_ZH.md) 记录真实复窗和独立内部地理留区。

[IW3 新非船在两个内部地点留出上的实测](research_round_20260925_global/sar_rd_goal_20261201/opensar_iw3_geo_holdout/RESULT_ZH.md) 减误报但损失船舶召回。

[OpenSAR 新负例曝光核验](research_round_20260925_global/sar_rd_goal_20261201/opensar_cyclic_doppler/EXPOSURE_AUDIT_ZH.md) 已确认同预算四臂中的对象重复范围。

[芬兰民船光学标签旧版核对](research_round_20260925_global/sar_rd_goal_20261201/finnish_recreational_optical_version_check/RESULT_ZH.md) 完成实际读取及物理采集版本交集。

[福建民船光学采集和全球 RAW 时钟核验](research_round_20260925_global/sar_rd_goal_20261201/fujian_manual_global_raw_clock/RESULT_ZH.md) 扩大到官方原始目录，未形成整景配对。

[IW3 模型等预算抽样验证](research_round_20260925_global/sar_rd_goal_20261201/opensar_iw3_exposure_weighting/PROTOCOL_ZH.md) 保留地理隔离和已固定的评分条件。

[IW3 等预算抽样对照实测](research_round_20260925_global/sar_rd_goal_20261201/opensar_iw3_exposure_weighting/RESULT_ZH.md) 检验过采样、弱船保留和误报变化。

[周期多普勒卷积和 IW3 新负例实测](research_round_20260925_global/sar_rd_goal_20261201/opensar_cyclic_doppler/RESULT_ZH.md) 完成四臂同预算训练与两景正式范围外的真实回放。

[OpenSAR 弱船召回边界排序](research_round_20260925_global/sar_rd_goal_20261201/opensar_recall_margin_loss/PROTOCOL_ZH.md) 已预先登记相同输入和等量随机船对照。

[IW3 现有分数的零误报上界](research_round_20260925_global/sar_rd_goal_20261201/opensar_iw3_pauc_ceiling/RESULT_ZH.md) 核验有限对象窗口和固定分数族。

[OpenSAR 弱船召回边界训练结果](research_round_20260925_global/sar_rd_goal_20261201/opensar_recall_margin_loss/RESULT_ZH.md) 完成同批五种损失实训，两地点正负结果均保留。

[Valencia 1F23 官方航摄曝光核查](research_round_20260925_global/sar_rd_goal_20261201/valencia_1f23_cnig_airframe_admission/RESULT_ZH.md) 对真实足迹内五处沿岸地点进行了访问。

[OpenSAR 实际距压中心偏差验证](research_round_20260925_global/sar_rd_goal_20261201/opensar_measured_center_sensitivity/PROTOCOL_ZH.md) 已锁全真波形共同支持和冻结阈值。

[ADC5 和 5996 两民用时钟来源核查](research_round_20260925_global/sar_rd_goal_20261201/adc5_5996_nasa_civil_clock/RESULT_ZH.md) 新读官方航天照片足迹和赛事文件。

[直布罗陀 8D3A 现代目录与原始测量访问](research_round_20260925_global/sar_rd_goal_20261201/ls_ssdd_8d3a_modern_repositories/RESULT_ZH.md) 已用官方入口复核。

[真实距压窗口偏移的敏感性](research_round_20260925_global/sar_rd_goal_20261201/opensar_measured_center_sensitivity/RESULT_ZH.md) 完成真实共同支持及已锁分数复验。

[OpenSAR 二维斜距–多普勒结构对照](research_round_20260925_global/sar_rd_goal_20261201/opensar_joint_rd_shape/PROTOCOL_ZH.md) 已登记相同参数和输入支持。

[OpenSAR 无训练边际功率读出](research_round_20260925_global/sar_rd_goal_20261201/opensar_range_doppler_dependence_readout/RESULT_ZH.md) 记录两个内部地点真实低尾证据与冻结阈值。

[挪威四景国家航拍档案核验](research_round_20260925_global/sar_rd_goal_20261201/norway_airborne_frame_archive_admission/RESULT_ZH.md) 保存实际公开查询及识别局限。

[OpenSAR 真实二维结构实训与等边际控制](research_round_20260925_global/sar_rd_goal_20261201/opensar_joint_rd_shape/RESULT_ZH.md) 保存全部指标及低误报负结果。

[意大利官方到离港时钟和泊位数据准入](research_round_20260925_global/sar_rd_goal_20261201/italy_mnsw_public_actual_port_call/RESULT_ZH.md) 已读取公开实际事件及观察窗边界。

[拉韦纳近期预计 IW 采集与实际港务窗口](research_round_20260925_global/sar_rd_goal_20261201/ravenna_december_iw_prospective_join/RESULT_ZH.md) 给出有据可复核的前瞻候选。

[OpenSAR 边际浓度的跨母景复验](research_round_20260925_global/sar_rd_goal_20261201/opensar_marginal_concentration_replay/RESULT_ZH.md) 保留低尾正增量未迁移的负结果。

[OpenSAR 同频两侧护带学习](research_round_20260925_global/sar_rd_goal_20261201/opensar_simultaneous_flank/PROTOCOL_ZH.md) 已登记独立频移和等容量护带对照。

[OpenSAR 左右背景的真实差异](research_round_20260925_global/sar_rd_goal_20261201/opensar_flank_background_disagreement/RESULT_ZH.md) 和 [拉韦纳原始资产访问](research_round_20260925_global/sar_rd_goal_20261201/ravenna_d584_2bba_native_access/RESULT_ZH.md) 已实测。

[OpenSAR 同频／错频两侧护带实测](research_round_20260925_global/sar_rd_goal_20261201/opensar_simultaneous_flank/RESULT_ZH.md) 与 [克罗地亚民用岸机过船时钟](research_round_20260925_global/sar_rd_goal_20261201/adriatic_hearmyship_optical_clock_admission/RESULT_ZH.md) 已核验。

[原生 RD 的 CNN 与谱集中度联合阈值](research_round_20260925_global/sar_rd_goal_20261201/opensar_iw3_score_pair_frontier/RESULT_ZH.md) 在两个内部 IW3 留区增加 1–2 艘检出，明确非船数维持原工作点。低误报约束仍未满足。

[原生 RD 跨半窗实测](research_round_20260925_global/sar_rd_goal_20261201/opensar_crosshalf_joint_support/RESULT_ZH.md) 与 [武汉、青岛岸机观测核查](research_round_20260925_global/sar_rd_goal_20261201/wuhan_qingdao_shore_sensor_pair_admission/RESULT_ZH.md) 已复算，正式评分仍为 0 km²。

[西非历史误报分层与浅水门上限](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_final_nuisance_bounds/RESULT_ZH.md) 理想删除全部 25 条明确非船后仍有 149 条计费告警，常规浅水门会损失至少 38 艘现有参考船。

[挪威官方及威尔士岸机档核查](research_round_20260925_global/sar_rd_goal_20261201/kystverket_camera_iw_archive/RESULT_ZH.md) 未获得与所查原生 IW 同期的独立图像。

[跨半窗相邻斜距对照](research_round_20260925_global/sar_rd_goal_20261201/opensar_crossfit_range_competition/RESULT_ZH.md) 补检 2–3 艘的固定点证据仍受既有虚警约束。

[挪威独立民渡实际时钟](research_round_20260925_global/sar_rd_goal_20261201/oksfjord_entur_realtime_reference/RESULT_ZH.md) 找到近期秒级正对照，历史雷达日暂无同期事件。

[原生 RD 规则的 4681 冻结复验](research_round_20260925_global/sar_rd_goal_20261201/opensar_4681_crossfit_range_replay/RESULT_ZH.md) 和 [西非独立光学、夜光及热红外时钟](research_round_20260925_global/sar_rd_goal_20261201/west_independent_swath_clock/RESULT_ZH.md) 已实读。

[JRC SUMO 整景同批原始数据核查](research_round_20260925_global/sar_rd_goal_20261201/jrc_sumo_full_scene_exact_parent_admission/RESULT_ZH.md) 核到三份目录匹配，未获得科学波形与全水面独立船舶清点。

[同频背景归一固定点](research_round_20260925_global/sar_rd_goal_20261201/opensar_repeat_peak_gain_transport/RESULT_ZH.md) 内部 IW3 保船且小幅少报，4681/IW1 未复现。

[西非二次复核规模](research_round_20260925_global/sar_rd_goal_20261201/west_bounded_second_pass_workload/RESULT_ZH.md) 与 [Øksfjord 真实过境及渡轮记录](research_round_20260925_global/sar_rd_goal_20261201/oksfjord_entur_prospective_iw/RESULT_ZH.md) 已核验。

[Planet 与 EMS 的 145 场原始数据同期核查](research_round_20260925_global/sar_rd_goal_20261201/rfinject_planet_ems_optical_clock_join/RESULT_ZH.md) 已核实读和权限范围。

[IW3 真实非船阈值试验](research_round_20260925_global/sar_rd_goal_20261201/opensar_iw3_explicit_calibration/RESULT_ZH.md) 和 [Horten–Moss 同期航段正例](research_round_20260925_global/sar_rd_goal_20261201/horten_moss_entur_burst_backtest/RESULT_ZH.md) 已核验，尚无正式可评分水域。

[七月预锁的西非阈带二级复核](research_round_20260925_global/sar_rd_goal_20261201/west_band_two_gate_replay/RESULT_ZH.md) 实际回放少 3 条计费，明确低于所需改善；[舟山 MarScenes3D 对时](research_round_20260925_global/sar_rd_goal_20261201/marscenes3d_native_clock_admission/RESULT_ZH.md) 已核验。

[IW3 固定保船负例筛查](research_round_20260925_global/sar_rd_goal_20261201/opensar_iw3_identity_preserving_veto/RESULT_ZH.md) 和 [西非方向背景对照](research_round_20260925_global/sar_rd_goal_20261201/west_sector_background_repeat/RESULT_ZH.md) 已完成复算。

[挪威五个同期渡轮的独立 AIS 轨迹](research_round_20260925_global/sar_rd_goal_20261201/horten_moss_kystverket_position_join/RESULT_ZH.md) 可用于原生回波时钟复核，逐船信息留在内存。

[Horten–Moss 311802 同期真实原生 RD](research_round_20260925_global/sar_rd_goal_20261201/horten_moss_311802_native_transform/RESULT_ZH.md) 已公开复算口径并完成首个本地物理转换。

[NBS 挪威双过境真实 L0 与聚焦对照](research_round_20260925_global/sar_rd_goal_20261201/horten_moss_exact_native_focus_access/RESULT_ZH.md) 找到两个已有同期独立位置参照的公开原生母景。

[Horten–Moss 311802 航道外同期 AIS 证据](research_round_20260925_global/sar_rd_goal_20261201/horten_moss_311802_water_scope/RESULT_ZH.md) 确认两个独立轨迹，实际可评分水域尚未建立。

[Horten–Moss 三渡轮的原生 RD 距离支撑](research_round_20260925_global/sar_rd_goal_20261201/horten_moss_311802_projected_support/RESULT_ZH.md) 已实测，仍待局部天线与散射归属验证。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 已更新两次严格同轨历史读数及盲筛漏船与错位对照。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 已更新固定门在第三次过境盲扫的验证，以及真实船、明确非船中心的等预算排序实训。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 已更新三次过境和 311802 全海面格的跨半窗同预算对照，保留固定 8 dB 失败。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 已更新预先圈定水面的原生盲扫、告警变化及独立整景验收口径。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 已更新挪威两次独立过境的主瓣选窗等预算实测和整景验收状态。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 已更新 311802 主瓣内真实回波等预算复查和同期整景验收状态。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_RESEARCH_OUTCOME_20261207_ZH.md) 中更新 311802 已知船位原生回波对照，含 2／3 主结果、弱参照和正式验收状态。

[SAR→RD 实测成效与工程差距](research_round_20260925_global/sar_rd_goal_20261201/RD_EFFECTIVENESS_20261207_ZH.md)　同次斜距共享表征有实证，西非纯 RD 历史回放召回 82.42%、计费查准 24.16%。北欧扩充候选可覆盖更多 AIS 参考，固定报警量的关联仍少。独立整景尚未评分。

**[SAR→RD 实测进展与验收差距](research_round_20260925_global/sar_rd_goal_20261201/RD_PROGRESS_CHECK_20261207_ZH.md)**　154 组真实同次配对验证共享斜距带。历史开发回放中纯 RD 召回 82.42%，计费查准 24.16%。加入聚焦 SAR 重访的固定比较为 80.00%、42.58%。正式独立整景尚待评分。

311802 在同一 21.094355 km² 与固定 8 dB 下，VV 找到三个同期参照，VH 为零，同频合取的宽门减量存在错频对照。 [真实极化对照](research_round_20260925_global/sar_rd_goal_20261201/horten_311802_native_dualpol_blind/RESULT_ZH.md)

公开 RD 第三过境 A8BD 已复核双极化真实波形。意大利协调海试同期原始目录可定位，MIT 与克罗地亚公开观察已确切对时。 [第三过境与复算](research_round_20260925_global/sar_rd_goal_20261201/horten_a8bd_092712_vv_vh_pair/RESULT_ZH.md) · [现场真值调查](research_round_20260925_global/sar_rd_goal_20261201/ueikap_controlled_campaign_rd_admission/RESULT_ZH.md)

A8BD 第三次过境固定阈值的 VV 出现重复检出增量，在共同水域相同前 10 条的比较持平。 [第三次盲扫](research_round_20260925_global/sar_rd_goal_20261201/horten_a8bd_092712_dualpol_blind/RESULT_ZH.md)

Warnemünde 港区精确雷达时窗已与两张真实岸基近时照片夹测。照明与相机标定继续限制正式评分。 [同期真值调查](research_round_20260925_global/sar_rd_goal_20261201/warnemunde_dual_shore_camera_native/RESULT_ZH.md)

Warnemünde 97AF 已公开实读双极化距频窗，前后港口画面可辨民船，最近后帧晚于真实接收 7.22 秒。 [原始距频与独立旁证](research_round_20260925_global/sar_rd_goal_20261201/warnemunde_97af_native_echo/RESULT_ZH.md) · [岸机实况](research_round_20260925_global/sar_rd_goal_20261201/warnemunde_97af_optical_truth/RESULT_ZH.md)

新实测完成 Warnemünde 港 357 格、13.53 km² 的同链真实双极化盲扫。固定门候选数增加，未核验候选身份；基尔港已找到名义重合的白昼岸机帧。 [最新盲扫](research_round_20260925_global/sar_rd_goal_20261201/warnemunde_97af_positioned_blind_scan/RESULT_ZH.md) · [基尔岸机时钟](research_round_20260925_global/sar_rd_goal_20261201/kiel_july_daylight_camera_native_join/RESULT_ZH.md)

独立评分证据实核了基尔岸机拼接时钟及 Hunte 河岸基 LiDAR 观测窗，并复算三次过境同报警数量的船舶匹配。 [独立真值审查](research_round_20260925_global/sar_rd_goal_20261201/kiel_daylight_optical_time_bound/RESULT_ZH.md) · [等量告警结果](research_round_20260925_global/sar_rd_goal_20261201/RD_MATCHED_ALERT_AUDIT_20261207_ZH.md)

基尔港 A9F3 已核原始包时钟、局部主瓣和双极化真实 RD 的固定条件对照。 [真实回波结果](research_round_20260925_global/sar_rd_goal_20261201/kiel_a9f3_three_anchor_echo/RESULT_ZH.md) · [独立观测时标](research_round_20260925_global/sar_rd_goal_20261201/kiel_a9f3_mainlobe_timing/RESULT_ZH.md)

基尔候选水面已完成原生主瓣包络、相机外参可辨性与时序空水域复查，浦项多传感器独立档案也完成同场准入。 [基尔配准实测](research_round_20260925_global/sar_rd_goal_20261201/kiel_a9f3_camera_calibration_review/RESULT_ZH.md) · [浦项定时核验](research_round_20260925_global/sar_rd_goal_20261201/pohang_poLaRIS_native_clock_admission/RESULT_ZH.md)

新增公开海事 RD 联合误报预算复算，以及瑞典和挪威民用观测源的实际计时核验。 [联合预算](research_round_20260925_global/sar_rd_goal_20261201/rd_joint_acceptance_budget_audit/RESULT_ZH.md) · [瑞典相机归档](research_round_20260925_global/sar_rd_goal_20261201/goteborg_alvsborgsbron_aisaux_independent_clock/RESULT_ZH.md) · [挪威港相机](research_round_20260925_global/sar_rd_goal_20261201/kristiansand_road_camera_prospective_iw/RESULT_ZH.md)

**[聚焦 SAR 到实测 RD：模型、数据和验收结果](research_round_20260925_global/sar_rd_goal_20261201/SAR_TO_RD_MODEL_ZH.md)** · [运行聚焦训练分类器](research_round_20260925_global/sar_rd_goal_20261201/native_rd_predict/README_ZH.md)　用公开聚焦海面作弱背景训练，三个较晚日期的未登记海窗报船由 170/174 降为 9/174，同时已知有船图命中由 160/190 降至 126/190。对齐到相同 80% 裁片召回，未登记海面报船从 169 降为 82。将新模型接回盲搜索，预先锁定的高召回点检出 136/165 艘、额外报警 653 次，面积预算 3 次。[训练和种子差异](research_round_20260925_global/sar_rd_goal_20261201/native_rd_empty_training/RESULT_ZH.md) · [补零与有效范围](research_round_20260925_global/sar_rd_goal_20261201/native_rd_empty_support/RESULT_ZH.md) · [真实搜索及乱配](research_round_20260925_global/sar_rd_goal_20261201/weak_background_chart_rerank/RESULT_ZH.md)。

挪威同频背景与分半相位实验已独立复跑。候选锁逐字节一致，八个分支评分一致，官方 AIS 响应长度相差 1 B。[复配实测与复核](./research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_civil_fixed_filters/RESULT_ZH.md)

西非设施邻域外分类补查保留历史同一 133 艘，八九月诊断少 82 条未关联。七月少一艘，按保护准则冻结点仍为 133 艘、264 次计费。[WorldCover 分类补查](./research_round_20260925_global/sar_rd_goal_20261201/west_outside_oil_worldcover/RESULT_ZH.md)

同对象斜距特征蒸馏三臂补齐 500 等效轮的方案已登记。使用同一批配对对象、教师、学生与采样次序。[延长档方案](./research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_order_control_500/STUDY_ZH.md)

训练预算核对新增 Sentinel-1 原始回波 500 轮作者对照与 12 月聚焦方法的可核范围。[训练长度对照](./research_round_20260925_global/sar_rd_goal_20261201/TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)

斜距有序、乱序和均值三臂已实跑 500 等效轮，完整拟合各为 2,855 更新／种子。历史已定位窗同检 96 艘，明确非船误判分别 23、28、24，功率护带 12。[300／500 轮实测](./research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_order_control_500/RESULT_ZH.md)

斜距顺序 500 等效轮独立复训，冻结阈值锁和全部匿名成绩逐字节一致。[实测与独立复训](./research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_order_control_500/RESULT_ZH.md)

设施外年度陆地类别用独立 Landsat 月度水体及前月、东移对照复核，已登记锁点和公开稀疏读图。[复核方案](./research_round_20260925_global/sar_rd_goal_20261201/west_monthly_water_control/PROTOCOL_ZH.md)

西非增加固定混合点的春季相干真／错位复核，亚得里亚海增加独立监测浮标的同次原生读数。[西非方案](./research_round_20260925_global/sar_rd_goal_20261201/west_residual_coherence/PROTOCOL_ZH.md) · [浮标方案](./research_round_20260925_global/sar_rd_goal_20261201/adriatic_e1_buoy_native/PROTOCOL_ZH.md)

挪威与丹麦固定同频门补做峰值亚频格相位修正，保留零修正和反号对照。[复核方案](./research_round_20260925_global/sar_rd_goal_20261201/norway_denmark_fractional_phase_gate/PROTOCOL_ZH.md)

亚得里亚海已确认的 E1 科研浮标完成同次短窗与四个 600 米偏移的实测，新增可归因雷达非船为 0。[同次原生复核](./research_round_20260925_global/sar_rd_goal_20261201/adriatic_e1_buoy_native/RESULT_ZH.md)

亚频格相位修正完成挪威、丹麦三片实测，真实修正无已知同期参照增益，反号减报伴随已知漏检。[跨景实测](./research_round_20260925_global/sar_rd_goal_20261201/norway_denmark_fractional_phase_gate/RESULT_ZH.md)

西非 Landsat 当月分支历史仅少 3 条未关联，东移也少 3 条。九月年度陆地的 78 个未关联中心当月均缺观测。[月度实测](./research_round_20260925_global/sar_rd_goal_20261201/west_monthly_water_control/RESULT_ZH.md)

挪威与丹麦亚频格实验均已独立实读复验。真实校正三片均无新增同期参照匹配。[完整报告](./research_round_20260925_global/sar_rd_goal_20261201/norway_denmark_fractional_phase_gate/RESULT_ZH.md)

西非 Landsat 月度规则独立复跑，工作点、分日覆盖和配对逐项一致。[月度实测与复核](./research_round_20260925_global/sar_rd_goal_20261201/west_monthly_water_control/RESULT_ZH.md)

西非固定历史目录叠加七月选中的春季长间隔相干，晚日保持原 133／165 艘，计费从 264 降到 224，明确非船少 4。[相干实测](./research_round_20260925_global/sar_rd_goal_20261201/west_residual_coherence/RESULT_ZH.md)

西非工程进度表并列原生 RD、历史目录和春季相干冻结点，已知非船和重复仍超面积预算。[工程进度表](./research_round_20260925_global/sar_rd_goal_20261201/ordinary_progress_west_20261206_ZH.md)

相干共同实测范围只含 22／34 个明确非船，理想清除该范围所有可计费非船和未关联仍剩 114 次。[共同支持上限](./research_round_20260925_global/sar_rd_goal_20261201/ordinary_progress_west_20261206_ZH.md)

西非春季长间隔相干重新读公开瓦片独立复现，七月锁与历史评分逐字节一致。[复核报告](./research_round_20260925_global/sar_rd_goal_20261201/west_residual_coherence/RESULT_ZH.md)

西非检验春季相干地图在原东移实搜边界之外的额外覆盖。[预登记](./research_round_20260925_global/sar_rd_goal_20261201/west_coherence_support_release/PROTOCOL_ZH.md)

亚得里亚海 E1 浮标登记同中心的 256 脉冲与三独立短窗复核。[预案](./research_round_20260925_global/sar_rd_goal_20261201/adriatic_e1_long_aperture/PROTOCOL_ZH.md)

西非设施邻域登记使用实际设施与反射位置的同步复波形对照，在同一相干冻结点上执行。[预案](./research_round_20260925_global/sar_rd_goal_20261201/west_facility_held_real_mirror/PROTOCOL_ZH.md)

长滩公开民用 X 波段相位历史登记扩展两个不重叠窗口。[预案](./research_round_20260925_global/sar_rd_goal_20261201/long_beach_feb02_disjoint_support/PROTOCOL_ZH.md)

亚得里亚海 E1 的 256 脉冲长窗与三个相离短窗均未达到预定原生归因条件。[实测](./research_round_20260925_global/sar_rd_goal_20261201/adriatic_e1_long_aperture/RESULT_ZH.md)

E1 长窗公开回波独立复读，两份匿名回执逐字节一致。[复验](./research_round_20260925_global/sar_rd_goal_20261201/adriatic_e1_long_aperture/verification.json)

西非放开原位相干地图支撑，七月保住71艘，晚日保持133艘且计费224→207。[实测](./research_round_20260925_global/sar_rd_goal_20261201/west_coherence_support_release/RESULT_ZH.md)

长滩三个互斥窗实测覆盖同一 11.446088 km²，未增加海面。固定阈下早晚交集零告警。[实测](./research_round_20260925_global/sar_rd_goal_20261201/long_beach_feb02_disjoint_support/RESULT_ZH.md)

西非工程表记录新的原位地图分支 133／207，保留适用边界和原生纯 RD 另表。[工程进度](./research_round_20260925_global/sar_rd_goal_20261201/ordinary_progress_west_20261206_ZH.md)

西非同次近设施原生 VH 实际设施与等距镜像均无报警通过双向预测门。[实测](./research_round_20260925_global/sar_rd_goal_20261201/west_facility_held_real_mirror/RESULT_ZH.md)

西非两项复跑处理公开目录偶发的 502，原有阈值和评分不变。[原位回放](./research_round_20260925_global/sar_rd_goal_20261201/west_coherence_support_release/RESULT_ZH.md) · [近设施回放](./research_round_20260925_global/sar_rd_goal_20261201/west_facility_held_real_mirror/RESULT_ZH.md)

长滩追加逐窗同船位置的复合匹配，可执行但暂无新窗真实位置评分。[诊断](./research_round_20260925_global/sar_rd_goal_20261201/long_beach_feb02_disjoint_support/JOINT_APERTURE_ZH.md)

西非 133／207 工作点完成独立公开地图重读，匿名锁与结果逐字节一致。[复验](./research_round_20260925_global/sar_rd_goal_20261201/west_coherence_support_release/verification.json)

近设施双向预测第二次独立实读，真实和镜像均零触发。[复验](./research_round_20260925_global/sar_rd_goal_20261201/west_facility_held_real_mirror/verification.json)

西非纯 RD 登记五列真波形的半窗多窗谱线、正交响应及同窗功率比较。[预案](./research_round_20260925_global/sar_rd_goal_20261201/west_held_multitaper_line/PROTOCOL_ZH.md)

西非纯 RD 的留出谱线、正交和同窗功率已实测，七月均未获启用，晚日原点保持 136／447。[谱线实测](./research_round_20260925_global/sar_rd_goal_20261201/west_held_multitaper_line/RESULT_ZH.md)

西非留出谱线完成独立实读，七月锁和晚日结果一致。丹麦四月两个新海面突发登记同规则盲扫。[西非复跑](./research_round_20260925_global/sar_rd_goal_20261201/west_held_multitaper_line/verification.json) · [丹麦预案](./research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_groups15_18_blind_rd/PROTOCOL_ZH.md)

原生 RD 论文结果更新分开呈现纯 RD 谱线和回顾性混合证据。[文字与证据清单](./research_round_20260925_global/sar_rd_goal_20261201/paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)

SAR→原生 RD 学习对照继续以 ESA 距压蒸馏学生的 300 轮为主档，500 等效轮为延长核验，逐臂记录实际更新、初始化、训练时间和选点。另核对最新跨传感器 DDA-SSD 的公开脚本与 ACmixSAR-YOLO11 的分段训练上限。 [训练预算](research_round_20260925_global/sar_rd_goal_20261201/TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)

丹麦 0674B9 IW2 第 15、18 组已复验，原始 RD 同景净增 159.25 km²，七组共 415.75 km²。固定同频门在新两组将 27 条报警降到 13 条，同期 AIS 严格参照为 0，报警保持未决，独立工程验收未评分。 [原生扫描](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_groups15_18_blind_rd/RESULT_ZH.md)

西非纯 RD 按日期只使用既有重访回波报警时，原位同支持回放将晚日 447 次额外减至 426，保持 136 艘同一身份。七月两个校准水域不重叠，冻结点仍为 136／447；当前原位共域即使完美筛除也至少保留 371 次。 [重访回放](research_round_20260925_global/sar_rd_goal_20261201/west_locked_gate_revisit/RESULT_ZH.md)

DeepOWT 专家事件与 145 个公开原始 IW 足迹及同次聚焦目录核对，三景共 18 个已建风机和 5 个水面参照。丹麦同景 3 个风机在第 15、18、30、33 组实测支持网格均无命中，报警身份未更新。 [固定设施目录联结](research_round_20260925_global/sar_rd_goal_20261201/deepowt_native_iw_admission/RESULT_ZH.md)

波罗的海 44A7 原盲扫重现 37→29，固定门在 200／240 m 均保留双公开 AIS 接收档共同的一条同期船位，实距 161.32 m，120 m 不匹配。整域工程仍未评分。 [双档关联](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_dual_ais_fixed_score/RESULT_ZH.md)

DeepOWT 的 3244 采集 15 个手标已建风机实际进入两个公开 IW1/VH burst 名义足迹，预列回波不足 13 MB；CAB1 五处水面有一组。入场核验实读原始回波 0 B，实际物理归因待查。 [原生分组入场](research_round_20260925_global/sar_rd_goal_20261201/deepowt_older_iw_burst_admission/RESULT_ZH.md)

西非真实五列的跨半窗谱形在七月保住 71 艘并减少一次计费。后来固定回放由 136／447 小幅至 136／446，减量只有未关联，197 次明确非船不变。 [跨半窗谱形](research_round_20260925_global/sar_rd_goal_20261201/west_split_spectrum_affinity/RESULT_ZH.md)

真实入射角加权窄 K 门三臂均未过七月逐船规则，晚日冻结留在 136／447。固定 α=4 的回顾诊断同删 26 条时，真实角 136／421，等量统一门 135／422，错址角 134／424；受限于同支撑与历史回顾。 [角度对照](research_round_20260925_global/sar_rd_goal_20261201/west_incidence_k_guard_transport/RESULT_ZH.md)

芬兰 EB0C 两完整固定突发实际扫 278.625 km²，读取 40,944,346 B 原始公开对象。两臂共域固定门将 222 次报警降到 169 次，收发两个时钟在 15／30 秒均无正式可匹配船位，报警仍待归因。 [实测与同期关联](research_round_20260925_global/sar_rd_goal_20261201/finland_eb0c_fixed_positive_blind/RESULT_ZH.md)

西部黄海同次 3244 原生 IW1/VH 实测建立 15 个手标风机的相干响应，全部在全窗和两半窗高于同支持邻距对照。两个突发 38 个公开对象、7,597,460 B；固定目标先按登记位置定位，未给出盲检测成绩。 [手标设施实测](research_round_20260925_global/sar_rd_goal_20261201/deepowt_3244_fixed_native_response/RESULT_ZH.md)

芬兰 EB0C 截断组实测跨两个物理存储块恢复 64 个连续脉冲。全波形支持域 1,666.75 km² 内一艘同期移动民船在两个时钟和两档时间窗口下均适格，原探测器和固定同频门在 120／200／240 m 均漏检。 [芬兰实测](research_round_20260925_global/sar_rd_goal_20261201/finland_eb0c_partial_native_blind/RESULT_ZH.md)

静止几何零残频筛查在七月保住 71 艘且少一次明确非船，冻结 6 dB 后晚日损失 7 艘，136／446 变为 129／438，保留原点。 [静止几何](research_round_20260925_global/sar_rd_goal_20261201/west_stationary_center_coherence/RESULT_ZH.md)

黄海 3244 盲扫两个组共 531.75 km²，基线 590、固定同频门 554、错频 12 条。15 个手标风机中实扫支持 7 个，基线和同频门均在 200／240 m 内关联 6 个，均在 120 m 内关联 1 个；错频均 0。 [黄海盲扫与固定物归因](research_round_20260925_global/sar_rd_goal_20261201/deepowt_3244_blind_fixed_controls/RESULT_ZH.md)

三个早期开发母采集 183 个实测窗口的等预算训练已复算，300／500 轮每臂每种子 2,288／3,813 次更新。六臂均未选中七月阈值，原纯 RD 136／446 保持。 [等预算训练](research_round_20260925_global/sar_rd_goal_20261201/west_early_spectrum_transfer/RESULT_ZH.md)

法国 CAB1 原生 IW3/VH 独立日期盲扫 630.875 km²，基线／同频／错频为 76／75／0 条。五个外部手标水面中的三个实测可用，三种半径均无关联。 [法国水面参照](research_round_20260925_global/sar_rd_goal_20261201/cab1_independent_water_blind/RESULT_ZH.md)

西非零附近与离零子带双保护五臂在七月均未选中规则，实际历史点不变。共测 481 条中，固定 0 dB 诊断真实离零臂比只用零频多保 18 条匹配船，也多保 26 条明确非船；等删报警数未提高船舶检出。 [双频带留出](research_round_20260925_global/sar_rd_goal_20261201/west_dual_lane_range_prominence/RESULT_ZH.md)

黄海 554 条和法国 75 条真盲告警中，两个过境皆无符合固定等距、±30° 预测三处共同搜索格的报警。三组全部回退。 [实测构型与回执](research_round_20260925_global/sar_rd_goal_20261201/native_rd_row_context/RESULT_ZH.md)

芬兰唯一同期民船所在等积格的原频距盒上方越阈12.51 dB，地面实际格约123×508 m，最近格心253.10 m。同一原生峰六格共享，去重留存格在776.04 m。盲匹配的漏失由地面表示和去重环节约束，峰身份未核实。 [芬兰漏检诊断](research_round_20260925_global/sar_rd_goal_20261201/finland_eb0c_partial_reference_diagnosis/RESULT_ZH.md)

芬兰回放固定原 111／76 个探测后，先锁地面反演，再读唯一外部船位。原格心 776.04 m、频距盒近中心代表 253.10 m、静止精轨反演 68.00 m；原固定 0/1 保留，峰归属未确认。 [地面反演](research_round_20260925_global/sar_rd_goal_20261201/finland_native_peak_ground_inversion/RESULT_ZH.md)


实测原生 RD 学习比较以 **300 等效轮**为主档、500 为延长档，逐臂记录参数更新和训练耗时。可核实的同链发布配置、聚焦 SAR 配方与项目训练回执见 [原生 RD 训练预算](research_round_20260925_global/sar_rd_goal_20261201/TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)。



最新原生 RD 复核使用固定报警比较了静止线扣除和双极化背景白化，另补两过境同期参考覆盖。工程状态及历史计费范围见 [可用性评估](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_READINESS_20261203_ZH.md)。



五列原生短窗口实测覆盖 602／602 条西非历史告警，完成 300／500 等效轮四臂对照。独立岸机的覆盖与缺失另按时钟、波形和入口逐项记录。 [最新工程核验](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_READINESS_20261203_ZH.md)。



同一已知对象上完成八至128脉冲的实测孔径、300／500轮增强和固定物理多普勒带宽对照。工作点与适用范围见 [工程核验](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_READINESS_20261203_ZH.md)。



实测 128 脉冲固定频宽及四时块护带的结果、逐舰损失和历史计费见 [当前工程核验](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_READINESS_20261203_ZH.md)。


原生 RD 按近期 Sentinel-1 同链研究采用 300 等效轮主档和 500 等效轮延长档。补充了作者训练代码核对与 30 轮蒸馏权重预热实测。在历史已定位窗同检 96 艘时，同址预热的明确非船由 23 增至 28。 [训练预算](research_round_20260925_global/sar_rd_goal_20261201/TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md) · [配对实测](research_round_20260925_global/sar_rd_goal_20261201/native_rd_distillation_warmup/RESULT_ZH.md)

西非 64 脉冲双侧护带门未获七月启用，预设的提前一块右侧对照保住原 136 艘、历史晚日计费 446→439。 [原生 RD 时块对照](research_round_20260925_global/sar_rd_goal_20261201/west_quarter_splitguard_consensus/RESULT_ZH.md)

冻结 136 艘工作点的 439 次计费报警已完成五档关联与实测孔径审计。支持从 128 脉冲扩大至实测短窗后覆盖 592／594，历史分类仍远超预算。 [审计结果](research_round_20260925_global/sar_rd_goal_20261201/west_retained_alarm_audit/RESULT_ZH.md)

ESA OpenSAR Insight 的公开学生记录实际为 103 轮，交付权重对应第 73 轮，300 是上限。RD 配方按实跑长度、完整上限和 500 轮延长档分别记账。 [权重内记录复算](research_round_20260925_global/sar_rd_goal_20261201/esa_opensar_student_training_trace/RESULT_ZH.md)

原生 RD 排序头完成 103 等效轮的独立重训和复算，每臂每种子 717 步，历史冻结点检出 136／165 艘、计费额外 538 次。 [与 100／300／500 轮对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_equal_103_epochs/RESULT_ZH.md)

按 ESA 实际训练长度补跑斜距顺序蒸馏。103 等效轮检出同样 96 艘时，有序教师误判 24 个明确非船，固定功率护带误判 12 个。 [配对三种子对照](research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_order_control_103/RESULT_ZH.md)

两次西非历史采集只有 328.92 km² 的共同实测海面。若仅处理该交集中的报警，即便全对仍保留 316 次计费。 [双日与水路档案](research_round_20260925_global/sar_rd_goal_20261201/west_retained_public_nonship_admission/RESULT_ZH.md) · [独立资料准入](research_round_20260925_global/sar_rd_goal_20261201/rbad_eopf_independent_admission/RESULT_ZH.md)

西非纯 RD 侧轨频谱门在两次历史采集保住 136 艘，计费 439→432。反斜率同样是 432。 [同支持、同删量对照](research_round_20260925_global/sar_rd_goal_20261201/west_adaptive_guard_ridge_prediction/RESULT_ZH.md)

E642 获得实际独立岸基位置档案。两个母景时段内的报位均未同时落进对应突发的时间和足迹，最近的近时参考距突发边界 4.914 秒。 [归档实读与覆盖](research_round_20260925_global/sar_rd_goal_20261201/ancona_e642_terrestrial_ais/RESULT_ZH.md)

西非历史全谱加峰门复算为 132 艘／408 次计费。原保全 136 艘点为 432 次。 [同源实测](research_round_20260925_global/sar_rd_goal_20261201/west_adaptive_full_spectrum_guard/RESULT_ZH.md)

Ancona E642 在较细水深图和固定单个水面对照的条件下完成 64 脉冲实测，近时报位约 −5.3 dB，水面对照约 +0.9 dB。 [实际回波与适用范围](research_round_20260925_global/sar_rd_goal_20261201/ancona_e642_native_tight_window/RESULT_ZH.md)

丹麦 44A7 第 1 组双向留出实际从 29 个告警减至 18，但丢一艘在航船。高度相位一致的固定门丢掉原 4 个配对。 [同期实船留出对照](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_held_ship_gate/RESULT_ZH.md)

挪威同频背景和同频两半相位联用保留 479／2,686 个告警，保留原 68.80 m 民船配对，但 200 m 时少一条其他已知配对。丹麦 44A7 第 4 组独立档案补核没有增加参考。 [挪威实测](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_civil_fixed_filters/RESULT_ZH.md) · [丹麦档案](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_group4_civil_registry/RESULT_ZH.md)

挪威把已固定的同频背景与分半相干分别重放，并按预定两种等支持错频加入交集诊断，先锁候选再查已确认民船。 [规则与复算](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_civil_fixed_filters/PROTOCOL_ZH.md)

挪威 06685C 原 2,686 条 RD 盲测告警摘要精确复现，同年船籍核验的一艘民用养殖支持船在固定匹配规则下距报警 68.80 m。 [独立民船匹配](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_verified_civil_match/RESULT_ZH.md)

挪威一条有同年船籍独立核验的民用参照进入原告警复配。须逐字复现原候选摘要后才允许按旧三半径计分。 [复配预案](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_verified_civil_match/PROTOCOL_ZH.md)

挪威 06685C 同一预锁实搜水域的四条既有 AIS 参照中，一条通过官方同年船籍确认为水产养殖支持船。新增是船型佐证。 [原船位及船籍](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_civil_ferrybox_join/RESULT_ZH.md)

设施邻域 24 个成对原生实测点中，细频保护及跨半窗设施消除均未挽回被静止门剔除的船。挪威两个实测突发的同期船载档案另行完整查阅。 [细频实测](research_round_20260925_global/sar_rd_goal_20261201/west_facility_native_fine_residual/RESULT_ZH.md) · [挪威独立档案](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_civil_ferrybox_join/RESULT_ZH.md)

西非设施近邻 24 个候选都有同次原生测量。粗频格在晚日静止剔除时少 5 个明确非船也少一艘已匹配船，七月保持原冻结点。完整 ICOADS 两日档没有同期可用船位。 [同次原生复核](research_round_20260925_global/sar_rd_goal_20261201/west_facility_current_native_rd/RESULT_ZH.md) · [完整日档](research_round_20260925_global/sar_rd_goal_20261201/west_icoads_exact_days/RESULT_ZH.md)

婆罗洲固定设施在互斥 32 脉冲的留出读数中相对近海仍有相干响应。西非设施邻域启动同次原生 VH 的设施静止和候选保留对照。 [婆罗洲实测](research_round_20260925_global/sar_rd_goal_20261201/borneo_fixed_held_phase/RESULT_ZH.md) · [西非同次预案](research_round_20260925_global/sar_rd_goal_20261201/west_facility_current_native_rd/PROTOCOL_ZH.md)

500 等效轮的独立复跑确认全部校准阈值与匿名结果数值一致。原锁只需按日期排列五折并更新结果所引用摘要，即可逐字节复现新记录。 [已核验实训](research_round_20260925_global/sar_rd_goal_20261201/native_rd_offset_robust_500/RESULT_ZH.md)

RD 论文工作稿纳入实际候选中心的 300／500 轮蒸馏对照、设施邻船反例与冻结工作点的证据范围。 [英文审阅记录](research_round_20260925_global/sar_rd_goal_20261201/paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md)

西非设施附近同次峰位核查，四个报警仅一艘匹配船具完整双尺度观测。其 RD 派生峰向设施移动，聚焦峰未达到同一位移条件。 [峰位核验](research_round_20260925_global/sar_rd_goal_20261201/west_facility_current_peak_alignment/RESULT_ZH.md)

巴尔的摩排除已知事故船后仍有 2 艘较紧时间的独立民船参照。CPHD 重新读取复现报警数量，但原候选摘要未复现，逐船匹配保留未评分。 [独立来源与回放核验](research_round_20260925_global/sar_rd_goal_20261201/baltimore_20240328_civil_ais/RESULT_ZH.md)

当前西非冻结混合点 133／165 艘、264 次计费，在 3,207.8956 km² 科研回放高于 3 次预算。整域工程表并列四个工作点，记录纯 RD、历史辅助、设施邻船代价及独立参考边界。 [当前工程证据](research_round_20260925_global/sar_rd_goal_20261201/ordinary_progress_west_20261206_ZH.md)

九月缺测补齐后，设施附近的两期同位亮峰规则在历史回放会误删 1 艘真船，综合为 132 艘及 252 次计费。七月未选中该规则，冻结历史混合点保持 133／264。 [读数补齐](research_round_20260925_global/sar_rd_goal_20261201/west_residual_facility_two_keys_recovery/RESULT_ZH.md)

巴尔的摩双星盲扫的 16.739136 km² 实测水域，完整 NOAA 日档提供三条近时独立民船参照。雷达匹配与整域验收仍待核验。 [独立民船参照](research_round_20260925_global/sar_rd_goal_20261201/baltimore_20240328_civil_ais/RESULT_ZH.md)

西非既有油气设施邻域的两期真实亮峰在八月实测筛去 10 条明确非船和 1 条未关联，但七月和九月全部缺共同输入，冻结规则保持原工作点。 [两期实测](research_round_20260925_global/sar_rd_goal_20261201/west_residual_facility_two_keys/RESULT_ZH.md)

实际候选中心的偏心增强 500 轮首跑完成，同址蒸馏事后同检 82 艘时明确非船由 20→24，固定功率护带为 16。原 300 轮偏移计数全部复现，独立复训核验进行中。 [两档实测](research_round_20260925_global/sar_rd_goal_20261201/native_rd_offset_robust_500/RESULT_ZH.md)

油气设施目录在西非强 RD 加早期目录的 34 次剩余明确非船中覆盖 14 次，但 50 m 内同时有 3 艘已匹配船。七月锁定的 20 m 门晚日删去 2 次明确非船并少检 2 艘。 [设施邻域实测](research_round_20260925_global/sar_rd_goal_20261201/west_residual_reference_subtypes/FACILITY_RESULT_ZH.md)

西非强 RD 加早期目录的历史冻结点为 133／165 艘、264 次计费。旧航海参考及跨日旁证覆盖强 RD 的 52 条明确非船，均已随早期目录剔除，剩余 34 条没有新增归因。 [剩余非船核验](research_round_20260925_global/sar_rd_goal_20261201/west_residual_reference_subtypes/RESULT_ZH.md)

威尔士 82C1 重读 15 个公开原始回波块，复现固定盲扫后与爱尔兰官方航标、测绘沉船及欧洲设施目录交叉核查。严格水域的 6 个候选没有同期可归因固定物，联合指标未评分。 [候选归因核查](research_round_20260925_global/sar_rd_goal_20261201/wales_82c1_catalog_attribution/RESULT_ZH.md)

实际候选中心上的同斜距蒸馏启动 500 等效轮复验，沿用 300 轮的三个对照、同母景划分与采样前缀。已通过偏移支持及预算测试，整组训练尚在执行。正式独立验收未评分。 [预定规则](research_round_20260925_global/sar_rd_goal_20261201/native_rd_offset_robust_500/PROTOCOL_ZH.md)

原生 RD 的 300 等效轮主档与 500 轮延长档对齐近期公开训练配方。西非原生排序头两档历史冻结均为 136／165 艘及 538 次计费。另有固定强纯 RD 工作点为 136／165 艘及 447 次计费。威尔士新实扫在 22.9375 km² 严格水域有 6 个去重候选，格丁尼亚两艘在港报告缺过境时刻的船位。正式独立验收未评分。 [训练长度与核验](research_round_20260925_global/sar_rd_goal_20261201/TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md) · [威尔士实扫](research_round_20260925_global/sar_rd_goal_20261201/wales_82c1_blind_water/README_ZH.md) · [格丁尼亚参考](research_round_20260925_global/sar_rd_goal_20261201/gdynia_2ae9_civil_berth_reference/RESULT_ZH.md)

西非原父级短窗缺测六条在不动地面候选和斜距格的前提下沿慢时间移动一脉冲，VV、VH 各自实测全部补齐，现历史冻结 603 条均有至少真实 8 脉冲支持。全部有支持且无船边的计费警报完美删除的事后结果为 136／165 艘及一次重复。实际 136／165 艘、447 次计费，正式独立验收未评分。 [最后六条真实波形](research_round_20260925_global/sar_rd_goal_20261201/west_last_short_support/RESULT_ZH.md)

西非父级短窗五列同频斜距实测覆盖 597／603 条历史报警，真实同频门未通过七月保船条件，晚日冻结仍为 136／165 艘、447 次计费。唯一在七月通过的错频门到晚日少 8 次计费也少 1 艘。正式验收未评分。 [父级同频斜距](research_round_20260925_global/sar_rd_goal_20261201/west_parent_range_compactness/RESULT_ZH.md)

格丁尼亚 2AE9 独立日期在双时钟与三指向的 4.75 km² 条件水域实际盲扫 9→8 告警，移除的一条距已登记固定灯标 250 m 内，真实散射类别与完整船位仍未知。西非跨日共享的无标签分位在三次历史后验预算最多匹配 126 艘，交换景分位参照同为 126 艘；真实局部密度划分被同支撑置换对照超过。正式独立验收未评分。 [格丁尼亚盲扫](research_round_20260925_global/sar_rd_goal_20261201/gdynia_2ae9_blind_ocean/RESULT_ZH.md) · [西非跨日证书](research_round_20260925_global/sar_rd_goal_20261201/west_shore_scene_transport/RESULT_ZH.md)

西非父级 SAFE 短窗支持在原地扩大至 597／603 条报警，8 个脉冲的理想剔除在事后同检 132 艘时仍有 5 次计费，实际冻结保持 136／165 艘、447 次。三头各三种子对 186 个真实对象执行每头每种子 2,325 更新和 300 等效轮，跨日风险、汇集与错频分支冻结均为原点。正式独立验收未评分。 [父级短窗](research_round_20260925_global/sar_rd_goal_20261201/west_short_vh_parent_support/RESULT_ZH.md) · [跨日训练](research_round_20260925_global/sar_rd_goal_20261201/west_cross_date_phase_guard/RESULT_ZH.md)

西非最长可测的 64／32／16 脉冲在 570／603 条报警上复算双段留出频率。0.10 门槛的真实支路晚日 96 艘、277 次计费；七月不保原身份，所有门关闭，实际冻结点仍为 136／165 艘、447 次计费。两次独立回放逐字节一致，正式验收未评分。 [短窗留出频率](research_round_20260925_global/sar_rd_goal_20261201/west_adaptive_short_rd/RESULT_ZH.md)

西非短 VH 的 64／32／16 脉冲累计实测 481／534／570 个原报警，在固定高召点的理想剩余计费为 108／62／34 次，三次预算尚未满足，现行评分保持 136／165 艘及 447 次。显式计入重复和原分顺序后，西非历史分层接纳的事后几何与固定匹配证书仍可用 3 次计费达到 132 艘，跨日期共用边界需至少 9 次。GFW 公开 11,965 条标签与 145 个匿名原生母景未得到同时空配对。正式独立验收保持未评分。 [West 短窗覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_pulse_support_downshift/RESULT_ZH.md) · [历史计费证书](research_round_20260925_global/sar_rd_goal_20261201/west_shore_operating_witness/RESULT_ZH.md) · [GFW 原始对照](research_round_20260925_global/sar_rd_goal_20261201/industrial_ship_label_raw_join/RESULT_ZH.md)

丹麦十月 604.5625 km² 双组实扫在固定斜距门后，102 条分组告警跨组去重至 101，重叠域要求共现后为 100。240 m 保留同 4／6 条 AIS 参考和同告警，96 条未关联。西非 64 脉冲短 VH 压限已共测 481／603 条报警，七月各支均不启用，晚日冻结仍为 136／165 艘、447 次计费额外。正式独立验收未评分。 [丹麦跨组](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_cross_group_alarm_union/RESULT_ZH.md) · [西非短脉冲](research_round_20260925_global/sar_rd_goal_20261201/west_native_pulse_influence/RESULT_ZH.md)

波罗的海补核公开科研船 CTD、岸基事件时钟与港口资料，未新增同期船位。最接近的 1C24 有 66 条作者坐标落入名义足迹，最近也距采集起点 270.617 秒，匿名路线未交付实际 L0。 [船位来源核验](research_round_20260925_global/sar_rd_goal_20261201/baltic_nonais_log_frontier/RESULT_ZH.md)

波罗的海新增四月丹麦 99.00 km² 实扫，固定门 56→49 告警，官方 AIS 各 1／2。十月丹麦同母两组的精确实扫并集为 604.5625 km²。波兰 3,153.75 km² 双段共同峰复跑，将 6 条告警增至 8 条。西非长窗二次相位保护七月未通过，历史工作点仍为 136／165 艘、447 次计费额外。正式独立验收未评分。 [四月实扫](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_groups21_24_blind_rd/RESULT_ZH.md) · [面积与置信上限](research_round_20260925_global/sar_rd_goal_20261201/baltic_engineering_exposure_update/RESULT_ZH.md) · [波兰双段对照](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_disjoint_aperture/RESULT_ZH.md) · [西非相位](research_round_20260925_global/sar_rd_goal_20261201/west_crossfit_quadratic_motion/RESULT_ZH.md)

原生 RD 学生的主表沿用近期同链距压研究的 300 等效轮，500 轮用于延长对照。新完成波兰 5996 两组 3,153.75 km² 条件盲扫，两时钟均 6 条原始告警。丹麦同母产品新增一组 412.625 km² 盲扫，门前后 105→73，唯一官方移动 AIS 参考在 240 m 内未匹配。西非固定斜距门丢失七月匹配，预登记保护后的强点仍为 136／165 艘、447 次计费额外。正式独立验收未评分。 [训练口径](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md) · [波兰盲扫](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_two_group_blind/RESULT_ZH.md) · [丹麦新增组](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_group4_blind_transfer/RESULT_ZH.md) · [西非固定门](research_round_20260925_global/sar_rd_goal_20261201/west_baltic_range_gate_transfer/RESULT_ZH.md)

丹麦 44A7 的精确实搜海域接入第二个公开 AIS 接收档，已证一条重合广播，新增参照为零。 [第二 AIS 档](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_group1_second_ais/RESULT_ZH.md)

丹麦 44A7 固定追加门从 37 减至 29 条，240 m 逐船核对保留同一批四艘 AIS 参照和同一原生告警。 [逐船匿名复核](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_group1_paired_identity/RESULT_ZH.md)

两次波罗的海原生盲扫的 576.625 km² 条件面积已计量。西非静止参考两侧频带试验未建立新的校准门。 [工程范围](research_round_20260925_global/sar_rd_goal_20261201/native_scope_after_baltic_blind/RESULT_ZH.md) · [频带对照](research_round_20260925_global/sar_rd_goal_20261201/west_static_sideband_handedness/RESULT_ZH.md)

西非历史非船辅助在保持 80% 召回时压低明确非船，仍有 264 次计费。波罗的海两景完成实际水域盲扫与可确认参照的关联。 [目录辅助](research_round_20260925_global/sar_rd_goal_20261201/west_fixed_history_at_strong_point/RESULT_ZH.md) · [44A7 实搜](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_group1_blind_water/RESULT_ZH.md) · [5996 实搜](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_group31_blind_pilot/RESULT_ZH.md)

波罗的海 5996 十处固定非船参照完成同次原生回波读取。严格距格双时钟 5／10 优于四处偏位，等范围峰值算子 0／10。 [固定设施回波](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_fixed_foundation_echo/RESULT_ZH.md)

丹麦 44A7 IW3 两组实读回波与七条同期民船，原固定局部读数各仅 1／7 通过。 [丹麦新原生实测](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_iw3_groups1_4_reference/RESULT_ZH.md)

波罗的海 5996 第 31 组新增 10 个有日期的固定非船参照。旧两种照射时钟对共同有效格的判断不同，待同点回波核验。 [固定参照](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_dated_nongeneric_reference/RESULT_ZH.md)

墨西哥湾新增公开船舶资料实核 194 个聚焦产品。五个同次 RAW 匿名样例均转登录，唯一 RFInject 同 datatake 至少差 321 秒。 [公开原始数据准入](research_round_20260925_global/sar_rd_goal_20261201/gulf_ship_scene_admission/RESULT_ZH.md)

已有物理门叠加强局部 RD 后保留相同 136 艘，计费 538→447。新的短窗振幅门减少明确非船也损失真船。 [组合结果](research_round_20260925_global/sar_rd_goal_20261201/west_existing_gate_stack/RESULT_ZH.md) · [振幅对照](research_round_20260925_global/sar_rd_goal_20261201/west_vh_local_envelope_stationarity/RESULT_ZH.md)

同链 RD 主档按 ESA 300 等效轮，500 轮做延长核验。萨凡纳全天独立船位完成固定报警匹配，主要工作点三臂零报警。 [训练配方](research_round_20260925_global/sar_rd_goal_20261201/west_distill_training_length/PROTOCOL_ZH.md) · [萨凡纳匹配](research_round_20260925_global/sar_rd_goal_20261201/savannah_aug03_fixed_noaa_alignment/RESULT_ZH.md)

同链 RD 蒸馏三臂训练至 500 个全批更新。真实配对比原 160 轮少 132 次未关联报警，固定 132 艘时仍较原 RD 多 4 次。独立复算一致。 [训练长度](research_round_20260925_global/sar_rd_goal_20261201/west_distill_training_length/RESULT_ZH.md) · [丹麦局部实测](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_groups21_24_new_looks/RESULT_ZH.md)

西非五个已有物理门联合检出相同的 136／165 艘，计费 631→539。萨凡纳实际相位历史共同水域获得更多独立民船参考，未作报警匹配。 [五门互补](research_round_20260925_global/sar_rd_goal_20261201/west_rd_registered_gate_complement/RESULT_ZH.md) · [萨凡纳参考](research_round_20260925_global/sar_rd_goal_20261201/savannah_aug03_official_ais_scope/RESULT_ZH.md)

旧金山湾扩展真正实测水域至 1.803456 km²。九个固定原生窗口下未增加原 −3 dB 同期船位。 [实读与同期核对](research_round_20260925_global/sar_rd_goal_20261201/sf_dec05_nonconcentric_physical_looks/RESULT_ZH.md)

纽瓦克 9 月 21 日新增 8.684 km² 实测子区的固定检测对照，真实／反号／错频的前 20、200 m 是 1／1／2 艘（参照 4 艘）。 [局部跨平台实测](research_round_20260925_global/sar_rd_goal_20261201/newark_sep21_static_rd_blind_replay/RESULT_ZH.md)

纽瓦克 9 月 21 日新增真实波形和同期独立民船，双侧 120 秒 4 艘；西非高分双极化同边纹理未稳定区别明确非船。 [纽瓦克](research_round_20260925_global/sar_rd_goal_20261201/newark_sep21_native_civil_reference/RESULT_ZH.md) · [纹理](research_round_20260925_global/sar_rd_goal_20261201/west_dualpol_edge_texture/RESULT_ZH.md)

四段原生多普勒的真实线性读数保留历史 136 艘、计费降至 596；共测同检处没有优于固定频率读数。 [频谱实测](research_round_20260925_global/sar_rd_goal_20261201/west_rd_quarter_spectral_trajectory/RESULT_ZH.md)

长滩真实 11.446 km² 的预锁独立 RD 子窗匹配完成。真实 RD 在前 20、200 m 命中 2／9，错频对照 3／9；正式联合验收仍未评分。 [整片子窗实测](research_round_20260925_global/sar_rd_goal_20261201/long_beach_feb02_static_rd_blind_replay/RESULT_ZH.md)

纽约湾新增 10.32 km² 实测水域，独立船位仍未覆盖有效域。长滩固定 X 波段盲扫已锁，参照匹配进行中。 [实际新增覆盖](research_round_20260925_global/sar_rd_goal_20261201/ny_bight_oct01_geometry_blind_looks/RESULT_ZH.md) · [长滩盲锁](research_round_20260925_global/sar_rd_goal_20261201/long_beach_feb02_static_rd_blind_replay/lock.json)

长滩独立民船参照新增实证。官方全日船位在原模型水域内提供 9 艘双侧 120 秒参考；既有 X 波段波形已实读。 [全日参照](research_round_20260925_global/sar_rd_goal_20261201/long_beach_feb02_official_ais_all_types/RESULT_ZH.md)

原高召 788 个候选的低误报容量和双图暗带完成复算。理想补齐缺测后的三次额度上限仍为 94／165 艘。 [共享额度](research_round_20260925_global/sar_rd_goal_20261201/west_rd_crossfit_spectral_capacity/RESULT_ZH.md) · [暗带](research_round_20260925_global/sar_rd_goal_20261201/west_signed_range_dark_pair/RESULT_ZH.md)

原生 RD 同频背景的跨半窗首模态投影完成真实复算。清除背景时也移除主峰船舶能量，冻结结果少检两艘。 [整域验证](research_round_20260925_global/sar_rd_goal_20261201/west_rd_crossfit_spectral_subspace/RESULT_ZH.md)

挪威海域的 2024 年以后 RFInject 目录完成实时复查。仅原已知 06685C 相交，继续保留独立采集未评分。 [数据源核验](research_round_20260925_global/sar_rd_goal_20261201/norway_rfinject_fresh_2024_coast/RESULT_ZH.md)

原生 RD 的实测斜距偏心增强已独立重训复现。真实候选的固定工作点尚无蒸馏增益，独立整景验收仍未评分。 [偏心增强结果](research_round_20260925_global/sar_rd_goal_20261201/native_rd_offset_robust_distill/RESULT_ZH.md)

原生 RD 的实测斜距偏心增强已完成首次训练，固定护带在最近候选的等召回处仍误判更少。 [偏心增强对照](research_round_20260925_global/sar_rd_goal_20261201/native_rd_offset_robust_distill/RESULT_ZH.md)

原生 RD 斜距跨半窗部署诊断与两地独立参照核验已归档。真实跨半窗在历史同检 132 艘为 377 次额外，固定中心 368 次。 [跨半窗](research_round_20260925_global/sar_rd_goal_20261201/west_native_slant_crosslook_gate/RESULT_ZH.md) · [挪威](research_round_20260925_global/sar_rd_goal_20261201/norway_d14f_2bcb_kystverket_archive/RESULT_ZH.md) · [爱尔兰](research_round_20260925_global/sar_rd_goal_20261201/ireland_d3c7_noc_surface_audit/RESULT_ZH.md)

原生 RD 的 300 等效轮同址斜距蒸馏完成真实候选中心回放。在最近候选组同检 82 艘，蒸馏／纯 RD／护带误判 21／19／16 个明确非船。正式整景验收未评分。 [实测窗口与控制](research_round_20260925_global/sar_rd_goal_20261201/native_rd_proposal_feature_replay/RESULT_ZH.md)

原生 RD 训练主档为 300 等效轮。新增 60 等效轮实训和两类首级报警诊断。60–500 轮历史后级高召固定为 136／165 艘及 538 次计费额外。正式独立验收未评分。 [论文训练档](research_round_20260925_global/sar_rd_goal_20261201/west_rd_sixty_round_anchor/BUDGET_ZH.md) · [双半窗](research_round_20260925_global/sar_rd_goal_20261201/west_rd_half_local_ridge_gate/RESULT_ZH.md) · [几何余差](research_round_20260925_global/sar_rd_goal_20261201/west_fallback_reference_axis/RESULT_ZH.md) · [丹麦](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_group27_disjoint_pulse_morphology/RESULT_ZH.md) · [爱琴海](research_round_20260925_global/sar_rd_goal_20261201/aegean_dd75_ferrybox_clock_audit/RESULT_ZH.md)

5 月 14 日两个真实阈下近邻完成同分等预算补训，冻结高召未改善。 [训练及复验](research_round_20260925_global/sar_rd_goal_20261201/west_may14_threshold_negative_training/RESULT_ZH.md)

丹麦第 27 组扩宽 AIS 关联只增加空间邻近，真实时间与错时对照计数相同，没有新确认身份。 [对时与地理核验](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_group27_ais_sensitivity/RESULT_ZH.md)

密苏里河 614D 两个真实原生 RD 短窗复现完成，保留 NOAA AIS 已读范围及没有场内正参照的边界。 [跨区域真回波核验](research_round_20260925_global/sar_rd_goal_20261201/missouri_614d_ais_readout/RESULT_ZH.md)

5 月 14 日追加核实一个高于旧阈值 1 logit 的明确非船局部峰，原两条近阈下入场数不变。 [实测范围](research_round_20260925_global/sar_rd_goal_20261201/west_may14_remaining_isolated/RESULT_ZH.md)

5 月 11 日真实非船群峰已完成三／四条小规模等预算补训，预锁高召仍未改善。 [补训结果与独立复验](research_round_20260925_global/sar_rd_goal_20261201/west_may11_group_peak_training/RESULT_ZH.md)

英吉利海峡 CAB1 的两个原生短窗与官方突发对时已验证，逐船真值仍缺。 [资料与复算](research_round_20260925_global/sar_rd_goal_20261201/manche_cab1_timestamp_reference/RESULT_ZH.md)

丹麦第 27 组盲扫 147.875 km² 条件水域，并于告警锁后匹配 1 条移动官方 AIS 参照，余 72 条身份未决。 [盲扫与统计范围](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_group27_blind_rd/RESULT_ZH.md)

5 月 14 日新增五条可用于小型对照的原生非船峰，两个位于高召阈下 0.25 logit 内。 [样本与范围](research_round_20260925_global/sar_rd_goal_20261201/west_may14_hard_background_admission/RESULT_ZH.md)

丹麦新增一个真实原生窗口中的移动民船参照通过两项预锁波形门槛；整景仍未评分。 [丹麦第 27 组](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_iw2_group27_moving_windows/RESULT_ZH.md)

五月补测得到 4 个实际非船群候选峰，其中一个仅低于原高召阈不到 0.25 logit。 [局部测量与身份范围](research_round_20260925_global/sar_rd_goal_20261201/west_may11_nonship_group_wide/RESULT_ZH.md)

近阈明确身份的配对优化已经重训验证。训练配对有局部作用，冻结高召未改善。 [结果与口径](research_round_20260925_global/sar_rd_goal_20261201/west_margin_pair_crossing_training/RESULT_ZH.md)

五月预锁的六个明确非船群中心实际可测，局部窗口没有合格原生候选峰。瓦伦西亚验证同次 Sentinel‑1 IW 原始 VH 可读、UPC AIS 参考无场内当时位置。 [五月群监督](research_round_20260925_global/sar_rd_goal_20261201/west_may11_nonship_group_admission/RESULT_ZH.md) · [瓦伦西亚核验](research_round_20260925_global/sar_rd_goal_20261201/valencia_ec7f_upc_ais/RESULT_ZH.md)

挪威加密地形查询清点得到八对陆水同窗实测。Long Beach 公开 X 波段聚焦前波形和独立 AIS 已复算，证据用于跨平台读数。 [挪威配对](research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_offaxis_geometry_pairs/RESULT_ZH.md) · [Long Beach](research_round_20260925_global/sar_rd_goal_20261201/long_beach_feb02_native_reference/RESULT_ZH.md)

五月两个阈上独立非船完成等预算补训，冻结高召点仍未改善。挪威继续核验独立岸水条件与真实 RD 读数。 [等预算训练](research_round_20260925_global/sar_rd_goal_20261201/west_may11_near_identity_training/RESULT_ZH.md) · [挪威原生读数](research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_terrain_matched_RD/RESULT_ZH.md)

五月严格隔离搜索只找到一个可测新非船中心，其原分离高召阈超过 1 logit，未新增可用近阈低分候选。 [原生测格](research_round_20260925_global/sar_rd_goal_20261201/west_may11_below_high_admission/RESULT_ZH.md)

两个五月近阈非船已经接入当前地面双极化背景读数。挪威 2BCB 完成官方场址的双窗原生与同源聚焦实测定位，设施回波身份未确认。 [五月语料实读](research_round_20260925_global/sar_rd_goal_20261201/west_may11_surface_admission/RESULT_ZH.md) · [挪威 2BCB 实测](research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_survey_geometry/RESULT_ZH.md)

固定阈值两侧配比的 300 等效轮对照已完成。近阈实测物理背景影响历史排序，预锁高召仍未改善。 [同侧训练对照](research_round_20260925_global/sar_rd_goal_20261201/west_margin_factorial_control/RESULT_ZH.md)

早期留存候选新增可核查的两个近阈明确非船身份。挪威 06685C 固定航标原生波形仍待建立可读正参照，现有归因条件的实测失败已记录。 [早期入场](research_round_20260925_global/sar_rd_goal_20261201/west_prejuly_operating_margin/RESULT_ZH.md) · [固定航标](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_native_mark_axis_diagnostic/RESULT_ZH.md)

同一已知非船的近阈实测副格做完 300 等效轮配对对照。固定幅度下可改善历史排序，但预锁高召仍为 136／165 艘、631 次计费。 [300 轮训练结果](research_round_20260925_global/sar_rd_goal_20261201/west_margin_observation_training/RESULT_ZH.md)

七月实测近邻补到了接近高召阈的非船读数，其中此前未拟合的独立参考只有 1 个。挪威新增同日场址和原生双波束 RD，设施散射尚无独立验证。 [标签网格复测](research_round_20260925_global/sar_rd_goal_20261201/west_closegrid_nonship_supervision/RESULT_ZH.md) · [挪威同日报告](research_round_20260925_global/sar_rd_goal_20261201/norway_2bcb_aquaculture_raw_admission/RESULT_ZH.md)

西非实测双极化 300 等效轮的一侧升分约束在历史严格点达到 90% 查准率与面积计费预算，召回仍为 18／165。补核 Mamba-UDA 的源域 300 轮和适配 150 轮，记录原生 RD 与外部方法的训练口径。 [300 轮对照](research_round_20260925_global/sar_rd_goal_20261201/west_ground_one_sided_guard/RESULT_ZH.md) · [训练预算](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md) · [训练标签覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_train_margin_exposure/RESULT_ZH.md)

挪威水文校正对原固定盲扫水域面积和共用原生 RD 测格的影响已核算。 [条件覆盖](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_hydrographic_matched_water/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

西非双极化地图的实测覆盖和低误报容量已量化，并完成五套旧分数的独立空间校准复核。桑托斯官方轨道与时间只能给出条件性突发候选。 [覆盖与容量](research_round_20260925_global/sar_rd_goal_20261201/west_rd_observed_support_frontier/RESULT_ZH.md) · [阈值迁移](research_round_20260925_global/sar_rd_goal_20261201/west_block_date_calibration/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

西非全域背景外推及历史时间对照、挪威水文基准的独立原生回波迁移、桑托斯样例回波组匹配均已核验。 [西非背景](research_round_20260925_global/sar_rd_goal_20261201/west_ground_background_surface/RESULT_ZH.md) · [独立观测](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_hydrographic_echo_transfer/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

Santos 公开作者复数样本完成 48×512 RD 实算，另复核同期港务系泊区间。样本与船位尚缺独立同链地理时刻绑定。 [波形与参照](research_round_20260925_global/sar_rd_goal_20261201/santos_1684_waveform_berth_context/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

Houston 056F 官方交付与两个 RFInject 极化路径已实检，原生回波仍待授权普通副本。 [独立数据准入](research_round_20260925_global/sar_rd_goal_20261201/houston_056f_packed_delivery_recheck/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

原生 RD 短窗有限改分的三域上界、已知非船地理延用、独立水文对丹麦复数回波的条件复测完成。 [西非改分限制](research_round_20260925_global/sar_rd_goal_20261201/west_residual_edit_budget/RESULT_ZH.md) · [丹麦水文回波](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_hydrographic_echo_replay/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

PANGAEA 北欧主航迹实际读到 51,678 条民用船载定位，核查 29 个已可匿名原生母景的同期参照，实际有定位的时间与覆盖交集为零。工程成熟度汇总同步最新模型及独立观测证据。 [航迹报告](research_round_20260925_global/sar_rd_goal_20261201/pangaea_northern_civil_navigation_join/RESULT_ZH.md) · [工程进度](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_READINESS_20261203_ZH.md)

西非双环方向背景的 300 等效轮对照和独立重跑完成。三个小头均选择保留原排序。固定报警的复核价值及丹麦同步潮位与斜距几何已量化。 [方向对照](research_round_20260925_global/sar_rd_goal_20261201/west_multiscale_background_excess/RESULT_ZH.md) · [报警账本](research_round_20260925_global/sar_rd_goal_20261201/west_annotation_priority/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

NORSE2019 同源 GRD 强度实读成功，IW3 对应实际突发目录窗无同期 GPS。西非原始候选的第二裁片实测覆盖及近船难例身份核查、丹麦附加斜距窗复验已发布。独立原生 RD 整景验收保持未评分。 [NORSE 双目录和实读](research_round_20260925_global/sar_rd_goal_20261201/norse2019_iw3_burst_followup/RESULT_ZH.md) · [西非重复裁片](research_round_20260925_global/sar_rd_goal_20261201/west_duplicate_crop_reproducibility/RESULT_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

原候选双半窗排序的 300／500 等效轮配对训练与独立重跑完成，两档七月都选择保留原排序。独立 NORSE2019 观测艇 GPS 与 Sentinel-1 科学 RAW 母景在目录时间和足迹相交，原始回波仍未取到。 [500 轮回放](research_round_20260925_global/sar_rd_goal_20261201/west_original_halfwindow_rerank_500/RESULT_ZH.md) · [原生训练预算](research_round_20260925_global/sar_rd_goal_20261201/TRAINING_COMPARISON_POLICY_ZH.md) · [独立实测记录](research_round_20260925_global/sar_rd_goal_20261201/norse2019_sailbuoy_c3a7_reference/RESULT_ZH.md)

西非原候选的 300 等效轮双半窗对照已完成。真实同频未改进七月可冻结的整域排序，收据经独立重训复核。同期记录更新包括七月固定报警的匹配半径、丹麦斜距与多普勒等规模对照、ICES 调查船独立时空核查。 [训练与回放](research_round_20260925_global/sar_rd_goal_20261201/west_original_halfwindow_rerank/RESULT_ZH.md) · [训练长度口径](research_round_20260925_global/sar_rd_goal_20261201/TRAINING_COMPARISON_POLICY_ZH.md) · [当前状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)

西非两期双极化原生短窗复核，7 月 24 日 27 个实测同址位置中 2 个两轴共峰，均为未关联。 [双极化短窗原生对照](research_round_20260925_global/sar_rd_goal_20261201/west_july_dual_native_peak/RESULT_ZH.md)

西非七月已测实际补集在保留严格名单时，即使知道身份最多 17／88 艘。丹麦原样迁移挪威局部响应条件，单点与 3×3 均为 0／2。 [追加几何界](research_round_20260925_global/sar_rd_goal_20261201/west_july_append_reach_bound/RESULT_ZH.md) · [丹麦条件复核](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_sparse_motion_local_transfer/RESULT_ZH.md)

双半窗同频确认补到原池不可达的一艘参考船，需使用较大的固定候选名单。小查询预算仍无新增匹配。 [西非半窗确认](research_round_20260925_global/sar_rd_goal_20261201/west_july_half_window_confirmation/RESULT_ZH.md)

西非七月的双极化近邻提议确认与固定功率融合在同量小名单下未增加已知船舶匹配。 [同短窗空间对照](research_round_20260925_global/sar_rd_goal_20261201/west_july_polar_vote/RESULT_ZH.md)

挪威固定 97 个几何偏移水域对照未达到局部门槛，先前同窗 AIS 邻域响应重现；西非尾部同频／异频对照变化随候选来源不同。特隆赫姆公开参考轨迹与 Sentinel-1 时间未重合。 [挪威实测](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_offset_water_local_controls/RESULT_ZH.md) · [西非尾部](research_round_20260925_global/sar_rd_goal_20261201/west_july_tail_matched_native_power/RESULT_ZH.md) · [独立参照](research_round_20260925_global/sar_rd_goal_20261201/trondheim_ntnu_native_reference/RESULT_ZH.md)

西非七月真实单极化备选的全池短窗复算完成，物理局部排序在两日各 12 个预算下均未保留新增已知船。 [等量短窗排序](research_round_20260925_global/sar_rd_goal_20261201/west_july_shortlist_local_rd/RESULT_ZH.md)

300 等效轮同对象斜距顺序对照得到 23／25／28 个明确非船误判，比较时历史候选窗同检 96 艘；固定功率护带为 12。七月候选尾部和挪威已知位置的实测局部窗口分别复核，仍缺独立整水域船舶真值。 [蒸馏顺序](research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_order_control/RESULT_ZH.md) · [西非尾部](research_round_20260925_global/sar_rd_goal_20261201/west_july_polar_tail_support/RESULT_ZH.md) · [独立参照核验](research_round_20260925_global/sar_rd_goal_20261201/noaa_usv_euro_hfr_reference/RESULT_ZH.md)

西非七月单极化近侧备选把历史候选几何容量由 80 提至 85 艘，盲选同量新增后没有带来实际船舶匹配。 [候选补集实验](research_round_20260925_global/sar_rd_goal_20261201/west_july_polar_proposal_complement/RESULT_ZH.md)

七月岸线包络已独立逐字节复跑。两个 NASA 民用航空档案核查了正式目录时空交会和科学数据下载响应，未取得可读的同期逐船成像。 [西非复跑](research_round_20260925_global/sar_rd_goal_20261201/west_early_shore_envelope/verification.json) · [NASA 独立参考](research_round_20260925_global/sar_rd_goal_20261201/nasa_airborne_gulf_smode_reference/RESULT_ZH.md)

丹麦 10.50 km² 已实测雷达水域的同日 20 m 光学分类全部为高概率云，且雷达与图幅时刻相隔逾五小时。两个 RFInject 案例仍缺同期独立船舶参照。 [公开光学核验](research_round_20260925_global/sar_rd_goal_20261201/rfinject_mar2024_commercial_optical_admission/RESULT_ZH.md)

西非七月多轴分数按岸线分层后，一次计费的历史上界为 49／88 艘，所需 71 艘在 32 次预算内仍不可达。跨日冻结的严格档在晚日均为零检出。 [七月岸线与冻结负例包络](research_round_20260925_global/sar_rd_goal_20261201/west_early_shore_envelope/RESULT_ZH.md)

西非历史岸线后验容量的日期对照表明，跨日期共用排序时三次预算最多匹配 124 艘，原带日期分层为 132 艘。 [日期与岸线对照](research_round_20260925_global/sar_rd_goal_20261201/west_geographic_date_control/RESULT_ZH.md)

西非按七月锁定的三类岸线规则在历史八、九月高召点同检 136 艘，计费额外由 631 降到 572；固定 132 艘比较为 302→331。历史容量仍待合格的独立冻结工作点支持。 [早锁实测](research_round_20260925_global/sar_rd_goal_20261201/west_shore_frozen_transfer/RESULT_ZH.md)

西非的历史候选库在 GSHHG 三类岸线分层下，三次全域计费的回看上界首次达 132／165 艘。判断其是否能从早期数据锁出可移植工作点仍需验证。同斜距蒸馏训练已独立逐字节复验。 [历史岸线结果](research_round_20260925_global/sar_rd_goal_20261201/west_geographic_multiaxis_budget/RESULT_ZH.md) · [300 轮复跑](research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_feature_distillation/verification.json)

丹麦 10.50 km² 盲扫已复核两艘同期 AIS 参考，原规则、同频与异频在 120／200／240 米均匹配 0／2。压低告警量未转化为已知船命中。 [丹麦稀疏参照补查](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_ais_stream_followup/RESULT_ZH.md)

同斜距 SAR→RD 特征蒸馏完成 300 等效轮主对照：历史对象窗事后同检 96 艘时误判 23 个明确非船，学习对照 27，固定护带 12。冻结阈值未改善。 [实验结果](research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_feature_distillation/RESULT_ZH.md)

鹿特丹两景实测 CPHD 的高分辨率官方曝光索引已补核。两份雷达足迹附近有航片摄影中心，曝光日期均晚于雷达。 [独立高分辨率覆盖](research_round_20260925_global/sar_rd_goal_20261201/rotterdam_highres_bmo_range/RESULT_ZH.md)

海事原生 RD 主对照采用 300 等效轮，500 等效轮检查训练长度敏感性。已固定共享斜距特征蒸馏协议并开始实训。鹿特丹逐张航片与 Oceanside 泊位核查未新增可评分的同期船舶覆盖。 [近期参照与实际更新数](research_round_20260925_global/sar_rd_goal_20261201/TRAINING_COMPARISON_POLICY_ZH.md) · [独立参照](research_round_20260925_global/sar_rd_goal_20261201/rotterdam_bmo_oceanside_civil_reference/RESULT_ZH.md)

丹麦独立过境在 10.50 km² 预锁水域盲扫中，同频背景告警 7→5，偏移频对照仍 7，船位配对仍未知。西非留出半窗的同频强侧实验在七月未锁定任何扣分，同检 132 艘回看时额外报警增至 448。 [丹麦原生迁移](research_round_20260925_global/sar_rd_goal_20261201/denmark_0674b9_signal_background_transfer/RESULT_ZH.md) · [西非方向对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_directional_frequency_guard/RESULT_ZH.md)

西非把三个匹配训练的冻结排序分数分别加到真实跨半窗旧轴系，三次共同计费的历史上界仍为理想清理后 128 艘，达到 132 艘仍需至少 7 次。 [新增读数容量](research_round_20260925_global/sar_rd_goal_20261201/west_rd_score_fusion_capacity/RESULT_ZH.md)

挪威已分别复现频带门限与 500 米抑制的原组件。先同频背景再空间抑制保留 308 个告警，错频对照 749，均保留三条已知 AIS 共址。 [组合顺序对照](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_signal_spatial_followup/RESULT_ZH.md)

哥德堡同次官方轨迹支持较早雷达时钟，并核实渡轮泊位附近两个预选水域的聚焦和原生距离支持。西非双极同脉冲相位未改善冻结工作点。 [哥德堡实测时钟](research_round_20260925_global/sar_rd_goal_20261201/gothenburg_c18_native_clock_support/RESULT_ZH.md) · [西非双极化相位](research_round_20260925_global/sar_rd_goal_20261201/west_rd_polar_phase_innovation/RESULT_ZH.md)

挪威同一批原生盲峰同频背景重估保留 591 条告警，错频背景对照保留 2,304 条。两组均与三条已知 AIS 几何共址。 [同多普勒背景](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_blind_signal_controls/RESULT_ZH.md)

西非真实跨半窗历史预算分解表明，理想清除 55 条已知非船后，只核实未关联身份至少需免计 6 条才可能达到三次预算；若只复核八月，整域容量最多 129 艘。 [角色与日期预算证书](research_round_20260925_global/sar_rd_goal_20261201/west_shared_budget_role_frontier/RESULT_ZH.md)

哥德堡新增一条泊位级民用渡轮参考，对应实读开放 CPHD。港靠覆盖两套相差近一分钟的雷达时钟，整景参考仍不完整。 [港靠与原生波形](research_round_20260925_global/sar_rd_goal_20261201/usace_gothenburg_closed_reference/RESULT_ZH.md)

挪威 06685C 的宽 500 m 地面近邻抑制仍留 808 条告警；同组原生重叠抑制减少较少并损失一条已知 AIS 共址。西非 300 等效轮的混合相位读数未改变七月冻结点。 [重复负担](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_blind_duplicate_burden/RESULT_ZH.md) · [四角相位](research_round_20260925_global/sar_rd_goal_20261201/west_rd_mixed_phase_rectangle/RESULT_ZH.md)

挪威 06685C 重放盲扫位置并核对七处有历史测量记录的固定航标，200 m 内有两处与同组报警共址。报警身份和整景评分仍未核定。 [海图共址核验](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_blind_chart_match/RESULT_ZH.md)

西非同预算稳健缩放控制显示，共用继承高召阈时真实跨半窗、相位及无短窗物理读数分支均为 135 艘/503 次计费。各项重复复算已通过。 [等容量控制与固定阈](research_round_20260925_global/sar_rd_goal_20261201/west_rd_robust_scale_controls/RESULT_ZH.md)

挪威 06685C 的 904.875 km² 原生盲扫得到 2,686 条去重报警，200 m 内与四条已知参照关联三条。该条件域中有七处具历史测量记录的固定航标，报警归属和整景评分仍待核验。 [盲扫](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_blind_OS_CFAR/RESULTS_ZH.md) · [航标](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_chart_controls/RESULT_ZH.md)

西非原生跨频带斜距位移在晚日仅触发一条已在原高召点内的未关联报警，未改变固定工作点。另登记稳健缩放的匹配物理输入对照。 [位移实测](research_round_20260925_global/sar_rd_goal_20261201/west_rd_cross_band_group_delay/RESULT_ZH.md) · [缩放对照协议](research_round_20260925_global/sar_rd_goal_20261201/west_rd_robust_scale_controls/PROTOCOL_ZH.md)

挪威四条同期参照在第 33 组可读同次 10 m VV/VH 聚焦样本，其中一条在两个极化均达到预设局部亮度门。整景评分仍待独立参照。 [原分辨率检查](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_full_grd_ais_anchors/RESULT_ZH.md)

挪威 06685C 的四条同期 AIS 中，有两条位置附近的原生 RD 响应达到预设门限并超过等搜索范围的移位对照。西非同景分位校正在同检 132 艘时优于来源分位，未超过同景 Hann 或相位对照。 [挪威回波实测](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_fixed_AIS_echo_response/RESULTS_ZH.md) · [同次聚焦复核](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_focused_review_admission/RESULT_ZH.md) · [西非匹配训练](research_round_20260925_global/sar_rd_goal_20261201/west_rd_scene_percentile_transfer/RESULT_ZH.md)

西非奇偶镜像实测在 2,899 个晚日短窗未观察到既定的连续复相位预测通过。已登记新的同景分位匹配对照试验。 [奇偶镜像实测](research_round_20260925_global/sar_rd_goal_20261201/west_rd_pulse_parity_alias/RESULT_ZH.md) · [同景分位协议](research_round_20260925_global/sar_rd_goal_20261201/west_rd_scene_percentile_transfer/PROTOCOL_ZH.md)

挪威 06685C 的固定实测条件域已与 Kystverket 同期档交叉核验，250 m 网格保留四条既有参照，500 m 保留三条。整景检测验收仍待评分。 [同期船位核验](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_ais_grid_membership/RESULTS_ZH.md)

西非按七月冻结阈值回放显示，真实跨半窗输入的这套联合规则未形成低误报工作点。挪威独立过境的实际 64 脉冲窗在 ASF 时钟假设下有非零条件覆盖，范围对时钟和网格敏感。 [七月锁点回放](research_round_20260925_global/sar_rd_goal_20261201/west_range_mode_locked_envelope/RESULT_ZH.md) · [挪威水域覆盖](research_round_20260925_global/sar_rd_goal_20261201/norway_06685c_focused_clock_water/RESULTS_ZH.md)

西非原生 VH 双远翼实测没有触发预定同频相位，七月选零扣分。丹麦 44A7 的公开船载档提供母景级近时正例，尚无七个已实测分段的同期参照。 [远翼结果](research_round_20260925_global/sar_rd_goal_20261201/west_rd_far_range_carrier_probe/RESULT_ZH.md) · [船载档](research_round_20260925_global/sar_rd_goal_20261201/atlantic_baltic_ferrybox_raw_cohort/RESULT_ZH.md)

西非加真实跨半窗斜距模态后，在理想移除 55 条明证非船的历史范围内，三次共享计费的检出上界由 125 增至 128 艘。同检 132 艘的最少计费从 9 次降为 7 次，现有入口仍未达到三次目标。 [300 等效轮与后验范围](research_round_20260925_global/sar_rd_goal_20261201/west_range_mode_shared_capacity/RESULT_ZH.md)

波罗的海 5996 核验整个七月 FerryBox 公开档。两个目标突发的 ASF 目录范围均有同日记录，实际脉冲窗前后各 180 秒均无同期观测。 [船载观测核验](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_cmems_ferrybox/RESULT_ZH.md)

西非在原严格阈下的载波残差具局部收益，同检 132 艘时与等容量旧输入由 322 次额外变为 324 次。波罗的海 5996 的实测在 36/48 海面频带更支持 ASF 聚焦中点时钟，3,153.75 km² 暂为条件性搜索范围。 [波罗的海时钟](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_beam_clock_readout/RESULTS_ZH.md) · [西非 300 等效轮](research_round_20260925_global/sar_rd_goal_20261201/west_rd_carrier_residual_axes/RESULT_ZH.md)

西非在既有读数上理想移除 55 条已核验明确非船后，后验同检 132 艘所需共享计费数由 11 降至 9，仍高于实际三次额度。 [共享误报最小值复核](research_round_20260925_global/sar_rd_goal_20261201/west_pair_verified_nonship_capacity/RESULT_ZH.md)

波罗的海 5996 同次两个原生突发得到 3,153.75 km² 的海图、实测斜距与静态相位覆盖。两种波束时钟在轴偏约束下分歧，完整同期参照仍缺。挪威和美国的新增岸基相机档案未提供同期独立标签。 [实测全距离水域](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_whole_water_steering/RESULTS_ZH.md) · [岸基影像核查](research_round_20260925_global/sar_rd_goal_20261201/ofotfjord_corpscam_clock_admission/RESULT_ZH.md)

西非单 VH 跨半窗模态四臂各完成三个种子、300 等效轮。真实模态事后同检 132 艘时额外报警比共同 Hann 对照少 7 次，七月冻结点仍维持 136 艘及 538 次计费额外。 [跨半窗相位和排序](research_round_20260925_global/sar_rd_goal_20261201/west_rd_single_vh_range_mode_transfer/RESULT_ZH.md)

西非共享三次计费额度的后验匹配上限在计入未关联时由 105 增至 125 艘，同支持错配为 124。目标仍需 132 艘，正式独立海域未评分。 [真实与错配读数容量](research_round_20260925_global/sar_rd_goal_20261201/west_pair_evidence_shared_budget/RESULT_ZH.md)

芬兰公开人工光学船艇标注的 18 景全部与现有原始资料及官方目录核对，新增同地同时配对为零。 [真实标注和原始采集核验](research_round_20260925_global/sar_rd_goal_20261201/finnish_manual_optical_native_admission/RESULT_ZH.md)

格丁尼亚另一采集得到 21.50 km² 的标称 −6 dB 条件水域，250 m 网格的保守轴偏共同面积为 4.75 km²，现场整景标注仍缺。西非三处独立航海固定物的实测支持可说明三条历史明确非船报警的局部来源，固定高召仍为 136 艘。 [格丁尼亚独立回波](research_round_20260925_global/sar_rd_goal_20261201/gdynia_2ae9_water_steering/RESULTS_ZH.md) · [西非独立非船核验](research_round_20260925_global/sar_rd_goal_20261201/west_chart_nonship_linkage/RESULT_ZH.md)

在相同旧候选量下，西非配对改分回放 135 艘及 540 次计费额外，未改善继承工作点。NOAA 航测与 PANGAEA 导航实读核查没有新增同期域内标签。 [配对排序额度复核](research_round_20260925_global/sar_rd_goal_20261201/west_rd_pair_quota_transfer/RESULT_ZH.md) · [独立航线与船位核查](research_round_20260925_global/sar_rd_goal_20261201/marine_geophysics_navigation_admission/RESULT_ZH.md)

Swansea 的完整突发包头与同次官方姿态已核验，按正向波束命令重算，标称增益门槛下两尺度合格水域仍为零。西非峰间连通在原阈只减少三条未关联报警，七月冻结点未改善。 [Swansea 波束时钟与姿态](research_round_20260925_global/sar_rd_goal_20261201/swansea_iw2_absolute_steering/RESULTS_ZH.md) · [西非双极化峰间连通](research_round_20260925_global/sar_rd_goal_20261201/west_rd_interpeak_bridge/RESULT_ZH.md)

西非同预算配对排序在历史事后同检 132 艘时较继承分减少 46 次计费额外，冻结高召点仍未改善。Swansea 实读支持和静态模型条件交集在 250 m 网格为 120.3125 km²，标称增益门槛下有效面积待核。 [300 等效轮配对训练](research_round_20260925_global/sar_rd_goal_20261201/west_rd_reversible_pair_ranking/RESULT_ZH.md) · [Swansea 条件水域核验](research_round_20260925_global/sar_rd_goal_20261201/swansea_iw2_water_support/RESULTS_ZH.md)

西非沿方位的同次聚焦确认在事后同检 132 艘时较地面原分减少 14 次计费额外。冻结高召点未改善。EMODnet 船载档公开实读，在 145 件原始母景内无同期域内船位。 [方向性对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_azimuth_focus_confirmation/RESULT_ZH.md) · [独立移动帆船档案](research_round_20260925_global/sar_rd_goal_20261201/emodnet_oceanrace_native_sailboat_admission/RESULT_ZH.md)

Swansea 的公开原始回波已通过距离压缩核验，两历史泊位在实读时距支撑内。西非同 IW 双侧距离背景的冻结高召减少一条未知报警，同检 132 艘时未减少额外报警。法国航摄和西雅图运营档的时空及权限核对已归档，正式独立整域仍未评分。 [Swansea 原生距压](research_round_20260925_global/sar_rd_goal_20261201/swansea_iw2_calibrated_rd/RESULT_ZH.md) · [西非配对对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_symmetric_band_guard/RESULT_ZH.md) · [法国航摄](research_round_20260925_global/sar_rd_goal_20261201/cerema_ortho_native_water_overlap/RESULT_ZH.md) · [S1C/D 准入](research_round_20260925_global/sar_rd_goal_20261201/s1cd_uncompressed_seattle_admission/RESULT_ZH.md)

西非两次已知历史采集的 SAFE 高程含义和九月原生短窗敏感性已核验。固定相同候选的 EGM2008 距离改位使船和明确非船的对比度中位数均下降。 [高程与原生短窗复现](research_round_20260925_global/sar_rd_goal_20261201/west_rd_vertical_reference/RESULT_ZH.md)

Swansea 的两个民用历史泊位与公开 82C1 原始回波覆盖已配对。实读未距压多普勒变换，两个泊位在过境秒级的船体状态仍缺外部证据。 [Swansea 原生覆盖](research_round_20260925_global/sar_rd_goal_20261201/swansea_static_vessel_native/RESULT_ZH.md)

丹麦同次两个原生 RD 窗实证了垂直基准对定位的影响。正号双 DPSS 最近参照距离下降，200 m 已知参照匹配同为 2／2，反号及 Hann 对照一并记录。 [公开高程复算](research_round_20260925_global/sar_rd_goal_20261201/denmark_iw2_geoid_grid/RESULT_ZH.md)

波兰 2AE9 另一日期按固定高程基准实读两个长期民用泊位。两个预定中心均未同时超过两侧异频对照，仍缺过境同期船体确认和正式整域评分。 [原生 RD 独立日期证据](research_round_20260925_global/sar_rd_goal_20261201/gdansk_gdynia_2ae9_transfer/RESULT_ZH.md)

公开海事 SAR→原生 RD 的近期训练配方已复核。主对照为 300 等效轮，500 等效轮检查延长训练，以实际更新数配对。既有整域训练两档的历史冻结结果持平，正式独立过境留待评分。 [研究预算与实际更新](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md)

波兰 44A7 用官方高程转换在同一批公开原生 RD 回波重读两个泊位。17 组修正中心高于两侧异频对照，14 组仍未通过正偏频对照；船体身份和整景指标待独立核实。 [垂直基准复测](research_round_20260925_global/sar_rd_goal_20261201/gdansk_gdynia_geoid_locked_rescore/RESULT_ZH.md)

波兰 44A7 已按两个公开固定民用泊位的几何，实读各 64 脉冲的原生 RD 窗。两个预定中心均弱于正偏频对照，仍待独立船体真值。 [真实原生 RD 几何](research_round_20260925_global/sar_rd_goal_20261201/gdansk_gdynia_native_geometry/RESULT_ZH.md)

西非三种子分差的等幅对照中，一致权未稳定改善冻结点；较早三日期 54 个明确非船的旧特征已核对，仍缺当前模型的完整输入。VENµS 和 ShipWakes 未增加同期标签。 [种子分差](research_round_20260925_global/sar_rd_goal_20261201/west_rd_residual_seed_spread/RESULT_ZH.md) · [较早过境准入](research_round_20260925_global/sar_rd_goal_20261201/west_rd_pre_july_input_admission/RESULT_ZH.md) · [光学时钟](research_round_20260925_global/sar_rd_goal_20261201/venus_shipwakes_native_clock_screen/RESULT_ZH.md)

西非训练非船同角色歧义的 50 个参考合为 13 组，50 m 有实测特征的 8 组均在原阈上，弱分监督仍未增加。 [同角色训练组核查](research_round_20260925_global/sar_rd_goal_20261201/west_rd_nonship_group_supervision/RESULT_ZH.md)

西非训练候选核查表明 97 个未入训练的明确非船中，83 个存在关联歧义，14 个附近没有原候选。沿标注补取实际短窗及其他读数后，50 m 严格范围新增 2 个训练对象，现有同预算训练未改善排序。法国 CLS 及波兰资料核查仍未增加可评分同期船舶真值。 [候选核查](research_round_20260925_global/sar_rd_goal_20261201/west_rd_train_proposal_admission/RESULT_ZH.md) · [近距补样](research_round_20260925_global/sar_rd_goal_20261201/west_rd_missed_nonship_training/RESULT_ZH.md) · [CLS 完全时标](research_round_20260925_global/sar_rd_goal_20261201/cls_label_archive_complete_screen/RESULT_ZH.md) · [波兰泊位](research_round_20260925_global/sar_rd_goal_20261201/gdansk_gdynia_static_civil_pair/RESULT_ZH.md)

西非受限残差缩幅在历史冻结高召回保持 136 艘，计费额外 538→502，变化来自未关联。固定系数的两组高召校准均选继承原分。已核训练区的 68 个可测明确非船都已使用，新增光学与爱尔兰港区查询未带来同期标签。 [幅度与中心](research_round_20260925_global/sar_rd_goal_20261201/west_rd_residual_centering/RESULT_ZH.md) · [固定系数](research_round_20260925_global/sar_rd_goal_20261201/west_rd_residual_centering/FIXED_RESULT_ZH.md) · [训练监督](research_round_20260925_global/sar_rd_goal_20261201/west_rd_unknown_score_anchor/RESULT_ZH.md) · [公开光学](research_round_20260925_global/sar_rd_goal_20261201/openaerialmap_rf_coastal_intake/RESULT_ZH.md) · [爱尔兰港区](research_round_20260925_global/sar_rd_goal_20261201/ireland_d3c7_harbour_archive/RESULT_ZH.md)

西非实际扩大支持并双向改分后，点损失七月联合锁晚日为 13 艘／7 次计费额外，三种等预算排序损失均未能锁出非空联合工作点。NOAA／IHO 测深和 Limhamn 相机未增加同期可评分船只。 [双向训练](research_round_20260925_global/sar_rd_goal_20261201/west_rd_signed_union/RESULT_ZH.md) · [排序损失](research_round_20260925_global/sar_rd_goal_20261201/west_rd_tail_objective/RESULT_ZH.md) · [测深档案](research_round_20260925_global/sar_rd_goal_20261201/noaa_csb_native_coastal_reference/RESULT_ZH.md) · [港区相机](research_round_20260925_global/sar_rd_goal_20261201/oresund_limhamn_camera_archive/RESULT_ZH.md)

西非沿用同池和 3 次计费预算，短 VH 与旧物理并集的双向 ±1 logit 事后上界为 134 艘，现共同支持无界也只有 116 艘。较宽支持具备 132 艘的理论容量，仍待真实模型和独立过境验证。 [支持扩展对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_support_expansion_envelope/RESULT_ZH.md)

西非原生 RD 漏检分解给出 6 艘无候选、17 艘仅阈下、6 艘存在阈上争用。同一掩膜的理想改分仍远离西非低额外报警工作点。挪威不重叠双窗算术均值报警 12→7，200 m 已知匹配仍为一条。两处独立资料核查尚无同期可评分船舶真值。 [西非漏检](research_round_20260925_global/sar_rd_goal_20261201/west_rd_missed_ship_opportunity/RESULT_ZH.md) · [挪威双窗](research_round_20260925_global/sar_rd_goal_20261201/norway_rd_disjoint_pair/RESULT_ZH.md) · [亚得里亚海相机](research_round_20260925_global/sar_rd_goal_20261201/adriatic_e642_camera_archive/RESULT_ZH.md) · [厄瓜多尔港口](research_round_20260925_global/sar_rd_goal_20261201/ecuador_adc5_independent_port_scope/RESULT_ZH.md)

西非 300 等效轮弱船配对在历史回放的冻结工作点未改善，15 艘阈下船只有 2 艘可配。挪威原生 RD 重叠谱窗的裁剪改变了排序，固定规则仍只匹配一条。Labrador 2022 船载定位与厄瓜多尔 ADC5 港口核验未增加可评分船只。 [等预算训练](research_round_20260925_global/sar_rd_goal_20261201/west_rd_weak_positive_pair_weight/RESULT_ZH.md) · [稳健汇聚](research_round_20260925_global/sar_rd_goal_20261201/norway_rd_window_robustness/RESULT_ZH.md) · [独立导航](research_round_20260925_global/sar_rd_goal_20261201/labrador_sep2022_independent_nav/RESULT_ZH.md) · [ADC5 公开回波](research_round_20260925_global/sar_rd_goal_20261201/ecuador_adc5_port_admission/RESULT_ZH.md)

挪威完整候选在 200 m 下经联合去重仍可覆盖四条已知航迹，现有分数直到第 4,191 条才都覆盖。120 m 下联合去重把完整候选覆盖从三条降到一条。 [排名与定位诊断](research_round_20260925_global/sar_rd_goal_20261201/norway_rd_rank_suppression/RESULT_ZH.md)

挪威全域的六种局部读出在 200 m 的前 32 报警并集只覆盖四条同期航迹中的一条，去重前完整峰并集可覆盖四条。 [候选与排序证据](research_round_20260925_global/sar_rd_goal_20261201/norway_rd_postscore_fusion/RESULT_ZH.md)

西非完整 30,606 候选的非线性谱功率对照，冻结点仍为 136／165 艘及 538 次计费额外。波罗的海公开船载 FerryBox 独立核验 14 次过境，未增加有效同期参照。 [完整候选试验](research_round_20260925_global/sar_rd_goal_20261201/west_rd_exponent_agreement/RESULT_ZH.md) · [船载观测](research_round_20260925_global/sar_rd_goal_20261201/baltic_syke_ferrybox_reference/RESULT_ZH.md)

大贝尔特早先的文件时刻配对经原始照片复核，实际曝光同步仍待核验。五个另选 Sentinel‑1 IW 已确认公开首块回波可读，同期研究船记录未新增可评分参照。 [原帧时钟](research_round_20260925_global/sar_rd_goal_20261201/great_belt_camera_frame_validation/RESULT_ZH.md) · [公开船载核验](research_round_20260925_global/sar_rd_goal_20261201/iberian_open_fleet_admission/RESULT_ZH.md)

丹麦等能量谱融合在同一七条报警下匹配到两条同期参照，挪威独立过境的 200 m 在 12→9 条报警时仍只匹配一条。实际误警归属和整域真值仍待核验。 [丹麦融合](research_round_20260925_global/sar_rd_goal_20261201/denmark_iw2_equal_power_mix/RESULT_ZH.md) · [挪威复验](research_round_20260925_global/sar_rd_goal_20261201/norway_dpss_hann_equal_blend/RESULT_ZH.md)

西非等预算四臂的 DPSS 谱差均未改善历史冻结工作点。丹麦原生谱线投影在同一两组减少了 3 条报警，200 m 配对仍为一条，未关联身份未知。 [训练复核](research_round_20260925_global/sar_rd_goal_20261201/west_rd_dpss_residual_transfer/RESULT_ZH.md) · [谱线实测](research_round_20260925_global/sar_rd_goal_20261201/denmark_iw2_spectral_line/RESULT_ZH.md)

挪威另一次原生 RD 测量用原先固定的逐点 16 照射窗复验丹麦多窗谱。200 m 三臂均匹配 1／4，240 m 双窗从 2 降到 1，单窗保持 2 并少一条身份未知报警。 [固定指引的跨采集复核](research_round_20260925_global/sar_rd_goal_20261201/norway_dpss_guided_window/RESULT_ZH.md)

等谱宽双 Hann 无法重现丹麦个例的新增关联。挪威另一采集在固定 81 窗与 641.60 km² 上，双 DPSS 使报出数量 75→49，三种读出均未匹配四条同期航迹。渔业作业日志未增加紧同期位置参照。 [等宽实测](research_round_20260925_global/sar_rd_goal_20261201/denmark_iw2_bandwidth_control/RESULT_ZH.md) · [跨采集实测](research_round_20260925_global/sar_rd_goal_20261201/norway_dpss_cross_acquisition/RESULT_ZH.md)

丹麦四月原生 RD 双窗谱在相同七条报警下将同期 AIS 匹配从一条提高到两条。双窗增益来自同次采集的第 30 组，完整船舶真值和跨采集验收待核。大贝尔特同步更正两份原始科学产品的官方目录编号。 [多窗实测](research_round_20260925_global/sar_rd_goal_20261201/denmark_iw2_multitaper/RESULT_ZH.md) · [原始交付](research_round_20260925_global/sar_rd_goal_20261201/great_belt_raw_delivery_crosscheck/RESULT_ZH.md)

丹麦新增一处岸基图像与单个 Sentinel‑1 IW 突发严格时空对齐的 AIS 辅助参照，官方 RAW 实际字节仍待取得。四月开发采集固定报警数的等权、功率质心均未挽回第 30 组漏配。 [岸基图像和目录](research_round_20260925_global/sar_rd_goal_20261201/great_belt_camera_raw_admission/RESULT_ZH.md) · [定位消融](research_round_20260925_global/sar_rd_goal_20261201/denmark_nms_centroid_ablation/RESULT_ZH.md)

新增核验十月丹麦 IW2 的跨过境船位覆盖，并实读 Ai2 专家标注库核查同次公开回波，两条路线均未新增可评分的独立采集。西非 300 等效轮邻峰排序在冻结高召回点仍为检出 136／165 艘和 538 次计费额外报警。 [十月覆盖](research_round_20260925_global/sar_rd_goal_20261201/denmark_october_iw2_refcheck/RESULT_ZH.md) · [标注交叉](research_round_20260925_global/sar_rd_goal_20261201/ai2_manual_reference_join/RESULT_ZH.md) · [排序实验](research_round_20260925_global/sar_rd_goal_20261201/west_rd_neighbor_score_stability/RESULT_ZH.md)

丹麦同次采集第 30 组复用原生 RD 固定规则，6.00 km² 内两条报警未匹配唯一同期 AIS 参照。对照第 33 组 4.50 km² 内匹配一条，组成同次采集的一正一负。实验主档 300 等效轮、延长档 500 轮，同时保留实际优化器更新数与原作者配方。 [第 30 组盲检](research_round_20260925_global/sar_rd_goal_20261201/denmark_iw2_group30_blind/RESULT_ZH.md) · [训练预算核验](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md)

丹麦第 33 组的原生 RD 盲搜索在 4.5 km² 条件支持区去重得到 5 条报警，其中一条距同期独立 AIS 船位 23.32 m。四条身份尚未核实，未形成正式查准率或虚警密度。 [盲搜索与复验](research_round_20260925_global/sar_rd_goal_20261201/denmark_april_iw2_focused_reference/BLIND_DIAGNOSTIC_ZH.md) · [独立参照覆盖](research_round_20260925_global/sar_rd_goal_20261201/denmark_iw2_independent_visibility/RESULT_ZH.md)

丹麦第 33 组实测 RD 波束支持内新增 1 艘同时 AIS 参照，原四幅聚焦小窗未覆盖该船。西非等预算复基带共轭对照未改善冻结点。 [丹麦同次参考](research_round_20260925_global/sar_rd_goal_20261201/denmark_april_iw2_focused_reference/RESULT_ZH.md) · [300 轮西非对照](research_round_20260925_global/sar_rd_goal_20261201/west_guard_conjugate_prediction/RESULT_ZH.md)

丹麦第 33 组的四个预定海面小窗两极化成像完整可读，面积 0.6724 km²。西非 2019/2020 火炬回放在原阈少 19 次额外报警、漏 3 艘。未达到正式工程验收。 [成像实读](research_round_20260925_global/sar_rd_goal_20261201/denmark_april_iw2_focused_reference/RESULT_ZH.md) · [火炬对照](research_round_20260925_global/sar_rd_goal_20261201/west_year2020_thermal_replay/RESULT_ZH.md)

丹麦 4 月 3 日 IW2 第 33 组完整实测 64 个脉冲，精轨几何核得 250 m 格稳健距离面积 527.1875 km²，三种轴偏同时通过 −6 dB 为 11.25 km²，正式船舶与虚警未评分。西非双载荷热异常未获近时旁证，NOAA 与 R2R 科考船档未新增真值。 [实测几何](research_round_20260925_global/sar_rd_goal_20261201/denmark_april_iw2_geometry/RESULT_ZH.md) · [热源核验](research_round_20260925_global/sar_rd_goal_20261201/west_same_date_thermal_reference/RESULT_ZH.md) · [科考参照](research_round_20260925_global/sar_rd_goal_20261201/research_ship_track_admission/RESULT_ZH.md)

公开同链 RD 论文比较确认 **300 等效轮主档、500 轮延长档**。补核 2026 年 11 月聚焦 SAR 对照使用 300 和 400 轮的具体任务。丹麦 4 月 3 日补核同一开发采集的 IW2 第 33 组实际中心回波，搜索面积及船位仍待核验。 [训练预算与实测对照](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md) · [丹麦覆盖核验](research_round_20260925_global/sar_rd_goal_20261201/denmark_april_iw2_extension/RESULT_ZH.md)

威尔士 82C1 三个实测 64 脉冲窗由同次生产时标与精轨地理投影。250 m 网格的全脉冲距离并集为 742.50 km²，零轴偏 −3 dB 为 48.4375 km²，三种 ±0.05° 指向情形共同通过 −3 dB 的面积为零。Erebus、RNLI 与 Cefas GPS 仍无同时场内船位，正式实搜面积和检测指标未评分。 [威尔士地理实测](research_round_20260925_global/sar_rd_goal_20261201/celtic_82c1_georeferenced_rd/RESULT_ZH.md) · [独立船位核查](research_round_20260925_global/sar_rd_goal_20261201/wales_82c1_event_evidence/RESULT_ZH.md)

威尔士 82C1 的公开光学与夜光目录未获秒级同次图幅，最近相交 Sentinel‑2 约早 6 小时 29 分钟。M5 小时站点距准确母景多边形约 17 km，两处威尔士制图站点仍待同期定位。西非双极化方向特征在七月三次额外锁点晚日为 38 艘、112 次额外，整景低误报告警未过门槛。 [独立光学](research_round_20260925_global/sar_rd_goal_20261201/wales_optical_support/RESULT_ZH.md) · [固定站点](research_round_20260925_global/sar_rd_goal_20261201/wales_external_nonship_sites/RESULT_ZH.md) · [西非尾部](research_round_20260925_global/sar_rd_goal_20261201/west_rd_antipodal_tail/RESULT_ZH.md)

休斯敦同一 NOAA 日档以两种传输方式完整读取，压缩对象 SHA-256 逐字节一致。27 个同次名义突发的全日比对为 300 艘紧时序民船，报告速度至少 1 节 105 艘。直接或通过速度一致性门槛的为 210 艘、88 艘至少 1 节。实际原始回波和工程搜索评分仍待核验。 [休斯敦全日整幅](research_round_20260925_global/sar_rd_goal_20261201/houston_full_scene_ais/RESULT_ZH.md)

休斯敦 NOAA 全日扫描发现原 4 MiB 前缀漏掉目标窗内全国 3,998 条报位，港湾五个 IW1 名义突发和海图水面内全日紧时序为 193 艘。西非 30,606 个 RD 候选全获分，锚定起伏比仍未过工程门槛。威尔士近海 82C1 实读原始回波，35 个突发时钟配对并集名义海面 29,053.59 km²，未获足够同期船位。 [休斯敦全日](research_round_20260925_global/sar_rd_goal_20261201/houston_full_ais_time/RESULT_ZH.md) · [西非全候选](research_round_20260925_global/sar_rd_goal_20261201/west_rd_ring_spread/RESULT_ZH.md) · [威尔士源准入](research_round_20260925_global/sar_rd_goal_20261201/celtic_82c1_iw_admission/RESULT_ZH.md)

休斯敦 27 个同次名义突发的 AIS 范围复读复现 259 艘。更紧的直接报位或报告航速航向一致的双侧插值为 155 艘，其中 69 艘至少 1 节。三突发制图水域名义并集 4,032.87 km²，同时覆盖港湾、其他近岸与外海。真实回波仍待取得。 [AIS 时配准](research_round_20260925_global/sar_rd_goal_20261201/houston_ais_clock_sensitivity/RESULT_ZH.md) · [读取规划](research_round_20260925_global/sar_rd_goal_20261201/houston_iw_acquisition_plan/RESULT_ZH.md)

休斯敦在 27 个同次名义突发的制图水面内，从 NOAA 官方 4 MiB 前缀核得 259 艘紧时序民船，92 艘至少 1 节。全日时窗覆盖与实际回波仍待核验。ESA A50C 内陆公开样例独立复读解码 VV 与 VH 各 48 个同步 IW 脉冲，得到两份 48×512 原生 RD。正式海事评分未开始。 [休斯敦船位](research_round_20260925_global/sar_rd_goal_20261201/houston_ais_scene_coverage/RESULT_ZH.md) · [双极化原始解码](research_round_20260925_global/sar_rd_goal_20261201/a50c_native_dualpol_rd/RESULT_ZH.md)

休斯敦 27 个同次突发核得 NOAA 制图水面 8,688.97 km²，港湾小域 1,181.69 km²。西非真实第二距离模板未超过扰时对照，同支持短 VH 无法影响的 130 次计费额外已高于 3 次预算。正式 Sentinel‑1 IW 独立评分仍待实测回波和完整参照。 [休斯敦水域](research_round_20260925_global/sar_rd_goal_20261201/houston_iw_burst_area/RESULT_ZH.md) · [西非短窗](research_round_20260925_global/sar_rd_goal_20261201/west_range_psf_persistence/RESULT_ZH.md)

西非 500 轮原序 Mamba 复训一致，同检 132 艘的计费额外从 300 轮的 651 降至 496，原检测器为 370。各自冻结高召点为 137／1,162 和 136／1,237。纽约湾 10 艘地图水域参照均不落在 5.4706 km² 实测三窗并集。正式独立 Sentinel‑1 IW 未评分。 [500 轮复验](research_round_20260925_global/sar_rd_goal_20261201/west_mamba_500_extension/RESULT_ZH.md) · [纽约湾支撑](research_round_20260925_global/sar_rd_goal_20261201/ny_bight_oct01_wide_reference/RESULT_ZH.md)

挪威在同一 641.6043 km² 实测支持上加入径向速度和斜距修正，历史 z≥4、240 m 条件由静止 12 次报警、匹配 2／4 条变为 32 次、匹配 1／4 条。近期训练预算新增核对聚焦 GRD 的 OSSDD 25 轮和 StreamAZ 聚焦学生的 300 轮上限、57 轮选点。正式独立工程评分未完成。 [挪威实测](research_round_20260925_global/sar_rd_goal_20261201/norway_rd_velocity_bank/RESULT_ZH.md) · [训练配方](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md) [休斯敦同次配对](research_round_20260925_global/sar_rd_goal_20261201/houston_056f_exact_grd_pair/RESULT_ZH.md)

RD 原型已复现同源公开原始回波，并以两个官方仪器版本核验波罗的海的标称扫速。历史保船点为 136／165 艘和 432 次计费额外，3 次面积预算未达到。 [回波复读](research_round_20260925_global/sar_rd_goal_20261201/ancona_e642_public_echo_replay/RESULT_ZH.md) · [仪器核验](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_aux_ins_archive_check/RESULT_ZH.md) · [历史点与对照](research_round_20260925_global/sar_rd_goal_20261201/west_adaptive_full_spectrum_guard/RESULT_ZH.md)

已复算 Ancona 报位与水面回波对照。丹麦实际 101 条报警的距压单侧旁瓣排查未产生减量。OSSDD 作者发布版发现四个母产品前缀跨训练／测试，本项目 14 个源产品均已排除。 [Ancona 完整复读](research_round_20260925_global/sar_rd_goal_20261201/ancona_e642_paired_transport_replay/RESULT_ZH.md) · [丹麦旁瓣](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_chirp_sidelobe_control/RESULT_ZH.md) · [源域核查](research_round_20260925_global/sar_rd_goal_20261201/esa_mpc_raw_samples_admission/RESULT_ZH.md)

丹麦同一过境原 101 条报警的定位复核关联 6／6 条严格 AIS，95 条身份未定。两块同轨聚焦 GRD 实读覆盖 603.9631 km²，已备不含 AIS 和报警的本地盲审底图。 [原生定位](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_two_group_native_location/RESULT_ZH.md) · [双极覆盖](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_focused_blind_corpus/RESULT_ZH.md)

丹麦 44A7 已有双模型盲读的三方空间对应。在共同试阅的 148.1370 km² 内，200 m 有三条对应同窗 AIS 与原生报警，其中两处共同呈船状。 [试阅记录](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_paired_reader_pilot/RESULT_ZH.md)

丹麦全域双人离线盲审包已完成，精确共同有效海面 603.963125 km²。离线软件已核验，独立人工阅读尚未提交。 [全域盲审及校准](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_offline_blind_review/RESULT_ZH.md)

同链原生 RD 船舶检测的实测成效汇总包含丹麦定位和报警对照、西非历史工作点、配对蒸馏与训练长度。 [12 月 7 日结果](research_round_20260925_global/sar_rd_goal_20261201/RD_EFFECTIVENESS_20261207_ZH.md)

DSSDD BA1E 同次聚焦图与作者图的局部配准已测两处，整景仿射偏差仍需处理。 [实测证据](research_round_20260925_global/sar_rd_goal_20261201/dssdd_crop_geo_tiepoints/RESULT_ZH.md)

墨西哥湾 SPLASH 船载雷达两份实测档已核卫星母片时空范围和匿名原始测量入口。 [独立参照核查](research_round_20260925_global/sar_rd_goal_20261201/splash_nonais_reference/RESULT_ZH.md)

丹麦 44A7 固定原生报警附近的 75／150 m 聚焦窗口已与等面积错位对照实测，记录局部增益和高阈值失败。 [聚焦与原生对照](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_focus_shift_control/RESULT_ZH.md)

丹麦另外两个公开航摄区的 17 个同日同区候选已复核时差。 [实际航空 UTC](research_round_20260925_global/sar_rd_goal_20261201/rfinject_danish_additional_clock/RESULT_ZH.md)

DSSDD BA1E 的共用成像几何取得新的遮盖船框留验证据。 [共用轨道与裁片配准](research_round_20260925_global/sar_rd_goal_20261201/dssdd_third_geo_control/RESULT_ZH.md)

新增 SARFish 全分区与 OSSDD 有界目录的同次原生 RD 准入核查。 [查证结果](research_round_20260925_global/sar_rd_goal_20261201/sarfish_ossdd_full_scope/RESULT_ZH.md)

波兰 5996 原生六条报警的零多普勒和拆窗相位已做读前锁定及公开源复验。 [核验结果](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_fixed_alarm_phase_split/RESULT_ZH.md)

安纳巴 473C 新增两个经历史公开光学窗核验的固定非船邻域。 [准入与复算](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_historical_fixed_reference/RESULT_ZH.md)

DSSDD BA1E 已补同五个校准裁片的固定行偏移消融与同次公开 RAW 核查。 [新对照](research_round_20260925_global/sar_rd_goal_20261201/dssdd_equal_calibration_20261207/RESULT_ZH.md)

安纳巴 473C 同次聚焦图的两处固定结构局部反差已实测。 [公开波段核验](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_grd_fixed_check/RESULT_ZH.md)

安纳巴 473C 两处民用防波堤新增同次聚焦图与真实原生 RD 的预锁错频对照。 [实测核验](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_native_jetty_controls/RESULT_ZH.md)

LS‑SSDD 第 15 景同次 Level‑0 的三个机构入口已进行实际匿名请求核对。 [准入核实](research_round_20260925_global/sar_rd_goal_20261201/ls_ssdd_gibraltar_institutional_routes/RESULT_ZH.md)

安纳巴固定非船的 64／128／256 原生孔径比较已复现，含严格等支撑分段功率和错频。 [局部实测](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_native_aperture_control/RESULT_ZH.md)

安纳巴新增同一地面支撑下的 VV 和 VH 聚焦强度，与短窗原生使用相同的 11 处位置。 [双极化结果](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_dualpol_grd/RESULT_ZH.md)

Embed2Scale 人工核验船舶裁片与公开原始采集的地理和时钟全表核查已完成。 [实读结果](research_round_20260925_global/sar_rd_goal_20261201/embed2scale_rfinject_annotation_join/RESULT_ZH.md)

NOAA 科研仪器独立 GPS 与 8693 的原生时间和反向目录复核已实测。 [公开参照核查](research_round_20260925_global/sar_rd_goal_20261201/noaa_0315137_8693_science_clock/RESULT_ZH.md)

安纳巴南堤固定错频强响应已通过不共用脉冲的相邻窗检验。 [实测](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_native_wrong_bin_repeat/RESULT_ZH.md)

NOAA 2025 民用船载科学定位与四次公开原始过境的同地同期核查已完成。 [结果](research_round_20260925_global/sar_rd_goal_20261201/reverse_0315161_false_alarm_audit/RESULT_ZH.md)

iVision-MRSSD 的 Harvard 完整归档目录和有界 Sentinel 图头已查原始来源。 [可复现证据](research_round_20260925_global/sar_rd_goal_20261201/ivision_archive_source_provenance/RESULT_ZH.md)

安纳巴 473C 已核实新公开海事辅助资料的实际时钟与覆盖。 [同期准入](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_external_maritime_clock/RESULT_ZH.md)

安纳巴两次错频强响应已从公开轨道与实测包时钟做静止位置反算。 [几何结果](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_residual_peak_geolocation/RESULT_ZH.md)

44A7 盲审队列及独立双阅到同窗 RD 的流程已验算，图像审阅面积与正式评分资格分别记录。 [核验结果](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_professional_adjudication_dry_run/RESULT_ZH.md)

西非 133／207 混合历史点新增按地点与日期的相干补集分析。 [定量上下界](research_round_20260925_global/sar_rd_goal_20261201/west_mixed133_overlap_counterfactual/RESULT_ZH.md)

15 个公开原始母景新增与实际 NOAA SOCAT 民用海上观测的同期检查。 [复现证据](research_round_20260925_global/sar_rd_goal_20261201/44a7_socat_civil_utc/RESULT_ZH.md)

安纳巴的两个固定频偏事件已取得同次 VV/VH 原始聚焦区域的两种配准对照。 [同次聚焦核验](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_peak_focused_transfer/RESULT_ZH.md)

安纳巴两处原生 RD 反算邻域获得历史岸线与固定防波堤距离核实。 [光学证据](research_round_20260925_global/sar_rd_goal_20261201/annaba_473c_optical_water_context/RESULT_ZH.md)

西非九月未关联报警的分日面积和外部参照已定量复核。 [发布证据](research_round_20260925_global/sar_rd_goal_20261201/west_september_unknown_external_intake/RESULT_ZH.md)

丹麦 44A7 的同母聚焦有效像元、两原生组实搜范围和时钟交集已分开核验。 [量化证据](research_round_20260925_global/sar_rd_goal_20261201/baltic_44a7_measured_focused_lineage/RESULT_ZH.md)

丹麦 44A7／103D 原波束短窗验算、相邻 A86F 档案和西非历史船舶观测核对 [查看状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)。

公开海事 SAR→RD 实测成效与换窗诊断 [查看汇总](research_round_20260925_global/sar_rd_goal_20261201/RD_EFFECTIVENESS_20261207_ZH.md)。

公开海事 RD 的固定设施双证据与丹麦过境环境核验 [查看状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)。

固定设施斜距空间相位的跨采集真实回波对照 [查看实测](research_round_20260925_global/sar_rd_goal_20261201/fixed_echo_spatial_phase_transfer/RESULT_ZH.md)。

5996 原地理窗的误报验收面积上界 [查看复算](research_round_20260925_global/sar_rd_goal_20261201/baltic_5996_false_alarm_certification_frontier/RESULT_ZH.md)。

公开 RFInject 的独立光学时窗与长滩冻结报警旁证 [查看进度](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)。

芬兰独立过境固定航标与冻结报警的原位、错位对照 [查看实测](research_round_20260925_global/sar_rd_goal_20261201/finland_eb0c_fixed_aid_alerts/RESULT_ZH.md)。

公开海事标注逐景准入与 Sentinel‑1C／1D 原始档案模式核对 [查看状态](research_round_20260925_global/sar_rd_goal_20261201/STATUS_ZH.md)。

[西非实测成效与验收差距](research_round_20260925_global/sar_rd_goal_20261201/RD_EFFECTIVENESS_20261207_ZH.md) 保留同一批 133 艘，混合点的计费额外由 264 降至 207。独立整景验收未评分。

[西非最强混合点的跨轨真控实测](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_exact_cross_track_replay/RESULT_ZH.md) 355／359 报警具共同观测，异轨降分少 10 条未关联、少 1 艘船，已知非船未降。 [高阶方位覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_high_order_azimuth_support/RESULT_ZH.md)。

[西非高阶方位真实功率复核](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_high_order_azimuth_power/RESULT_ZH.md) 两方向各删 3 条已知非船，真实方向损失更多船，官方校准后方向对照结论不变。

[原生 RD 三段谱形的固定模型对照](research_round_20260925_global/sar_rd_goal_20261201/opensar_test_frozen_spectral_readout/RESULT_ZH.md) 在 4681 已知对象局部窗，两个中心均由 6 艘增到 10 艘，误判总数分别与亮度模型相同。

[西非三段谱形候选级固定门复核](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_spectral_frozen/RESULT_ZH.md) 排除两个评价母景重新拟合，三段谱形较亮度保留多 1 艘、少 3 条已知非船，召回低于门槛。

[三段谱形的真实 64 与 128 脉冲对照](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_short_spectral/RESULT_ZH.md) 短窗多覆盖 57 条，固定门未在该增量范围消除已知非船。

[九月非船的短窗缺测原因](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_spectral_support_causes/RESULT_ZH.md) 原位 32×17 在 5 条已确认非船中实测 3 条，一格位移没有新增。 [阈下等量对照](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_narrow_joint_controls/RESULT_ZH.md)。

[西非 32×17 原生短窗](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_32x17_spectral/RESULT_ZH.md) 实测新增 31 条支持。新支持范围等量删 20% 的三臂均为 133 艘、202 条计费，正式独立整景仍未评分。

[格陵兰 F263 原始回波与实测船载航迹](research_round_20260925_global/sar_rd_goal_20261201/greenland_f263_civil_navigation_screen/RESULT_ZH.md) 独立真实回波已解码，公开导航暂无共时空参考。

[西非短回波覆盖与计费下界](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_nested_window_oracle/RESULT_ZH.md) 8×9 实测覆盖 357／359，全部明确非船有实测窗口，固定工程工作点未达标。

[丹麦 VDS2RAW 同景光学参考](research_round_20260925_global/sar_rd_goal_20261201/vds2raw_danish_optical_iw_admission/RESULT_ZH.md) 对 166 幅标签索引与八日真实 GeoTIFF 头的核查尚无同期配对。

[西非浅水测深来源](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_bathymetry_provenance/RESULT_ZH.md) 17 条明确非船在两个公开产品均属浅水，资料来源匹配同时覆盖真船。

[西非 8×9 复相位闭合](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_8x9_phase_closure/RESULT_ZH.md) 八景拟合后在 357 条实测报警上检验，冻结门少报但未维持所需召回。

[西非相位闭合的同源孔径对照](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_aperture_phase_transport/RESULT_ZH.md) 比较同裁片原生 8–64 脉冲，当前配方扩大孔径仍未保住所需召回。

[4681 公开测试对象的相位对照](research_round_20260925_global/sar_rd_goal_20261201/opensar_test_aperture_phase_transport/RESULT_ZH.md) 固定长窗减少两条对象误判，查准与排序仍不足。

[Fishers Island 航空查船与原始回波](research_round_20260925_global/sar_rd_goal_20261201/fishers_aerial_2017_native_admission/RESULT_ZH.md) 公开航空调查与两次目录过境同日同域，具体曝光时刻和匿名回波仍缺。

[Kapisillit 港区原生 HH](research_round_20260925_global/sar_rd_goal_20261201/greenland_f263_kapisillit_native_support/RESULT_ZH.md) 证实可在近港预测距离带取原始回波，3 dB 鲁棒支持与船舶真值仍待核。

[西非长短窗一致性筛查](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_aperture_selective_confirmation/RESULT_ZH.md) 早期锁保船回放后，63 项对照未显示高召回下的明确非船减量。

[西非七族检测和误报边界](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_empirical_operating_frontier/RESULT_ZH.md) 统一历史面积与分母复核 357 个实测分支，早期冻结规则仍离联合目标很远。

[弗吉尼亚 Lynnhaven 航道的近时光学档案](research_round_20260925_global/sar_rd_goal_20261201/lynnhaven_corpscam_iw_admission/RESULT_ZH.md) 61 个快照目录候选及三景实际光学读数，原始回波与逐船参照尚缺。

[可匿名读取雷达与民用船舶参照的反向关联](research_round_20260925_global/sar_rd_goal_20261201/rfinject_corpscam_inverse_admission/RESULT_ZH.md) 检查了 36 个实际相机站与 145 个原始母景的公开覆盖，未得同期场。

[西非短谱与异轨门的逐报警复测](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_cross_track_short_overlap/RESULT_ZH.md) 共同拒绝仅减 2 次未关联报警，保船状态下明确非船不变。

[西非短窗缺测的五期 VH 实测](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_cross_track_missing_32/RESULT_ZH.md) 39 条全部取得观测，局部同轨筛查保全部 133 艘并去 3 条明确非船。

[比雷埃夫斯两次 IW 采集的公开 AIS 参照](research_round_20260925_global/sar_rd_goal_20261201/harbor_piraeus_brest_actual_ais_admission/RESULT_ZH.md) 已实测两次雷达时窗内的49和34个报位键，原始波形仍需官方授权读取。

[Escravos 通告点实读回波](research_round_20260925_global/sar_rd_goal_20261201/west_ukho_wreck_1406_measured_echo/RESULT_ZH.md) 已实测原位、平移、同轨重复及独立角度，限制将最近原生 RD 提议归到公开沉船位置的判断。

[西非残余非船的水深分层](research_round_20260925_global/sar_rd_goal_20261201/west_mixed_bathymetry_recheck/RESULT_ZH.md) 已核实固定点 29 条非船的设施邻域和浅水分布，等支持移位对照约束浅水剔警。

[8E49 的 VIIRS 公开像元实读](research_round_20260925_global/sar_rd_goal_20261201/viirs_public_nightlight_pixel_followup/RESULT_ZH.md) 确认有值区域全属白天，暗船验收仍待独立同步参考。

[VIIRS夜光定位档案交会](research_round_20260925_global/sar_rd_goal_20261201/rfinject_viirs_dnb_nominal_admission/RESULT_ZH.md) 找到两个公开雷达母产品的名义光学海域重合，保留逐行时刻及船身份待核。

[连续脉冲块的高分报警试验](research_round_20260925_global/sar_rd_goal_20261201/west_rd_pulse_block_rejection/RESULT_ZH.md) 在相同信号支持与预先锁定的剔警规则下，未降低西非连续删样的额外报警，保留交错和原分的公平对照。

[真实提议斜距重定位](research_round_20260925_global/sar_rd_goal_20261201/native_rd_cross_half_recenter/RESULT_ZH.md) 已实测两半独立读分，保留原位、反向与同搜索支持。等召回的已知非船误判上升。

[三个不重叠局部 RD 窗的对齐试验](research_round_20260925_global/sar_rd_goal_20261201/rd_disjoint_spectral_rank/RESULT_ZH.md) 已得到两次公开验证过境的预锁窗分类结果。局部固定点有小幅改善，AUC 和反号对照未支持静止几何补偿稳定增益。

大贝尔特 01CF [双相机标签与原始档案](research_round_20260925_global/sar_rd_goal_20261201/great_belt_01cf_dual_camera_admission/RESULT_ZH.md) 已补核整片名义时段和双极化 DAT 交付。实际曝光与正式检测范围仍待确认。

OpenSAR Insight [公开复数实读与验证窗](research_round_20260925_global/sar_rd_goal_20261201/opensar_public_signal_prefix/RESULT_ZH.md) 已复算两次采集 311 张 VH，确认局部原位亮度区分船和明确非船的能力有限，并保留不同脉冲窗的严格支持范围。

OpenSAR Insight 三套分区与原始裁片 [核验记录](research_round_20260925_global/sar_rd_goal_20261201/opensar_full_split_end_to_end_admission/RESULT_ZH.md) 已确认三个独立测试母景与匿名测试裁片入口。现有可见性筛选仅覆盖约一成名义测试海面，整海域正式验收仍待完整真值。

西非同支撑下按原 RD 分剔警，一船损失档在晚日仍检出 136／165 艘，计费额外由 631 降至 554。两船档同检 134 艘时原分 483 次、真实时序交互 628 次。婆罗洲新增两个同轨独立日期，4／5 个固定登记点在两日两极化均超过各自最亮水面对照。 [剔警对照](research_round_20260925_global/sar_rd_goal_20261201/west_guard_timing_loss_budget/RESULT_ZH.md) · [跨日期固定散射](research_round_20260925_global/sar_rd_goal_20261201/borneo_two_date_focused_persistence/RESULT_ZH.md)

婆罗洲五个登记设施用同次双极化聚焦图复核，VV、VH 各四处强于所有当地水面对照。真实非重叠脉冲复测保留四处中三处的正向相干差。西非四个冻结剔警臂均无可用七月阈，新奥尔良公开原始相位与 NOAA 档案前缀已实读。 [同次 GRD](research_round_20260925_global/sar_rd_goal_20261201/borneo_3aed_grd_fixed_crosscheck/RESULT_ZH.md) · [不重叠脉冲](research_round_20260925_global/sar_rd_goal_20261201/borneo_disjoint_facility_echo/RESULT_ZH.md) · [西非门槛](research_round_20260925_global/sar_rd_goal_20261201/west_guard_timing_interaction/RESULT_ZH.md) · [新奥尔良](research_round_20260925_global/sar_rd_goal_20261201/new_orleans_feb09_official_reference/RESULT_ZH.md)

旧金山 12 月 4 日补齐官方 NOAA 清单的六分钟窗，三个较紧时间口径合并后只有一艘民船落在 20 m 内缩水域。西非残余多普勒与斜距漂移的同一条件对照中，物理符号未优于反号；冻结后期仅少三次计费额外且也少三艘。 [官方船位](research_round_20260925_global/sar_rd_goal_20261201/sf_dec04_official_projection/RESULT_ZH.md) · [残余多普勒检验](research_round_20260925_global/sar_rd_goal_20261201/west_carrier_envelope_transfer/RESULT_ZH.md)

婆罗洲实读固定设施同窗回波，四处中三处在相干补偿后强于各自水面对照。波罗的海实测扫频偏置在第 25 组有留出收益，在同次第 31 组两个独立距离带均未迁移。 [固定设施对照](research_round_20260925_global/sar_rd_goal_20261201/borneo_3aed_facility_echo/RESULT_ZH.md) · [扫频迁移](research_round_20260925_global/sar_rd_goal_20261201/baltic_clutter_scan_transfer/RESULT_ZH.md)

婆罗洲的偏零多普勒候选窗已用本次生产的 IW2/VH 天线标定复核。各假定偏移分别都有 5／4 处设施可选；要求共用一个窗时，两组均为 0 处。 [生产方向图复算](research_round_20260925_global/sar_rd_goal_20261201/borneo_3aed_fixed_calibrated_pattern/RESULT_ZH.md)

婆罗洲固定参照补查完整原始窗口。两个 IW2 组各有 5／4 处设施位于完整斜距范围，均不满足零多普勒居中的 64 脉冲窗。现有未定标电子扫描代理保留偏零多普勒的候选窗，尚无设施回波和评分。 [固定设施几何](research_round_20260925_global/sar_rd_goal_20261201/borneo_3aed_fixed_range_controls/RESULT_ZH.md)

波罗的海真实回波用同次生产标定复核了方位覆盖。原 800 m 方位邻域在 −3 dB 和 64 脉冲下无合格代理海格，零轴偏且缩为 400 m 时为 3,100.75 km²。婆罗洲取得新实测原生 RD，波士顿核实一艘独立同期运动民船，西非现有裁片缺同窗距离模糊母点。 [标定与覆盖](research_round_20260925_global/sar_rd_goal_20261201/baltic_production_antenna_support/RESULT_ZH.md) · [婆罗洲回波](research_round_20260925_global/sar_rd_goal_20261201/borneo_3aed_water_read/RESULT_ZH.md) · [波士顿船位](research_round_20260925_global/sar_rd_goal_20261201/boston_march15_official_reference/RESULT_ZH.md) · [西非母点](research_round_20260925_global/sar_rd_goal_20261201/west_range_ambiguity_admission/RESULT_ZH.md)

RD 论文对照维持 300 等效轮主档、500 轮延长档。西非同一候选池两过境共用规则时，三次额外报警容量为 125／165 艘，匹配 132 艘至少需 10 次。新增四日同步脉冲阴性结果、婆罗洲固定民用设施候选和韩国近岸双星几何佐证。 [训练预算](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md) · [共用规则](research_round_20260925_global/sar_rd_goal_20261201/west_shared_guard_resolution/RESULT_ZH.md) · [真实脉冲](research_round_20260925_global/sar_rd_goal_20261201/west_receiver_common_mode/RESULT_ZH.md) · [固定参照](research_round_20260925_global/sar_rd_goal_20261201/borneo_3aed_fixed_reference/RESULT_ZH.md) · [双星几何](research_round_20260925_global/sar_rd_goal_20261201/commercial_simultaneous_civil_looks/RESULT_ZH.md)

长滩 8 月 16 日实测三窗在同一 10.118 km² 上完成 NOAA 全天档评分。120 秒组从 3 艘增到 5 艘，前 20 警报的静止评分 3／5，速度确认 1／5。旧金山 12 月 6 日独立短窗完成双岸线复制，两套水域在 200 m 下各有一艘可评，半窗均第 4 名。 [长滩实测](research_round_20260925_global/sar_rd_goal_20261201/long_beach_aug16_official_references/RESULT_ZH.md) · [旧金山实测](research_round_20260925_global/sar_rd_goal_20261201/sf_dec06_rd_detection/RESULT_ZH.md) · [直布罗陀海岸核验](research_round_20260925_global/sar_rd_goal_20261201/ls_ssdd_gibraltar_coast_reference/RESULT_ZH.md)

LS‑SSDD 第 15 景已通过官方 GRD 与作者图的原生留出配准。248 个作者船框中，234 个中心和四角都在同次 Level‑0 名义目录足迹内。实际回波和独立工程计分仍待取得。 [配准与统计](research_round_20260925_global/sar_rd_goal_20261201/ls_ssdd_gibraltar_registration/RESULT_ZH.md) · [公开入口复查](research_round_20260925_global/sar_rd_goal_20261201/ls_ssdd_8d3a_and_kaohsiung_reference/RESULT_ZH.md) · [Umbra 高雄精确匹配](research_round_20260925_global/sar_rd_goal_20261201/umbra_thesis_taiwan_match/RESULT_ZH.md)

十月实测四窗同一批 56 个报警在 120 m 内关联 12／14 艘表观位置，固定报警和船后只保留 1 条地面关联。LS‑SSDD 手册 15 个产品都有同次 Level‑0 目录对应，五幅测试图已有 2,378 个船框。第 14 景的手册编号和论文地域冲突，第 15 景直布罗陀地理注释可实读，作者图框的地理映射仍待核。 [定位复核](research_round_20260925_global/sar_rd_goal_20261201/october_fixed_alarm_motion/RESULT_ZH.md) · [整景入场](research_round_20260925_global/sar_rd_goal_20261201/ls_ssdd_whole_scene_l0_admission/RESULT_ZH.md) · [源图几何](research_round_20260925_global/sar_rd_goal_20261201/ls_ssdd_test_grd_source_geometry/RESULT_ZH.md) · [其他公开参照](research_round_20260925_global/sar_rd_goal_20261201/non_sar_catalogue_coastal_screen/RESULT_ZH.md)

SAR→RD 正式比较以 300 等效轮为主、500 等效轮核验训练长度敏感性，复现外部基线沿用其公开配方。Sentinel‑1 十月七段的校正复跑在同一 56／280 报警和 200 m 地面匹配下，两半取较低分检出 2／2 艘，四窗均值与两半均分均为 2／3 艘。 [训练预算](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md) · [实测与复核](research_round_20260925_global/sar_rd_goal_20261201/october_corrected_split_ranking/RESULT_ZH.md)

三套独立标定坐标目录与 RFInject 的 145 个公开母景均未相交。Wettzell 的独立光学与测量文献仍未定位降轨反射器相心，保留为待标定采集。 [独立坐标核验](research_round_20260925_global/sar_rd_goal_20261201/independent_reflector_crosscheck/RESULT_ZH.md)

旧金山同一频带把真实孔径延至 256 脉冲。两半窗重复排序找回四艘由 30 个报警降至 12 个，但预锁门槛仍无报警。静态 256 脉冲按预锁门槛报 3 次、匹配 1 艘，所属 Umbra 单景历史诊断。 [64／256 脉冲复算](research_round_20260925_global/sar_rd_goal_20261201/sf_dec05_aperture_length/RESULT_ZH.md)

Wettzell 已取得同次 Sentinel-1A IW2 独立标定候选的生产时标和两个小窗目录，固定公式给出 94.77 m 距离零点修正。公开站点级坐标已确认，具体反射器相心仍待验证。 [Wettzell 标定入场](research_round_20260925_global/sar_rd_goal_20261201/wettzell_calibration_admission/RESULT_ZH.md)

旧金山公开 Umbra 64 脉冲窗口完成冻结回放，几何支持域 5 个独立参照，静态 RD 的 z≥4 为 0 报警、0 匹配，前 20 匹配 2 艘。爱尔兰西岸 IW 实读 60,190 个复数样点，公开独立船位仍缺。Sentinel-1 IW 正式独立评分未完成。 [旧金山检测实测](research_round_20260925_global/sar_rd_goal_20261201/sf_dec05_rd_detection/RESULT_ZH.md) · [旧金山天线模型](research_round_20260925_global/sar_rd_goal_20261201/sf_dec05_beam_mask/RESULT_ZH.md) · [爱尔兰实读](research_round_20260925_global/sar_rd_goal_20261201/ireland_d3c7_reference/RESULT_ZH.md)

挪威 D14F 的 37 个原生分组有同次 SLC 时段对应，首组复回波实读通过。未取得同刻独立船位，保留为新过境的数据准备证据。 [挪威实读与参照](research_round_20260925_global/sar_rd_goal_20261201/west_norway_d14f_reference/RESULT_ZH.md)

瓦伦西亚同次生产斜距零点统一修正 97.405 m，两处旧窗口逐地物相干改善中位分别 +5.82 和 +4.24 dB。九个同次突发段的原生首包与公开目录最大差 11 μs。旧金山独立船位与已读 Umbra FX 窗有名义几何支持，正式独立过境仍未评分。 [瓦伦西亚实测](research_round_20260925_global/sar_rd_goal_20261201/valencia_physical_timing/RESULT_ZH.md) · [生产时标](research_round_20260925_global/sar_rd_goal_20261201/valencia_slc_burst_time_reference/RESULT_ZH.md) · [旧金山海面参照](research_round_20260925_global/sar_rd_goal_20261201/sf_authoritative_water_pair/RESULT_ZH.md) · [旧金山短窗支持](research_round_20260925_global/sar_rd_goal_20261201/sf_dec05_supported_refs/RESULT_ZH.md)

实测短脉冲 Mamba 完成 100、160、300 轮对照。同检 132 艘时，原序 300 轮额外 651 次，160 轮 728 次，原检测 370 次。七月锁定的高召点未改善。正式独立过境仍未评分。 [训练长度实测](research_round_20260925_global/sar_rd_goal_20261201/west_mamba_length_profile/RESULT_ZH.md)

训练预算按 ESA 距压蒸馏的 300 轮为主、聚焦 SAR 的 500 轮为延长档。另核验瓦伦西亚同次生产用仪器辅助数据，两个历史定位窗的查表俯仰增益差约 0.006 dB，绝对方位指向仍无激励系数表可验证。 [训练预算依据](research_round_20260925_global/sar_rd_goal_20261201/PEER_TRAINING_BUDGET_ZH.md) · [瓦伦西亚同次波束核验](research_round_20260925_global/sar_rd_goal_20261201/valencia_electronic_beam/RESULT_ZH.md)

十月 75 个原生 RD 报警都有完整实测包络，按同次官方两程天线图直接移动后历史地面匹配从 4／14 降到 0；一致性门槛未放行任何移动。给定历史所需方向时，12 个表观匹配中只有 4 个的相关高于零位移。正式独立过境仍未评分。 [沿轨包络校正核验](research_round_20260925_global/sar_rd_goal_20261201/october_envelope_position/RESULT_ZH.md)

瓦伦西亚用实测地球定向和同次精轨核验 25 条下传姿态，候选机械轴均符合右视，投影回两处原生窗的方位角改变量均约 +0.00035°。南冰岛原生双极化共同支持 81 个海格，留出峰位间距约 190–240 m，均未达 120 m。 [瓦伦西亚机械轴](research_round_20260925_global/sar_rd_goal_20261201/valencia_attitude_frames/RESULT_ZH.md) · [冰岛双极化留出](research_round_20260925_global/sar_rd_goal_20261201/iceland_polar_holdout/RESULT_ZH.md)

智利同次公开 VH 回波已实际读出，四份官方 VMS 当日资料未提供合格近时船位。 [智利实际核验](research_round_20260925_global/sar_rd_goal_20261201/patagonia_iw_vms_admission/RESULT_ZH.md)

瓦伦西亚同次 GRD 官方标注实读 25 条下传来源姿态四元数，两处 RD 窗的真实时间均被记录夹住。坐标轴和绝对波束方向待核定。佛罗里达 RFI 公开候选已完成目标目录、同日船位和有限回波输运筛查，目标回波和合格同期船位均未入场。 [瓦伦西亚姿态与时标](research_round_20260925_global/sar_rd_goal_20261201/valencia_downlink_attitude/RESULT_ZH.md) · [佛罗里达准入](research_round_20260925_global/sar_rd_goal_20261201/opensar_rfi_florida_reference/RESULT_ZH.md)

十月 5,615.08 km² 实测 VV 海面，在相同 56 个报警和 240 m 关联下，官方扫频速率约束的 16 窗选择把冻结 CNN 的历史匹配由 1／14 提至 4／14；表观与地面定位仍有差距。瓦伦西亚第二处原样迁移偏移未复现增益。西非 32 脉冲覆盖恢复搜索圆，固定对照仍少于原门槛。正式独立评分仍待完成。 [十月跨景选窗](research_round_20260925_global/sar_rd_goal_20261201/october_tops_window_transfer/RESULT_ZH.md) · [瓦伦西亚第二处](research_round_20260925_global/sar_rd_goal_20261201/valencia_grd_second_locality/RESULT_ZH.md) · [西非短窗核验](research_round_20260925_global/sar_rd_goal_20261201/west_chart_native_rd_short/RESULT_ZH.md)

波罗的海用 12.01 MB 投影实读取到第二套 AIS，实搜区唯一可用的船位与原 14 艘中一艘同键同段，分段中点相差 105.43 m。西非固定海图点原生窗口覆盖分别最多 60 和 10 脉冲，原预设 64 脉冲对照仍缺测。 [波罗的海双源](research_round_20260925_global/sar_rd_goal_20261201/baltic_2024_aisstream_points/RESULT_ZH.md) · [西非原生覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_chart_native_rd_tiepoint/RESULT_ZH.md)

挪威两段实测 641.60 km² 上，TOPS 选窗在固定 240 m 历史匹配下从 0／4 到 2／4，原局部阈值报警从 75 到 12；120 m 仍为零。瓦伦西亚同次建筑空间留出 6／8 点超过预定邻窗。西非固定海图点出现五期 GRD 与独立 Landsat 实测复现。萨凡纳新增同期 NOAA 实点，独立 Sentinel-1 原始测量仍需登录，主验收未评分。 [挪威选窗](research_round_20260925_global/sar_rd_goal_20261201/norway_beam_window_gate/RESULT_ZH.md) · [瓦伦西亚定位留出](research_round_20260925_global/sar_rd_goal_20261201/valencia_grd_static_alignment/RESULT_ZH.md) · [西非固定点](research_round_20260925_global/sar_rd_goal_20261201/west_chart_grd_tiepoint/RESULT_ZH.md) · [美国逐点准入](research_round_20260925_global/sar_rd_goal_20261201/us_2024_iw_point_admission/RESULT_ZH.md)

密苏里河另核实一景公开 IW 回波元数据及 13.87 km² 的局部地图水面。NOAA 公开日档的 4 MiB 实读前缀时间不单调，未形成同期逐船参照。 [内河资料准入](research_round_20260925_global/sar_rd_goal_20261201/inland_missouri_july08_iw/RESULT_ZH.md)

原生 RD 主训练对照采用 300 等效轮。额外跑到近期公开配方推算的 7,800 与 42,800 次更新，仅最长档的固定阈值损失把历史冻结点从 136 艘／538 次额外改为 136／534；减少均为未关联候选。 [训练轮数及实际更新对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_update_count_anchor/RESULT_ZH.md)

瓦伦西亚核对同次公开 VH GRD 定位标注与公开精轨，港区附近的三个格点几何一致。实测 RD 码头邻窗对照仍未给出绝对配准。西非另核实一处有跨年航海资料支持的固定结构，未关联至现有报警。 [瓦伦西亚地理读数](research_round_20260925_global/sar_rd_goal_20261201/valencia_port_ground_readout/RESULT_ZH.md) · [西非独立设施资料](research_round_20260925_global/sar_rd_goal_20261201/west_2020_chart_independent_reference/RESULT_ZH.md) [另三景同期公开参照](research_round_20260925_global/sar_rd_goal_20261201/alternative_civilian_iw_archives/RESULT_ZH.md)

瓦伦西亚按港区斜距重新实读第 8 组晚段，取得 32×4,921 原生 RD 和 1.04 MB 实际复数回波传输。名义地面海格已核对，实际照射、可搜索面积和逐船参照尚待核定。 [港区目标斜距实际回波](research_round_20260925_global/sar_rd_goal_20261201/valencia_port_target_window/RESULT_ZH.md)

拉布拉多 2025 年 3 月 15 日原始产品的约 54,202 km² 名义多边形仅与地图海面相交约 56.63 km²。已核验匿名 VH 元数据，尚无同期独立船位或实测可搜水面。 [拉布拉多原始资料预筛](research_round_20260925_global/sar_rd_goal_20261201/labrador_iw_march15_admission/RESULT_ZH.md)

拒绝未复核或缺测报警后，695 次复核的七月冻结高召点历史回放为 133 艘和 481 次额外。减半时理想匹配上界仅 108 艘。瓦伦西亚先前短窗离港区斜距超过 11 km。 [复核预算和实测工作点](research_round_20260925_global/sar_rd_goal_20261201/west_review_budget/RESULT_ZH.md) · [瓦伦西亚短窗距离](research_round_20260925_global/sar_rd_goal_20261201/valencia_rd_footprint/RESULT_ZH.md)

新核验瓦伦西亚 Sentinel‑1C IW3 的两组公开 VH 原始回波及同期 26 艘港务实报。两组已生成 32×512 原生 RD，实际搜索面及可定位的独立船舶参考尚待核验。 [新 Sentinel‑1 IW 采集](research_round_20260925_global/sar_rd_goal_20261201/s1_iw_valencia_may2025/RESULT_ZH.md)

父级 SAFE 逐格核验补回 23 个明确非船位置，七月高召冻结点仍为 136 艘和 538 次额外。波罗的海 52 格位置相关的公开回波盲算及官方 IW3 仪器参数已核验。 [SAFE 复核](research_round_20260925_global/sar_rd_goal_20261201/west_vh_parent_mask/RESULT_ZH.md) · [位置相关盲算](research_round_20260925_global/sar_rd_goal_20261201/baltic_ground_search/RESULT_ZH.md)

旧金山湾 12 月 5 日和 6 日两景已实测原生窄带 RD，USGS 海面交集为 3.7015 和 4.3861 km²。水域向内缩 20 m 后，同期民船参照为 5 和 1。可优先验证 12 月 5 日的港区算法；适用于独立 Umbra 数据诊断，Sentinel‑1 IW 工程评分仍未执行。 [独立原生 RD 及水面](research_round_20260925_global/sar_rd_goal_20261201/sf_federal_water_mask/RESULT_ZH.md)

新核验的旧金山湾两景在三方共同足迹内分别有 8 艘、5 艘同期民船，均实读同产品原始相位历史样本。各景约 24–25 km²，共同可搜水域和正式评分尚待验证。 [独立港区参照](research_round_20260925_global/sar_rd_goal_20261201/independent_open_pair_novel/RESULT_ZH.md)

扩充早期 VH 监督新增 50 个明确非船，等步数对照仍为 136 艘和 538 次额外。波罗的海两组完整 VV 回波和 64 脉冲窗口已实测，有效搜索面积待核验。 [新增样本对照](research_round_20260925_global/sar_rd_goal_20261201/west_early_guard_expansion/RESULT_ZH.md) · [完整回波](research_round_20260925_global/sar_rd_goal_20261201/baltic_full64_signal_validation/RESULT_ZH.md)

同一 RD 第二级模型已跑完 100、200、300、500 等效轮。四档的七月高召校准均保留原工作点，历史回放为 136 艘及 538 次额外报警。300 等效轮保留为主对照预算。 [训练预算和实测结果](research_round_20260925_global/sar_rd_goal_20261201/west_rd_training_length_profile/RESULT_ZH.md)

三个等容量小学生完成 300 等效轮训练。固定 0.5 幅度下，二分类臂保住 136 艘并把历史多报由 538 降至 467，明确非船由 207 降至 201。七月固定阈校准和重新选统一阈的高召回均仍选零幅度，工程验收不变。

查尔斯顿 8 月 26 日 16:41 的全船型官方点档已核验。共同足迹严格参照为 3 个，仍低于 4 个入场线；四景只有这一景严格参照非零。波罗的海名义波束下 64 脉冲保留两种读取方案的几何面积，96 和 128 的完整邻域共同受照为零。两个局部 128 脉冲原生 RD 已实测。

查尔斯顿 8 月 11 日 04:08 景的全船型入场核验完成。十个行组的完整时间筛选后，分阶段实读 62,796,493 B；共同足迹内的直接、近时和插值参照均为零。

确认非船的邻域复核完成。在固定试验幅度下少报 10 个明确非船并少检 1 艘；按七月逐日保船或两日合计 80% 重新校准后，直接邻近非船的分支均选择零幅度，冻结点明确非船仍为 207 次。

波罗的海的两组低传输方案经公开对象目录和精轨核验，约 81.56 MB 对应 3,100.75 km² 名义几何海面，两组均实读局部 VV 窗。丹麦 AIS 前缀完整解压至 05:09:03 UTC，已读过境时窗内没有进入母产品名义足迹的报位。实际搜索面积和正式独立评分仍待完成。

查尔斯顿 8 月 26 日 18:20 景完成全部官方跨行组核验。两侧 60 秒与 120 秒均有真实跨组配对，但插值、直接及最近报位在共同足迹内均为零，严格公共水域参照上限为零。

波罗的海新过境的 36 个 VV 回波组均已用实测首包与同次聚焦突发逐组配对。34 组名义覆盖内的波兰海面为 13,993.38 km²；精轨斜距模型内缩后约 13,298.48 km²。IW3 和 IW2 均新增原生 RD 实读短窗，实际搜索面积、同期 AIS 和正式评分仍待完成。

在原有局部 RD 七月锁点追加只降分复核，两个晚日保持 136/165 艘，额外报警由 559 降至 538。21 次减量均为未关联，207 次明确非船不变。冻结工作点未达到联合工程验收。

查尔斯顿 8 月 26 日 18:20 的四个全船型行组已复核直接和近时报位，共同足迹内为零，跨组插值仍未确认。波罗的海同日丹麦官方 AIS 连续解压至 00:53:21 UTC，未达到 05:00 过境窗口。

波罗的海 2025 年 7 月 24 日已匿名实读 32 个连续 Sentinel‑1A VV 脉冲，生成 32×512 原生 RD，并独立复读一致。同轨聚焦突发时钟已经核对。实际搜索面积和 05:00 UTC 同期船位尚未验得；丹麦日档实读起始前缀只到 00:01:07。

同一七月学习与晚日回放中，固定同检 132 艘时三轴真实对应为 340 次额外，三基础轴为 349，错位重训为 352、357、390。相对基础轴的 9 次减量均为未关联；冻结高召回点各臂都保留原分。

查尔斯顿 8 月 11 日 23:19 的官方全船型点档已完整读取两个相关行组和五列，共 35,601,526 B。全国 ±180 秒窗内有 40,242 条报位，该景扩展足迹内为零。按同一报位档和固定规则，严格公共水域参照上限为零，未进入独立评分。

300 轮蒸馏锁和匿名结果已独立逐字节复现。查尔斯顿全船型 ZIP 本轮传输未完成，另已核实官方逐点 GeoParquet 与时间裁剪读取成本。休斯敦和普吉特湾的独立大面积候选来源已核查，实际搜索面积和正式评分仍待获得。

300 等效轮蒸馏完成匹配学习率对照。同检 96 艘时，固定率同址教师误判 26 个明确非船，余弦同址 27 个，固定功率护带 12 个。查尔斯顿 8 月 26 日两景的货船与油轮严格参照上限为 1 和 0，低于每景 4 个的既定入场值。

联合三轴事后排序的容量对照完成。保留候选位置、日期、原分分档和读数可用性，三个随机三轴置换中两组优于真配对上界。一组事后在零额外报警内匹配 133 艘。已有整数界不能用于估计部署差距。

训练主预算按直接原生 RD 检测 60 轮和 ESA 距压蒸馏 300 轮分别登记。补充的 300 等效轮调度对照匹配 1,413 次更新。固定与余弦严格回放为 55 艘／40 次和 57 艘／42 次额外报警，高召回共同为 136 艘／631 次；正式独立确认仍未评分。

七月训练的六轴模型在事后同检 132 艘时将额外报警由 370 降至 340，七月冻结的高召回规则仍选用原分。另一个原生候选多样性对照未提高历史漏检发现率。查尔斯顿两个八月裁片在货船和油轮档案的时空窗口内无保留报位，全国全船型档案已核实入口，独立评估仍待完成。

联合事后排序在 3 次共享计费下最多匹配 131 艘，132 艘需至少 4 次。同处真实减扰相的等量排序仍为 2 船／22 次额外，与真实谱和错位差分相同。

萨凡纳 2024-08-11 独立实测 1 MiB。均值／标准差和中位数／MAD 在 120 m 前 20 对 3 艘均无命中；后者多出 9 个 Z≥4 未关联候选。查尔斯顿两条水域数据入口已核验。

二级短窗身份、相干与跨半窗守卫复验已完成，外侧同 24 次查询均未超过谱原分的 2 艘／22 次额外。同步守卫的三报警回看上界 133／110，错位控制 138／116。

同量重排的共同严格阈为 6 船／3 次额外，查准 66.7%。原生谱峰补回 2 艘并新增 41 次额外，其中 1 艘旧池不可达。萨凡纳 3 艘参照都有搜索格，邻域最高 Z 低于原前 20 门槛。

Savannah 2024-10-08 独立 Capella 盲测已评分。3 艘同期近邻参照在 120 m、前 20 候选的三个静态对照均未命中；全部候选匹配 1／3／2，运动方向未评分。

另有四景 Capella 完成时钟、水域和同期 AIS 核验，Savannah Oct08 的 3 个同期近邻参照居首。长滩两景已历史评分，本次仅重筛。

已核验历史 ESA ASAR／ERS 三个港区原始目录。Newark 两景 2010 年 ASAR 交付要求官方登录；同期 NOAA 月档目录可读，当前未获得波形或同期船位。

共 3 次额外报警的两级回看上界加入条件分数后为 129／105 艘，低于 132。拥挤次峰双半窗准入在七月无合格项；定向原次峰仅增 1 艘和 7 次额外。沿轨条带共同支撑不足。

同日同原分档实测 RD 校正已独立复算。事后同找 132 艘额外 370→353，七月高召锁仍为 136／631，严格锁 24／45 超出整域预算。

Newark Feb15 独立公开盲搜已评分。3 艘较紧参照中，120 m Top-20 的物理静态符号／反号／移频匹配 0／1／0，局部 Z≥4 均未命中。实际运动方向未评分。

另筛 12 景公开港口相位历史，5 景完成时钟、水域和 AIS 核验，最多 3 艘较紧参照。Newark Feb15 的独立报告另行补充。

已完成并独立重训原生 RD 同预算蒸馏。300 等效轮时真实配对／错配／纯 RD 事后同检 96 艘的明确误判为 26／29／30，500 轮时为 27／27／29。全部学习分支的预锁定点仍为 119／36。

原生 RD 短窗 CNN 的 500 轮等效曝光已完成并独立复跑。300→500 轮拟合损失继续下降，晚日七月严格点从 55 艘／40 次额外变为 54／41，冻结高召点保持 136／631。

近期 FIHL-Net 的 SSDD／HRSID 训练长度已从全文核对为 300／500 轮。现有原生 RD 学生按同样的等效样本曝光安排纯 RD、正确教师与错配教师对照，训练结果待核验。矩形窗和 Hann 差谱在两后期日期的方向不一致，冻结高召点保持 136 艘／631 次额外。

ESA 公开样例的原生 VV 注记和索引已验证 53 个实际锚点。0.1 秒窗口位置为 168 包、2.673 MB；Barcelona 仍需同景配套文件。 [真实配套文件复算](research_round_20260925_global/sar_rd_goal_20261201/s1_l0_packet_span/RESULT_ZH.md)

弱风险的 10% 污染假设在七月锁点保留 136 艘，额外从 631→598，明确非船仍是 210；其他两项物理读数未改善全域同召排序。 [弱风险对照](research_round_20260925_global/sar_rd_goal_20261201/west_weak_mixture_risk/RESULT_ZH.md) · [匿名交付审计](research_round_20260925_global/sar_rd_goal_20261201/barcelona_raw_access_audit/RESULT_ZH.md)

Barcelona 同次 Sentinel‑1A RAW 和 IW1 VV 港区目录已核验。公开 AIS 归并得到 41 艘较紧参照，7 艘直接报位，3 艘有运动证据。匿名原始包交付为 HTTP 401，仍待实际观测。 [独立配对和官方节点](research_round_20260925_global/sar_rd_goal_20261201/expanded_independent_barcelona/RESULT_ZH.md)

完美移除 27 对有明确参考的复现非船后，三次共同预算的两级上界只由 115／94 提高至 118／97，仍低于 132。 [两级预算复算](research_round_20260925_global/sar_rd_goal_20261201/west_recurrent_budget_closure/RESULT_ZH.md)

只靠早一期 RD 候选，双向唯一规则在七月固定点将 631 次额外降至 624 次。用两期已知身份理想去除 27 对非船，同检 132 个船观测仍有 317 次额外。 [时间复算](research_round_20260925_global/sar_rd_goal_20261201/west_causal_unique_revisit/RESULT_ZH.md) · [理想删除](research_round_20260925_global/sar_rd_goal_20261201/west_recurring_nonship_removal/RESULT_ZH.md) · [跨极化位置检验](research_round_20260925_global/sar_rd_goal_20261201/west_crosspol_static_coordinate/RESULT_ZH.md)

整域共同三次预算只计明确非船最多 115/165，同时计未关联至多 94/165。共有海面实测发现 27 对有对应参照的重复非船报警。Long Beach 同日 AIS 已取回验证，仅 1 艘较紧同期参照，仍未入场。 [预算上界](research_round_20260925_global/sar_rd_goal_20261201/west_budget_score_closure/RESULT_ZH.md) · [地点复现](research_round_20260925_global/sar_rd_goal_20261201/west_common_water_nonship_recurrence/RESULT_ZH.md) · [独立资料](research_round_20260925_global/sar_rd_goal_20261201/independent_ais_day_recovery/RESULT_ZH.md)

100／300 轮对照中，斜距中心在仅短窗可测子组排名优于固定偏移，但七月高召回规则仍采用原分数。Long Beach 的公开 AIS 未完成读取，暂缺共同水域的同期参照。 [位置对照](research_round_20260925_global/sar_rd_goal_20261201/west_short_cnn_range_isolation/RESULT_ZH.md) · [独立资料准入](research_round_20260925_global/sar_rd_goal_20261201/unscored_short_cphd_reference/RESULT_ZH.md)

在所有旧候选的 220 m 邻域外搜索，等预算的局部背景对比补回 2 艘并增加 46 个报告。七月锁定门限在两次后续过境均未放行新候选。 [位置与误报诊断](research_round_20260925_global/sar_rd_goal_20261201/west_rd_outside_pool_proposals/RESULT_ZH.md)

近期公开研究的 100／300 轮长度已用于实际提案上的等效曝光。后期两景高召回工作点与原分数一致。低学习率延长训练降低拟合损失，短窗 AUROC 从 .738 变为 .730。 [实测整域对照](research_round_20260925_global/sar_rd_goal_20261201/west_short_cnn_scene/RESULT_ZH.md)

训练预算按近期公开研究报告的 100／300 轮等效样本曝光对照。纯 RD CNN 在 100 轮配较低学习率时留出 AUROC 0.661，固定保护带仍为 0.759。另核验短窗逐频与支撑分层，独立 Savannah 完成 1 MiB 真实波形和公开 AIS 复核。 [训练时长](research_round_20260925_global/sar_rd_goal_20261201/native_rd_cnn_training_budget/RESULT_ZH.md) · [非线性收敛](research_round_20260925_global/sar_rd_goal_20261201/west_cfar_tail_training_budget/RESULT_ZH.md) · [独立试验](research_round_20260925_global/sar_rd_goal_20261201/independent_cphd_band_preflight/RESULT_ZH.md)

春季相干教师在真实七月拟合候选上可区分已知身份，纯单次 RD 学生未在短窗独有层获得收益。回看同 132 艘时真实与错配教师均为 457 次额外，原分为 370。 [相干蒸馏](research_round_20260925_global/sar_rd_goal_20261201/west_coherence_teacher_rd/RESULT_ZH.md) · [英文稿](research_round_20260925_global/sar_rd_goal_20261201/paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md)

短窗独有支撑层的身份排序仍决定是否能达到覆盖。只完善其余两层，完整域与隔离域的最宽松上限分别为 130 与 25 艘。经典六分数的非线性尾部头在严格冻结点为 7 艘、3 次额外，仍未满足查准与召回。Newark 单次有界回波请求已结束，无评分。 [身份分层](research_round_20260925_global/sar_rd_goal_20261201/west_union_stratified_limits/RESULT_ZH.md) · [非线性对照](research_round_20260925_global/sar_rd_goal_20261201/west_cfar_nonlinear_confirmed_tail/RESULT_ZH.md) · [Newark](research_round_20260925_global/sar_rd_goal_20261201/newark_march19_bounded_rd/EXECUTION_ZH.md)

实际拒绝两种原生 RD 实测均缺失的原高分提案后，原队列的晚日匹配 136→132、额外报警 631→567、明确非船 210→189。仅在共同测量并集重校仍无低误报工作点。另新增 Newark 独立港区公开相位历史和水面入场，回波评分尚待完成。 [并集工作点](research_round_20260925_global/sar_rd_goal_20261201/west_joint_measured_rd_rerank/RESULT_ZH.md) · [回退审核](research_round_20260925_global/sar_rd_goal_20261201/west_short_vh_support/FALLBACK_ROLES_ZH.md) · [Newark](research_round_20260925_global/sar_rd_goal_20261201/newark_march19_bounded_rd/EXECUTION_ZH.md)

真实 64 脉冲窗把西非可匹配上限从 116 提到 140。短窗回退在冻结高召点保留 136 艘、额外 631→597，明确非船仅减 2。在三次额外预算下已测工作点远低于 132 艘，另有现有六分数的确定非船支配上界。 [覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_short_vh_support/RESULT_ZH.md) · [锁阈排序](research_round_20260925_global/sar_rd_goal_20261201/west_guard_aperture_adaptation/RESULT_ZH.md) · [明确非船上界](research_round_20260925_global/sar_rd_goal_20261201/west_confirmed_nonship_score_dominance/RESULT_ZH.md)

斜距剖面蒸馏已测四母采集 119 艘船。真实教师两列内 38.0%，纯 RD 35.8%，同母采集错配 39.3%。真实提案斜距子集窄容差有局部改善，沿用中心的平均误差更低。 [空间蒸馏](research_round_20260925_global/sar_rd_goal_20261201/rd_range_profile_distillation/RESULT_ZH.md) · [论文工作稿](research_round_20260925_global/sar_rd_goal_20261201/paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md)

实际提案移植揭示已知位置下优胜的 3×3 能量分数在场景候选上失去优势。相同 68 艘时 3×3 与 Joshi K 为 203／82 次额外。单 VH 完整窗口扩大了可实读提案，最大匹配仍为 116/165 艘。另核验同对象斜距中心误差和两独立港区高分名单上界。 [候选对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_guard_transfer/RESULT_ZH.md) · [宽松 VH 覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_vh_guard_coverage/RESULT_ZH.md) · [中心诊断](research_round_20260925_global/sar_rd_goal_20261201/native_rd_guard_center_sensitivity/RESULT_ZH.md) · [独立复核](research_round_20260925_global/sar_rd_goal_20261201/capella_shortlist_transfer_bound/RESULT_ZH.md)

实测焦后 SAR 教师在四留出母采集的固定窗口试验已完成。同 96 艘时纯 RD、真实配对教师、固定局部 3×3 能量比分别误判 31、27、12 个明确非船。西非相位复核的低误报审计显示整景门控仍留下每千平方公里 65.46 个已知非船报警。两种证据均已纳入作者工作稿。 [配对结果](research_round_20260925_global/sar_rd_goal_20261201/native_rd_parent_teacher/RESULT_ZH.md) · [工程边界](research_round_20260925_global/sar_rd_goal_20261201/west_cfar_engineering_bound/RESULT_ZH.md) · [英文稿](research_round_20260925_global/sar_rd_goal_20261201/paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md)

英文论文初稿及西非强基线直接实测已补入。615 个共同可测候选的七月锁点，相位加 K 与经典融合均匹配 98 艘，额外报警 153 对 202。低段经典融合和整体 AP 的 OS-CFAR 各有优势，直接为经典融合增加相位时校准选择零权重。新增 Savannah 独立混合域盲评负结果和四母采集的公开配对裁片准入。 [英文初稿](research_round_20260925_global/sar_rd_goal_20261201/paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md) · [高召回段及反例](research_round_20260925_global/sar_rd_goal_20261201/west_cfar_phase_confirmation/RESULT_ZH.md) · [独立复验](research_round_20260925_global/sar_rd_goal_20261201/savannah_native_rd_trial/RESULT_ZH.md) · [准入](research_round_20260925_global/sar_rd_goal_20261201/native_rd_parent_split_admission/RESULT_ZH.md)

论文采用同数据、同候选及同评分的相对比较。西非 517 个共同候选上新跑的 OS 与 Joshi 式 K 基线优于现有局部学习排序或同召回额外计数。独立 Charleston 原生短窗证据也已锁定评分。 [论文规则](research_round_20260925_global/sar_rd_goal_20261201/paper_native_rd_comparison_20261203/BENCHMARK_PROTOCOL_ZH.md) · [同支持实测](research_round_20260925_global/sar_rd_goal_20261201/west_joshi_rd_cfar_baseline/MATCHED_LOCAL_ZH.md) · [独立港区](research_round_20260925_global/sar_rd_goal_20261201/charleston_native_rd_trial/RESULT_ZH.md)

独立 Charleston 拿到 4 艘不同低速民船和 6 个跨年度位置一致的固定民用助航物。西非实际扫描同期降水在晚日高分报警只覆盖 2 条，名录后仅 1 条未关联，不能解释此批剩余额外报警。 [船位参照](research_round_20260925_global/sar_rd_goal_20261201/charleston_civil_ais_reference/RESULT_ZH.md) · [助航物参照](research_round_20260925_global/sar_rd_goal_20261201/charleston_civil_fixed_aids/RESULT_ZH.md) · [同期降水](research_round_20260925_global/sar_rd_goal_20261201/west_cmorph_rain_gate/RESULT_ZH.md)

Charleston 下午优先景通过实际发射时钟和 CPHD/GEC 共同覆盖的独立 AIS 复核，仍有 1 艘 ±30 秒内直接报位、3 艘两侧各 ±120 秒可插值。 [实测计数、限制与代码](research_round_20260925_global/sar_rd_goal_20261201/capella_civil_ais_intake/RESULT_ZH.md)

新增可实读的 Charleston／Savannah 民用 CPHD 和轨道时钟核对。Charleston 下午名义 CPHD 足迹的公开 AIS 有 1 艘近时直接报位和 3 艘宽时双侧插值候选，待按实际搜索域复验。 [公开参照入口与源码](research_round_20260925_global/sar_rd_goal_20261201/capella_civil_ais_intake/RESULT_ZH.md)

苏伊士从公开脉冲参数复核，256 脉冲真与反号的共同第 1 名在同一个网格，仅相差 0.196 原生频格。此处反号不是独立的检出反证。 [几何诊断与源码](research_round_20260925_global/sar_rd_goal_20261201/suez_directional_alias/RESULT_ZH.md)

苏伊士长孔径使真和反号在 200 m 内同到第 1 且过固定分数，窄口径仍无有效近邻。西非双极化空间相位与支撑边界的小训练在七月保护召回时均选零扣分。 [苏伊士孔径](research_round_20260925_global/sar_rd_goal_20261201/suez_nested_civil_rd/RESULT_ZH.md) · [空间相位](research_round_20260925_global/sar_rd_goal_20261201/west_rd_crosspol_spatial_phase/RESULT_ZH.md) · [支撑掩膜](research_round_20260925_global/sar_rd_goal_20261201/west_support_boundary_topology/RESULT_ZH.md)

北海同次采集嵌套 64、128、256 脉冲测试，船位 120 m 内正确多普勒最佳排名 2166、1754、288。方向对照保留，各路仍无预设报警。 [实测、预算和代码](research_round_20260925_global/sar_rd_goal_20261201/north_sea_nested_rd/RESULT_ZH.md)

独立苏伊士 Capella 真短窗新增有地理参照的检验。大船报告位置 120 m 内未进入前 20，宽 250 m 内真实与反号均排第 7，未显出真方向特异性。 [实测、对照和代码](research_round_20260925_global/sar_rd_goal_20261201/suez_grounded_civil_phase/RESULT_ZH.md)

联合检验两期历史 VH 亮峰和早期原位相干。七月固定扣分选择零，晚日仍 23 艘／11 次额外。统一扣分诊断去掉 6 次明确非船，单用相干去掉同一批，仍有 5 次额外。 [实测、源码和独立复算](research_round_20260925_global/sar_rd_goal_20261201/west_repeat_coherence_joint/RESULT_ZH.md)

50 篇滤波研究逐条区分全文与源码，新增 CPHD 相位补偿和固定散射展宽实测。北海真实连续与相干读出均未恢复已知船报警，西非展宽物理形态未跨日复现。 [代码与证据](research_round_20260925_global/sar_rd_goal_20261201/rd_filter_literature_50/CODE_AUDIT_ZH.md) · [北海盲评](research_round_20260925_global/sar_rd_goal_20261201/north_sea_fractional_rd/RESULT_ZH.md) · [西非配对](research_round_20260925_global/sar_rd_goal_20261201/west_focused_response_prediction/RESULT_ZH.md)

七月两期历史 VH 实读补齐严格原候选 11/12，旧名录后 10/11。五个固定回放均为 9/88 艘、1 次额外，七月未获得减报。42.65 MB 公开读取均在内存，不改验收点。 [七月实测](research_round_20260925_global/sar_rd_goal_20261201/west_july_strict_repeat/RESULT_ZH.md)

同一北海锚泊参照用三个固定原生窗复核，实际共同海面 67.2549 km²，120 m 内真实 RD 最优排名 1293/2276，错向 1112/2269，错频 1131/2270，前 20 均未命中。两个独立盲筛重算一致，临时坐标文件已删。 [三窗复测](research_round_20260925_global/sar_rd_goal_20261201/north_sea_anchored_multiwindow/RESULT_ZH.md)

北海独立锚泊参考实际落在 89.43 km² 共测海面内，真实 RD 最近峰 38.7 m、120 m 内最佳为 2166/2485，前 20 无命中。西非早期名录严格点的 8 次明确非船均有两次近位历史峰，6 次邻近已登记设施，事后合取筛查仍为 23 艘/5 次额外。 [北海盲筛](research_round_20260925_global/sar_rd_goal_20261201/north_sea_anchored_case/RESULT_ZH.md) · [设施核验](research_round_20260925_global/sar_rd_goal_20261201/west_strict_facility_attribution/RESULT_ZH.md)

四个原生脉冲窗经过边际抵消后，真实扫描校正与错距的后日同检 132 艘均为 373 次额外，原分 370。另一个逐频经验尾秩在七月锁定严格点为 10 艘及 5 次额外，4 次明确非船超出预算。两个试验逐字节复算一致。 [四窗结构](research_round_20260925_global/sar_rd_goal_20261201/rd_native_joint_recurrence/RESULT_ZH.md) · [逐频尾秩](research_round_20260925_global/sar_rd_goal_20261201/rd_native_empirical_doppler_cfar/RESULT_ZH.md)

官方扫描校正已接入真实船检。同支持双极化分支的七月原切点保留 136 艘、578 次额外，原几何相位 574 次；事后同找 132 艘，校正为 373 次、原 RD 分 370 次，VV 单路为 374 次。两次实际重放一致，独立确认留出。 [检测回放](research_round_20260925_global/sar_rd_goal_20261201/rd_native_steering_filter/RESULT_ZH.md)

官方 TOPS 天线扫描率补偿把三日同位置 256 脉冲的两半背景频差中位数从 681→58、625→56、581→164 Hz，反号未复现。亮轨剔除原切点保留 136 艘、额外 631→582，严格尾部和可辨非船未得到相应改善。逐候选 OCN 和密集独立船位暂无新增有效评分。 [原生相位](research_round_20260925_global/sar_rd_goal_20261201/west_ocn_native_compare/RESULT_ZH.md) · [背景筛查](research_round_20260925_global/sar_rd_goal_20261201/rd_native_reference_censoring/RESULT_ZH.md) · [独立船位](research_round_20260925_global/sar_rd_goal_20261201/dense_port_phase_overlap/RESULT_ZH.md)

50 篇原始研究核读及作者代码状态已登记。原生跨半窗频谱滤波在西非开发日保留 136/165 艘，额外 631→596，宽带及错频均为 594，错距为 593；在事后同检 132 艘时，频谱滤波为 375 次，原分为 370 次。独立确认仍留出。 [全文与代码索引](research_round_20260925_global/sar_rd_goal_20261201/rd_filter_literature_50/README_ZH.md) · [实测回放](research_round_20260925_global/sar_rd_goal_20261201/rd_native_spectral_filter/RESULT_ZH.md)

稀疏非船筛查在七月逐区锁定后，晚日保持 135/165 艘、额外 349→346，减掉的均为未关联，68 次明确非船不变。原生条带读取完整实测 21.9 MB。8 月 24 日同次海面多普勒资料支持 175/207 个候选中心，98 个有四个共同对照，尚无检测打分。 [阈值回放](research_round_20260925_global/sar_rd_goal_20261201/west_sparse_clutter_gate/RESULT_ZH.md) · [海面多普勒](research_round_20260925_global/sar_rd_goal_20261201/west_ocn_radial_background/RESULT_ZH.md)

七月锁定的入射角调整保留两个校准区各自的命中，晚日 135 艘及 479 次额外变为 134 艘及 456 次，减量来自九月；3 次预算下事后最多 11 艘。东京湾同次 RAW／SLC／GRD 与 AIS 接收期目录已核对，加拿大十次 CPHD 时钟已实读，两处仍无新增可评分的同期船位。 [入射角](research_round_20260925_global/sar_rd_goal_20261201/west_incidence_strata/RESULT_ZH.md) · [参考入口](research_round_20260925_global/sar_rd_goal_20261201/japan_canada_reference_intake/RESULT_ZH.md)

工程应用差距以同一开发域复核。纯 RD 为 136/165 艘、559 次额外，引入历史、风场与多间隔相干为 135 艘、349 次，验收要求至少 132 艘和最多 3 次。只抬高现有阈值，在明确非船可能进入预算时至多保留 88/165 艘，宽松补充参考时召回上界仍为 66.1%。当前是候选搜索原型，三个正式确认留出。 [工程差距](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_READINESS_20261203_ZH.md) · [阈值边界](research_round_20260925_global/sar_rd_goal_20261201/west_current_reference_gap/RESULT_ZH.md)

西非加入 24／36／48 天真实复访相干度。固定长间隔门保持七月 71/88 艘、额外 228→213，晚日保持 135/165 艘、额外 365→349，仍高于 3 次预算。同容量连续读出与对照均锁定零幅度。先前已知身份比较的 36 对均低于 0.60，低相干排名与高门机制分别复核。塞得港校正同次时钟约 6.752 秒，公开 64 脉冲静止 RD 共同水面 2.919 km²，同景聚焦的局部排序相关接近零。 [多间隔相干](research_round_20260925_global/sar_rd_goal_20261201/west_coherence_decay/RESULT_ZH.md) · [近邻核对](research_round_20260925_global/sar_rd_goal_20261201/west_coherence_local_shape/RESULT_ZH.md) · [塞得港独立采集](research_round_20260925_global/sar_rd_goal_20261201/port_said_static_phase_pilot/RESULT_ZH.md)

西非实际读出春季 12 日跨访相干度。0.60 的同址规则配旧名录，原 135 艘保持，额外 479→412；七月回算 71/88 艘、301→248。同址相干与七月锁定风场分的后续开发组合达到 135 艘／365 次额外，在 3 次预算外。按同岸带和历史亮度近似配对，12 对中 10 对的同址相干度正确将明确非船排前，另 2 对同值。塞得港取得新独立原始数据入口但同步船位置仍未核实。 [相干度](research_round_20260925_global/sar_rd_goal_20261201/west_repeat_pass_coherence/RESULT_ZH.md) · [组合](research_round_20260925_global/sar_rd_goal_20261201/west_repeat_pass_coherence/FUSION_ZH.md) · [独立资料](research_round_20260925_global/sar_rd_goal_20261201/dense_harbor_reference_audit/RESULT_ZH.md)

长滩 2025-08-16 补齐独立同链实测。实际共同水面 10.11845 km²，仅 3 艘进入较宽的双侧 120 秒参考组。前 20、120 米下，中央 RD／三窗静止／同速确认／旋转速度分别为 1／2／0／3 艘。真实同速相对对照暂无收益，主时钟区内无合格已知船，未估计整景误警。 [长滩盲测](research_round_20260925_global/sar_rd_goal_20261201/long_beach_aug16_blind_rd/RESULT_ZH.md)

西非首次按候选实读反向轨道，788 个固定高召位置有 781 个得到当期与反向两期共同支持。原名录 135 艘／479 次额外，反向为 134／446，旋转为 135／467，同向为 133／405。后登并联保住同样 133 艘，得到 396 次额外，旋转为 404，远超 3 次预算。长滩八月实测头部时钟核到完整发射窗 1 艘直接报位、三个短窗各为零。 [实测异轨](research_round_20260925_global/sar_rd_goal_20261201/west_opposite_track_measured/RESULT_ZH.md) · [独立长滩预锁](research_round_20260925_global/sar_rd_goal_20261201/long_beach_aug16_pvp_intake/RESULT_ZH.md)

工程中期评估已按预锁、固定幅度诊断和独立实测分别核算。可比西非全域在纯 RD 的七月锁点为 136/165 艘、559 次额外，同次聚焦与历史名录分支为 134/165 艘、367 次额外，验收至少 132 艘、至多 3 次。实测方向纹理在已知船和明确非船中出现比例接近，保持原工作点与外部候选时至少留 359 次额外。三个正式确认保持留出。 [工程判断](research_round_20260925_global/sar_rd_goal_20261201/ENGINEERING_READINESS_20261203_ZH.md) · [水面纹理](research_round_20260925_global/sar_rd_goal_20261201/west_water_periodicity/RESULT_ZH.md)

公开 ICEYE 鹿特丹与德班的采集分别历时 21.223 和 23.041 秒，两段 MP4 均播放 25 秒。实际 COG 无可确认的逐帧采集时刻，独立秒级船位也未核到。预置五个子孔径的位移诊断中，两景水域共有 2 和 10 条完整轨迹，均未通过各自的一致性门槛，德班留出陆面仍出现 2 条连贯尾部轨迹。实验用于表观位移和背景控制，不参与正式 RD 验收。 [时钟核查](research_round_20260925_global/sar_rd_goal_20261201/iceye_video_timing/RESULT_ZH.md) · [鹿特丹](research_round_20260925_global/sar_rd_goal_20261201/iceye_rotterdam_displacement/RESULT_ZH.md) · [德班](research_round_20260925_global/sar_rd_goal_20261201/iceye_durban_displacement/RESULT_ZH.md)

西非平衡配对训练在同找 132 艘时把基准额外报警从 370 降至 358–360，但在 3 次额度内未改善召回。巴尔的摩同窗双星 RD 独立试配了静态船体，单路最近 17 m、联合 117 m；同钟水平夹角约 0.554°。工程验收仍未达。 [西非排序](research_round_20260925_global/sar_rd_goal_20261201/west_balanced_pair_rank/RESULT_ZH.md) · [巴尔的摩试配](research_round_20260925_global/sar_rd_goal_20261201/baltimore_two_look_static/RESULT_ZH.md) · [独立资料](research_round_20260925_global/sar_rd_goal_20261201/independent_look_availability/RESULT_ZH.md)

十月公开第 10、25 段五窗回波已独立读取并复算。第 25 段 2,373 个陆地锚点的空间留出误差中位 3,450 m，相同容量距离和平均幅度对照 3,387 m。原第 10 段聚焦线迹未胜过旋转对照。两种线索尚不能支持船舶位置修复，工程验收未达。 [幅度与空间留出](research_round_20260925_global/sar_rd_goal_20261201/denmark_october_illumination/RESULT_ZH.md) · [新回波](research_round_20260925_global/sar_rd_goal_20261201/denmark_october_land_signal/RESULT_ZH.md) · [聚焦盲查](research_round_20260925_global/sar_rd_goal_20261201/denmark_october_wake_probe/RESULT_ZH.md) · [运动可辨识性](research_round_20260925_global/sar_rd_goal_20261201/denmark_motion_identifiability/RESULT_ZH.md)

丹麦四月、十月开发过境按实际接收段时钟和实测格核得 32、14 艘参考，其中仅 28、7 艘也符合名义母产品足迹。按原 96、56 报警，最佳固定名单只关联 7、1 艘，十月完整候选并集上限仍为 10 艘。原工程验收未达。 [实测格和官方 AIS](research_round_20260925_global/sar_rd_goal_20261201/denmark_measured_center_ais/RESULT_ZH.md) · [公开逐段时钟](research_round_20260925_global/sar_rd_goal_20261201/denmark_public_burst_geometry/timing_20240403.json) · [十月官方时窗](research_round_20260925_global/sar_rd_goal_20261201/denmark_official_october_window/RESULT_ZH.md) · [补充参考范围](research_round_20260925_global/sar_rd_goal_20261201/denmark_reference_completeness/RESULT_ZH.md)

西非纯 RD 的局部读数扩支持后仍检出 136 艘，基准额外报警从 631 降至 559，查准率约 19.6%。等容量原分与覆盖率对照接近，真实孔径交互在同召回下未超过错频或错对象。三期独立光学佐证一个早期固定地点，工程验收仍未达到。 [RD 回放和等容量对照](research_round_20260925_global/sar_rd_goal_20261201/west_rd_aperture_scale_coupling/RESULT_ZH.md) · [同次聚焦尾值](research_round_20260925_global/sar_rd_goal_20261201/west_cross_stream_energy_probe/RESULT_ZH.md) · [历史设施证据](research_round_20260925_global/sar_rd_goal_20261201/west_public_clutter_corroboration/RESULT_ZH.md) · [独立参考核验](research_round_20260925_global/sar_rd_goal_20261201/west_independent_reference_followup/RESULT_ZH.md)

在七月锁定的排序下，西非同期聚焦与 RD 联合检出 135 艘，额外报警由 479 降为 447。统一检出 132 艘后，联合为 256 次，RD 单路为 230 次。缩小联合去重范围后同检出数仍有 225 次额外，工程验收未达。墨尔本公开雷达和光学时标差 15.623 秒，盲读没有符合规则的共同船体参考。 [联合回放](research_round_20260925_global/sar_rd_goal_20261201/west_rd_focused_fusion/RESULT_ZH.md) · [门控上界](research_round_20260925_global/sar_rd_goal_20261201/west_joint_proposal_gate/RESULT_ZH.md) · [轴向实测](research_round_20260925_global/sar_rd_goal_20261201/west_focused_rd_core_axis/RESULT_ZH.md) · [光学试配](research_round_20260925_global/sar_rd_goal_20261201/melbourne_optical_radar_pilot/RESULT_ZH.md)

在实际 RD 正负得分和面积固定条件下，40 m 中心精修的保守 120 m 唯一匹配上界为 128 艘。加入同期聚焦锁点备选可达几何上限 132，仍至少需独立核实 6 个新增候选和处理 6 个原组。五月长滩的同次局部排名诊断可复算，工程验收仍未达到。 [中心精修](research_round_20260925_global/sar_rd_goal_20261201/west_rd_center_refine/RESULT_ZH.md) · [候选容量边界](research_round_20260925_global/sar_rd_goal_20261201/west_alternate_proposal_headroom/RESULT_ZH.md) · [独立 RD／GEC 证据](research_round_20260925_global/sar_rd_goal_20261201/long_beach_may02_motion/RESULT_ZH.md)

邻近候选的同址双极化对比未稳定胜过远置控制，地理隔离的三个混合报警组均无该输入。更严格的唯一 120 m 关联把全域名录固定报警的匹配上限缩到 126 艘。长滩另一次真实三窗回放完成，直接组同速与反向对照均 1/2。工程联合验收仍未达到。 [邻域与支持边界](research_round_20260925_global/sar_rd_goal_20261201/west_rd_peer_contrast/RESULT_ZH.md) · [关联公差](research_round_20260925_global/sar_rd_goal_20261201/west_alarm_match_tolerance/RESULT_ZH.md) · [长滩真实回放](research_round_20260925_global/sar_rd_goal_20261201/long_beach_dec19_motion/RESULT_ZH.md)

西非名录锁点上，即使完美整组处理 400 m 同日报警，3 次预算内也只能找回 128 艘，至少还需辨识 4 个真假混合组。RD 尾部概率与跨极化重复性的实测未改善同召回或身份判别。悉尼新观测证实公开资料同链可读且已校准时刻，公开轨迹覆盖未通过。工程验收未达到。 [误警空间边界](research_round_20260925_global/sar_rd_goal_20261201/west_alarm_group_resolution/RESULT_ZH.md) · [传感器尾部与整海结果](research_round_20260925_global/sar_rd_goal_20261201/west_rd_pareto_tail/RESULT_ZH.md) · [悉尼核验](research_round_20260925_global/sar_rd_goal_20261201/sydney_public_phase_reference/RESULT_ZH.md)

固定 RD 阈值的有界校正在七月直接优化明确非船计数。真实物理头在边距条件下的训练上界仍低于目标，晚日与两期名录合用的预锁高召为 135 艘／452 次额外，回看同 132 艘为 235 次，名录单用为 230 次。工程验收未达到，另有跨极化模式、协方差白化和公开参考接入核验。 [训练与跨日期结果](research_round_20260925_global/sar_rd_goal_20261201/west_rd_budget_integer/RESULT_ZH.md) · [公开参考接入](research_round_20260925_global/sar_rd_goal_20261201/new_public_reference_intake/RESULT_ZH.md)

严格早于七月的四期公开 VH 同址复访在晚日原高分 781/788 条处共测。固定幅度 0.5、同一七月基线阈保留原 134 艘，额外 365→334，旋转对照为 354。各自七月高召点四期 136／430、单期 134／367。可改位置不限幅度仍至少需 92 次额外才可达 132 艘。2017／18 热红外旁证的 750 m 固定筛查为 133／610，原 136／631。三次正式确认留出，工程目标未达到。[四期实测与上界](research_round_20260925_global/sar_rd_goal_20261201/west_prejuly_persistent_sites/RESULT_ZH.md) · [独立热红外旁证](research_round_20260925_global/sar_rd_goal_20261201/west_thermal_flare_history/RESULT_ZH.md)

三段相隔数秒的真实公开回波复核运动盲搜。休斯敦事后支持回退后与福尔雄预锁分别有 1 艘可评参考，各路前 20 均 0/1。纽瓦克实测运动模板仅 4/8 留出方向胜过静止，非水域对照也有 5/8。福尔雄相位历史以独立轨道修正 −27.636983 秒，实际 NOAA 88 MiB 限量前缀存在大量时间回跳，参考覆盖仍不完整。主工程目标未达，三次正式确认留出。[新港区](research_round_20260925_global/sar_rd_goal_20261201/public_motion_rd_transfer/RESULT_ZH.md) · [运动留出](research_round_20260925_global/sar_rd_goal_20261201/motion_heldout_pilot/RESULT_ZH.md) · [独立时标](research_round_20260925_global/sar_rd_goal_20261201/physical_motion_data_access/RESULT_ZH.md)

公共海事 RD 的同期聚焦暗条带在七月预锁后为 135 艘／407 次额外，原双极化 135／405。局部 RD 连通组七月高召回选零改分，完整域仍 136／631。等面积位移和等半径置换复算齐备。8 条双极化候选的母点模型未稳定降低独立半窗中心残差。NISAR 两组同轨入口的实际匿名范围请求返回 401。工程目标未达到，三个正式确认继续留出。[暗条带](research_round_20260925_global/sar_rd_goal_20261201/west_grd_wake_context/RESULT_ZH.md) · [RD 连通](research_round_20260925_global/sar_rd_goal_20261201/west_rd_basin_topology/RESULT_ZH.md) · [复数母点预测](research_round_20260925_global/sar_rd_goal_20261201/west_parent_echo_residual/RESULT_ZH.md) · [NISAR 接入](research_round_20260925_global/sar_rd_goal_20261201/nisar_public_transfer/RANGE_ACCESS_ZH.md)

更早的 2020 年 5 月 11 和 14 日共补入 **178 个同次 VV/VH 明确对象**。晚日预锁高召回为 137 艘／439 次额外，七月单训为 135／405。各自幅度回看同 132 艘为 195 对 210，统一幅度则七月单训额外更少。隔离域和整域均未达目标，正式确认仍留出。[五月双极化扩充](research_round_20260925_global/sar_rd_goal_20261201/west_grd_polar_expanded/RESULT_ZH.md)。

同次聚焦 VV/VH 实测，原高分共支持 782/788 条。真实对齐与镜像在各自七月高召锁点为晚日 135 艘／405 与 135 艘／409，晚日同 132 艘均为 210 次额外。固定幅度 1 同召回真实 189、镜像 196，原 VH 弱峰与名录为 215。官方中心热噪声修正未稳定胜过同支持原 DN。整海目标仍未达到，三个正式确认未评分。[双极化响应及同样本对照](research_round_20260925_global/sar_rd_goal_20261201/west_grd_polar_contrast/RESULT_ZH.md)

实测跨块 3×3 将原高分聚焦可测数由 721 提到 782/788。保持原七月阈和同一批 134 艘，本次补测把额外报警从 384 降至 367。按晚日真值理想压分现已可覆盖 132 艘且零额外，但只随 RD 与聚焦峰两个实测分数单调递增的规则在 3 次预算内至多找 72 艘。整海工程目标仍未达到，三个正式确认未评分。[跨块实测与排序边界](research_round_20260925_global/sar_rd_goal_20261201/west_grd_tile_recovery/RESULT_ZH.md) · [新 Sentinel‑1 L0 目录与访问](research_round_20260925_global/sar_rd_goal_20261201/nisar_public_transfer/SENTINEL1_L0_ACCESS_ZH.md)

单期聚焦 VH 把高召回原报警的可测数从 678/788 增至 721/788，与两日历史名录合用为晚日 134 艘／384 次额外。同 132 艘回看由 219 到 216，固定校正幅度为 220。中心形状未超过等维移位对照。按已测范围作理想降分仍至少 21 次额外，预算为 3。对其余 67 条缺测的几何核验发现 61 条因内部边缘规则被挡，57 条可用仍完全落在单块内的 3×3 几何，实际幅度有待重新读取。三个正式确认未评分。[单期复核](research_round_20260925_global/sar_rd_goal_20261201/west_current_grd_support/RESULT_ZH.md) · [图块缺测核验](research_round_20260925_global/sar_rd_goal_20261201/west_current_grd_support/FOOTPRINT_ZH.md) · [外部数据的可得性](research_round_20260925_global/sar_rd_goal_20261201/nisar_public_transfer/ALTERNATIVES_ZH.md)

三期真实 Sentinel-1 VH 同址变化在七月高召锁点选择零幅度。统一幅度同找 132 艘时真实变化额外 456 次，镜像 443。已阅单支结果后将本次聚焦弱峰与两日历史名录合用，开发回放 134 艘／385 次，同找 132 艘由名录 230 次降到 219 次。沿用现有候选及测量支持，即使理想降分仍至少 33 次，预算为 3。另核验 NISAR 的同次回波与聚焦图配对及官方 AIS 可用日期，当前未开展跨传感器信号实验。三个正式确认未评分。[三期验证](research_round_20260925_global/sar_rd_goal_20261201/west_grd_novelty/RESULT_ZH.md) · [NISAR 配对](research_round_20260925_global/sar_rd_goal_20261201/nisar_public_transfer/INTAKE_ZH.md)

把每个候选的真实双极化回波分为两个不重叠半窗后，同极化斜距—多普勒有向统计在两个后日近分对中分别把船排在前面 23/37、21/35 次，换后半窗对照为 12/37、17/35。七月高召锁点上真实统计保留原 136 艘，额外报警从 631 到 591，错频对照为 580。同 132 艘回看，真实 387、原分 370。整景未达验收，三个正式确认未评分。[实测、对照与核验](research_round_20260925_global/sar_rd_goal_20261201/west_range_tilt_repeat/RESULT_ZH.md)

独立 Landsat 年度与细岸线同判干的固定幅度诊断保住原 136 艘、631→573 次额外，七月无联合干地，锁点幅度为零。原理想剩余 144 次未关联中 20 个中心有光学干与细图陆共证，理想扩宽到陆地和距岸 1 km 仍有 72 次额外。三景正式确认未评分。[残余近岸实测与上界](research_round_20260925_global/sar_rd_goal_20261201/west_residual_coast/RESULT_ZH.md)

设施目录与两日历史联合在锁定高召回点检出 132/165 艘、432 次额外，原分 136／631；同检 132 艘时，联合 267 次，单独历史 230 次。即使理想调整设施邻域与历史位置仍至少有 169 次额外。同期目录属于回顾性测量，三个正式确认未评分。[设施邻域锁点评估](research_round_20260925_global/sar_rd_goal_20261201/west_facility_conditional/RESULT_ZH.md)

西非方位模糊母点以同支持 90° 对照。共测明确非船里预计方向较亮 67/130、旋转 69/130，原始亮度也无稳定身份增量。现有裁片同子波束相邻突发的双覆盖为零。日期覆盖设施 50 米内聚集 127 次明确非船、15 次未关联和 4 个船命中。正式确认未评分。[三个误报来源核查](research_round_20260925_global/sar_rd_goal_20261201/west_azimuth_ambiguity/RESULT_ZH.md)

两次早期五月过境新增 178 个实测训练对象，127 船、51 明确非船。扩充合并头在晚日七月预锁点为 123 艘／2,543 次额外，七月单训 122／6,742，原 RD 136／631。无硬限改分跨度已超过理论必要幅度，三次预算内仍无正命中；正式确认未评分。[跨过境实测与排序检验](research_round_20260925_global/sar_rd_goal_20261201/west_early_extreme_rank/RESULT_ZH.md)

两日七月训练块的 21,330 个同址聚焦残差只在训练时监督 RD 学生。两晚日三头均检出同一 139/165 艘，真配／错配／标签额外 968／809／882，原 RD 为 136／631。固定候选最多降 0.5 的联合乐观上界为 54/165 与隔离域 16/32，正式确认未评分。[聚焦残差监督和有限降分边界](research_round_20260925_global/sar_rd_goal_20261201/west_paired_identity_distill/RESULT_ZH.md)

西非同轨实测 128 脉冲覆盖原阈的 788/788 条报警，补齐 52 条缺长窗候选。原阈仅补窗少 11 次额外；各自七月高召阈下虽仍命中同一 136 艘，旧四窗 590 次额外、只补窗 641、统一真实 128 为 680，均超 3 次。只改缺长窗的事后联合上界为 4/165 艘，三个正式确认未评分。[实测短窗与覆盖上界](research_round_20260925_global/sar_rd_goal_20261201/west_native_window_transfer/RESULT_ZH.md)

西非四窗候选的物体存在／条件身份分解已与同容量三类头对比。原七月高召回阈使四臂只允许零扣分；固定0.5补校后，实测分解保住同一批136艘，额外631→590，三类头597，只读原分582。真分在八、九月的近分船判别为20/34、65/90，移频为22/34、61/90。三次正式确认未评分。[二任务分解](research_round_20260925_global/sar_rd_goal_20261201/west_object_identity_factorization/RESULT_ZH.md)

纽瓦克与萨凡纳三次历史回放共 774 个现日 RD 候选，649 个可查历史，479 个满足等支持错位。固定联合历史 RD/GEC 把纽瓦克 1 月 28 日主组前 20 从 1/4 提到 2/4，直接组从 1/2 降为 0/2。三景 z≥4 仍报 1／0／1。辅助 ENC 当前快照中，两日四个≤120 m重复 RD 对均未靠近同一早日期固定条目。三个正式确认未评分。[历史同址回放](research_round_20260925_global/sar_rd_goal_20261201/port_historical_rd_clutter/RESULT_ZH.md)

长滩 2025-01-25 新过境用真实 64 脉冲和同次聚焦图锁定六路。官方整日 AIS 核验 7,182,735 行，精确实测共水域 12.47053 km²。前 20 报警真 RD／GEC 对主 60 秒各为 1/1，对宽 120 秒为 2/7、1/7，对全发射期直接组为 1/2、2/2。休斯敦航道、巴尔的摩另核实匿名同链数据，但手头子档的严格参考只有 0、1 艘。三个正式确认未评分。[长滩测量](research_round_20260925_global/sar_rd_goal_20261201/long_beach_jan25_replay/RESULT_ZH.md)

七月补齐双极化 RD 的逐种子盲推理，基线三个原工作点复现。619 七月严格口径为 7 艘、0 次额外，晚日为 20/165 艘、28 次额外。逐格双种子较小值为 0／1。按七月尺度归一的均值保住原 136 艘，额外 631→616，隔离域 59→57。局部坐标 25 种扰动下各严格和高召回阈值相同，逐参考准入仍留证据边界。工程目标未达到，三个正式确认未评分。[逐种子锁点](research_round_20260925_global/sar_rd_goal_20261201/west_seed_consensus/RESULT_ZH.md)

西非固定早日高召回双门保住同一批 136/165 艘，基准额外 631→613，非邻接块对照为 628。3 次预算的事后邻块排序保住原 3 艘并新增 4 艘。并入两个 RD 学生和两种子的独立提议，几何上限从 153/165 扩到 162/165，3 次预算事后仅 8 艘，单种子 619 可复现，271 为零。工程目标仍未达到，三个正式确认未评分。[逐船去留及提议](research_round_20260925_global/sar_rd_goal_20261201/west_budget_recovery/RESULT_ZH.md)

固定 RD 报警近分配对中，八月与九月的全有效 17×17 聚焦／RD 窗均无法形成已知船—明确非船对。放宽到已有真实聚焦峰，并额外匹配双极化实测功率对比和中心频份额，聚焦峰分别给船更高分 7/11、17/24，原 RD 分为 8/11、9/24。局部增量只在九月出现。七月逐对象校准复算仍未确认，不增训、不改工作点，三个正式确认未评分。[难例对照](research_round_20260925_global/sar_rd_goal_20261201/focused_teacher_hard_pairs/RESULT_ZH.md)

三次港口过境同址外围聚焦小幅改善留出 RD 背景误差，纽瓦克真校正的主组前 20 分别由 1/6、1/4 变为 2/6、0/4，尺度单项也未跨港复现。西非五个匹配随机分组均可事后达到八成召回、零基准额外。三个正式确认未评分。[外围背景实测](research_round_20260925_global/sar_rd_goal_20261201/newark_focus_background/RESULT_ZH.md) · [随机分组上界](research_round_20260925_global/sar_rd_goal_20261201/range_band_randomized_control/RESULT_ZH.md)

三个公开港口实测跨窗峰位排序，48 m 真配对在宽时间组前 20 仍为 1/5、1/10、2/8。放宽加分的萨凡纳收益未跨港，长滩最大权重由 2/8 降到 0。西非同候选物理错位残差在已知对象中未超过受限错配。三个正式确认未评分。[跨窗峰位实测](research_round_20260925_global/sar_rd_goal_20261201/port_peak_correspondence/RESULT_ZH.md) · [西非残差对照](research_round_20260925_global/sar_rd_goal_20261201/west_range_doppler_joint/RESIDUAL_READOUT_ZH.md)

长滩 1 月 28 日完成三个 64 脉冲窗、12.43820 km² 共域盲检。官方 AIS 复核下，同一在域货船的真 RD 最近前 20 报警在厂商窗 105.63 m、整秒窗 776.20 m。另一合格民船在两个报位窗分别为 116.59 m、68.62 m。三个正式确认未评分。[整秒对齐与对照实测](research_round_20260925_global/sar_rd_goal_20261201/long_beach_clock_check/RESULT_ZH.md)

长滩 1 月 9 日 6,315,520 条 NOAA 官方记录已验完整。原盲检主 60 秒组有 1 艘，真 RD 前 20 零命中；宽 120 秒组有 10 艘，真 RD、反频、短相干和聚焦各为 1、2、2、1 艘。1 月 28 日另核实两个不重叠的短孔径覆盖实报整秒，回波搜索继续。三个正式确认未评分。[全档盲检](research_round_20260925_global/sar_rd_goal_20261201/long_beach_first_blind/RESULT_ZH.md) · [新采集时钟](research_round_20260925_global/sar_rd_goal_20261201/long_beach_clock_check/CLOCK_ZH.md)

长滩 2025 年 1 月 9 日以 64 脉冲实搜 12.56991 km²。货船／油轮子档的宽时间组 4 艘中，固定前 20、120 m 真 RD 1 艘、反频 1 艘、短相干 2 艘、聚焦 0 艘。主 60 秒组无可评对象，NOAA 完整档仍待复核。另核实该港不同日期的同链回波和同期报位。三个正式确认未评分。[长滩独立盲检](research_round_20260925_global/sar_rd_goal_20261201/long_beach_first_blind/RESULT_ZH.md) · [其他公开采集](research_round_20260925_global/sar_rd_goal_20261201/long_beach_first_blind/SOURCES_ZH.md)

两个 128 脉冲半孔径的真实中环相位在西非历史回放为 137/169 艘、398 次基准额外，错置中环为 137/396，中心相位为 137/393。事后同找 136 艘，旧排序 349 次额外、真实中环 377 次。休斯敦另核实官方同采集 RAW、SLC 及 NOAA AIS 前缀，100 艘在 RAW 时间报位，匿名回波下载仍需登录。三个正式确认未评分。[分半回波实测](research_round_20260925_global/sar_rd_goal_20261201/west_half_background_phase/RESULT_ZH.md) · [休斯敦公开数据](research_round_20260925_global/sar_rd_goal_20261201/houston_public_reference/RESULT_ZH.md)

对原生双极化回波实测 240 m 与 420 m 中环，紧路由检出 137 艘、404 次基准额外。仅覆盖率和错置背景都是 137/401。加入中环分档的事后预算仍远离工程目标，三个正式确认未评分。[实测中环及对照](research_round_20260925_global/sar_rd_goal_20261201/west_background_ranking/RESULT_ZH.md)

同期聚焦距离和峰分的软筛查在七月预锁规则下为 136 艘、405 次额外。事后同召回仍多于原分排序，单纯分距离和日期选 RD 门槛也远离 3 次额外预算。三个正式确认未评分。[软排序和候选上界](research_round_20260925_global/sar_rd_goal_20261201/west_soft_focus_ranking/RESULT_ZH.md)

复核西非两个开发日的 211 次未关联报警，161 次距已评同日参考超过 800 m。203 个可测者中有 120 个与同期聚焦峰相邻，既有明确非船也常有峰。固定加峰筛查为 130 艘、318 次额外，独立同期逐船参考仍未取得。[未关联报警与同期证据](research_round_20260925_global/sar_rd_goal_20261201/west_unassociated_reference/RESULT_ZH.md)

核查四个早期过境的非船粗类标签与公开设施目录，按参考来源和距岸加权后依旧为 133 船、411 次额外的量级。原单相位即使完美去掉 203 个明确非船，仍有 212 个未关联或重复报警。三个正式确认未评分。[非船参考与锁点回放](research_round_20260925_global/sar_rd_goal_20261201/early_nonship_subtypes/RESULT_ZH.md)

同类标签按日期等权，恢复了跨日反转的两个特征方向，固定整海为 133 艘、411 次基准额外。逐日剔除和几何匹配将反转主要定位在 5 月 14 日的已知候选。现有低误报预算下仍最多匹配 5 艘，三个正式确认未评分。[日期加权和配对诊断](research_round_20260925_global/sar_rd_goal_20261201/early_native_date_weighting/RESULT_ZH.md)

从公开归档恢复 669 份 VV 并完成四次早期双极化盲扫，实际入模 160 船、54 明确非船。五日期合并拟合晚日为 127 艘、461 次基准额外，旧七月两特征对照 134/419，原单相位基准 137/415。相位特征方向跨日反转，三个正式确认仍未评分。[四早日盲扫与训练对照](research_round_20260925_global/sar_rd_goal_20261201/early_native_candidate_pool/RESULT_ZH.md)

本轮对照进一步核实了同次真实回波与聚焦图直接训练、聚焦标签投影、选择性成像和硬件端到端计时的先例。先形成真实二维 RD 迁移和整海误报警的实证稿。工程筛查稿保留固定准确性和端到端成本两项条件。双极化真共位、同一七月候选池下探均未解决额外报警。三个正式确认未评分。[论文定位](research_round_20260925_global/sar_rd_goal_20261201/PUBLICATION_CASE_ZH.md) · [双极化共位](research_round_20260925_global/sar_rd_goal_20261201/west_coherent_polar_overlap/RESULT_ZH.md) · [候选下探](research_round_20260925_global/sar_rd_goal_20261201/west_early_coherent_pool/REPORT_ZH.md) · [早期双极化归档](research_round_20260925_global/sar_rd_goal_20261201/early_raw_training_inventory/RESULT_ZH.md)

西非只读回波的双半窗真实位置复核，在事后同找 136 艘时需 343 次额外，原 13 点全窗相干为 349，保留两物理轴的对侧位置是 339。盲移 133 条报警后命中仍 137，额外 415 变 414，其中一条改变为未决关联。纽瓦克固定锚点前 20 未增加，两半协议重定位在一个日期多找一艘，另一个日期非相干对照也增加一艘。独立 OOGP 目录回顾性移除 17 次明确非船，纯相干结果由 137/415 变成 136/398，目录叠加旧历史规则后只有 135 艘。三次正式确认未评分。[西非双半窗实测](research_round_20260925_global/sar_rd_goal_20261201/west_half_position/RESULT_ZH.md) · [点响应与轴向对照](research_round_20260925_global/sar_rd_goal_20261201/half_position_geometry/RESULT_ZH.md) · [纽瓦克局部复验](research_round_20260925_global/sar_rd_goal_20261201/newark_half_position/RESULT_ZH.md) · [独立设施目录回放](research_round_20260925_global/sar_rd_goal_20261201/west_oogp_alarm/RESULT_ZH.md)

历史名单的可核验公开链晚于 2020 年两次评估，实际当时的数据可得性仍待证明。独立 OOGP 回顾性目录在两晚日仅回波面内有 24 和 34 个设施中心，未接入报警。历史加相干剩余的 200 次未关联中 156 次距同日已有参考超过 800 m。低水面支撑筛查固定同得 136 艘，仅将额外由 275 降至 269。无旧记录处增添同样本真实相干份额的冻结结果是 126 艘、299 次额外，低于旧历史方法的 136 艘、275 次。无历史分支的真实份额也是 126 艘，未改善原纯回波相干确认的 137 艘、415 次。三次正式确认未评分。[名单公开时间与独立资料覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_catalogue_asof/RESULT_ZH.md) · [筛查后剩余报警](research_round_20260925_global/sar_rd_goal_20261201/west_after_history_error/RESULT_ZH.md) · [同窗相干份额](research_round_20260925_global/sar_rd_goal_20261201/west_coherence_fraction/RESULT_ZH.md) · [独立港区回波](research_round_20260925_global/sar_rd_goal_20261201/external_coherence_fraction/RESULT_ZH.md)

在西非仅回波首级与真 256 脉冲确认之后，沿用只由七月前参考形成的两次非船记录近邻规则，冻结工作点由 137 艘、415 次额外变为 136/169 艘、275 次。事后同找 136 艘时额外由 349 降至 211，明确非船 201 降至 72。隔离域无早期记录，未改善。给予历史覆盖内完美修正、其余仍仅用原分的事后上界，在 3 次预算下晚日共用规则至多 44 艘。新增实测二维真相位形态在同找 136 时需 425 次，未超过 13 点真实确认。理想单点在 256 脉冲下方位响应约 31–33 m，20 m 网格下可能像细长目标。三个正式确认仍未评分。[历史非船与误报上界](research_round_20260925_global/sar_rd_goal_20261201/native_confirm_error_strata/RESULT_ZH.md) · [二维形态相同召回对照](research_round_20260925_global/sar_rd_goal_20261201/echo_spatial_shape/RESULT_ZH.md) · [理想点响应](research_round_20260925_global/sar_rd_goal_20261201/native_psf_shape/RESULT_ZH.md) · [独立港口实际量测](research_round_20260925_global/sar_rd_goal_20261201/newark_shape_probe/RESULT_ZH.md)

西非仅回波 624 窗接入实测相干确认，七月锁定的 256 脉冲硬门找回 137/169 艘、415 次额外，原分 138/461。事后同找 136 艘，原分 376、真 256 为 349、等窗非相干 405。对原分少 13 次明确非船和 14 次未关联，对非相干的差额只来自未关联。固定原坐标上限 138，允许每窗一个输出在合法水格移动的上限 145。13 点完整长窗覆盖 547/624，名义孔径内 374。纽瓦克实测窗内重定位在 120 m 口径仍为 1/6 与 1/4，独立确认没有支持全域验收。[回波确认与短拟合](research_round_20260925_global/sar_rd_goal_20261201/echo_native_confirmation/RESULT_ZH.md) · [长窗支持](research_round_20260925_global/sar_rd_goal_20261201/native_confirmation_support/RESULT_ZH.md) · [位置及多峰上界](research_round_20260925_global/sar_rd_goal_20261201/native_route_matching/RESULT_ZH.md) · [纽瓦克局部相干重定位](research_round_20260925_global/sar_rd_goal_20261201/echo_local_grid_probe/RESULT_ZH.md)

西非只用双极化回波重建首级，测区由 3,207.90 扩为 3,418.95 km²、165 增至 169 艘参考船。固定逐日 2.5% 小窗仅留 134/169。仅按七月参考锁定共同开窗分数，晚日实际用 97.24 km²（2.84%）保住 146/169，窗内聚焦回放 133 艘、341 次额外。原七月 RD 报警阈直接复算为 139 艘、697 次额外。实际只读回波的局部确认在原配对分母中，真 64 找回 132/165 艘、574 次额外。真 256 与等窗非相干同为 130 艘，分别 522 和 560 次额外。未达到工程目标，三个正式确认未评分。[首级仅回波全域复验](research_round_20260925_global/sar_rd_goal_20261201/west_echo_only_route/RESULT_ZH.md) · [独立掩膜复算](research_round_20260925_global/sar_rd_goal_20261201/echo_support_independent/RESULT_ZH.md) · [七月锁点](research_round_20260925_global/sar_rd_goal_20261201/july_echo_calibration/RESULT_ZH.md) · [实际局部回波确认](research_round_20260925_global/sar_rd_goal_20261201/echo_focus_guard/RESULT_ZH.md)

西非两晚日用 RD 小方窗圈定 2.5% 有效海面，保留 132/165 艘参考中心，窗内同期聚焦峰按七月阈实际得 121 艘、314 次额外。相比原 RD 同找 132 艘的 370 次，以原高召回阈开窗后再用聚焦分事后达到相同召回，仍需 384 次。两次纽瓦克在 20% 面积下最多覆盖 4/6 和 3/4。相同 600 m 混合路由在丹麦达到八成的事后覆盖需要 76.02% 和 13.20%。另测得西非约 1% 输出地面对应 4.99%/6.64% 的归档距压样本，整行读取为 22.76%/27.53%。实际聚焦处理时间及三次正式确认仍待验证。[西非路由和冻结聚焦回放](research_round_20260925_global/sar_rd_goal_20261201/west_selective_focus_route/RESULT_ZH.md) · [局部相干处理与真实输入量](research_round_20260925_global/sar_rd_goal_20261201/local_focus_kernel_feasibility/RESULT_ZH.md) · [纽瓦克裁边路由](research_round_20260925_global/sar_rd_goal_20261201/newark_route_footprint/RESULT_ZH.md) · [丹麦双采集](research_round_20260925_global/sar_rd_goal_20261201/denmark_route_footprint/RESULT_ZH.md)

这轮定向查新确认真实机载 RD 船检、真实星载回波船检、距压域专用网络和同链 SLC 标注投影均有先例。当前优先稿件为公开实测下的聚焦 SAR→真实 RD 可迁移性和整海评价。西非连续 CNN 背景的双环尾率未改善相同召回的排序。原锁点，近岸 240 次未关联中 225 次附近无早期记录，外海 199 次明确非船中 133 次有至少两个旧日非船记录。纽瓦克定向背景窗改善一个日期的事后排序，早日零额外锁点跨日仍无命中。三个正式确认未评分。[查新与可成稿条件](research_round_20260925_global/sar_rd_goal_20261201/PUBLICATION_CASE_ZH.md) · [连续背景上尾](research_round_20260925_global/sar_rd_goal_20261201/west_dense_clutter_context/RESULT_ZH.md) · [岸区和历史误报](research_round_20260925_global/sar_rd_goal_20261201/west_negative_source_strata/RESULT_ZH.md) · [双侧候选峰](research_round_20260925_global/sar_rd_goal_20261201/west_candidate_psf_groups/RESULT_ZH.md) · [纽瓦克独立复验](research_round_20260925_global/sar_rd_goal_20261201/newark_cross_context/RESULT_ZH.md)

在西非，把斜距与正确多普勒频带的能量交集扣除两轴各自的聚集后，在同样找回 132/165 艘时须报 541 次额外，原 RD 分数为 370。对固定候选的原 RD 分数与同期聚焦 SAR VH 分数，任意随两路分数递增的组合在 3 次额外预算下的乐观上界为 28/165 艘，允许逐日重调也至多 36/165。即使先只计明确非船，上界仍为 46/165。纽瓦克两日的分半频率复核与反号对照表现相同，西非跨极化包络同步在两个日期方向相反。三个正式确认仍未评分。[斜距与频带交集](research_round_20260925_global/sar_rd_goal_20261201/west_range_frequency_interaction/RESULT_ZH.md) · [两路分数的联合上界](research_round_20260925_global/sar_rd_goal_20261201/west_joint_threshold_ceiling/RESULT_ZH.md) · [纽瓦克分半频率复核](research_round_20260925_global/sar_rd_goal_20261201/newark_split_doppler/RESULT_ZH.md) · [跨极化包络同步](research_round_20260925_global/sar_rd_goal_20261201/west_spectral_synchrony/RESULT_ZH.md)

双极化局部尾测量覆盖30,604/30,606。比较门槛放宽使幅度计数更细，真联合改善近分身份对照，仍不能改善同132艘的整域排序，额外517对原370。[中心门槛](research_round_20260925_global/sar_rd_goal_20261201/west_local_joint_tail/RESULT_ZH.md) · [放宽计数与乱配](research_round_20260925_global/sar_rd_goal_20261201/west_relaxed_joint_tail/RESULT_ZH.md) · [纽瓦克独立局部统计](research_round_20260925_global/sar_rd_goal_20261201/newark_local_empirical_tail/RESULT_ZH.md) · [扇区几何门控](research_round_20260925_global/sar_rd_goal_20261201/west_annulus_sector_audit/RESULT_ZH.md)。

按七月固定召回约束投影为只降分，晚日原阈保持136艘、额外631→588；同132时375对原370，3次预算下仍最多3艘。全域870个弱尾部候选未改善等数量对照。[损失与锁点](research_round_20260925_global/sar_rd_goal_20261201/west_budget_tail_training/RESULT_ZH.md) · [扩大弱候选库](research_round_20260925_global/sar_rd_goal_20261201/west_matched_weak_tail/RESULT_ZH.md) · [纽瓦克跨日尾部](research_round_20260925_global/sar_rd_goal_20261201/newark_cross_day_tail/RESULT_ZH.md)。

在同日同束且原分相近的 35／35 对已知身份峰上，真实 VV–VH 相位与错相位的胜负次序跨日反转；全域相同 132 艘真实相位额外 481 次，原分 370。原分的 165 个未关联里 127 个距离全部已有参考超过800 m。[西非双极化相位](research_round_20260925_global/sar_rd_goal_20261201/west_copolar_phase_contrast/RESULT_ZH.md) · [未关联与门径识别](research_round_20260925_global/sar_rd_goal_20261201/reachable_margin/RESULT_ZH.md) · [纽瓦克二阶相位](research_round_20260925_global/sar_rd_goal_20261201/newark_phase_curvature/RESULT_ZH.md) · [真实邻格形状](research_round_20260925_global/sar_rd_goal_20261201/matched_excursion_connectivity/RESULT_ZH.md)。

20,733 九轨、9,872 单轨和 1 个双极化图面合计覆盖西非全部 30,606 个固定候选。原阈三级为 134/495，原分为136/631；同检132艘的额外仍为420，原分370。[全域回退实测](research_round_20260925_global/sar_rd_goal_20261201/west_complete_rd_fallback/RESULT_ZH.md) · [纽瓦克侧轨与中心](research_round_20260925_global/sar_rd_goal_20261201/newark_support_aware_routing/RESULT_ZH.md) · [无完整窗的邻峰对照](research_round_20260925_global/sar_rd_goal_20261201/fallback_angular_context/RESULT_ZH.md)。

西非同找 132 艘时，真实 256 脉冲 787 次额外，重复中央 64 至相同长度 431 次，原分 370。纽瓦克两日保留窗间相位前20命中2与0，仅合并四窗能量各2。联合工程目标继续未达到。[真实长窗与重复对照](research_round_20260925_global/sar_rd_goal_20261201/west_long_pulse_mamba/RESULT_ZH.md) · [纽瓦克双日实际观测](research_round_20260925_global/sar_rd_goal_20261201/newark_pulse_phase_link/RESULT_ZH.md)。

冻结工作点的覆盖约束在长 256 脉冲九轨分支至少留下 189 个额外，事后最乐观也只能在面积 3 次预算下匹配 117/165 艘。[覆盖与回退的必要条件](research_round_20260925_global/sar_rd_goal_20261201/west_fixed_fallback_audit/RESULT_ZH.md) · [长短脉冲及乱序验证安排](research_round_20260925_global/sar_rd_goal_20261201/west_long_pulse_mamba/PROTOCOL_ZH.md)。

西非实测 64 脉冲小模型，同检 132 艘时真序 Mamba 为 728 次额外，低于乱序 803 和卷积 1,083，原分为 370。原阈下纯斜距亮度同检 136 艘、额外 631→605；明确非船少 1 次。工程精度仍未达到。[Mamba 物理时间序列](research_round_20260925_global/sar_rd_goal_20261201/west_pulse_mamba/RESULT_ZH.md) · [斜距与谱整景消融](research_round_20260925_global/sar_rd_goal_20261201/west_range_doppler_joint/RESULT_ZH.md) · [纽瓦克方向对照](research_round_20260925_global/sar_rd_goal_20261201/newark_local_range_rerank/RESULT_ZH.md) · [聚焦条带蒸馏](research_round_20260925_global/sar_rd_goal_20261201/rd_shared_axis_supervision/RESULT_ZH.md)。

三个晚日的名义共同斜距带亮度 R² 为 .529／.653／.346。154 个对象的亮度配对找到 112 个，DINOv2 真／错为 93／89，Perception Encoder Tiny 为 105／82，后者距带真遮挡与假遮挡均为 97/152。适用范围为已知窗口，整景工作点仍未达到。[物理距离带](research_round_20260925_global/sar_rd_goal_20261201/rd_modern_mapping/MATCHED_AXIS_ZH.md) · [两个教师、错配与独立复算](research_round_20260925_global/sar_rd_goal_20261201/rd_modern_mapping/RESULT_ZH.md)。

同址检索的背景对照显示，纽瓦克两日的严格外围仍找回 14/56 与 15/56，表明海面位置可携带跨表示线索。[背景隔离与独立复算](research_round_20260925_global/sar_rd_goal_20261201/newark_local_mapping_control/RESULT_ZH.md) · [SAR 专用与通用视觉教师的公开证据](research_round_20260925_global/sar_rd_goal_20261201/rd_modern_teacher_evidence/REVIEW_ZH.md)。

西非四窗第二高在相同132艘时额外396次，优于同容量中央窗、全长窗及错频，但原分仍为370。纽瓦克同景四段的跨日方向不一致。[西非整域重排](research_round_20260925_global/sar_rd_goal_20261201/west_disjoint_consensus_rank/RESULT_ZH.md) · [23日四窗](research_round_20260925_global/sar_rd_goal_20261201/newark_disjoint_consensus23/RESULT_ZH.md) · [28日四窗](research_round_20260925_global/sar_rd_goal_20261201/newark_subaperture28/RESULT_ZH.md)。

西非30,606个固定候选中29,080可取真实256连续脉冲，全部落在双极化名义照射内的为14,710。用真实128谱短训，冻结原阈时同为136/165、额外631→578，匹配到同样132艘时仍弱于原分与错频对照。[双极化实采覆盖](research_round_20260925_global/sar_rd_goal_20261201/west_nested_rd_observability/RESULT_ZH.md) · [等容量整域回放](research_round_20260925_global/sar_rd_goal_20261201/west_nested_rd_rerank/RESULT_ZH.md)。

纽瓦克两日用真实 64／128／256 脉冲重复固定报警规则，主参考的前 20 命中分别为 1／1／2 和 1／2／1。只加密原 64 脉冲的频格也出现一次单日增益，延长观测尚无稳定跨日收益。[同实测信号的网格控制](research_round_20260925_global/sar_rd_goal_20261201/doppler_grid_interpolation/RESULT_ZH.md) · [23 日真实长窗](research_round_20260925_global/sar_rd_goal_20261201/newark_longer_cpi23/RESULT_ZH.md) · [28 日真实长窗](research_round_20260925_global/sar_rd_goal_20261201/newark_longer_cpi28/RESULT_ZH.md)。

直接围绕原七月高召回阈值训练，较强保护组找回 132/165 艘、额外 575 次，原分为 136 艘、631 次。同等找回 132 艘的事后排序仍为该组 572 对原分 370。原分达到 132 艘前已有 204 次不同明确非船报警。[固定阈训练](research_round_20260925_global/sar_rd_goal_20261201/rd_locked_cutoff_suppression/RESULT_ZH.md) · [近分配对](research_round_20260925_global/sar_rd_goal_20261201/rd_score_matched_suppression/RESULT_ZH.md) · [非船冲突复核](research_round_20260925_global/sar_rd_goal_20261201/rd_false_collision_audit/RESULT_ZH.md)。

纽瓦克短孔径 RD 海面对比沿等斜距相关更强，等面积方向匹配收益两日不稳定。官方航标可作非船地点核对，直接删除近航标报警在一日漏掉一艘船。[匹配方向对照](research_round_20260925_global/sar_rd_goal_20261201/newark_axis_tolerance/RESULT_ZH.md) · [固定灯塔与系泊浮标](research_round_20260925_global/sar_rd_goal_20261201/newark_charted_aids/RESULT_ZH.md)。

纽瓦克 1 月 28 日新增独立采集，实读 64 脉冲和完整 NOAA 日档。在 9.40 km² 的实搜域，前 20 个报警按 120 m 匹配，RD／聚焦为 1/4 对 0/4。旧固定标准分下 RD 无报警。[新时相参考来源](research_round_20260925_global/sar_rd_goal_20261201/newark_jan28_reference/RESULT_ZH.md) · [同次盲搜与复核](research_round_20260925_global/sar_rd_goal_20261201/newark_jan28_search/RESULT_ZH.md)。

合用七月、八月同地历史增至九月 1,094.27 km²，两个日期都能查为 89.65 km²。最近历史合库在两日 3 次额外预算内的事后最多命中为 14/165，基准查准至少 90% 时为 11/165。旧高召回锁点少找 3 艘、多期仍未过线。[多期回放、错移对照与独立复核](research_round_20260925_global/sar_rd_goal_20261201/revisit_history_fusion/RESULT_ZH.md)。

九月开发海域使用八月同地实测 RD 作历史参照，固定高召点仍检出 100/123 艘，额外报警由 474 降至 465，两处错移对照均为 472。面积预算内仍未达到目标。[八月到九月的因果复访](research_round_20260925_global/sar_rd_goal_20261201/causal_august_replay/RESULT_ZH.md) · [新分数极有利身份上界](research_round_20260925_global/sar_rd_goal_20261201/rd_low_false_rank/uncertainty/RESULT_ZH.md)。

纽瓦克 1 月 23 日补齐 NOAA 整日档后，沿用原盲报警，固定前 20 个在 120 m 下 RD／聚焦命中为 1/6、2/6，前缀旧结果为 0/5、2/5。[完整船位档复核](research_round_20260925_global/sar_rd_goal_20261201/newark_january_complete/RESULT_ZH.md)。两个丹麦短孔径的近零多普勒集中度未稳定分开船和邻海。[纽瓦克数据入场](research_round_20260925_global/sar_rd_goal_20261201/newark_january_reference/RESULT_ZH.md) · [港区实测](research_round_20260925_global/sar_rd_goal_20261201/newark_january_search/RESULT_ZH.md) · [丹麦双窗物理对照](research_round_20260925_global/sar_rd_goal_20261201/pulse_spectral_fraction/RESULT_ZH.md)。

低误报成对训练在西非隔离子域的零额外报警下事后最多命中数由 1/32 提到 6/32。固定结合原分后，完整域同检 132 艘的额外报警由 370 减至 355，七月冻结点的额外报警仍增加，工程目标尚未达到。[低误报排序与必要改分幅度](research_round_20260925_global/sar_rd_goal_20261201/rd_low_false_rank/RESULT_ZH.md) · [固定比例回放](research_round_20260925_global/sar_rd_goal_20261201/rd_low_false_rank/blend/RESULT_ZH.md)。萨凡纳补齐完整 NOAA 官方日档，实测短窗的合格船参考未增加。[完整逐报核验](research_round_20260925_global/sar_rd_goal_20261201/savannah_reference_complete/RESULT_ZH.md)。

西非两个开发过境的工程目标仍未达到。原模型在七月冻结的高召回点找到 136/165 艘、额外报警 631 次，面积预算 3 次。允许所有实测中心评分后，同样检出 132 艘时，中心读出、全部可见格和训练减格的额外报警为 388、7,792、6,247 次，原模型为 370 次。完整 100 m 覆盖下的乐观上限仅为 102 艘，允许所有中心后上限为 153 艘。三次正式确认仍未评分。[可见格训练对照](research_round_20260925_global/sar_rd_goal_20261201/rd_masked_patch_rank/RESULT_ZH.md) · [完整窗与覆盖上界](research_round_20260925_global/sar_rd_goal_20261201/rd_texture_residual/RESULT_ZH.md)。

用四个实测短孔径重做萨凡纳的历史货船匹配，按广播整秒取窗有命中，错频也命中。亚得里亚海 IW2 在距离带外验证，完整扫频校正使频率误差中位数从 29.08 Hz 增至 35.91 Hz。[萨凡纳时间敏感性](research_round_20260925_global/sar_rd_goal_20261201/savannah_time_alignment/RESULT_ZH.md) · [亚得里亚海留出检验](research_round_20260925_global/sar_rd_goal_20261201/adriatic_range_drift/RESULT_ZH.md)。

亚得里亚海的 IW2 相对扫频斜率与官方模型接近，IW1 对照不足，两个实际接收段均缺绝对主瓣锚点。[实测波束可信度](research_round_20260925_global/sar_rd_goal_20261201/adriatic_beam_check/RESULT_ZH.md)。

新萨凡纳已盲搜约 3.53 km²，60 秒双侧合格的 1 艘在前 20 个 RD 报警中未命中，同次聚焦命中。正确相位与静态几何仍有局部水面对应。[萨凡纳盲搜](research_round_20260925_global/sar_rd_goal_20261201/savannah_repeat_search/RESULT_ZH.md)。

新增萨凡纳公开独立过境，一艘货船在完整实际发射区间直接广播（距孔径中点 1.859 秒，独立复算），另一艘拖带类在两侧60秒内可核对。限定公开源前缀只支持下限，萨凡纳的实搜见上方四窗记录。[原始回波与同期民船](research_round_20260925_global/sar_rd_goal_20261201/independent_us_port_reference/RESULT_ZH.md)。

亚得里亚海固定设施的冻结 RD 模型判断有 6/17 和 9/17 判船。西非 12 条整海排序把所有未知报警都按真船给足信用，3 次明确非船预算下最高乐观召回仍只为 6.67%，再加查准率门槛仅 1.82%。[固定设施直接复验](research_round_20260925_global/sar_rd_goal_20261201/adriatic_conditional_cnn/RESULT_ZH.md) · [西非全阈值上界](research_round_20260925_global/sar_rd_goal_20261201/rd_label_uncertainty_frontier/RESULT_ZH.md)。

亚得里亚海过境未获同时民船正例。新增同日可核独立系泊浮标参考，未测其雷达响应。[民船归档与浮标](research_round_20260925_global/sar_rd_goal_20261201/adriatic_vessel_reference/RESULT_ZH.md)。

亚得里亚海实读核了 17 处同位固定设施，聚焦全数高于海环，当前短孔径几何 RD 为 10/17，反号 12/17。读取西非较早真实 RD 峰，在原高召回阈值少报 27 次、少找 3 艘，仍未达标。[亚得里亚海同位实测](research_round_20260925_global/sar_rd_goal_20261201/adriatic_static_geometry/RESULT_ZH.md) · [西非历史回放](research_round_20260925_global/sar_rd_goal_20261201/older_rd_candidate_replay/RESULT_ZH.md)。

亚得里亚海的 2022 年公开真实 VH 回波已生成 RD 小窗，37 个接收段可配对同次聚焦图，官方跨期名录提供 50 个有覆盖的固定水面设施候选。实际回波归属与全海真值尚待核实。[公开实测来源](research_round_20260925_global/sar_rd_goal_20261201/adriatic_reference_intake/RESULT_ZH.md)。

西非 3 次额外报警预算下，事后邻块校准最多找回 7/165 艘，原分为 3/165，预锁高召回点更多报。两种子分数包络的任意调权，上界仍为 48/165。相邻独立脉冲的双段确认在 6 艘双覆盖参考上未获得稳定收益。[邻块排名](research_round_20260925_global/sar_rd_goal_20261201/rd_area_tail_calibration/RESULT_ZH.md) · [两种子门控](research_round_20260925_global/sar_rd_goal_20261201/polar_envelope_gate/RESULT_ZH.md) · [分数上限](research_round_20260925_global/sar_rd_goal_20261201/rd_envelope_ceiling/RESULT_ZH.md) · [独立接收段](research_round_20260925_global/sar_rd_goal_20261201/interburst_persistence/RESULT_ZH.md)。

四月复现实测四相位均分在同一源阈值减少报警，533→248 保留原同 4/34 艘，十月 117→82 保留原同 2/14 艘。固定总量未改善召回。[四月均分](research_round_20260925_global/sar_rd_goal_20261201/april_simple_consensus/RESULT_ZH.md) · [十月均分](research_round_20260925_global/sar_rd_goal_20261201/october_phase_consensus/RESULT_ZH.md)。

两种同容量读出只用聚焦 SAR 训练，迁移到四月、十月 RD 后，加入交错采样一致性在固定总量下的命中没有增加，各自源阈还分别少找两艘和一艘。又以同次聚焦的局部方向排序辅助短训，八、九月同找 132 艘仅少 1 次额外报警，锁定阈值未获得收益。[聚焦源训练](research_round_20260925_global/sar_rd_goal_20261201/focused_source_consensus/RESULT_ZH.md) · [四月迁移](research_round_20260925_global/sar_rd_goal_20261201/april_source_readout/RESULT_ZH.md) · [十月迁移](research_round_20260925_global/sar_rd_goal_20261201/october_source_readout/RESULT_ZH.md) · [局部方向短训](research_round_20260925_global/sar_rd_goal_20261201/focused_local_rank_training/RESULT_ZH.md)。

在两次同次配准的真实船窗中，聚焦最亮格在 RD 5×5 窗的相对秩均明显高于邻海，同时精确峰位一致仅 10/30、3/14。[局部邻域排序证据](research_round_20260925_global/sar_rd_goal_20261201/scandinavia_peak_correspondence/RESULT_ZH.md)。

四月独立过境按同一方案复验，在 200 m 与两档报警预算各多匹配一艘，120 m 各少一艘，240 m 持平。十月四相位均值在原聚焦源阈值少报 35 次并保留原已关联两艘，固定报警总量未增命中。[四月复现](research_round_20260925_global/sar_rd_goal_20261201/april_staggered_cnn/RESULT_ZH.md) · [四相位一致性](research_round_20260925_global/sar_rd_goal_20261201/october_phase_consensus/RESULT_ZH.md)。

同一聚焦源 CNN 在十月的四个交错中心共同去重后，前 56 和 280 在 200 m 均由 1/14 提至 2/14，仍未达到工程工作点。对单点实测排序另复核，前 47,671 个报警才覆盖 12/14 艘。[交错中心 CNN](research_round_20260925_global/sar_rd_goal_20261201/october_staggered_cnn/RESULT_ZH.md) · [子点独立复算](research_round_20260925_global/sar_rd_goal_20261201/october_subcell_sampling/verification.json)。

十月实测 120 m 平均格复算后释放约 60 m 子点，200 m 内的全池覆盖从 5/14 艘增至 12/14，固定前 56、280 报警仍为 0/14、1/14。继续以同等预算评估改选峰、去重和背景尺度。[实测子点](research_round_20260925_global/sar_rd_goal_20261201/october_subcell_sampling/RESULT_ZH.md) · [粗格选峰](research_round_20260925_global/sar_rd_goal_20261201/october_external_proposal_order/RESULT_ZH.md) · [丹麦去重](research_round_20260925_global/sar_rd_goal_20261201/candidate_suppression_scale/EXTERNAL_ZH.md) · [固定 CNN 峰的背景尺度](research_round_20260925_global/sar_rd_goal_20261201/october_peak_scale_context/RESULT_ZH.md)。

完成沿轨／横轨中心六次短训、两种物理背景尺度与候选去重。西非原工作点同找回 132/165 艘时，原点／沿轨／横轨多报 370／414／403 次；两尺度重排减少至 355 次，但七月锁点多报 674 次。更密候选将一对一上限从 153 提到 158 艘，同召回未降低多报。在 200 m 下，丹麦十月现有经典与 CNN 候选并集至多匹配 9/14 艘。[中心训练](research_round_20260925_global/sar_rd_goal_20261201/track_axis_center_training/RESULT_ZH.md) · [海面背景尺度](research_round_20260925_global/sar_rd_goal_20261201/rd_local_scale_rank/RESULT_ZH.md) · [去重对照](research_round_20260925_global/sar_rd_goal_20261201/candidate_suppression_scale/RESULT_ZH.md) · [四航过瓶颈](research_round_20260925_global/sar_rd_goal_20261201/candidate_stage_audit/RESULT_ZH.md)。

同一批实测 RD 固定候选重新训练排序，在同找回 132/165 艘时，分组上尾训练把明确非船从 204 次减到 187 次，额外报警总数由 370 增至 481 次。三张细格尾迹的最低功率方向与位置不支持盲定位。[排序与原模型对照](research_round_20260925_global/sar_rd_goal_20261201/tail_candidate_ranking/RESULT_ZH.md) · [同过境尾迹对照](research_round_20260925_global/sar_rd_goal_20261201/finer_measured_wake/RESULT_ZH.md)。

在纽瓦克公开 HH 相位历史上复现几何对齐，实际水面 7.969 km²，RD 前 20 命中 0/6，聚焦命中 1/6。美国历史 AIS 及两种坐标区的独立核验已完成。十月共支撑复数图的 5,054 行冻结报警和 198 项匹配已全部复现。[纽瓦克实测](research_round_20260925_global/sar_rd_goal_20261201/newark_phase_history/RESULT_ZH.md) · [数据来源资格](research_round_20260925_global/sar_rd_goal_20261201/public_phase_catalogue_followup/RESULT_ZH.md) · [十月独立数值核验](research_round_20260925_global/sar_rd_goal_20261201/october_coherent_rd/independent_verify.json)。

另一次四月公开过境中，运动表观参考在固定96报警使经典由7/33增到10/33，CNN由2/33增到6/33。十月复数相干全海对照尚无稳定的真实地面定位收益；用已知速度对真实复回波显式试配，仅2/14严格胜过全部对照模板。[四月独立过境](research_round_20260925_global/sar_rd_goal_20261201/april_motion_diagnostic/RESULT_ZH.md) · [AIS误差](research_round_20260925_global/sar_rd_goal_20261201/ais_motion_uncertainty/RESULT_ZH.md) · [同海域复数重建](research_round_20260925_global/sar_rd_goal_20261201/october_coherent_rd/RESULT_ZH.md) · [实测相位诊断](research_round_20260925_global/sar_rd_goal_20261201/observed_motion_phase/RESULT_ZH.md)。

在十月真实轨道与脉冲时标上，和匀速船有同一瞬时距离/距离率的静止位置偏移中位 406 m；64 个脉冲内两者最大双程距离差中位 0.010 mm。[可辨识性检查](research_round_20260925_global/sar_rd_goal_20261201/single_pass_motion_identifiability/RESULT_ZH.md)。

十月丹麦原 56 个报警，以历史航迹的地面位置匹配 1/14；使用外部实测速度与精轨预测的静像表观位置后为 11/14，反号为 0/14。萨凡纳公开相位历史五窗平均提高水面局部对比相关，固定 RD 报警对两个可评分广播仍为 0/2。[运动位移诊断](research_round_20260925_global/sar_rd_goal_20261201/october_motion_diagnostic/RESULT_ZH.md) · [X 波段时间、参照和复算](research_round_20260925_global/sar_rd_goal_20261201/public_xband_phase_history/RESULT_ZH.md)。

首次从 X 波段公开港区 CPHD 实读差分 RD。同次聚焦 SAR 与正确方向 RD 在 6,388 个公示水面格的强度相关为 0.460，反向对照为 0.255。十月丹麦两个不同候选生成法的全部位置合并仍至多覆盖 10/14，低于 80% 需要的 12 艘。[X 波段同次观测](research_round_20260925_global/sar_rd_goal_20261201/phase_history_rd/RESULT_ZH.md) · [丹麦候选覆盖](research_round_20260925_global/sar_rd_goal_20261201/scandinavia_candidate_union/RESULT_ZH.md)。

芬兰加回 388.03 km² 边缘后新增两艘可评船，固定 286 个报警时 RD 命中 0/2，聚焦图命中 2/2。把当地海面波动纳入候选分数，四月丹麦同预算命中由 3/34 增到 5/34，十月保持 1/14。西非三个日期的多普勒偏移持续性未形成一致船型判据。[岸边准入](research_round_20260925_global/sar_rd_goal_20261201/finnish_edge_coverage/RESULT_ZH.md) · [原峰排名](research_round_20260925_global/sar_rd_goal_20261201/finnish_candidate_visibility/RESULT_ZH.md) · [跨航过对照](research_round_20260925_global/sar_rd_goal_20261201/scandinavia_candidate_context/RESULT_ZH.md) · [西非实测](research_round_20260925_global/sar_rd_goal_20261201/doppler_offset_persistence/RESULT_ZH.md)。

芬兰同次过境已完成整域冻结评估。完整段实搜 5,726.36 km²，有 6 座已核非船设施。计入部分段后有 1 艘可核货船，经典 RD 在前 71 个报警中找到，弱海面模型源阈值漏掉。[整域盲搜与准入](research_round_20260925_global/sar_rd_goal_20261201/finnish_full_water/RESULT_ZH.md) · [双输出训练](research_round_20260925_global/sar_rd_goal_20261201/coarse_three_class/RESULT_ZH.md) · [挪威多普勒漂移补偿](research_round_20260925_global/sar_rd_goal_20261201/norway_doppler_drift/RESULT_ZH.md)。

芬兰独立按面积选择的 1,409.72 km² 有实际 RD 海格，源阈值报警 3 次，内区的可用同步广播与已知风机均为零；继续按全部可观测海面评估，单段召回和真误报保持未评分。[先选海域的盲评](research_round_20260925_global/sar_rd_goal_20261201/finnish_independent_sea/RESULT_ZH.md) · [同次民船与固定设施来源](research_round_20260925_global/sar_rd_goal_20261201/independent_public_coastal_pairs/RESULT_ZH.md) · [全水域的预置规则](research_round_20260925_global/sar_rd_goal_20261201/finnish_full_water/PROTOCOL_ZH.md)。

挪威在同一海面同一时窗中心比较 64 与 128 脉冲，更细的频格没有增加前 32 个 RD 报警的航迹命中。芬兰另一次公开 VV 采集已独立锁定海域并生成实测局部谱。[脉冲窗对照](research_round_20260925_global/sar_rd_goal_20261201/norway_aperture_compare/RESULT_ZH.md) · [芬兰公开雷达来源及盲选区](research_round_20260925_global/sar_rd_goal_20261201/finnish_independent_sea/SELECTION_ZH.md)。

在 641.60 km² 同次挪威实测海域，4 条独立广播航迹可评分。RD 源模型前 32 个报警命中 0/4，同期聚焦局部对比前 6 个命中 2/4。加入弱海面后 RD 的报警减少 2,021 次，源阈值下的命中由 2/4 降为 0/4。[信号与搜索图解](research_round_20260925_global/sar_rd_goal_20261201/norway_focused_cnn/RESULT_ZH.md) · [实测海域和信号几何](research_round_20260925_global/sar_rd_goal_20261201/norway_rd_search/RESULT_ZH.md) · [等预算训练](research_round_20260925_global/sar_rd_goal_20261201/coarse_sea_training/RESULT_ZH.md)。

挪威海域找到四次新的公开复数采集，两次已经重建同链 RD。2024-03-11 取得四个满足 30 秒双侧时间条件的匿名航迹参考，静态船型与同时刻独立渔船确认均为空。[雷达与参考覆盖](research_round_20260925_global/sar_rd_goal_20261201/north_atlantic_source_check/RESULT_ZH.md) · [渔业和科研导航核验](research_round_20260925_global/sar_rd_goal_20261201/norway_vessel_references/RESULT_ZH.md)。

从三个独立母产品实读 35 对聚焦与距压数据，同波束可作错图对照的 33 对均为陆地。核验了共享的距离向亮暗与剩余卷积信息，并另查两日海域的独立船载、海面与监管记录。[外部观测](research_round_20260925_global/sar_rd_goal_20261201/external_range_pair/RESULT_ZH.md) · [亮度基准](research_round_20260925_global/sar_rd_goal_20261201/range_profile_control/RESULT_ZH.md) · [独立资料覆盖](research_round_20260925_global/sar_rd_goal_20261201/public_identity_evidence/RESULT_ZH.md)

**471 对真实聚焦 SAR／RD 训练的共同特征空间**在三个保留日期都能预测同一距离带。整片海面同检 132 艘时，地面基准额外报 370 次，跨域模型 413 次，预算 3 次。[两种评价的实测对照图](research_round_20260925_global/sar_rd_goal_20261201/native_rd_band_alignment/RESULT_ZH.md) · [只用同图船与非船比较](research_round_20260925_global/sar_rd_goal_20261201/native_rd_within_band_training/RESULT_ZH.md) · [从整图到 13 个距离带的理论上限](research_round_20260925_global/sar_rd_goal_20261201/range_band_order_limit/RESULT_ZH.md)

逐图只改一个分数时，后两日同检 132/165 艘即使理想选阈仍至少多报 23 次，预算 3 次。将历史非船过滤缩至候选附近后，10 张曾漏掉的混合图有 9 张重新报出候选，其中 7 张的峰靠近已知船。另用等预算训练分开核对中央与周边。 [逐图上限](research_round_20260925_global/sar_rd_goal_20261201/chart_order_limit/RESULT_ZH.md) · [混合图里的船](research_round_20260925_global/sar_rd_goal_20261201/local_history_presence/RESULT_ZH.md) · [中央与周边](research_round_20260925_global/sar_rd_goal_20261201/central_rd_transfer/RESULT_ZH.md)

<details><summary>本阶段各项数据、模型和对照实验</summary>

同一聚焦模型不改阈值，在新 133 张多对象原生 RD 图中只检出 57/88 张有船图；174 张经两套岸线确认的全海无登记窗中有 170 张报船。整图分类分数加入地面候选后，80% 召回处额外报警从 370 增到 996；无标签亮度分布对齐也没有减少未登记海面的图级报警。[裁片构成外推试验](research_round_20260925_global/sar_rd_goal_20261201/historical_site_replay/CHIP_MIX_ZH.md) · [两级整海面验证](research_round_20260925_global/sar_rd_goal_20261201/native_rd_chart_rerank/RESULT_ZH.md) · [两域分位映射](research_round_20260925_global/sar_rd_goal_20261201/native_rd_marginal_transfer/RESULT_ZH.md)。

只用聚焦 SAR 训练的模型在 154 张已选的原生 RD 单对象裁片中，结合公开图幅历史检出 90/102 艘，错判 10/52 个非船；只看像素错判 41 个，只查图幅也能取得 89.5% 查准率。该结果是有地理辅助的裁片分类。四段慢时间 18 次训练、真实海区与岸距对照均已完成。[裁片对照、推理和逐日结果](research_round_20260925_global/sar_rd_goal_20261201/historical_site_replay/CROP_RESULT_ZH.md) · [四段原生 RD](research_round_20260925_global/sar_rd_goal_20261201/native_rd_time_views/RESULT_ZH.md) · [岸距](research_round_20260925_global/sar_rd_goal_20261201/coastal_working_point/RESULT_ZH.md) · [实际海域](research_round_20260925_global/sar_rd_goal_20261201/historical_chart_validity/RESULT_ZH.md)。

五次历史航过的标签在两日 3,207.90 km² 海面上把额外报警从 631 降到 479，仍检出 135/165 艘。即使允许完美修改早期记录 200 m 内的报告，只要区外候选和分数固定，达到 80% 召回时仍至少多报 92 次，预算为 3 次。另已核对两期真实历史影像，并完成按地点控制重复的 36 次原生裁片训练。[回顾性整海面试验与上限](research_round_20260925_global/sar_rd_goal_20261201/historical_site_replay/RESULT_ZH.md) · [影像亮峰与覆盖](research_round_20260925_global/sar_rd_goal_20261201/historical_image_repeat/RESULT_ZH.md) · [训练地理偏差](research_round_20260925_global/sar_rd_goal_20261201/geo_balanced_native/RESULT_ZH.md)。

[本轮简报与数据入口](research_round_20260925_global/sar_rd_goal_20261201/PAIRED_RD_BRIEF_ZH.md) · [大规模 SAR 预训练的受控对照](research_round_20260925_global/sar_rd_goal_20261201/dense_ssl_probe/RESULT_ZH.md) · [独立地理子域整片搜索](research_round_20260925_global/sar_rd_goal_20261201/paired_rd_external_water/RESULT_ZH.md) · [成像前复相干与身份的配对观察](research_round_20260925_global/sar_rd_goal_20261201/matched_complex_observations/RESULT_ZH.md)。

从公开实测回波到模型分数均可回放。使用聚焦 SAR 训练并冻结门槛直接读原生二维 RD，298 张单例源训练在后日 154 张裁片上找到 60/102 个船参考、错判 18/52 个非船；471 张聚焦训练窗为 30/102、错判 4/52。单文件模型可读公开距压复数或原生线性 RD 功率，154 个后日分类结果逐窗重现。独立配准未支持把聚焦图斜距列直接当成原生 RD 定位真值。整片海面检测的工程目标尚未达到，三次正式确认过境未评分。[通俗解读](research_round_20260925_global/sar_rd_goal_20261201/NATIVE_RD_GUIDE_ZH.md) · [可运行模型](research_round_20260925_global/sar_rd_goal_20261201/native_rd_predict/README_ZH.md) · [真实扩大聚焦训练集](research_round_20260925_global/sar_rd_goal_20261201/native_rd_bag_sar_transfer/RESULT_ZH.md) · [实测工作点图](research_round_20260925_global/sar_rd_goal_20261201/native_rd_operating_points/RESULT_ZH.md) · [成像前检测综述](research_round_20260925_global/sar_rd_goal_20261201/NATIVE_RD_PRIOR_WORK_ZH.md) · [原生定位标签核验](research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_localization/RESULT_ZH.md)。

<details><summary>历次实测、数据与专题核验</summary>

在同一批 531 对原生二维 RD 和聚焦 SAR 上验证了大规模聚焦预训练、实测双极化、相对相位与多物体弱标签。真双极化 MoCo 骨干使用聚焦标签直接迁移的整体 AUC 为 0.636，同日同子波束为 0.496。添加 173 张有可靠存在性标签的早期 RD 裁片，同一后日 102 船 / 52 明确非船上，冻结门槛从命中 57、错判 13 变为命中 59、错判 12。工程目标仍未达成。[一页说明及数据源](research_round_20260925_global/sar_rd_goal_20261201/NATIVE_RD_GUIDE_ZH.md) · [分路线结果图](research_round_20260925_global/sar_rd_goal_20261201/native_rd_operating_points/RESULT_ZH.md) · [公开预训练和双极化](research_round_20260925_global/sar_rd_goal_20261201/native_rd_dual_polar_probe/RESULT_ZH.md) · [扩大实际训练集](research_round_20260925_global/sar_rd_goal_20261201/native_rd_bag_expansion/RESULT_ZH.md) · [相位读出](research_round_20260925_global/sar_rd_goal_20261201/native_rd_phase_readout/RESULT_ZH.md)。

已把聚焦 SAR 训练的模型直接用于完整实测的斜距 × 方位多普勒二维功率图。531 对单例按日期分开后，三日 102 个船、52 个非船上，沿用聚焦门槛找到 60 艘、误判 18 个非船；用 RD 标签训练的卷积模型找到 57 艘、误判 13 个非船，多普勒频带加权找到 84 艘、误判 30 个非船。按日期、子波束和地理间隔的控制结果分别披露。这是给定原生 RD 裁片的分类；原有覆盖海面搜索工程目标仍未达成。[原生迁移](research_round_20260925_global/sar_rd_goal_20261201/native_rd_focus_transfer/RESULT_ZH.md) · [图与所有阈值](research_round_20260925_global/sar_rd_goal_20261201/native_rd_operating_points/RESULT_ZH.md) · [原生 RD 对照](research_round_20260925_global/sar_rd_goal_20261201/native_rd_range_pool/RESULT_ZH.md) · [定位限制](research_round_20260925_global/sar_rd_goal_20261201/native_rd_shift_audit/RESULT_ZH.md) · [先例与指标辨析](research_round_20260925_global/sar_rd_goal_20261201/NATIVE_RD_PRIOR_WORK_ZH.md)。

共同空间在 8 月、9 月的同类首选检索分别为 61.3%、49.3%；直接逐像元比较为 77.0%、9.2%。同时避开两个七月训练海域和五个早期配对日期的训练中心 2.1 km 后，留下 403.44 km²、31 个船参考，冻结门槛下共同空间检出 26 个、额外报警 56 次，原模型为 26 个、59 次。改变外围配对或保证全部身份标签反传均未稳定消除明确非船，预设工程目标尚未达成。[主要结果与图解](research_round_20260925_global/sar_rd_goal_20261201/paired_semantic_space/RESULT_ZH.md) · [直接像元基准](research_round_20260925_global/sar_rd_goal_20261201/raw_pair_retrieval/RESULT_ZH.md) · [地理复核](research_round_20260925_global/sar_rd_goal_20261201/paired_embedding_geography/RESULT_ZH.md) · [外围配对](research_round_20260925_global/sar_rd_goal_20261201/foreground_pair_training/RESULT_ZH.md) · [身份训练](research_round_20260925_global/sar_rd_goal_20261201/covered_identity_detector/RESULT_ZH.md) · [新增公开来源](research_round_20260925_global/sar_rd_goal_20261201/semantic_source_intake/README_ZH.md)。

用五个早期日期的真实配对训练 24 维共同表示。八月与九月在同日同类候选中找回自己聚焦窗的首选命中率为 59%–63% 和 46.7%–52.0%，遮掉正中 160 m 后仍保留大部分对应信息。两次过境在七月锁定门槛下找回与原检测器完全相同的 136/165 个船参考，额外报警从 631 降到 608 次，同检 132 时为 377 对 370 次。两个日期海域预算为 3 次，正式确认过境未评分。[共同特征空间与整片评分](research_round_20260925_global/sar_rd_goal_20261201/paired_semantic_space/RESULT_ZH.md) · [亮核形状和覆盖](research_round_20260925_global/sar_rd_goal_20261201/reference_appearance_pairs/RESULT_ZH.md)。

两次公开历史过境中，原 RD 网络与同次聚焦教师在七月冻结高召回点共同找到 128/165 个船事件，也共同错报 183–192 个明确非船事件。只要原模型 210 次明确非船报警按现有参考归属成立，即使把其余所有报警都算对，在这个门槛的查准率也至多为 73.4%。同样找到 132 艘时，原模型、正确配对的聚焦教师指导、九频格谱形读出和同日邻近峰读出分别多报 370、372、889、771 次。谱形和邻域实验各有同容量对照及窗口支持统计。三个正式确认过境仍未评分。[判断矩阵](research_round_20260925_global/sar_rd_goal_20261201/focused_rd_agreement/RESULT_ZH.md) · [一格 RD 功率怎样形成、保留谱形的实测结果](research_round_20260925_global/sar_rd_goal_20261201/READ_ONE_RD_PIXEL_ZH.md) · [配对训练与查准上界](research_round_20260925_global/sar_rd_goal_20261201/paired_dense_teacher/RESULT_ZH.md) · [谱形对照](research_round_20260925_global/sar_rd_goal_20261201/azimuth_shape_transfer/RESULT_ZH.md) · [同日邻域](research_round_20260925_global/sar_rd_goal_20261201/within_scene_context/RESULT_ZH.md)。

整片检测器在地面格上读取两个极化的局部 RD 功率投影，14 份作者距压复数裁片已逐级复算。在后两次历史过境，原 RD 网络与同次聚焦教师在七月锁定的高召回点共同找到 128/165 个船事件，也共同把 183–192 个不同的明确非船事件报成船。正确配对的聚焦教师指导 RD 训练时，同样找到 132 艘需要多报 372 次，打乱教师为 368 次。工程目标尚未达到，三次正式确认过境仍未评分。[从回波读懂一个像元](research_round_20260925_global/sar_rd_goal_20261201/READ_ONE_RD_PIXEL_ZH.md) · [配对训练](research_round_20260925_global/sar_rd_goal_20261201/paired_dense_teacher/RESULT_ZH.md) · [同一物体的错误重叠](research_round_20260925_global/sar_rd_goal_20261201/focused_rd_agreement/RESULT_ZH.md) · [标注来源](research_round_20260925_global/sar_rd_goal_20261201/manual_review_coverage/RESULT_ZH.md)。

公开聚焦 SAR 的船舶身份分可部分迁移到同链 RD。在两次历史开发过境，只用七月选择轻融合强度，两路检出同样的 136/165 艘，基准多报从 631 降至 618 次，全部净差在 9 月。把公开设施图用作额外负样本，与同档案同数量噪声对照，同样找回 132 艘时分别多报 492 和 370 次。原检测器近岸和外海每千平方公里基准多报分别为 867.8、130.2 次，未匹配报警仍缺同期身份判读。两日期域内预算为 3 次，工程目标尚未达到，三次原定正式确认过境未评分。[一页研究简报](research_round_20260925_global/sar_rd_goal_20261201/PAIRED_RD_BRIEF_ZH.md) · [图解](research_round_20260925_global/sar_rd_goal_20261201/identity_transfer_figure/README_ZH.md) · [融合校准](research_round_20260925_global/sar_rd_goal_20261201/focused_calibrated_fusion/RESULT_ZH.md) · [公开设施监督](research_round_20260925_global/sar_rd_goal_20261201/gfw_facility_control/RESULT_ZH.md) · [近岸与外海](research_round_20260925_global/sar_rd_goal_20261201/coastal_scope_density/RESULT_ZH.md)。

在七月 1,064 对真实聚焦 SAR／RD 训练窗上比较正确位置的聚焦教师和窗内乱序。后两日同样找到 132/165 艘时，两路分别产生 372、368 次基准额外报警，纯标签为 370 次。公开参考中 225/226 个明确非船有人工参与发现，原作者的文件质量筛选未提供逐个物体的身份复判。[整海面配对训练](research_round_20260925_global/sar_rd_goal_20261201/paired_dense_teacher/RESULT_ZH.md) · [复数谱形实测](research_round_20260925_global/sar_rd_goal_20261201/azimuth_spectrum_observability/RESULT_ZH.md) · [人工参考覆盖](research_round_20260925_global/sar_rd_goal_20261201/manual_review_coverage/RESULT_ZH.md)。

九日聚焦 SAR 学到的船舶身份特征直接用于同链 RD，在完整窗内 82 个船和 120 个明确非船报警上的 AUROC 为 0.662，同景打乱训练标签后为 0.521。搜索全部 3,207.90 km²、同样找回 132/165 艘时，原检测器多报 370 次，加入真实源身份分后多报 471 次。另一组在实际报警位置训练的功率模型按七月冻结阈值找到 133 艘、多报 570 次，工程面积预算为 3 次。三个正式确认过境仍未评分。[分类和搜索对照图](research_round_20260925_global/sar_rd_goal_20261201/identity_transfer_figure/README_ZH.md) · [整海面迁移](research_round_20260925_global/sar_rd_goal_20261201/focused_identity_full_sea/RESULT_ZH.md) · [训练位置对照](research_round_20260925_global/sar_rd_goal_20261201/peak_aligned_identity/RESULT_ZH.md) · [三种公开非船监督](research_round_20260925_global/sar_rd_goal_20261201/external_nonship_sources/RESULT_ZH.md)。

在同一组七月已知物体外，增加高分或随机未关联海面峰后，同样检出 132/165 时，未匹配报警从 560 次降至 382 或 311 次，明确非船报警从 162 次增至 181 次；三路总量仍高于原检测器，未知海面身份保留。[弱背景等量对照](research_round_20260925_global/sar_rd_goal_20261201/candidate_background_control/RESULT_ZH.md)。

实测两次后续过境共 165 艘、3,207.90 km²。同位置双极化小模型在七月冻结的高召回阈值下找到 136 艘，多报 631 次，其中 210 次关联明确非船。大规模 SAR 预训练早层在事后找到同样 132 艘的比较中，相对固定随机早层把多报从 752 降至 476 次，覆盖全部阈值的平均精度则从 0.384 降至 0.301。与训练地理隔离的 410.92 km² 子域中，冻结高召回阈值的双极化小模型检出 27/32、多报 59 次。三个正式确认过境仍未评分，工程目标尚未达到。

同样找到 132/165 艘时，真实与打乱身份监督分别有 204、203 次报警匹配到明确非船。固定原候选只改身份排序，两种监督均为 204 次。原两日 164 个可用非船训练事件中，两种子合计实际见过 87 个。[双头训练](research_round_20260925_global/sar_rd_goal_20261201/dense_identity_heads/RESULT_ZH.md) · [固定候选](research_round_20260925_global/sar_rd_goal_20261201/fixed_candidates_identity/RESULT_ZH.md) · [训练曝光](research_round_20260925_global/sar_rd_goal_20261201/identity_exposure_audit/RESULT_ZH.md)。

让单独分类器覆盖七月全部 317 个已知船和非船后，后两日在等召回处多报 369 次，原检测器 370 次。对同样 124 个船和 195 个非船，功率身份分在标注中心与实际检测峰的 AUROC 分别为 0.679、0.582。[全参考标签训练](research_round_20260925_global/sar_rd_goal_20261201/all_reference_identity/RESULT_ZH.md) · [同物体两种读取位置](research_round_20260925_global/sar_rd_goal_20261201/identity_center_peak/RESULT_ZH.md)。

固定七月高召回阈值，八、九月实测 3,207.90 km²、165 艘。单通道找到 139 艘、基准多报 1,224 次；同位置双通道找到 136 艘、多报 631 次，面积预算为 3 次。逐日等召回对照方向相反，工程目标尚未达到。[两种工作点的图解](research_round_20260925_global/sar_rd_goal_20261201/paired_rd_figure/README_ZH.md) · [双通道训练](research_round_20260925_global/sar_rd_goal_20261201/dense_polar_channels/RESULT_ZH.md) · [船长与缺失参考](research_round_20260925_global/sar_rd_goal_20261201/length_recall_audit/RESULT_ZH.md)。

同位置双极化采用相同模型和训练窗，正确聚焦船中心、随机初值在两个后日合计找到 132 艘时多报 370、380 次；单个日期未重现这 10 次差异。[正确、错置与随机源起点](research_round_20260925_global/sar_rd_goal_20261201/dual_source_control/RESULT_ZH.md)。

加入第二次早日 RD 过境、匹配每批船中心数量后，后两日实际海域累计 3,207.90 km²。随机初值模型按事后共同阈值检出 132/165 时多报 361 次；使用早日冻结高召回阈值时为 140/165，多报 1,151 次。联合目标仍未达到，正式确认集未评分。[双日期训练与独立地理子域](research_round_20260925_global/sar_rd_goal_20261201/multidate_dense_control/RESULT_ZH.md) · [三月原始父数据的入场状态](research_round_20260925_global/sar_rd_goal_20261201/march_raw_intake/README.md)。

工程目标要求在同一个工作点查准率≥90%、召回率≥80%、每 1,000 km² 实搜海面至多一次虚假报警。开发三次过境 324 艘、6,706.78 km²，严格点用早期非船筛查后为 39 艘、4 个基准误报；宽松学生为 305 艘、5,704 个基准误报。三次原定最终确认采集仍未评分。[严格点](research_round_20260925_global/sar_rd_goal_20261201/historical_revisit/RESULT_ZH.md) · [宽松点](research_round_20260925_global/sar_rd_goal_20261201/unlabelled_cutoff/RESULT_ZH.md) · [完整公开配对数据的入场条件](research_round_20260925_global/sar_rd_goal_20261201/public_pair_extension/RESULT_ZH.md)。

两次独立丹麦过境中，同一报警密度上限下，仅用聚焦对象训练、加入弱海面训练、局部强度三种方法读取真实 RD，四月 VH 为 1/34、2/34、7/34，十月 VV 为 1/14、1/14、0/14。报警身份未普查。十月全部 34,095 个去重 RD 强度候选最多匹配 5/14 个参考。[两次实测对比图](research_round_20260925_global/sar_rd_goal_20261201/oct_two_pass_figure/README_ZH.md) · [十月 15 个工作点](research_round_20260925_global/sar_rd_goal_20261201/october_reference_scoring/RESULT_ZH.md) · [候选覆盖诊断](research_round_20260925_global/sar_rd_goal_20261201/october_candidate_coverage/RESULT_ZH.md) · [其他国家历史海事数据覆盖](research_round_20260925_global/sar_rd_goal_20261201/alternative_reference_coverage/RESULT_ZH.md)。

另一套公开 OSSDD 聚焦 SAR 训练的 CNN，在 203 个开发 RD 候选中找到 84/104 个参考船、把 83/99 个明确非船判为船。相同复数回波的四段功率合并在两日期产生方向不同的分类变化。[作者档案实读审计](research_round_20260925_global/sar_rd_goal_20261201/ossdd_source/RESULT_ZH.md) · [同候选域转换与负类](research_round_20260925_global/sar_rd_goal_20261201/ossdd_source_transfer/RESULT_ZH.md) · [相干与四段功率的等预算训练](research_round_20260925_global/sar_rd_goal_20261201/subaperture_comparison/RESULT_ZH.md)。

独立海面雷达 KuRALS 同日两段共 203 帧，提供实测 RD 和谱区标签。39 个已知窗口的少量标注训练改善排序，四种预算与方向组合中未见 SAR 初始化优势。[原始数据](research_round_20260925_global/sar_rd_goal_20261201/marine_public_rd/RESULT_ZH.md) · [实测窗口适配](research_round_20260925_global/sar_rd_goal_20261201/marine_public_rd/window_adaptation/RESULTS_ZH.md)。

两次独立过境合计，三种 RD 工作点的全海面召回上限为 76.77% 至 78.76%。在 174 个已知候选上用 RD 做小规模适配，后两日的候选排序改善，固定阈值下仍有 44 个明确非船被报为船。[上限计算](research_round_20260925_global/sar_rd_goal_20261201/two_pass_feasibility/RESULT_ZH.md) · [早期标签适配](research_round_20260925_global/sar_rd_goal_20261201/ossdd_adaptation/RESULT_ZH.md) · [局部亮点怎样落到盲搜候选](research_round_20260925_global/sar_rd_goal_20261201/october_focus_scale/RESULT_ZH.md) · [七月整片海面选点对照](research_round_20260925_global/sar_rd_goal_20261201/proposal_order/RESULT_ZH.md) · [源母产品与确认集独立性](research_round_20260925_global/sar_rd_goal_20261201/ossdd_source_registry/RESULT_ZH.md)。

整幅公开 SAR 船中心训练后，7 月 24 日在 3,225.21 km² 真实 RD 与同景聚焦海面均找到 88/153 艘，共同命中 75 艘，各有 13 艘独有。两路分别有 93 与 37 个基准额外报告。另核清早期模型 990 次明确非船警报来自 122 处。[跨域定位模型与聚合图](research_round_20260925_global/sar_rd_goal_20261201/ossdd_dense_detector/RESULT_ZH.md) · [重复非船的实体位置计数](research_round_20260925_global/sar_rd_goal_20261201/nonship_event_audit/RESULT_ZH.md)。

7 月 24 日 16 选 1 对应海面检索为 23.75%，亮度对照 15.74%、随机期望 6.25%。12 次早日训练和整片海域回放显示，达到 80% 召回所需的最少基准额外报告仍为 173 个，本域只允许 3 个。[同地特征比较](research_round_20260925_global/sar_rd_goal_20261201/paired_feature_space/RESULT_ZH.md) · [整域 RD 适配](research_round_20260925_global/sar_rd_goal_20261201/ossdd_dense_adaptation/RESULT_ZH.md) · [框候选的实测窗口评分](research_round_20260925_global/sar_rd_goal_20261201/full_scene_adapted_rerank/RESULT_ZH.md) · [新公开参考覆盖](research_round_20260925_global/sar_rd_goal_20261201/channel_independent_sources/README.md)。

七月规则冻结后，在丹麦四月、十月的 120 m 格上，同位置首选分别为 12/128 与 12/80（16 选 1）。统一投影并用第二投影重算，四月已有实测海域内有 3 幅 UEIKAP 尾迹裁片，此前的零交集已更正。[外部地理配对检验](research_round_20260925_global/sar_rd_goal_20261201/paired_feature_external/RESULT_ZH.md) · [公开标签交集更正](research_round_20260925_global/sar_rd_goal_20261201/channel_independent_sources/README.md)。

三幅公开成对尾迹裁片（合计 43.48 km²）有真实接收与距离采样支持，尾迹约 1.71 km²。实测 RD 的尾迹中心区域并非在三幅图中一致偏暗。[采样核实](research_round_20260925_global/sar_rd_goal_20261201/ueikap_signal_coverage/README.md) · [尾迹可见性](research_round_20260925_global/sar_rd_goal_20261201/ueikap_wake_visibility/RESULT_ZH.md)。

7 月 24 日的七条路线各自达到八成召回时，至少 82 处作者 HIGH 非船被全部报出。改变早日非船训练惩罚的同预算重训未稳定解决该差距。[实体误报下界](research_round_20260925_global/sar_rd_goal_20261201/dense_error_floor/RESULT_ZH.md) · [匹配海面对照](research_round_20260925_global/sar_rd_goal_20261201/dense_hard_background/RESULT_ZH.md) · [参考来源核验](research_round_20260925_global/sar_rd_goal_20261201/reference_provenance_audit/README.md)。

对八月和九月 488 张注册裁片回放七月模型，实搜 3,207.90 km²。三条主路线在同一阈值合计找到 132/165 个参考船观测时，最少多报 383 次，其中 208 次关联明确非船，累计预算为 3 次。[两个后续日期的结果及复算图](research_round_20260925_global/sar_rd_goal_20261201/dense_later_replay/RESULT_ZH.md)。

</details>

</details>
<!-- END_SAR_RD_GOAL_20261201 -->

<!-- U57_U60_ACTUAL_20261021_01 -->



## 当前状态（2026-11-26）

- [NORA 续作修订 02 与逐图核验](research_round_20260925_global/paper_boundary_refinement_20261120/design/CONTINUATION_AUDIT_20261126_02.md)：全文主线、五张核心方法图和正负案例图注已修订；正文 13 页，公开补材 26 页。保留实验表体、公式、证据范围和 Umbra 待评分状态。



- [现行 NORA 论文与图件续作交接](research_round_20260925_global/paper_boundary_refinement_20261120/NORA_CONTINUATION_20261126.md)。汇总三条问题与方法、主稿和补材、实测结论、图源、研究历史及后续验收。



- [NORA 精简正文与独立补充材料](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。正文至结论 12 页，含参考文献 13 页。保留核心方法、等预算对照及真实案例的证据线，补充材料保留扩展稿的 15 张数据表及完整复现细节。引言与相关工作围绕三个技术问题对应展开，方法和图件统一采用 GT 多边形、轮廓或掩膜等对象名称。



- [NORA 整体架构与 ROH 网络层图](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。新版图 3 展示完整接口，图 6 展开逐端点打分头。十页方法图册可逐元素编辑。



- [NORA 引言与相关工作扩写](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。引言展开 SAR 船体边界问题，相关工作比较已有路线和 NORA 接续点，证据移至实验章节。



- [NORA 九幅新方法图及完整稿](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。同一 SAR 裁片串起场景、原生像元与写回。新增偏移、读出、ROH 和交并比解释图。



- [GLDet 精读与 NORA 全部插图重绘](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。五张方法图分别展示整体、ROH 和写入控制，定性对照沿用原有实测。公开图和构图、证据索引随稿更新。



- [NORA 稿件统一 ROH 模块简称](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。摘要定义残差占据率头，正文、图表和投稿摘要统一采用 ROH。原始实验编号可从复现索引定位。



- [NORA 新版完整稿](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。标题采用方法简称与全称，核心限距对照提前。正文以拟合数和效果区间交代重复，精确实验编号留在复现索引。



- [TGRS 全文终审稿与题注精简](research_round_20260925_global/paper_boundary_refinement_20261120/design/PROSE_FINAL_REVIEW_20261126.md)。重写完整英文稿，压缩图表说明，保留原公式、数据表、失败结果及前瞻外测状态。



- [完整研究设计与 CVPR 图件修订](research_round_20260925_global/paper_boundary_refinement_20261120/design/DESIGN_RATIONALE_ZH.md)。完整稿的方法图、定性对照、定量结果与消融图全部修订，公开版含 16 张可编辑矢量图；本机作者审阅版含真实 SAR 叠图。



- [TGRS 完整稿与图件索引](research_round_20260925_global/paper_boundary_refinement_20261120/COMPLETE_MANUSCRIPT.md)。25 页 IEEE 双栏，补回独立选点、限距重配、动态吸引力、Phoenix 和 SegRefiner 的实测定性对照，并保留全部量化和消融证据。



- [DEV705 最小累计平方距离见证实测](research_round_20260925_global/code/DEV705_MIN_CUMULATIVE_WITNESS_20261126/ACTUAL.md)。无标注覆盖 36 个候选、19 个来源前缀。作者参考评分仅改变 1,461 个固定匹配中的一艘，低于预锁覆盖门。相对限距重配的 mask AP 变化 −0.001385 点，两阶段自然退出并通过回执核验，按协议结束该分支。



- [TGRS 英文主稿与作者交接](research_round_20260925_global/paper_boundary_refinement_20261120/submission_20261126/AUTHOR_HANDOFF_ZH.md)。新版 10 页，已核对 HRSID 官方训练分母、限距和单像元结果及复现条件。英文投稿信已备。交接方在 21 个候选入口未发现精确名称的 Umbra 回件，正式前瞻评分与期刊投稿尚未执行。



- [研究交接与续研入口（2026-11-26）](research_round_20260925_global/SAR_SEAL_RESEARCH_HANDOFF_20261126.md)。含原研究目标、历史版本、已核验效用与失败、前瞻外测及复现入口。



- PSeg-SSDD 的 232 图已完成冻结 D-FINE 学习占据率的等预算限距对照。独立选点相对限距重配 +0.021 mask AP、+0.069 连续 IoU［0.030, 0.109］点，未过 +0.30 AP 门槛。使用同图两套作者参考，固定全船体栅格 IoU 的对应差值为 PSeg +0.040 点、SPSD −0.007 点，两参考差为 −0.047［−0.088, −0.007］点。两套参考含各自原生匹配，采集范围相同。 [实际评分与复现](research_round_20260925_global/code/PSEG232_DFINE_COMMON_CAP_20261126/ACTUAL_SCORE.md)



- D-FINE E24 已完成同一 74 图保留集的冻结等预算强对照。同一 D-FINE 候选、占据率头和逐候选增删数下，独立选点相对限距重配 +0.344 mask AP、+0.133 连续 IoU［0.018, 0.251］点，42 个有效改动覆盖 11 个传感器日期块。D-FINE 与 RF-DETR 两套流程在同一队列均达到相应判据。一像元 Boundary IoU 的进一步收益仍不确定。 [完整实测和复现](research_round_20260925_global/code/DFINE_RSDD74_COMMON_CAP_20261126/ACTUAL.md)



- Instance-RSDD 74 图同预算、同位移上限的两评分头交叉验证已完成。PointRend 上独立选点相对限距重配 +0.095 mask AP、−0.037 连续 IoU［−0.172, 0.086］点，覆盖达标，未过效用门槛。原占据率头的 +0.479 AP、+0.116 IoU 复现。两评分头的连续 IoU 交互为 +0.153［−0.008, 0.339］点，完整保留集差异仍不确定。 [实测、复现和可编辑图](research_round_20260925_global/code/RSDD74_POINTREND_COMMON_CAP_20261126/SCORE_ACTUAL.md)



- 在 SAR-SSP 历史验证集上以同一冻结点头和逐候选总编辑数检验短轴方差上限。相对原自由分配，短轴约束 +0.133 mask AP、+0.143 固定匹配 IoU［−0.185, 0.487］点，误分 −1.105、漏分 +0.597 个参考面积百分点。相对等量分配为 −0.006 AP、−0.070 IoU；相对同规模面积和长轴对照的 IoU 区间均跨零。没有通过实用或方向特异性判据。 [实测、阈值与复现](research_round_20260925_global/code/SAR_SSP_TRANSVERSE_QUOTA_20261126/SCORE_ACTUAL.md)



- 74 图历史保留集已补做一像元 Boundary IoU 强对照。逐候选增删数不变时，限距重配相对距离优先增加 +0.735 点［0.207, 1.243］，独立选点相对限距重配为 −0.034 点［−0.373, 0.278］。改用传感器日期块和两像元宽度结论一致。独立选点相对限距重配此前的 +0.479 mask AP 和 +0.116 连续面积 IoU 对应其他指标。 [实测及可编辑图](research_round_20260925_global/code/RSDD74_BOUNDED_BOUNDARY_20261126/ACTUAL.md)



- 完成 10 页英文审阅稿统稿。更新原生边界限距匹配、定量口径和定性失败解释，新增可编辑三路同预算方法图。四张量化表的数据保持已核验版本。两批 Umbra 前瞻评价等待独立轮廓回传。[正文 PDF](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement_main.pdf) · [证据索引](research_round_20260925_global/TGRS_MANUSCRIPT_EVIDENCE_20261123.md)



- 在 HRSID FIT109 上完成分侧排序损失的三种子、五折同预算训练，合计 30 次拟合，逐候选增删数保持一致。排序损失相对同配方 BCE 为 +0.074 mask AP、+0.013 固定匹配连续 IoU［−0.007, 0.033］点，相对历史独立选点为 +0.066 AP、+0.025 IoU［−0.013, 0.059］点。两项均未通过 +0.30 AP 与几何区间的联合判据，维持原方法。原检测器见过该源域图像，只有点头按组留出。 [实测与复现](research_round_20260925_global/code/FIT109_SIGNED_RANK_LOSS_20261126/SCORE_ACTUAL.md)



- SRNet 末级回贴面积积分与原生网格平滑完成同预算对照。面积积分相对原方法 −0.163 AP、+0.008 连续 IoU［−0.016, 0.032］，与平滑对照 AP 相同。候选选点确有改变，未达到改进阈值。复核同时更正了旧 SRNet 表格的小目标 AP 显示。[实测、积分代码及更正记录](research_round_20260925_global/code/SRNET_RSDD74_PIXEL_INTEGRAL_20261126/ACTUAL.md)



- SRNet 在原 74 图的可写点未触及先验截断。完整分数较仅用先验 +0.192 连续 IoU［0.091, 0.290］、+0.045 AP。去掉直接先验 −0.163 AP，IoU 区间跨零。[截断分箱与同预算消融](research_round_20260925_global/code/SRNET_RSDD74_PRIOR_STRATA_20261126/ACTUAL.md)



- SRNet 的 74 图逐阈值诊断中，AP70 +1.627 点，AP80 −0.176 点，其余八个阈值持平。相同端点和增删数的真值辅助几何上界较实际独立选点 +0.530 连续 IoU 点［0.259, 0.834］。[完整实测和可编辑图](research_round_20260925_global/code/SRNET_RSDD74_THRESHOLD_ORACLE_20261126/ACTUAL.md)



- 冻结 SRNet 在原 74 图上完成相同候选、等增删数对照。独立选点较原配对 +0.145 mask AP、+0.159 固定匹配连续 IoU［0.088, 0.236］。32 个匹配覆盖 13 个父景及 12 个日期组。AP 未达 0.30 点门槛，预锁判据为证据不足。[整批实测](research_round_20260925_global/code/SRNET_SSDD_E24_RSDD74_PAIRED_REPLAY_20261126/ACTUAL_REPLAY.md)



- 本地 SRNet SSDD FIT741 E24 在 8 张固定 RSDD 影像上完成无标注原生旋转回贴核验，8 个 RLE 与作者实现精确一致。[实测与复现](research_round_20260925_global/code/SRNET_SSDD_E24_RSDD74_NATIVE_PARITY_20261126/ACTUAL.md)



- 固定预算选点新增独立 CPU 入口，支持读者自备的 COCO 候选与端点分数。原 74 图上两臂均逐项复现 7,346 个 RLE，FP32 并列顺序和零预算透传通过验证。[运行入口与验收](research_round_20260925_global/code/RFDETR_MATCHED_POINT_REFINEMENT_20261120/README_FIXED_COUNT.md)



- 实测补查 Instance-RSDD 原产品身份。42 图的日期分离视图仍含 25 张来自三个共享舍入中心的 TerraSAR-X 父景。ESA 目录与高分三号公开入口的核查暂未给出原产品对应。保留集的地理证据边界已写入正文。[来源核验及目录实测](research_round_20260925_global/code/PUBLIC_HULL_REFERENCE_SCOPE_20261126/ACTUAL.md)



- 74 图保留集的三种选点规则已完成同输入精修计时。一核六轮，端点、占据分数、原配对和预算预先缓存。原配对、限距重配、独立选点的选择加 RLE 写回中位耗时为 26.1、138.6、27.4 毫秒/图，原掩膜全部逐位复现。[分段耗时、次序和复现](research_round_20260925_global/code/LEARNED_BOUNDED_PAIRING_20261126/rsdd_timing/ACTUAL.md)



- 等预算限距重配已在 HRSID DEV705 三个冻结点头和 Instance-RSDD 完成。HRSID 限距重配比距离优先 +0.475 AP，独立选择再增 +0.431 AP，两项固定匹配连续 IoU 区间均为正。74 图保留集上，独立选择较限距 +0.479 AP，固定匹配连续 IoU +0.116［0.008, 0.242］。高分三号两项 AP 都低于门槛。[实测、统计口径及复现](research_round_20260925_global/code/LEARNED_BOUNDED_PAIRING_20261126/ACTUAL.md)



- 可变增删分配在三个种子上均超过各自的等量对照。相同候选、目标函数及逐候选总翻转数下，PSeg-SSDD／SPSD 的平均 mask AP 为 +2.299／+1.751 点，固定匹配 IoU 为 +0.971／+0.573 点。两套标注对应相同的 183 张源域开发影像。[重复评分](research_round_20260925_global/code/SPSD_PSEG_REPEAT_VARIABLE_SIGNED_BUDGET_SEEDS5298_5299_20261126/ACTUAL.md)

- 直接迁移到 SAR-SSP 232 张作者验证图，mask AP −0.139 点，固定匹配 IoU −0.212 点 [−0.547, 0.104]。漏分减少，船外误分增加，未达到预锁的跨库门槛。[冻结迁移评分](research_round_20260925_global/code/SAR_SSP_DFINE_BCE5297_VARIABLE_SIGN_TRANSFER_20261126/ACTUAL.md)

- 同一冻结点头在 SAR-SSP 上将已选动作的交集增量高估 +0.896／+0.628 个真值面积归一点。源域同口径点估计 +0.089／+0.231，内外侧误差差值区间均跨零。[目标域](research_round_20260925_global/code/SAR_SSP_SIGNED_POSTERIOR_ATTRIBUTION_20261126/ACTUAL.md) · [源域](research_round_20260925_global/code/SPSD_PSEG_SIGNED_POSTERIOR_ATTRIBUTION_20261126/ACTUAL.md)

- 在 SAR-SSP 原生匹配上，393 个额外船外误分中 392 个连着保留的主分量，四邻域和八邻域一致。净误分分为原生背景转前景 +0.667 和原生前景保留 +0.711 个真值面积归一点。[误分分解](research_round_20260925_global/code/SAR_SSP_FALSE_FOREGROUND_ATTACHMENT_20261126/ACTUAL.md)

- 实做 RankIoU-RMA 比值与独立端点模型的精确期望对照。源域自由配额 136／8,785 个候选改变写回，两参考 Mask AP 与固定匹配 IoU 完全一致。精确期望下，自由配额相对等量仍为 +2.461／+1.782 AP 和 +0.993／+0.580 IoU 点。历史 SAR-SSP 的实际结果也逐值一致。[SAR-SSP 复算](research_round_20260925_global/code/SAR_SSP_EXPECTED_IOU_SIGNED_BUDGET_20261126/ACTUAL.md) · [直接先例对照](research_round_20260925_global/code/SPSD_PSEG_EXPECTED_IOU_SIGNED_BUDGET_20261126/ACTUAL.md)

- 复核了外部公开船体标注入口和 74 图保留集的原始冻结时间线。严格叠加两项已知日期和近似中心筛查仅剩 17 图和 5 父景，低于原覆盖门槛。[独立性及数据资格](research_round_20260925_global/code/PUBLIC_HULL_REFERENCE_SCOPE_20261126/ACTUAL.md)

- 冻结 Instance-RSDD 原生边界复评。高分三号 5202 和 74 图父景保留集的一像元 Boundary IoU 分别 +0.466 和 +0.701 点，配对区间均为正。高分三号 5203 一像元区间跨零。三个等量配对对照的两像元敏感性均为正。[边界指标、阈值和证据](research_round_20260925_global/code/INSTANCE_RSDD_NATIVE_BOUNDARY_IOU_20261126/ACTUAL.md)

- 空间相邻端点的联合模型通过 FIT 判据，两参考留折 Brier 较独立模型降低 0.0578／0.0891。冻结同量写回只改变 206 个共同正预算匹配中的 1 艘，两参考 Mask AP 持平，固定 IoU 为 0.000／+0.002 点。[真实配对和冻结评分](research_round_20260925_global/code/SPSD_PSEG_SPATIAL_PAIR_EXPECTED_IOU_20261126/ACTUAL.md)

- 固定每种增删配额的端点动作后，仅用源训练组折外预测拟合四系数校准。相对原可变配额，两参考的 Mask AP −0.324／−0.071，固定 IoU −0.164／−0.032 点。相对等量仍正，同容量打乱对照的两个区间跨零。按预设未推进。[实测](research_round_20260925_global/code/SPSD_PSEG_FIXED_WINNER_QUOTA_CALIBRATION_20261126/ACTUAL.md)

- 在 SAR-SSP 历史队列上复算原写回。保留每种配额的预测端点排序，真值辅助重选增删量可恢复 +0.958 个固定匹配 IoU 点。同配额内重选端点为 +0.180 点。共同替换真实面积和静态交集收益为 +0.005 点，区间跨零。[配额诊断](research_round_20260925_global/code/SAR_SSP_FROZEN_POLICY_REGRET_20261126/ACTUAL.md)

- 补充 Umbra 队列的 24 个独立采集全部通过原生窗口提取和 96 个原始瓦片独立校验，两份盲判包已核验。原 12 景与补充队列分别封存、评分和报告。实际判读回传和精度评价待完成。[预锁名单](research_round_20260925_global/code/UMBRA_SUPPLEMENT_METADATA_20261126/LOCK.md) · [原生窗口实测](research_round_20260925_global/code/UMBRA_SUPPLEMENT_NATIVE_20261126/ACTUAL.md) · [盲判包](research_round_20260925_global/UMBRA_SUPPLEMENT_REVIEW_PACKETS_ACTUAL_20261126.md)

- 补充 24 景的冻结模型推理、掩膜写回和独立重放均完成。两位判读者的原始掩膜回件齐全后，按预锁规则独立评分。[冻结掩膜记录](research_round_20260925_global/UMBRA_SUPPLEMENT_FROZEN_CARRIER_ACTUAL_20261126.md) · [双参考评分](research_round_20260925_global/code/UMBRA_SUPPLEMENT_DUAL_REVIEW_SCORE_20261126/README.md)

- Umbra 盲态覆盖核验已实际完成。技术汇总按预锁保留在协调端，待封存两份原始判读后接续原评分。[核验程序](research_round_20260925_global/code/UMBRA12_COORDINATOR_EDIT_COVERAGE_20261126/README.md)

- 上一版投稿正文候选压缩为 10 页 IEEE 双栏，含 6 图、4 表与 29 条参考。保留固定增删数的单像元证据边界、三种子配额对照、定性得失实例和强对照。[正文 PDF](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement_main.pdf) · [LaTeX](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement_main.tex) · [24 页完整证据稿](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf)

- 更新 24 页 IEEE 双栏英文审阅稿，含 15 图和 14 表。标题、摘要与结论区分固定增删数的独立端点排序和固定总翻转数的可变分配。新增可编辑配比示意图、目标函数的定量对照与 RankSEG-DEP 适用边界。作者和投稿信息按约定留为占位。[PDF](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf) · [LaTeX](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.tex) · [读图与复现](research_round_20260925_global/TGRS_MANUSCRIPT_EVIDENCE_20261123.md)



## 研究记录（2026-11-25）



- 可变增删分配首次通过预锁的两套参考及特异性门槛。每候选保持相同 2k 总翻转，使用相同目标函数时，PSeg／SPSD Mask AP +2.461／+1.782，固定 IoU +0.993／+0.580。本记录为首次种子，跨库和新增种子结果见 11 月 26 日。[闭合评分](research_round_20260925_global/code/SPSD_PSEG_SCORE_VARIABLE_SIGNED_BUDGET_SEED5297_20261125/ACTUAL.md)





- 选择性采用固定 2,844 个候选和逐图逐 k 构成。学习排序较同量原边际规则在 PSeg／SPSD 的固定 IoU 为 +0.084／+0.154 点，区间均为正。较全量 BCE 联合为 −0.090／−0.243 点，未通过总门槛。同菜单全船体真值辅助联合上界 **+0.0586 点**，低于 +0.15。[真实评分](research_round_20260925_global/code/SPSD_PSEG_GATE_SELECTIVE_BCE_ADOPTION_SEED5297_20261125/ACTUAL.md) · [完整上界](research_round_20260925_global/code/SPSD_PSEG_GATE_SELECTIVE_BCE_ALL_HULL_ENVELOPE_20261125/ACTUAL.md)





- 冻结 D-FINE 在原 915 图的空间特征全部获取并读回，91,500 个候选概率平面逐字节复现。对齐空间特征相对原回归为 +0.020／+0.125 mask AP 和 −0.053／−0.041 固定 IoU，分侧内错位对照未被稳定超越。[全流程捕获](research_round_20260925_global/code/SPSD_PSEG_TRAIN915_DFINE_SPATIAL_CUES_20261125/ACTUAL.md) · [同容量拟合](research_round_20260925_global/code/SPSD_PSEG_FIT_MATCHED_SPATIAL_CARRIER_CUES_SEED5297_20261125/ACTUAL.md) · [真实评分](research_round_20260925_global/code/SPSD_PSEG_GATE_MATCHED_SPATIAL_CARRIER_CUES_SEED5297_20261125/ACTUAL.md)





- D-FINE 中间特征前的点网格诊断已完成。8,785 个有编辑预算的开发候选中，8,773 个的内外端点共享插值单元，原连续坐标无两侧重合。该结果明确同单元内插值权重仍可不同。[几何计数与原作者先例](research_round_20260925_global/SPSD_PSEG_NATIVE_POINT_STRIDE_GEOMETRY_20261125_ACTUAL.md)





- 三组端点灰度输入完成同预算评分。联合作为参照相对原回归的 Mask AP +0.051／+0.126（PSeg／SPSD），固定 IoU +0.018／+0.002 点，区间均跨零。相对同量静态仍有 +0.220／+0.754 AP，对分侧参照的特异性未通过。[实测与复现](research_round_20260925_global/code/SPSD_PSEG_GATE_MATCHED_RADIOMETRIC_CONTRAST_SEED5297_20261125/ACTUAL.md)





- 三组等容量灰度特征拟合完成。独立的 FIT 组外线性探针覆盖 5,042 个动作，共用灰度中秩较等容量原灰度的平均收益误差差 +0.0374 个编辑预算百分点，配对区间跨零。[组外检验](research_round_20260925_global/SPSD_PSEG_FIT_CROSSFIT_GRAY_RADIOMETRIC_PROBE_20261125_ACTUAL.md) · [非线性头拟合](research_round_20260925_global/code/SPSD_PSEG_FIT_MATCHED_RADIOMETRIC_FEATURES_SEED5297_20261125/ACTUAL.md)





- 三组同预算校准已完成固定写回评分。平均收益相对逐参考回归，PSeg／SPSD AP +0.065／−0.012，固定 IoU −0.0002／−0.031 点，主效用及分量特异性未通过。相对同量静态仍有 +0.233／+0.616 AP。[真实评分和分量归因](research_round_20260925_global/code/SPSD_PSEG_GATE_MATCHED_GAIN_CALIBRATION_SEED5297_20261125/ACTUAL.md)





- 审阅稿明确列出 14 维端点特征及灰度邻域公式，收紧迁移和原生候选覆盖的讨论，并按 IEEE 要求说明写作、作图和分析代码中的工具使用范围。新版保留 13 图、12 表。[英文审阅稿](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf)

- 三组双参考收益校准完成等预算拟合，各 1,346 参数和 1,000 次更新。原回归权重精确复现，平均收益和参考差异分别作为辅助监督。[三组训练与复现](research_round_20260925_global/code/SPSD_PSEG_FIT_MATCHED_GAIN_CALIBRATION_SEED5297_20261125/ACTUAL.md)





- 两参考最小收益的成对排序完成同动作、同预算真实对照。相对回归联合，PSeg／SPSD IoU −0.003／+0.042 点，区间均跨零；排序正确率点估计 +1.980 个百分点，仍未达到写回推进门槛。[完整实测](research_round_20260925_global/code/SPSD_PSEG_GATE_MATCHED_ROBUST_RANKING_SEED5297_20261125/ACTUAL.md)





- 同一有限菜单的真值分量替换显示，双参考平均收益估计和参考差异惩罚分别贡献 +0.227／+0.139 个保守 IoU 点，均为回顾性归因。固定同一训练动作后的回归与成对排序已完成同预算拟合，留出评分单独进行。[误差分解](research_round_20260925_global/SPSD_PSEG_GATE5297_MIDPOINT_DISAGREEMENT_ATTRIBUTION_20261125_ACTUAL.md) · [排序配对拟合](research_round_20260925_global/code/SPSD_PSEG_FIT_MATCHED_ROBUST_RANKING_SEED5297_20261125/ACTUAL.md)





- 部署动作拟合已在历史 183 图开发组完成固定对照。与当前同运行环境旧动作相比，PSeg／SPSD mask AP +0.015／−0.131，固定 IoU −0.010／−0.072 点，未达到预锁门槛。相对同量静态吸引力仍为 +0.168／+0.628 AP。用同一动作比对时误差下降，选中动作真实至少一侧下降仍各为 70/206。[留出实测](research_round_20260925_global/code/SPSD_PSEG_GATE_MATCHED_DEPLOYMENT_ACTION_BANK_SEED5297_20261125/ACTUAL.md) · [FIT 动作覆盖](research_round_20260925_global/code/SPSD_PSEG_FIT_MATCHED_DEPLOYMENT_ACTION_BANK_SEED5297_20261125/ALIGNMENT_ACTUAL.md)





- 双参考训练已完成部署动作与旧动作的匹配对照。两臂均为 1,346 参数、1,000 次更新，保持相同端点和动作抽样次数。五折交叉拟合生成部署方案，单独计入成本。保留首次历史权重精确复现失败及当前环境重复核验，留出评价单独核验。[训练实测](research_round_20260925_global/code/SPSD_PSEG_FIT_MATCHED_DEPLOYMENT_ACTION_BANK_SEED5297_20261125/ACTUAL.md)





- OpenSARShip 官方上游 87 个 Sentinel-1A 产品对应 57 个采集组。两个分包无同名产品，但共享 18 个采集组。两项后续研究的作者船体轮廓和原切片对应仍待取得。[采集溯源与标注状态](research_round_20260925_global/OPENSARSHIP_ACQUISITION_GROUPS_20261125.md)





- SAR-SSP 作者压缩包已验收。232 张官方验证图的 139 个实例轮廓全部通过 PNG／JSON 核验，31 个母图均也出现在作者训练划分，坐标与船框确认来自 AIR-SARShip-1.0 的高分三号影像，已排除历史 B1 作为全量无接触外测载体。现行冻结模型 232 图冻结推理、等量编辑和作者标注评分均已完成。等量独立选点 AP −0.005 点，未达到预锁门槛。原规则只允许 1/47 个未匹配船体在真值辅助下跨 IoU 0.50。[现象图与上界](research_round_20260925_global/SAR_SSP_COVERAGE_AND_EDIT_CEILING_ACTUAL_20261125.md) · [实测报告](research_round_20260925_global/SAR_SSP_FROZEN_TRANSFER_ACTUAL_20261125.md) · [验收](research_round_20260925_global/SAR_SSP_AUTHOR_INTAKE_ACTUAL_20261125.md) · [溯源](research_round_20260925_global/SAR_SSP_PROVENANCE_NOTE_20261125.md)

- SAR-SSP 增加 D-FINE 同队列复验。等量独立选点相对距离配对为 +0.076 AP、+0.022 母景等权离散 IoU 点，区间跨零。[第二载体结果](research_round_20260925_global/SAR_SSP_DFINE_E24_SAME_COHORT_20261125_ACTUAL.md)

- SPSD 与 PSeg-SSDD 作者影像完全一致，切换轮廓后，冻结自然量独立选点相对原生的 AP 从 +0.344 变为 −0.491 点。同量解除配对从 +0.081 变为 −0.007 点。[同图八臂对照及复现](research_round_20260925_global/SPSD_PSEG232_ANNOTATION_SENSITIVITY_20261125_ACTUAL.md)

- 同图同候选误差分解通过预锁门槛。自然量精修换参考后的 −0.359 IoU 效应差中，−0.286 点来自改动像素的参考分歧。已逐图复现原总效应。[机制与复现](research_round_20260925_global/SPSD_PSEG232_SHARED_HULL_DECOMPOSITION_20261125_ACTUAL.md)

- 双参考同量几何上界通过。每候选固定签名预算时，相对静态吸引力的保守 IoU 改善为 +0.313 点，127 艘、86 个影像组。两参考联合选择器已通过合成测试，真实训练待受理。[双参考上界](research_round_20260925_global/SPSD_PSEG232_MAXIMIN_STATIC_QUOTA_ORACLE_20261125_ACTUAL.md) · [下一轮设计](research_round_20260925_global/DUAL_REFERENCE_FIXED_K_SELECTOR_20261125_DESIGN.md)

- 双参考源训练名单验收完成，排除 12 张跨测试重复与 1 张不完整标注图，保留 915 图／901 个精确 RGB 组。固定训练 732 图，源域留出 183 图，无编码或解码重叠。[数据验收与协议](research_round_20260925_global/SPSD_PSEG_DUAL_REFERENCE_TRAIN_ADMISSION_20261125_ACTUAL.md)

- 双参考 915 张训练图的 D-FINE 冻结前向和独立读回完成，保留 91,500 个候选。拟合与源域内部验证标签分开导出并独立验收。容量匹配的四臂训练核心已用合成输入核对 1,000 次更新。[捕获](research_round_20260925_global/SPSD_PSEG_TRAIN915_DFINE_E24_CAPTURE_20261125_ACTUAL.md) · [标签](research_round_20260925_global/SPSD_PSEG_DUAL_REFERENCE_LABEL_EXPORT_20261125_ACTUAL.md)

- 双参考种子 5297 已完成四臂真实拟合。各臂 1,346 参数、1,000 次 AdamW 更新，共享初始化、点对与批次。[端点准备](research_round_20260925_global/SPSD_PSEG_TRAIN915_DFINE_POINT_PREP_20261125_ACTUAL.md) · [真实等量拟合](research_round_20260925_global/SPSD_PSEG_TRAIN732_MATCHED_OCCUPANCY_SEED5297_20261125_ACTUAL.md)

- 双参考 5297 的 183 图源域留出已实测。相对同量静态吸引力，两参考 AP +0.173／+0.415、IoU +0.167／+0.300 点。SPSD 上的同头均值与逐像元保守排序几何更高，完整晋级未通过。[九臂结果与复现](research_round_20260925_global/SPSD_PSEG_TRAIN183_DFINE_DUAL_REFERENCE_SOURCE_GATE_SEED5297_20261125_ACTUAL.md)

- 5297 归因实测主要差距来自占用分数。在相同菜单中以作者占用排序恢复 +0.366 保守 IoU 点，真值下扩大端点空间另 +0.178。当前预测目标的全端点额外改善上界仅 0.001858 预测像元。[真值诊断](research_round_20260925_global/SPSD_PSEG_TRAIN183_SEED5297_DUAL_MAXIMIN_DIAG_20261125_ACTUAL.md) · [预测界限](research_round_20260925_global/SPSD_PSEG_GATE5297_PREDICTED_MAXIMIN_BOUND_20261125_ACTUAL.md)

- 静态参照有符号收益损失完成两臂同容量、各 1,000 步及固定留出评分。对纯 BCE 的 AP +0.046／+0.108 点，IoU +0.017／+0.051 点，低于预锁推进幅度，且预测误差未稳定下降。[拟合](research_round_20260925_global/SPSD_PSEG_FIT_MATCHED_SIGNED_ACTION_SEED5297_20261125_ACTUAL.md) · [九臂评分](research_round_20260925_global/SPSD_PSEG_GATE_MATCHED_SIGNED_ACTION_SEED5297_20261125_ACTUAL.md)

- 动作监督覆盖已核对。动作训练组在实际变更的候选上，平均 63.99% 有符号像元变化能量位于训练动作所张成的空间之外。下一轮检验与推理候选一致、等动作数量的训练监督。[无标注诊断](research_round_20260925_global/SPSD_PSEG_GATE_MATCHED_ACTION_BANK_SPAN_20261125_ACTUAL.md)

- SAR-SSP 锁定 RF-DETR 原生配对后，D-FINE 几何上可多匹配 10 艘，涉及 3 个母景，未达到预锁场景范围。[互补上界](research_round_20260925_global/SAR_SSP_CROSS_CARRIER_NATIVE_COMPLEMENT_20261125_ACTUAL.md)

- HRSID FIT109 扩边上限实测完成。原候选和预算不变时，完整框内 1–4 层相对抽样端点仅增 0.098 离散 IoU 点，第 3–4 层无额外收益，未达到扩边训练门槛。[实测与源码](research_round_20260925_global/HRSID_FIT109_NESTED_SUPPORT_ORACLE_ACTUAL_20261125.md)

- HRSID FIT109 第二查询端点排序已实测。逐候选增删量一致，拟合真实线索的 AP 与原独立排序相同，未达推进门槛。原独立选点相对距离配对仍高 1.204 AP 点。[实测与源码](research_round_20260925_global/HRSID_FIT109_SIBLING_ENDPOINT_RANK_ACTUAL_20261125.md)

- FIT109 跨检测器等量对照完成。确定性 D-FINE 投票较原独立选点高 0.567 AP 点，学习型融合低于投票，未过主门槛。[带完整对照的实测](research_round_20260925_global/HRSID_FIT109_CROSS_DETECTOR_ENDPOINT_ACTUAL_20261125.md) · [DEV705 候选资格，无标注](research_round_20260925_global/HRSID_DEV705_CROSS_CARRIER_DONOR_CENSUS_ACTUAL_20261125.md)

- DEV705 同量供体投票冻结复验已完成。较原独立选点的 AP +0.017、连续 IoU +0.056 点，AP75 +0.494 与 AR100 −0.275 同时出现，未通过预设效用门槛。[复验与全部对照](research_round_20260925_global/HRSID_DEV705_FROZEN_DONOR_VOTE_ACTUAL_20261125.md)

- COCO P2 同量补点实测完成。相对原独立排序 AP +0.013 点，离散 IoU 区间跨零，空间置换和灰度对照均未被有效超过。[完整对照和源码](research_round_20260925_global/HRSID_FIT109_COCO_P2_ENDPOINT_ACTUAL_20261125.md)

- 候选上游诊断完成。SAR-SSP 全 164 条查询只额外覆盖 2 艘未匹配船体。HRSID FIT109 仍有 30 艘已有框且原掩膜失败，框内训练样本已导出。[外部框诊断](research_round_20260925_global/SAR_SSP_RAW164_BOX_COVERAGE_ACTUAL_20261125.md) · [源域上界和语料](research_round_20260925_global/HRSID_FIT109_BOX_REGROWTH_AND_ROI_ACTUAL_20261125.md)

- 自主 CleanUNet++ 的框内成对试验完成。每臂 800 次实际更新。均匀与弱例加权各恢复 6 艘原漏配船体，但全量 AP 均低于原生；加权比均匀低 0.322 AP 点。无模型的 48×48 还原对照减少 0.456 AP 点。[训练与核验](research_round_20260925_global/HRSID_FIT109_WEAK_ROI_PAIRED_ACTUAL_20261125.md)

- 原生前景不变的同量补点已实测。CleanUNet++ 排序比原生 logits 同量对照高 0.394 mask AP 点，固定几何区间跨零，原漏配恢复有限。[预算和全部对照](research_round_20260925_global/HRSID_FIT109_NATIVE_PRESERVING_ROI_ACTUAL_20261125.md)

- 同预算补点筛选已实测。原检测置信度保留 52.64% 的全量补点像素，mask AP 只低 0.007 点，并超过联合置信度筛选。联合筛选未达到推进门槛。[预锁对照与几何上限](research_round_20260925_global/HRSID_FIT109_ROI_EQUAL_BUDGET_ACTIVATION_20261125_ACTUAL.md)



- 固定加点的删点限量恢复原版 +0.907／+0.878 AP（RSDD／PSeg），仍低于冻结独立选点。浅层同量的连续几何改善未转化为达到门槛的 AP 增益。[实测回执和复现](research_round_20260925_global/SEGREFINER_DELETION_CAP_ACTUAL_20261125.md)



- 同量删点几何上限已用 Instance-RSDD／PSeg 的同一原版候选算清。理想删点位置留有 **5.594／3.512 连续 IoU 点**余量，允许减少原删点数又增加 **4.256／4.189 点**。[闭合实测、公式和复现](research_round_20260925_global/SEGREFINER_DELETION_BUDGET_CEILING_ACTUAL_20261125.md)





- PSeg-SSDD 的原版、增删分解和等量位置评分已完成。67 艘、57 组的固定匹配中，两个删点对照使连续 IoU 下降 4.033 和 3.977 点，与 Instance-RSDD 的结果一致。浅层删点的实用增益未复现。[原版与本地对照](research_round_20260925_global/SEGREFINER_STOCK_ACTUAL_20261123.md) · [增删分解](research_round_20260925_global/SEGREFINER_SIGN_ACTUAL_20261123.md) · [位置对照](research_round_20260925_global/SEGREFINER_DEPTH_ACTUAL_20261123.md)



- Instance-RSDD 原版删点的拓扑诊断已完成。两个对照各有 26 艘 IoU 下降，其中 24 艘保持连通分量和孔洞计数。审阅稿新增对照与 QuBER 先例，并明确等量独立选择的数学保证范围。[实测和复算](research_round_20260925_global/SEGREFINER_SIGN_ACTUAL_20261123.md#受门槛船体的拓扑诊断) · [新版审阅稿](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf)



- DGX Spark 已用作者权重通过 SegRefiner-LR 原版合成满批测试。32 个合格候选用时 10.70 秒，PyTorch 峰值保留 17.36 GiB。本机随后完成官方 232 张的原版推理。[合成与真实队列的核验范围](research_round_20260925_global/SEGREFINER_STOCK_ACTUAL_20261123.md#dgx-spark-原版路径资源核验合成输入)



- 独立数据补查已核清 HRSID 和 Umbra 的公开参考范围。HRSID 5,604 张轮廓图均有历史使用。Umbra 的 12 个预锁窗口有 9 个存在非空原生候选，实际采集组覆盖待两份独立轮廓评分。[数据核验](research_round_20260925_global/STRONG_REFINER_AND_PROSPECTIVE_DATA_UPDATE_20261123.md#两条已核清的补充路径)



- SegRefiner-LR 的同量删点位置对照已完成 Instance-RSDD。浅层规则较邻近迁移 +1.291 AP、+0.838 连续 IoU；较作者原版 +0.543 AP，几何区间跨零。[全部分组、区间与复现](research_round_20260925_global/SEGREFINER_DEPTH_ACTUAL_20261123.md)



- SegRefiner-LR 的冻结增删分解已在 Instance-RSDD 完成。39 个受门槛覆盖的原始匹配中，删除在两个上下文中使连续 IoU 下降 4.09 点，11 个传感器日期组提供支持。[实际分解与复现](research_round_20260925_global/SEGREFINER_SIGN_ACTUAL_20261123.md)



- SegRefiner-LR 原版面积门槛实测。Instance-RSDD／PSeg 主队列分别有 **39／67 个固定几何匹配**达到原版 512 像素门槛，覆盖 11／57 组。全候选覆盖为 3,074／5,067 个，Instance-RSDD 的原版精修全量评分为 **56.574 AP**，原生及本地独立选点分别为 58.277 和 58.827 AP。PSeg 的实测评分已闭合，结果见本节首条。[原版实测](research_round_20260925_global/SEGREFINER_STOCK_ACTUAL_20261123.md)[门槛覆盖、范围和复现](research_round_20260925_global/SEGREFINER_STOCK_EXPOSURE_ACTUAL_20261123.md)



- 在同端点、同分、同量下加入受限重新配对。Instance-RSDD／PSeg 完整队列相对固定配对 **+0.250／+0.534 AP**，完全独立再 **+0.236／+0.197 AP**，同时保留两步正向连续几何差值。[实测与矢量图](research_round_20260925_global/PHOENIX_BOUNDED_MATCH_ACTUAL_20261123.md) · [强精修与新增数据核验](research_round_20260925_global/STRONG_REFINER_AND_PROSPECTIVE_DATA_UPDATE_20261123.md)



- 固定 Phoenix 后验的同量独立选点在两个历史队列复验通过。Instance-RSDD 74 图 **+0.486 AP、+0.327 连续 IoU［0.169, 0.479］**；PSeg-SSDD 232 图 **+0.731 AP、+0.595 IoU［0.415, 0.787］**。同量静态吸引力在 PSeg 的 AP 仍高 0.195 点。[四视图实测与复现](research_round_20260925_global/PHOENIX_PAIR_OPERATOR_ACTUAL_20261123.md)



- PSeg-SSDD 历史官方 232 图复验了两种编辑约束。整图定额较阈值 **+2.525 AP、+4.001 连续 IoU [2.644, 5.382]**。在同一窄端点、相同总翻转量下，等量增删较自由分配 **+1.842 AP、+1.151 IoU [0.701, 1.594]**。等量 Phoenix 与同量静态吸引力相差 −0.195 AP，固定几何区间跨零。[整图定额](research_round_20260925_global/PSEG232_PHOENIX_SUPPORT_BUDGET_ACTUAL_20261123.md) · [同增删量](research_round_20260925_global/PSEG232_PHOENIX_BALANCED_RANK_ACTUAL_20261123.md)



- HRSID 源域五视图的保守排序完成。相对同样 1,209 次交换的普通平均为 **−0.333 连续 IoU 点 [−0.489, −0.149]**，147 个有差异船体、32 个来源组。按预设规则停止此排序扩展。[实测和复现](research_round_20260925_global/HRSID36_SHIFT_ROBUST_ORDER_ACTUAL_20261123.md)



- Phoenix 可写范围 × 翻转预算四组实测完成。同一整图支持与可编辑候选下，回到定额较作者阈值 **+9.393 AP、+9.462 连续 IoU [6.329, 13.283]**，整图和窄端点同量之差则未通过全队列的几何判据。[实测和复现](research_round_20260925_global/RSDD74_PHOENIX_SUPPORT_BUDGET_ACTUAL_20261123.md)



- Phoenix 同端点、同翻转量的面积消融闭合。严格等面积比自由增删 **+0.190 mask AP、+0.083 连续 IoU [−0.191, 0.401]**，差异覆盖达标，效用未通过。保留与整掩膜过扩张不同的解释范围。[实测和复现](research_round_20260925_global/RSDD74_PHOENIX_AREA_ABLATION_ACTUAL_20261123.md)



- Instance-RSDD 74 图的冻结 Phoenix 整掩膜对照完成。LVIS 面积规则比同量 Phoenix **−17.779 mask AP、−9.825 连续 IoU 点 [−14.014, −6.440]**，原候选外溢面积明显增加。同量 Phoenix 的 **58.976 AP** 结果保留。[实测、局限及复现](research_round_20260925_global/RSDD74_PHOENIX_WHOLEMASK_ACTUAL_20261123.md)



- 英文论文按 **52 篇原稿研读**重排为 **20 页 IEEE 双栏审阅稿**，包含 13 图、12 表。摘要与结论以等预算主对照为主线，方法补充估计误差界和动态空间吸引力的计算，数据总表列出 SAR-SSP 并说明栅格参考与母景关系。引言从细长船体的边界偏移和 HRSID 几何证据展开，相关工作分三条技术脉络，图 6 对照两套作者标注下的 IoU 效果与同一候选的标签分歧。[审阅 PDF](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf) · [逐篇评阅和改版对照](research_round_20260925_global/style_review/STYLE_REDESIGN_20261123.md) · [可编辑图件](research_round_20260925_global/paper_boundary_refinement_20261120/figures/README.md) · [证据与投稿判断](research_round_20260925_global/TGRS_MANUSCRIPT_EVIDENCE_20261123.md)



- Instance-RSDD 严格阈值重评分完成。5203 高分三号 583 图同动态预算的学习减动态 AP90 由栅格 **−0.149** 变为连续 **+0.004**，表示改变量 **+0.153 [−0.195, 0.579]**。原 COCO 栅格指标保留。[实测与复现](research_round_20260925_global/RSDD_STRICT_CONTINUOUS_ACTUAL_20261123.md)



- Instance-RSDD 第二个 RF-DETR 载体 5203 已闭合。高分三号 583 图同头同量独立选点较固定配对 **+0.299 mask AP、+0.196 连续 IoU [0.136, 0.253]**。完整 740 图及已有新增父景 74／42 图通过预设判据。[各头结果和复现](research_round_20260925_global/INSTANCE_RSDD_CARRIER5203_ACTUAL_20261123.md)



- HRSID FIT109 同量灰度邻域对照完成。真实灰度位置较距离圈均值 **+1.519 mask AP、+0.165 归一化真值交集点**，也通过与静态吸引力的机制对照。AP 分别低于端点灰度秩 **0.370 点**、学习占据率 **3.039 点**，未通过实用推进判据。[实测和复现](research_round_20260925_global/FIT109_IMAGE_SHELL_ACTUAL_20261123.md)



- Instance-RSDD 74 图同量横移对照完成。输入横移一像素时，Phoenix 质心响应 **0.117 像素**、三种子占据率均值 **0.070**，配对差 **+0.047 [0.028, 0.064] 像素**。42 图日期分离视图保留方向，结论限于此前已测队列。[实测与复现](research_round_20260925_global/RSDD74_IMAGE_ALIGNMENT_ACTUAL_20261123.md)



- Gulf 固定锚点尺度与航向诊断完成。25 艘同样本换用源 XML 地理尺度后原生偏差 **+107.05 米**。23 艘有航向的同一子集，沿 AIS 航向 MAE 减少 **7.60 米**，仍平均高估 **71.27 米**。[实测与复现](research_round_20260925_global/GULF_AIS_GEOSCALE_ACTUAL_20261123.md)



- SAR Ship Gulf 独立采集船长外测完成。64 轨道日期组预选 244 图、242 图完成冻结预测，25 艘共同可测，23 艘有正预算。同量独立选点比固定配对减少 **0.168 米 MAE** [−1.523, 1.692]，覆盖达标，物理收益未通过。原生平均表观长度高估 **105.42 米**。[实测与复现](research_round_20260925_global/GULF_AIS_FROZEN_ACTUAL_20261123.md)



- Phoenix 的同量分侧对照已闭合。只换为占据率新增位置，74 图平均 **−0.012 mask AP 点**；只换删除位置为 **−0.225 AP 点**。真实交集两个调整区间均跨零，未选用混合策略。[实测与复现](research_round_20260925_global/RSDD74_PHOENIX_SIGNED_SIDES_ACTUAL_20261123.md)



- Instance-RSDD 74 图的冻结 Phoenix 同端点同量对照已闭合。Phoenix **58.976 mask AP**，较三个占据率头均值 **+0.308 AP、+0.135 连续 IoU 点**。几何区间跨零，两个方向均未通过联合判据，适用范围限于冻结端点排序。[实测与复现](research_round_20260925_global/INSTANCE_RSDD_PHOENIX_EQUAL_COUNT_ACTUAL_20261123.md)



- Instance-RSDD 74 图的三种子经典同量对照通过。相对动态规则 **+0.468 mask AP、+0.431 连续 IoU 点**，相对静态 **+0.203 AP、+0.301 IoU**。静态 AP75 高 0.173 点。42 图日期分离视图保持主指标正向。[实测与复现](research_round_20260925_global/INSTANCE_RSDD_CLASSICAL_FAIR_MATCH_ACTUAL_20261123.md)



- UEIKAP 342 图的整框覆盖对照已闭合。528 艘发布船体在掩膜 IoU 0.50 上，原生、粗渲染和冻结 PointRend 分别匹配 **121、111、30 艘**。固定框后 PointRend 较原生低 4.138 连续 IoU 点，未通过推进条件。[实测与复现](research_round_20260925_global/UEIKAP_POINTREND_COVERAGE_ACTUAL_20261123.md)



- FIT109 争议位置校正完成。DEV705 同接受量下 **+0.01795 连续 IoU、+0.01575 mask AP 点**，通过源域判据。PSeg-SSDD 去重 222 图同对照区间跨零，AP 较纯静态低 0.11484 点，外域未通过。[实测与复现](research_round_20260925_global/ATTRACTION_LOCAL_CORRECTION_ACTUAL_20261123.md)



- 学习排序与静态吸引力的同量分侧对照已复算三套数据。HRSID 增、删侧提高真实交集 **+0.308、+0.446 点**；PSeg-SSDD 和 UEIKAP 两侧点估计下降，侧间直接区间跨零。[实测和复现](research_round_20260925_global/ATTRACTION_SIGNED_SIDES_ACTUAL_20261123.md)



- UEIKAP 342 张作者图的冻结外测完成。528 艘中原生匹配 **121 艘**，120 艘、10 组有正编辑量。同量独立选点 **+0.02954 连续 IoU 点**，原判据通过。[实测及复现](research_round_20260925_global/UEIKAP_ADDITIONAL_FAMILIES_ACTUAL_20261123.md)



- Instance-RSDD 同预算双侧对照已闭合。两侧独立选点相比仅改添加位置／仅改删除位置，历史高分三号 583 图分别 **+0.224／+0.199 mask AP 点**，新增父景 74 图分别 **+0.169／+0.288 点**，四个连续 IoU 区间均为正。[实测和复现](research_round_20260925_global/INDEPENDENT_SIDE_FACTORIAL_ACTUAL_20261123.md)



- 保留 PointRend 每候选的实际增删配额和区域外像素后，改用占据率选择位置。新增父景 74 图和历史高分三号 583 图的三种子平均分别提高 **0.662、0.144 mask AP 点**，连续 IoU 区间均为正。日期分离 42 图的连续 IoU 区间跨零。[实测和复现](research_round_20260925_global/POINTREND_SIGNED_QUOTA_SWAP_ACTUAL_20261123.md)



- 外部 74 图三种子的分数监督控制完成。分数标签相对保留半格对照 **−0.030 mask AP、−0.009 连续 IoU 点**，相对原 COCO 栅格 +0.122 AP、+0.109 IoU。主对照未达预设推进条件。[完整试验](research_round_20260925_global/RFDETR_FRACTIONAL_TIE_TRANSFER_ACTUAL_20261123.md)



- NovaSAR 跨传感器的 AIS 尺寸外测完成。142 图中四种策略共同可测 34 条，17 条有正交换预算。等量独立选点的船长 MAE 减少量 −0.204 米，区间跨零，未通过预设条件。[实测](research_round_20260925_global/NASTAR_AIS_PHYSICAL_ACTUAL_20261123.md)



- 74 图的单线程 CPU 精修对照测得占据率 **227.1 毫秒/图**，同量 PointRend 1,221.5，整框 PointRend 1,049.2。两轮均复现三条路径的全部候选掩膜。[实际计时](research_round_20260925_global/INSTANCE_RSDD_RESERVE_CPU_COST_ACTUAL_20261123.md)



- Instance-RSDD 新增 74 图的直接对照通过，同端点同编辑量时占据率排序较冻结 PointRend **+0.477 mask AP、+0.395 连续 IoU 点**。日期分离 42 图为 +1.061 AP 和 +0.490 IoU。整框 PointRend 在本队列低 1.293 AP，在历史高分三号队列领先 0.211 AP。[实测和复现](research_round_20260925_global/INSTANCE_RSDD_RESERVE_POINTREND_ACTUAL_20261123.md)



- HRSID 官方 1,962 图与 Instance-RSDD 原 740 图的论文冻结主表均完成独立复现，**3,434 项数值最大差异 0**。DEV705 center5202 的 2,233 项评分及回放检查亦全部通过。[实测](research_round_20260925_global/SAR_B5_MAIN_TABLES_REPRODUCTION_ACTUAL_20261123.md) · [复现入口](research_round_20260925_global/code/SAR_B5_MAIN_TABLES_20261123/README.md)



- 74 图新增父景实验的干净环境复现已通过。官方数据重建、真实 HRSID 最小训练和冻结全量评分均执行成功。图像、预测与编辑记录逐字节一致，**1,470 项数值最大差异 0**。[实测](research_round_20260925_global/INSTANCE_RSDD_B5_REPRODUCTION_ACTUAL_20261123.md) · [复现入口](research_round_20260925_global/code/INSTANCE_RSDD_B5_REPRO_20261123/README.md)



- Instance-RSDD 新增 74 图父景复验通过。冻结同头同量独立选点较固定配对 **+0.436 mask AP、+0.318 连续 IoU 点**。排除历史同传感器同日期后的 42 图为 +0.840 AP。两传感器单列均未达覆盖门槛。[新增父景实测](research_round_20260925_global/INSTANCE_RSDD_PARENT_RESERVE_ACTUAL_20261123.md) · [像素中心与填充对照](research_round_20260925_global/INSTANCE_RSDD_CENTER_RANKING_ACTUAL_20261123.md)



- Instance-RSDD 两层完整边界的同量对照已闭合。高分三号上占据率排序较 PointRend 排序 **+0.390 mask AP、+0.223 连续 IoU 点**。扩大范围较原占据率方案仅 +0.011 AP，整框 PointRend 仍高 0.200 AP。保留原范围为主稿默认。[实测与复现](research_round_20260925_global/INSTANCE_RSDD_EXPANDED_RANKING_ACTUAL_20261123.md)



- HRSID DEV705 同排序、同量配额实测完成。完整候选 AP 监督为 **56.890 mask AP**，较原生 +0.819 点，较最强预设比值对照 −0.253 点。按预锁停止扩展这套回归。保留全部候选和几何复核。[实测与复现](research_round_20260925_global/HRSID_DEV705_QUOTA_COMPETITION_ACTUAL_20261123.md)



- HRSID FIT109 已核验 109 个来源组、三种子 313,135 个可行配额动作。原匹配几何监督已保留，完整候选匹配竞争的替换计算通过合成 COCO 复算。[样本和代码](research_round_20260925_global/RFDETR_FIT109_FROZEN_QUOTA_ACTIONS_ACTUAL_20261123.md)



- 端点与配额诊断完成。高分三号只替换原端点内的 PointRend 决策得到 61.782 AP，距整框 0.049 点且召回更高。HRSID DEV705 冻结排序下，真值增删配额在相同总编辑量时提高 1.264 连续 IoU，三个种子均正。[端点拆分](research_round_20260925_global/INSTANCE_RSDD_POINTREND_SUPPORT_FACTOR_ACTUAL_20261123.md) · [配额上界](research_round_20260925_global/RFDETR_DEV705_FROZEN_ORDER_QUOTA_ACTUAL_20261123.md)



- Instance-RSDD 已完成同载体 PointRend 对照。583 张高分三号图上，同端点同量时，本方法较 PointRend 排序 +0.312 mask AP、+0.250 连续 IoU（采集组 95% 区间 [0.163, 0.338]）。整框 PointRend 为 61.831 AP，本方法为 61.620 AP。代码、各策略可编辑范围及两方面结果均已核验。[结果和复现](research_round_20260925_global/INSTANCE_RSDD_POINTREND_TRANSFER_ACTUAL_20261122.md) · [英文审阅稿](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf)



- Instance-RSDD 完整 740 图评价闭合。583 张高分三号影像上，两次 HRSID 冻结点头分别提高 0.587、0.517 mask AP。同头同量独立选点较固定配对均约 +0.483 AP。均值 +0.552 低于预锁 1 点，按规则保留两次结果。自然独立策略相对原生的 AP90 小幅下降。[结果及源码](research_round_20260925_global/INSTANCE_RSDD_FROZEN_HRSID_ACTUAL_20261122.md) · [标注核验](research_round_20260925_global/INSTANCE_RSDD_AUTHOR_FILES_ADMISSION_ACTUAL_20261122.md)



- UEIKAP 候选诊断发现，139 艘中 100 艘存在达标框，其中 90 艘的最佳框候选掩膜面积不足真值一半。全图八次理想等面积交换只将覆盖从 17 增到 18。按框关联后，90 个弱掩膜在 15 个组有正预算，同量独立选点的连续 IoU 差区间仍跨零。[候选上界](research_round_20260925_global/UEIKAP_RFDETR_CANDIDATE_GEOMETRY_ACTUAL_20261122.md) · [弱掩膜对照](research_round_20260925_global/UEIKAP_RFDETR_BOX_ASSOCIATION_ACTUAL_20261122.md)



- 同一 UEIKAP 作者轮廓队列上，冻结 RF-DETR 匹配 17／139 艘，原 D-FINE 匹配 2／139。4 个有正编辑预算的采集组均出现同量独立选点收益，全队列 +0.03014 连续 IoU 点，覆盖仍低于 20 艘、8 组的预设线。[复验](research_round_20260925_global/UEIKAP_RFDETR_CARRIER_ACTUAL_20261122.md) · [Instance-RSDD 原图和父景映射核验](research_round_20260925_global/INSTANCE_RSDD_IMAGE_ACCESS_ACTUAL_20261122.md)



- PSeg 目标域 FIT109 点头完成 200 次更新。DEV187 上相对同量动态规则 +0.695 AP，相对冻结 HRSID 头 −0.150 AP，相对原生 −0.885 AP。固定匹配连续 IoU 相对原生 −0.470 点，区间 [−0.621, −0.325]。按预锁结束此同量配方。[实测与代码入口](research_round_20260925_global/PSEG_RFDETR_TARGET_FIT109_ACTUAL_20261122.md)



- PSeg 目标域强载体冻结点头复验中，学习排序较动态空间吸引力 +0.845 AP、+0.193 连续 IoU，几何区间跨零。原生 AP 70.694 仍最高，同量学习 69.958。固定端点的事后同量几何上界高于原生 2.246 点。[实验报告](research_round_20260925_global/PSEG_RFDETR_FROZEN_SOURCE_HEAD_ACTUAL_20261122.md) · [英文审阅稿复核](research_round_20260925_global/paper_boundary_refinement_20261120/ACADEMIC_REVIEW_20261122.md)



- [HRSID DEV705 同量经典对照](research_round_20260925_global/HRSID_DEV705_CLASSICAL_ATTRACTION_ACTUAL_20261122.md)在检测器训练未使用的历史开发集上，学习排序较动态空间吸引力 +2.428 mask AP、+5.353 AP75、+1.150 连续 IoU；三个推进条件通过。PSeg-SSDD 的同量比较保持原有相反几何方向。



- [Umbra 独立采集盲测](research_round_20260925_global/UMBRA12_FROZEN_CARRIER_ACTUAL_20261123.md)在 12 个原生 1024² 窗口完成冻结检测、等量编辑和独立重放。[作者整掩膜 Phoenix 对照](research_round_20260925_global/UMBRA12_PHOENIX_WHOLE_ACTUAL_20261123.md)完成 718 个提示及原生读回。[双参考评分器](research_round_20260925_global/UMBRA12_DUAL_REVIEW_SCORE_READINESS_20261123.md)通过七项合成测试。精度评价等待两份独立轮廓回传。

- [三张匿名图的智能体盲判试点](research_round_20260925_global/UMBRA_AI_BLIND_PILOT_20261123.md)产生一条候选轮廓和若干待核回波，材料保存在独立评议流程中，Umbra 精度评分继续使用预锁的原始参考。



- [HRSID 官方划分原生基线实测](research_round_20260925_global/HRSID_OFFICIAL_CENTER5202_E24_NATIVE_SCORE_ACTUAL_20261121.md)覆盖 1,962 图，原生 RF-DETR 的 mask AP / AP75 / AR100 为 54.433 / 62.190 / 61.694。两套评分程序的 39 项指标逐值一致。此结果是历史参与过项目选型的官方划分上的固定原生基线。



- [PSeg-SSDD 完整划分冻结跨库评分](research_round_20260925_global/PSEG_SSDD_TEST232_DFINE_FROZEN_ACTUAL_20261121.md)覆盖 232 图和 546 条浮点原标注。mask AP 17.974→18.319（+0.344），去除 10 张历史重复图后仍 +0.389。相同点头和逐候选编辑量下，独立选点较固定配对 +0.081 AP 点、+0.106 连续 IoU 点。同轮逐图配对中，等价取样将 CPU 精修均值由 158.8 降到 104.3 毫秒，最终掩膜与分数完全一致。同量原生概率对照出现的新增孔洞更少。



- [RF-DETR 第二检测器的同量实测](research_round_20260925_global/RFDETR_COMMON5203_DEV705_FROZEN_ACTUAL_20261122.md)完成 24 轮和 DEV705 全量复验。三个冻结点头上，独立选点较固定配对均提高 AP，平均 +0.838 AP、+0.583 连续 IoU 点。自然计数 AP 55.914→56.726。同量自由增删比较的连续 IoU 区间跨零。



- [HRSID 官方划分冻结精修实测](research_round_20260925_global/HRSID_OFFICIAL_FROZEN_REFINEMENT_ACTUAL_20261122.md)已完成预测独立回读及 12 条处理预测的评分。RF-DETR mask AP 54.433→55.454，三点头种子全部提升。同头同量独立选点较固定配对 +1.216 AP、+1.958 AP75；相对同量自由增删平均 +0.324 AP，其中一个种子退步。两个预锁敏感性口径保留增减方向。



- [UEIKAP 预留采集组正式评分](research_round_20260925_global/UEIKAP_RESERVED_HULL_ACTUAL_20261122.md)覆盖 108 张作者影像、139 个已标注船体、18 个 Sentinel-1 采集组。冻结 D-FINE 仅匹配 2 个船体，二者固定配对预算均为零。检查全部 30,910 个候选也只有 5 个达到 IoU 0.50，前 100 的八对等面积交换真值上限为 4 个。



- [PSeg-SSDD 同编辑量经典对照](research_round_20260925_global/PSEG_TEST232_CLASSICAL_ATTRACTION_ACTUAL_20261122.md)在 232 图上，学习排序相对动态空间吸引力为 −0.026 AP、+0.279 AP75、−0.270 连续 IoU，后者配对区间为 [−0.440, −0.098]。去除 10 张历史重复后方向一致。



- [新增误差诊断](research_round_20260925_global/DEV705_MATCHED_PAIRING_GEOMETRY_MODIFIERS_20261121.md)发现相同编辑量下本船 IoU 提升可能伴随邻船侵入。跨库真值上界显示，同一端点支持与总翻转数下，PSeg-SSDD 放开等面积后还有 +2.020 点连续 IoU 的几何空间。[PSeg-SSDD 上界](research_round_20260925_global/PSEG_SSDD_TEST232_DFINE_FROZEN_ACTUAL_20261121.md#same-support-geometric-ceilings) · [Schwegmann 中心船辅助复验](research_round_20260925_global/SCHWEGMANN_DFINE_FROZEN_WRITER_EVAL_20261121.md)750 张新图像均完成评价与独立复算。107 个非空中心候选均小于编辑下限，五臂逐像素一致。



- [FIT109 邻船侵入同量对照](research_round_20260925_global/FIT109_NATIVE_RIVAL_OCCUPANCY_ACTUAL_20261122.md)通过预设判据，113 个近邻固定匹配上较无邻船证据的同量对照少侵入 0.262 平方像元，本船连续 IoU +0.221 点，全量 AP +0.012 点。DEV705 冻结复验仅 7 个实际暴露匹配、3 个来源组，未达覆盖要求，整体 AP 不变。



- [HRSID FIT109 拓扑对照实测](research_round_20260925_global/FIT109_BOUNDARY_SIMPLE_POINT_PILOT_ACTUAL_20261121.md)复现原五折和四个历史结果。各等量方案 36,351 次交换。拓扑约束将组件或孔洞数发生变化的掩膜由两种同量对照的 806／646 个降为 0，AP 相同，连续 IoU 差 −0.0035 点，未过预锁门槛。



- [FIT109 三种子排序与邻域方向对照](research_round_20260925_global/code/FIT109_QUERY_LOGIT_ORDER_CONTEXT_20261121/CONTEXT_NOTE.md)。相同编辑预算下，普通成对损失较 BCE 平均 +0.078 AP 点，三个种子中有一个小幅下降。保留角度的邻域读出较环内排序低 0.437 AP 点，未达预锁条件。数据与英文审阅稿已更新。



- [HRSID 官方 PNG 输入审计](research_round_20260925_global/HRSID_OFFICIAL_PNG_TEST_INPUT_ACTUAL_20261121.md)已完成实测和独立复核。1,962 图、5,922 条原标注保留为正式评分主口径。发现 4 条空栅格、2 张与 FIT 完全相同的图及 1 组 TEST 内重复，已冻结两套敏感性口径。[原生基线评分源码与合成核验](research_round_20260925_global/code/HRSID_OFFICIAL_BASELINE_SCORE_20261121/README.md)



- [PointRend 同载体实测](research_round_20260925_global/RFDETR_POINTREND_FIT109_ACTUAL_20261121.md)已完成五折训练、六臂比较及独立复算。同头同量下，独立选点较固定配对 +1.047 mask AP 点，较自由增删 +0.938 点。自由增删对照的连续 IoU 增益只有 +0.084 点，区间跨零，未通过预锁条件。



- [AP 与连续边界效应](research_round_20260925_global/FIT109_POINTREND_AP_GEOMETRY_AND_IOU_WRITER_20261121.md)定位了阈值收益，并完成估计 IoU 的等量写回试验。新规则较固定偏置 +0.354 AP，低于等量增删和原生对照，按预锁停止。



- [固定预算的点排序上界和训练对照](research_round_20260925_global/FIT109_POINT_RANKING_AND_DECISION_SUPERVISION_20261121.md)。同预算理想排序还有 3.013 个连续 IoU 点的空间。普通同侧成对排序较原生 +1.068 AP；共享容量的 SPO+ 略低于 BCE 与普通排序，两次实测逐值核验一致。



- [PSeg-SSDD TEST232 输入核验](research_round_20260925_global/code/PSEG_SSDD_OFFICIAL_TEST232_INPUT_20261121/README.md)在本地独立复核 232 图、546 个非空原始实例。作者 Drive 的文件名和大小已核对，未提供校验和，远端字节认证待续。 [作者元数据记录](research_round_20260925_global/results/PSEG_SSDD_AUTHOR_METADATA_SAFE_20261121.json)



- [更新后的英文审阅稿](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf)纳入 HRSID 官方划分的冻结复验、匹配对照和敏感性结果。保留历史官方划分接触、三点头共享检测器与自由增删混合结果的范围说明。 [可编辑图件](research_round_20260925_global/paper_boundary_refinement_20261120/figures/README.md)



- [同量经典空间吸引力对照实测](research_round_20260925_global/FIT109_CLASSICAL_ATTRACTION_ACTUAL_20261121.md)已完成。同一 FIT109 端点和逐候选实际编辑数下，学习占据率较动态吸引力 +5.192 mask AP 点、+1.104 连续 IoU 点，AP90 −0.164 点。已核对原进程、全部等量计数和原匹配阈值记录。



- [分数标签与两个硬标签的同量对照](research_round_20260925_global/FIT109_FRACTIONAL_TARGETS_ACTUAL_20261122.md)完成三种子和 9,000 次更新。相对 COCO 硬栅格 +0.184 AP，相对同一占据率硬化 +0.051 AP、一个种子下降。覆盖两种硬标签的预设一致性判据未通过。



- [FIT109 四臂整合实验](research_round_20260925_global/RFDETR_QUERY_CHANNEL_FIT109_ACTUAL_20261121.md)已结束且独立复算一致。查询条件特征相对普通空间特征 +0.352 AP 点，未超过置换或零填充对照，按原判据停止扩展。



- [论文收尾计划](research_round_20260925_global/PAPER_CLOSEOUT_PLAN_20261121.md)。北京时间 11 月 23 日 18:00 冻结正文证据，11 月 24 日 22:00 交付审阅稿和投稿判断。 [最新 TGRS 投稿评议](research_round_20260925_global/SAR_SHIP_TGRS_SUBMISSION_REVIEW_20261120.md)



- [TGRS 投稿准备度与待验证门槛](research_round_20260925_global/TGRS_SUBMISSION_READINESS_20261109.md)。 [通用复合仿射实测](research_round_20260925_global/TGRS_SUBMISSION_READINESS_20261109.md#通用复合仿射的真实-fit-对照)在相同等距取整下，与单次中心的 4,145 条训练掩膜及源像素索引逐值一致。

- [HRSID 中心模型的双侧边缘筛选](research_round_20260925_global/HRSID_FIT_CENTERED_TWO_FLANK_SCOUT_ACTUAL_20261112.md)。36 张 FIT 图实际前向，在 109 个固定匹配上仅有 2 个有效编辑，与普通对照同向，未过门槛。[等预算真值上界](research_round_20260925_global/HRSID_FIT_CENTERED_TWO_FLANK_SCOUT_ACTUAL_20261112.md#同一位移菜单的真值上界)短轴 +1.549、长轴 +1.029 点，两轴差区间跨零。[同编辑预算局部上界](research_round_20260925_global/HRSID_FIT_CENTERED_TWO_FLANK_SCOUT_ACTUAL_20261112.md#同编辑预算的局部轮廓上界)较最佳平移 +4.777 点，严格匹配 11→32。[固定查询位移试点](research_round_20260925_global/HRSID_FIT_CENTERED_TWO_FLANK_SCOUT_ACTUAL_20261112.md#固定查询的配准位移试点实测)完成 180 次 CPU 前向。评分纳入 166 个固定匹配，法向读出较不编辑 −0.575 IoU 点，未通过预锁门槛。 [同次数的补删比例上界](research_round_20260925_global/HRSID_FIT_AREA_FLEX_ORACLE_ACTUAL_20261112.md)在相同 1,718 次翻转下较等量补删多 +0.766 连续 IoU 点，严格达标 24→26。动作由真值选择。 [三种子候选关联试点](research_round_20260925_global/HRSID_FIT_SEED_CONSENSUS_20261112.md)完成 108 次前向，双供体仅 47 个候选、4 个来源组，覆盖门槛未通过。 [关联与身份风险复算](research_round_20260925_global/HRSID_FIT_ASSOC_STRUCTURE_20261112.md)普通贪心确认 131 艘船、35 个来源组，保留全部未决关系。 [新图组面积确认](research_round_20260925_global/HRSID_FIT_SEED_AREA_CONFIRM_20261112.md)均值校准减小 0.934 点面积误差，中位数未超过普通均值，按门槛停止。

- [论文主张与实验依据](research_round_20260925_global/SAR_SHIP_MASK_TGRS_EVIDENCE_MATRIX_20261112.md)。汇总旧残差方案的停止依据、两种架构的 HRSID 实测、几何与评分对照、SSDD 小数标注验证及正式测试边界。[冻结特征梯度](research_round_20260925_global/HRSID_FIT_LARGE_VECTOR_SHAPE_ACTUAL_20261112.md#冻结特征的跨尺寸损失方向)随前缀留出和范数对照改变方向，保留首次有限步检查失败。[等面积复算](research_round_20260925_global/HRSID_FIT_LARGE_VECTOR_SHAPE_ACTUAL_20261112.md#大船固定面积的查询掩膜复算)为混合结果。[真实查询投影的四步更新](research_round_20260925_global/HRSID_FIT_LARGE_VECTOR_SHAPE_ACTUAL_20261112.md#共享查询投影的四步真实更新)固定面积 IoU +0.0089 点，未达方向门槛。

- [HRSID 固定共同行 E24 实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#共同行-e24-的固定-dev705-实测)。固定同序监督实例的种子 5202 通过独立验收，DEV705 mask AP **51.434→56.072（+4.638 点）**，AP75 +9.314 点，大目标 AP −6.672 点。正式 TEST 继续隔离。[全量候选的连续多边形复评](research_round_20260925_global/HRSID_DEV705_CONTINUOUS_AP_SENSITIVITY_20261111.md)在相同 1,761 条有效标注上将配对 AP 增益从 +4.679 收窄至 +2.673 点，AP90 差值由 +0.530 变为 −0.228 点。[共享半像素偏移的 FIT 检验](research_round_20260925_global/HRSID_FIT114_SHARED_PHASE_NEGATIVE_RESULT_20261111.md)低于逐视图独立对照，按预设条件停止进入训练。 [大船核心漏分的 FIT 诊断](research_round_20260925_global/HRSID_FIT_LARGE_COMPLEMENTARY_QUERY_DIAGNOSTIC_20261111.md)两臂各完成 28 张图的固定导出，已锁定同面积补充查询对照。 [实际评分](research_round_20260925_global/HRSID_FIT_LARGE_COMPLEMENTARY_QUERY_RESULT_20261111.md)显示中心臂相对等面积膨胀的核心召回仅 +0.030 点，且出现新增连通桥，按预锁规则停止该配方。 [冻结读出的空间留出诊断](research_round_20260925_global/HRSID_FIT_LARGE_FIXED_QUERY_READOUT_DIAGNOSTIC_20261111.md)已锁定相同新增面积的三项常规对照。 [固定基底导出](research_round_20260925_global/HRSID_FIT_LARGE_FINAL_BASIS_CAPTURE_20261111.md)两臂各 28 次前向，原候选和全部查询 logits 逐位复现。 [读出与真值编辑复算](research_round_20260925_global/HRSID_FIT_LARGE_FIXED_QUERY_AND_EDIT_ENVELOPE_RESULT_20261111.md)的有界方法未通过门槛，四种真值编辑的核心增量均低于门槛。允许删除误分时，整掩膜 IoU 上界相对原锚有 +3.315 点余量。 [实际固定删除](research_round_20260925_global/HRSID_FIT_LARGE_LOGIT_DELETION_RESULT_20261111.md)使严格达标 42→28。[前缀留出停止](research_round_20260925_global/HRSID_FIT_LARGE_LOGIT_ABSTENTION_RESULT_20261111.md)只覆盖一个前缀且使严格达标 42→40。按门槛停止该规则。 [等量补删上限实测](research_round_20260925_global/HRSID_FIT_LARGE_PAIRED_BOUNDARY_MENU_ACTUAL_20261112.md)中心组真值三选一受限上限 +0.096 IoU 点，按预锁停止方向拟合。 [大船训练标签连续复算](research_round_20260925_global/HRSID_FIT_LARGE_VECTOR_SHAPE_ACTUAL_20261112.md)28 张图、191 条有效配对视图，中心采样连续 IoU +1.227 点，直缩与裁剪均为正。 [固定预测的尺寸匹配复放](research_round_20260925_global/HRSID_FIT_LARGE_VECTOR_SHAPE_ACTUAL_20261112.md#固定预测中的同图查询匹配复放)实际改变 19 个中小目标代价列，33 个混合图大目标均无查询改配。 [同一匹配的连续多边形复算](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#固定匹配的连续多边形复算)中，1,605 对的平均 IoU 增益由 +2.041 收窄到 +1.006 点。 [标签取样位置与固定上移对照](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#固定预测的标签取样位置与纵向平移对照)中，原预测有方向一致性，上移 1 像素后未通过正剩余信号门槛。 [全量候选 AP 对照](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#全量候选的固定纵向平移-ap)显示原生上移提高 2.861 AP 点，中心臂仍领先 1.777 AP 点。

- [PSeg-SSDD 目标域同预算 E24 实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-目标域同预算-e24-实测)。独立验收通过，固定整数 DEV187 的 mask AP **67.819→69.500（+1.680 点）**，AP75 +1.533、AP90 +3.411。当前为单种子开发集结果，正式 TEST 继续隔离。

- [PSeg-SSDD 重复图像敏感性与共同行实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-精确重复敏感性与固定共同监督实测)。FIT／DEV 精确像素交集为零，DEV 内五组像素副本的 32 种代表选择均保留增益，AP +1.702 至 +1.885 点。真实原生 CPU 加载 32 视图的 62 条共同监督通过两臂核对。[固定共同监督的 GPU 短窗](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-固定共同监督的-windows-gpu-短窗实测)各完成 32 次 FIT 访问和 8 次 AdamW／EMA 更新，独立核对共同实例 56 条及 31 次仅掩膜变化。

- [PSeg-SSDD 旧整数标签实验的第二种子](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-自然保留的第二种子首次短窗)。同一 Q100 初值，种子 5202 两臂各 32 次 FIT 访问、8 次更新，29 次访问仅掩膜不同。[E24 两臂已独立验收](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-第二种子-e24-闭合和独立验收)，各完成 24 轮、4,464 次 AdamW 和 EMA 更新。[固定 DEV187 复验完成](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-第二种子的固定-dev187-实测)，两种子 AP 分别提高 1.680 和 0.806 点，均值 +1.243。 [第二种子几何诊断和两种子标注敏感性](research_round_20260925_global/SSDD_DEV187_GEOMETRY_AND_GT_SENSITIVITY_20261111.md)。固定两种供体分数后第二种子仍有正向整数 AP 差值。候选浮点标注下两组 AP 差值为 −3.113、−3.897 点，收益方向依赖 DEV 标注版本。[字段交叉与半像素平移](research_round_20260925_global/SSDD_DEV187_GEOMETRY_AND_GT_SENSITIVITY_20261111.md#ssdd-dev187-的多边形栅格化与坐标原点敏感性)确认多边形单独解释全部口径差异，正向半像素平移可复现两种子 AP 和 AP75 的反号。 [候选归档 TRAIN 标签](research_round_20260925_global/SSDD_DEV187_GEOMETRY_AND_GT_SENSITIVITY_20261111.md#本地候选归档的-train-标注字节核验)与浮点派生所用源文件逐字节一致，远端版本和像素坐标约定仍待核验。 [正式划分候选包审计](research_round_20260925_global/U57_INTERNAL_DATASET_PROTOCOL_TRACE_20261024.md#候选归档划分与测试图像重复审计)确认 10 张测试 JPEG 与当前 FIT741 训练图同字节。 [作者远端训练标注核验](research_round_20260925_global/PSEG_SSDD_OFFICIAL_TRAIN_PROVENANCE_AND_ENCODINGS_20261111.md)确认 1,857 个训练标注记录与本地逐字节一致。2,041 条 VOC 整数轮廓可由作者 COCO 小数坐标逐顶点截断精确重现。 [训练几何四格实测](research_round_20260925_global/PSEG_SSDD_FLOAT_FIT_FACTORIAL_ACTUAL_20261111.md)中，小数和整数顶点的中心采样分别提高小目标连续 IoU 5.310 和 2.492 点。 [小数 FIT741 全量输入](research_round_20260925_global/PSEG_SSDD_FLOAT_FIT_FACTORIAL_ACTUAL_20261111.md#官方小数-fit741-输入构建和原尺寸栅格实测)已读回，1,606 条原尺寸掩膜改变，两套均无空掩膜。 [RF-DETR 真实读取器复验](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_SAME_VIEW_ACTUAL_20261111.md)核对 32 个增强视图的图像、框、类别及随机状态，四格同保留 55 条非空实例。 [Windows 全量共同监督](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_SAME_VIEW_ACTUAL_20261111.md#windows-真实读取器的完整-fit741-共同监督)在 741 图上共同保留 1,457 条非空实例，另有 1 条中心独有非空。 [小数配对训练方案](research_round_20260925_global/PSEG_SSDD_OFFICIAL_FLOAT_COMMON_TRAIN_PROTOCOL_20261111.md)。 [小数 CPU 真实短训](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_CPU_SHORT_ACTUAL_20261112.md)两臂各 32 次 FIT 访问、8 次 AdamW／EMA，57 条共同实例，30 批掩膜不同。 [DGX 原请求预检](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_CPU_SHORT_ACTUAL_20261112.md#dgx-原训练请求实际预检)完成，CUDA 仅可用 2.91 GiB。 [GB10 两项 CUDA 算子实测](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_CPU_SHORT_ACTUAL_20261112.md#dgx-gb10-的实际-cuda-算子核验)通过，当时可用 2.68 GiB。 [Windows 备用入口](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_CPU_SHORT_ACTUAL_20261112.md#windows-原生-cuda-备用入口)已通过 CPU 预检。 [发布版请求](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_CPU_SHORT_ACTUAL_20261112.md#已发布-windows-入口的实际请求预检)也已通过。 [Windows BF16 CUDA 两臂](research_round_20260925_global/PSEG_SSDD_RFDETR_FLOAT_CPU_SHORT_ACTUAL_20261112.md#windows-原生-cuda-两臂实测)实际各 32 次访问、8 次 AdamW／EMA，56 条共同监督。正式 E24 待验证。 [E24 实际运行预锁](research_round_20260925_global/code/SSDD_WINDOWS_FLOAT_COMMON_E24_20261112/SSDD_WINDOWS_FLOAT_COMMON_E24_OPERATION_PRELOCK_20261112.md)已通过 CPU 预检和完整轮次时钟用例。 [Windows 隔离启动修正](research_round_20260925_global/code/SSDD_WINDOWS_FLOAT_COMMON_E24_ISOLATED_START_20261112/SSDD_WINDOWS_FLOAT_COMMON_E24_ISOLATED_START_AMENDMENT_20261112.md)保留首次前向前退出，按同一训练方案通过真实解释器导入和 FIT741 读取。 [E24 实际进展与验收入口](research_round_20260925_global/code/SSDD_WINDOWS_FLOAT_COMMON_E24_ACCEPTANCE_20261112/README.md)[原生 A 已独立验收](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md)24 轮、17,856 次访问、4,464 次 AdamW／EMA；[中心 B 与完整配对验收](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md#中心-b-闭合与完整配对验收)同为 24 轮、17,856 次访问、4,464 次 AdamW／EMA，[固定 DEV187 小数主结果](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md#dev187-小数主评分实测)为 67.460→70.694 AP，对强参考仅 +0.220 点，低于预锁 +1 门槛。[等量候选和连续轮廓实测](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md#首轮等量候选固定分数与连续轮廓)固定分数后仍 +2.755／+4.009 AP，377 个共同匹配的连续 IoU +0.967 点。[5202 两臂实际短训验收](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md#5202-两臂真实短训验收)各 32 次 FIT 访问和 8 次更新，29 次只改变掩膜。[5202 完整训练与评价入口](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md#5202-原生完整训练与固定评估入口)[原生 A 已验收完整 E24，中心 B 也已完整验收](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md#5202-两臂-e24-独立闭合与固定评价启动)。两臂各 24 轮和 4,464 次更新。[固定 DEV187 两种子复验](research_round_20260925_global/SSDD_WINDOWS_FLOAT_COMMON_E24_NATIVE_ACTUAL_20261112.md#5202-固定小数-dev187-实测与两种子取舍)已完成，配对均值 +2.810 mask AP 点，对强参考 +0.197 点，按原门槛停止追加种子。 [小数主评分入口](research_round_20260925_global/code/SSDD_FLOAT_PRIMARY_DEV187_20261112/PROTOCOL.md)通过五项合成 CPU 检查，实际导出及评分待两组 E24 独立验收。 [Windows 正式评估入口](research_round_20260925_global/code/SSDD_FLOAT_PRIMARY_DEV187_WINDOWS_OWNER_20261112/README.md)通过四项检查及真实合成 JobObject 退出核验。 [连续轮廓复评](research_round_20260925_global/SSDD_DEV187_GEOMETRY_AND_GT_SENSITIVITY_20261111.md#两套标注在连续多边形重叠下的复评)中，标注顶点更换后两种子的 AP 方向仍反转。 [质心与形状四格复评](research_round_20260925_global/SSDD_DEV187_GEOMETRY_AND_GT_SENSITIVITY_20261111.md#固定候选的标注质心与形状交叉复评)在固定轮廓形状时仍出现反号。 [等距长短轴复评](research_round_20260925_global/SSDD_DEV187_GEOMETRY_AND_GT_SENSITIVITY_20261111.md#等距长轴与短轴平移复评)中，两种子在垂直长轴的 AP 方向敏感性更大。 [HRSID 同类复评](research_round_20260925_global/HRSID_DEV705_CONTINUOUS_AP_SENSITIVITY_20261111.md#长轴与垂直方向的等距平移复评)中，等距位移也对垂直长轴的 AP 影响更大。 [两库固定匹配 IoU](research_round_20260925_global/HRSID_DEV705_CONTINUOUS_AP_SENSITIVITY_20261111.md#hrsid-与-ssdd-的固定匹配对称位移)中，中心组多出的方向损失为 0.173 至 0.204 点。 [同字节 FIT 标注核验](research_round_20260925_global/PSEG_SSDD_FLOAT_FIT_FACTORIAL_ACTUAL_20261111.md#同字节训练图的轮廓标注差异)中，10 组官方小数轮廓 IoU 平均 82.280%，对齐质心后 83.598%。

- [SRNet 外部对照的原生 FIT 与全量几何实测](research_round_20260925_global/SRNET_SSDD_FIT741_BASELINE_NATIVE_PATH_20261111.md#全-fit-的裁剪与回贴四组几何实测)。1,661 个真值目标的重建 IoU 为原版 96.414%、匹配回贴 97.988%、中心采样 98.736%。真实训练图另触发一条跨层目标错配。原版 E24 在第 4 轮触及进程显存配额，完成 670 次 SGD 更新。分配器重试已完成 24 轮、4,464 次 SGD 更新和 17,856 次访问，原进程退出及最终权重通过独立验收，固定 DEV187 作者阈值 AP 为 **60.540**，低阈值敏感性为 **61.134**。 [两套标注复评](research_round_20260925_global/SRNET_SSDD_FIT741_BASELINE_NATIVE_PATH_20261111.md#固定-srnet-预测的两套标注复评)的小数 AP 分别为 62.720、63.203，使用原候选及分数。[固定评分和同预算 RF-DETR 对照](research_round_20260925_global/SRNET_SSDD_FIT741_BASELINE_NATIVE_PATH_20261111.md#同一-e24-权重的固定-dev187-评分实测)。两档原生 CPU 导出在一张预选 FIT 图各完成 242 个掩膜的逐像素编码复核。[实测](research_round_20260925_global/SRNET_SSDD_FIT741_BASELINE_NATIVE_PATH_20261111.md#原生两档阈值的真实-fit-cpu-实测)。

- [PSeg-SSDD 等量候选与轮廓诊断](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-重训后的等量候选和轮廓复算)。逐图等量后，各臂 9,024 个非空候选。IoU 0.90 最大一对一覆盖 81→104，两种固定分数下 AP90 均提高，共同匹配 IoU +0.922 点。

- [PSeg-SSDD 固定配对平移上界](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-共同行预测的平移上界)。375 个共同匹配上，原始平均 IoU 优势 +0.922 点，纵向 ±2 后 +0.729 点，二维 ±2 后 +0.254 点。二维对齐后中心在 IoU 0.90 多 15 个固定配对。

- [PSeg-SSDD 固定海陆分层](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-重训后的固定海陆分层)。目标域重训的全水面／含陆地 AP 分别 +1.003／+3.527 点，IoU 0.90 等量候选最大匹配分别 66→82、15→22。保留低阈值对照与冻结源模型的不同结果。

- [DGX 的 HRSID Q164 初始化及 FIT2937 解码](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#dgx-完整-fit2937-接收及独立解码)。DGX 已逐位复现完整 Q164 初值。2,937 张训练图全部通过原编码与 RF-DETR 原生解码字节核验，B/C 实际训练资格仍待完成。

- [DGX 原 B/C 入口的 CPU 初值核验](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#dgx-bc-原训练入口的-cpu-初值实测)。完整训练环境下 Q100、Q164 摘要及 545 个 CPU 张量通过。首次缺依赖的失败保留，实际 GPU 短窗仍待资源准入。

- [HRSID 逐步中心 B 与单次复合中心 C 的真实短窗](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#windows-bc-真实短窗与独立验收)。本机两臂各 32 次 FIT 访问和 8 次更新。16 次直缩逐值一致，16 次裁剪中 13 次出现实际入训掩膜变化。独立验收通过，E24 效用待验证。

- [HRSID 固定 B/C E24 实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#逐步中心与单次复合中心的固定-dev705-实测)。逐步中心 55.881 AP，单次复合 55.828 AP，同训练预算差 −0.053 点，相对更强的同种子自然保留参考差 −0.303 点，按预锁判据停止单次复合配方扩展。

- [HRSID FIT 大目标标签机制预锁](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#fit-全量大目标计数与标签足迹检验预锁)。完整 FIT 有 50 条大目标标注，来自 28 张图、4 个前缀。已完成全部 28 图的 112 视图回放。共同大目标的标签 FN 下降 0.845 点，足迹 IoU 提高 1.829 点，未支持标签收缩解释。

- [HRSID 共同行大目标复算](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#大目标退化及配对组敏感性)。大目标 16 条集中在 3 个前缀组，逐组剔除 APl 差值 −8.958 至 +0.109 点，整体 AP 始终为正。等量候选并固定分数模板后，大目标仍下降。 [大船漏分区域复算](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#大船内部与两像素边带的漏分复算)中，平移后核心、边带的单位面积漏分增量为 +4.79、+11.19 点，核心优先采样未过门。

- [HRSID 固定共同行的 IoU 0.90 缺口](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#共同行-iou-090-缺口与像素预算)。中心独有的 178 个严格覆盖中，176 个原生候选已在 0.75 至 0.90 之间。827 个共同近阈值目标的最少编辑中位数 39→25 像素。两臂在等量候选上无严格一对一分配损失。 [827 个近严格目标的预算上界](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#近严格目标的固定最佳与全候选编辑上界)中，改用全部候选只多恢复 1 个原生目标，中心目标无新增。

- [HRSID 高 IoU 转移的平移上界](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#共同行严格覆盖转移的平移上界)。178 个仅中心达标的真值中，原生掩膜经真值辅助二维 ±2 平移恢复 72 个。17 个受面积比限制，89 个仍未恢复。原进程和独立复算均完成。

- [HRSID 一像素边界带的编辑上界](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#一像素边界带的固定编辑预算)。最佳平移后 129 个失败掩膜中，同预算真值辅助可恢复 90 个，一像素带与整图恢复数一致，其中 87 个为小目标。独立复算完成。

- [HRSID 一像素形态基线实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#一像素二值形态规则的真实评分)。固定中心臂 67,386 条候选，补孔和去孤点的 mask AP 变化 +0.00263 点，AP90 与同编辑量随机臂一致，原固定匹配无严格新增或失守。

- [HRSID FIT114 边界分数与采样相位实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#fit114-冻结边界分数与采样相位对照)。独立核对 414,942 个边界点。55 张留出图上真实相位仅改 4 像素，严格达标净变化为 0，与同编辑量的有序 logits 和打乱相位的总裕量相同。

- [HRSID FIT114 局部强度五折实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#fit114-渲染强度与等编辑量的五折实测)。真实强度在等预算下胜过有序 logits 和置换强度的裕量，弱于绝对 logit 与原掩膜。当前编辑规则止于 FIT。

- [HRSID 输出网格实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#fit114-输出网格的误差下界与可表达性实测)。496 条 FIT 标注上，距离场构造达到 IoU 0.90 的数量为 228→437，净增全部在小目标。粗网格有 3 条不可达证书，未测模型 AP。 [保留原节点的嵌套细格实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#保留原节点的细网格可表达性实测)为 228→436，新增 208 条均为小目标。 [固定候选的单元内残差实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#固定候选上的单元内残差实测)中，五种峰位置均恢复同一条 IoU 0.90 匹配，中点无独有恢复。

- [HRSID FIT 固定查询裁块对照](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#fit-固定查询的原生裁块与低通裁块实测)。16 图的原生与低通裁块按同配额都净增 1 个 IoU 0.90 达标，配对 2 胜 10 平 2 负。直接替换符号时两组 IoU 均下降。

- [Phoenix 外部细化对照的 CPU 编码实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#phoenix-官方样例的-cpu-编码实测)。官方 EfficientViT-XL1 权重已核验，作者示例完成图像编码。提示生成、五轮解码与 SAR 固定候选评分待执行。

- [Phoenix DGX 完整推理和 HRSID FIT 试点](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#phoenix-完整推理与固定-fit-候选试点)。作者样例的单掩膜与批量结果逐像素一致。两图 145 条原候选中，官方 1% 门槛激活 0 条；全非空适配改动 39 条，两个固定配对的平均 IoU 0.848→0.768。

- [OpenCV 新旧最近邻复算](research_round_20260925_global/MASK_RTDETR_HRSID_FIT_CPU_GEOMETRY_PROTOCOL_20261111.md#opencv-5-原生与精确最近邻实测)。Windows 4.5.5 与 5.0.0 默认输出相同。5.0.0 显式精确模式在此前合成坐标上的差异只见于半格平局。[固定 96 个真实训练视图](research_round_20260925_global/MASK_RTDETR_HRSID_FIT_CPU_GEOMETRY_PROTOCOL_20261111.md#opencv-5-在真实-fit-栅格上的直接对照)上，显式精确模式与整数中心 615 条掩膜逐像素一致。 [训练尺寸全范围的合成索引实测](research_round_20260925_global/MASK_RTDETR_OPENCV_AXIS_ENVELOPE_ACTUAL_20261112.md)覆盖 2,252.8 万位置，显式精确模式的 9,722 处差异全在半格。

- [HRSID E24 冻结模型到 SSDD DEV187 的跨库诊断](research_round_20260925_global/HRSID_TO_SSDD_FROZEN_DEV187_PROTOCOL_20261110.md)。六臂评分与独立复算已完成。固定 SSDD DEV187 上三组平均 +0.376 mask AP 点，未达到预设跨库支持门槛。 等量候选的 IoU 0.75 最大覆盖三组增加 5、20、22 个，IoU 0.90 增加 1、0、0 个。 固定共同匹配的 IoU 平均 +0.519 点，纵向方向组合仅两组通过。 [海陆分层](research_round_20260925_global/HRSID_TO_SSDD_FROZEN_DEV187_PROTOCOL_20261110.md#sl-ssdd-海陆分层复算)中，31 张含陆地图的平均 AP −0.686、AP75 +4.578，三组总 AP 均下降。 [同量候选 AP50 复算](research_round_20260925_global/HRSID_TO_SSDD_FROZEN_DEV187_PROTOCOL_20261110.md#含陆地图-ap50-的候选与评分对照)仍下降 4.535 点，固定候选和固定分数的对照均定位到负向影响。

- [Schwegmann 中心船散射掩膜辅助验证](research_round_20260925_global/HRSID_TO_SCHWEGMANN_CENTRAL_SHIP_PROTOCOL_20261110.md)。32 张图、16 个采集组的六臂评分与独立复算完成。中心船平均 IoU +3.906 点，采集数低于预设门槛，保留为描述性结果。 [负例获取](research_round_20260925_global/HRSID_TO_SCHWEGMANN_CENTRAL_SHIP_PROTOCOL_20261110.md#同采集海杂波与疑似目标的实际获取)匹配海杂波 2 条、疑似目标 3 条，组覆盖不足。

- [UEIKAP 四个训练家族标签复核](research_round_20260925_global/HRSID_CROSSSET_EVIDENCE_BOUNDARY_20261108.md#ueikap-四个独立训练采集家族的标签复核)。四例均找到对应 TXT／COCO／AIS，6 条 TXT 类别 1 与 COCO 尾迹掩膜逐值一致。船体类别和整图标签完整性仍待核，预留外测隔离。

- [Mask RT-DETR 掩膜取样的真实 FIT 复算](research_round_20260925_global/MASK_RTDETR_HRSID_FIT_CPU_GEOMETRY_PROTOCOL_20261111.md)。96 个固定视图的小目标纵向绝对质心误差 0.914→0.191 像素，连续栅格 IoU +8.890 点，3／581 条中心输出变空。[原始多边形复核](research_round_20260925_global/MASK_RTDETR_HRSID_FIT_POLYGON_AND_SUPPORT_PROTOCOL_20261111.md)的 IoU +6.874 点，三条空行在当前网格的最高连续 IoU 均低于 0.5。实际模型 AP 待验证。 [Windows CUDA 原训练器](research_round_20260925_global/MASK_RTDETR_AUTHOR_CPU_FIT_QUALIFICATION_PROTOCOL_20261111.md#windows-cuda-原作者两次-fit-更新)已验收两次 AdamW、调度和 EMA。 [固定实例配对](research_round_20260925_global/MASK_RTDETR_AUTHOR_CPU_FIT_QUALIFICATION_PROTOCOL_20261111.md#固定实例的原生与中心-cuda-两步配对)已验收两臂各两步、15 条共同实例，实际训练输入只改变掩膜。 [HRSID FIT2937 同预算 E24 方案](research_round_20260925_global/MASK_RTDETR_HRSID_FIT2937_E24_AUTHOR_PROTOCOL_20261111.md)完成官方 COCO 单类迁移、真实原生读取器及两臂各 8 次更新的资格验收。 原生 A 已自然完成 24 轮并通过[独立验收](research_round_20260925_global/results/MASK_RTDETR_HRSID_FIT2937_NATIVE_E24_INDEPENDENT_ACTUAL_SAFE_20261111.json)，70,560 次 FIT 访问、17,640 次 AdamW／调度／EMA 返回，训练约 8,015.84 秒，Paddle 峰值保留显存约 18.17 GiB。E8／E16／E24 检查点及 E24 状态重载均通过。中心 B 也已自然完成 24 轮，独立核对每臂 70,560 次访问、17,640 次更新以及完全相同的非空支持。 [完整配对验收](research_round_20260925_global/MASK_RTDETR_HRSID_FIT2937_E24_PAIR_ACTUAL_20261112.md)。[单类作者导出](research_round_20260925_global/MASK_RTDETR_HRSID_FIT_ONE_CPU_EXPORT_ACTUAL_20261111.md)在一张 FIT 图实测 100 条原生有序 800² 掩膜，固定 DEV705 已评分。 [评分接口](research_round_20260925_global/MASK_RTDETR_AUTHOR_MASK_SCORE_ADAPTER_ACTUAL_20261111.md)已用固定 FIT 图核对 12 项 COCO 指标及 AP90。 [多图、EMA 与跨图评分实测](research_round_20260925_global/MASK_RTDETR_HRSID_NATIVE_ENDPOINT_EVAL_FIT_QUALIFICATION_20261111.md)验证真实三图的原始 ID 和 300 条掩膜、646 个 EMA 张量、29 图的独立评分一致性。 [逐图导出和独立评分](research_round_20260925_global/MASK_RTDETR_FIXED_ENDPOINT_STREAM_FIT_ACTUAL_20261111.md)从已闭合的训练 EMA 实测三图 300 条候选，两种 COCO 评分口径逐值对齐。[固定 DEV705 原生作者实测](research_round_20260925_global/MASK_RTDETR_HRSID_DEV705_AUTHOR_PAIR_ACTUAL_20261112.md) mask AP **50.304→56.043（+5.739 点）**，AP75 +10.344、AP90 +1.914、小目标 AP +6.345、大目标 AP −14.038。固定一个配对种子，正式 TEST 隔离。 [连续几何实测](research_round_20260925_global/MASK_RTDETR_HRSID_DEV705_AUTHOR_PAIR_ACTUAL_20261112.md#固定候选的连续多边形复算)在同 1,761 条有效标注上将 AP 增益从 +5.757 收窄至 +3.625 点，AP75 +6.330，大目标 AP −14.038。 [候选覆盖与固定匹配实测](research_round_20260925_global/MASK_RTDETR_HRSID_DEV705_CANDIDATE_AND_GEOMETRY_ACTUAL_20261112.md)等量下 IoU 0.75 最大覆盖 +125，固定两种分数模板 AP +5.728／+5.864，共同匹配连续 IoU +1.533 点。 [同一批大船的跨架构诊断](research_round_20260925_global/MASK_RTDETR_HRSID_DEV705_CANDIDATE_AND_GEOMETRY_ACTUAL_20261112.md#两种架构在同一批大船上的误分与漏分)共同 13 条，RF-DETR 主要增漏分，Mask RT-DETR 主要增误分。 [Windows 统一导出入口](research_round_20260925_global/MASK_RTDETR_FIXED_ENDPOINT_STREAM_FIT_ACTUAL_20261111.md#windows-实际-cuda-导出的统一入口)已通过源码和验收检查。 [作者分类语义和真实训练批次归因](research_round_20260925_global/MASK_RTDETR_FIT_MATCH_AND_TARGET_ATTRIBUTION_ACTUAL_20261111.md)核实固定 v2.9.0 实际走框 IoU MAL。四图六个实例的最终普通层查询均未改配，BCE、Dice 随掩膜标签改变。 [密集批次复验](research_round_20260925_global/MASK_RTDETR_FIT_DENSE_ASSIGNMENT_REPLAY_ACTUAL_20261111.md)的 72 个实例中，主格 21 个改配，正查询集合相同。四次额外匹配抽样核对到标签改配 21–29，原生标签随随机点变化改配 41–44。

- [同一 Mask RT-DETR 算子的 SSDD FIT 几何复验](research_round_20260925_global/MASK_RTDETR_PSEG_SSDD_FIT_CPU_GEOMETRY_PROTOCOL_20261111.md)。96 个固定视图，99 条小目标均在两臂非空。连续整数多边形 IoU +4.961 点，栅格参考纵向质心误差减少 0.344 像素。模型 AP 待同预算训练。

- [Mask RT-DETR 原生 Windows CPU 资格](research_round_20260925_global/MASK_RTDETR_AUTHOR_CPU_FIT_QUALIFICATION_PROTOCOL_20261111.md)。官方读取器实际通过 8 张 SSDD FIT 图，646 个官方 COCO 张量逐值加载，一次前向输出 100 个候选。Windows 两步训练在首批前向后受资源保护停止。[DGX ARM CPU 独立两步资格](research_round_20260925_global/MASK_RTDETR_S_DGX_ARM_CPU_TRAIN_QUALIFICATION_PROTOCOL_20261111.md)已验收，AdamW、调度和 EMA 各 2 次，三份原生档案已核对。模型 AP 待完整训练。

- [Mask RT-DETR 的原生／中心配对短窗](research_round_20260925_global/MASK_RTDETR_S_DGX_ARM_CPU_TRAIN_QUALIFICATION_PROTOCOL_20261111.md#第二载体的配对短窗预锁)。沿用作者训练器和相同 SSDD FIT8，目标是验证真实批次中位图缩放是唯一输入差异。合成通过，真实配对待资源准入。

- [FIT114 输入位移实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#fit114-冻结模型的输入位移实测)。单种子 8 个来源组、26 个目标、48 次冻结前向。三个位置相对真值的 IoU 均改善，+1 配准改善受一个来源组影响，−1 配准基本持平。

- [固定点目标值试点](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#固定监督点目标值试点实测)。同一 487 点、三臂各 8 次真实更新，单次复合中心相对逐步中心在裁剪留出上 +0.065 IoU 点，低于预设 0.5 点。连续值对照精确复现。 [多边形覆盖率四臂实测](research_round_20260925_global/HRSID_FIT_FROZEN_VECTOR_OCCUPANCY_ACTUAL_20261111.md)相对源栅格覆盖率 −0.028 IoU 点，8 个留出裁剪组无一提高，按预锁停止该试点。 [方向占据率留出实测](research_round_20260925_global/HRSID_FIT_ORIENTED_OCCUPANCY_ACTUAL_20261112.md)各臂 8 次更新，沿长轴组相对预设最强对照 −0.044 IoU 点，8 组无改善，未通过长训门槛。

- [冻结模型的点监督分配试点](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#冻结模型点监督诊断预锁)。固定八张源图上的分歧富集为同配额随机期望的 1.87 倍。随后同预算 8 次原生投影更新的轮廓指标未达到晋级门槛。

- [HRSID 训练标签的多边形优先对照](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#hrsid-fit-only-多边形优先对照)。456 个固定训练视图已完成。核心裁剪中单次中心相对逐步中心在两种参考下提升 +6.45、+6.27 个几何 IoU 点。模型效用待同预算实测。

- [距离–多普勒迁移的适用范围和验证设计](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#模型迁移决策与海面实例分割先例)。已取得一对有船的同景聚焦 SLC 与复数距压，FFT 数值核验通过，完整配准与模型收益待测。双目录核验含船裁块对应母幅零起点 burst 5，原 XML 的第 9 项与该行序不一致。逐行有效采样及多普勒标定待核。[目录实测](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#同景样本的母幅-burst-行列归属实测)。已核对实测海面 RD 回波实例分割先例和 KuRALS 定位试点边界。[三条验证路径与评分](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#rd-试验的执行顺序与评分)。 [模型迁移与有效格点评分](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#本轮迁移决策与-kurals-pd-的有效格点)。 [零样本、RD 定位和同景轮廓的验证条件](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#泛化结果的命名与主线选择)。 [少标注迁移的强对照与论文决策](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#少标注迁移的对照与论文决策)。 [坐标核验与错位对照](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#坐标核验与轮廓收益的判别试验)。 [结构、权重迁移及同景配准验收](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#从空间模型迁移到-rd-的首轮验收)。

- [RD 功率的方位歧义与复数分支对照](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#复数相位与船体轮廓的输入对照)。合成移位复算中，慢时间中心相差 11 格，功率谱在数值精度内相同。已给出同景功率、复数与错配对照，真实 RD 模型结果待测。



主实验 PLAIN/FULL 每组已验收 **37050 次正式更新**。整数栅格下 FULL 的 mask AP 低 0.166 个百分点，依预设规则停止自动扩训。候选浮点栅格下差值为 +0.786 个百分点，列为评估口径敏感性。374 个固定配对的共同区总误差差值为 +0.047 点，未达到预设 1 点门槛。RF-DETR 原生 BF16 强基线已按完整 E100 调度连续完成 **E24、4,464 次更新**。固定 DEV187 整数 GT 的 mask AP 为 **67.443**，AP75 为 **85.386**。候选浮点 GT 另报。



- [374 对共同区域的实际结果及误差解释](research_round_20260925_global/MAIN_E50_DUAL_GT_FIXED_PAIR_ACTUAL_20261107.md)

- [HRSID 原生 E24 训练与 DEV705 实测](research_round_20260925_global/HRSID_COCO_E24_DEV705_NATIVE_EVALUATION_PROTOCOL_20261109.md)。原训练独立验收 24 轮、17,640 次 AdamW 和 EMA 更新，三处固定归档通过。固定 DEV705 的 mask AP **50.427**、AP75 **54.466**、AP90 **1.466**。HRSID 官方 TEST 继续隔离。[固定候选误差普查](research_round_20260925_global/HRSID_DEV705_NATIVE_CANDIDATE_COVERAGE_PROTOCOL_20261109.md)独立复算确认 1,778 个有效 GT 仅 104 个有 0.90 达标候选，原顺序达到最大一对一匹配数。

- [HRSID 历史 DEV705 固定掩膜平移](research_round_20260925_global/HRSID_DEV705_NATIVE_TRANSLATION_PROTOCOL_20261109.md)。1,049 个近严格配对中，±2 像素真值辅助平移恢复 159 个，361 个受面积比限制。固定上移新增 82 个并损失 48 个既有严格配对。

- [RD 原生格点及输入核验](research_round_20260925_global/RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md#原生-rd-网格与模型接入核验)。64×800 合成图的裁补往返逐格一致，核查了 RF-DETR 默认缩放与补边影响的验证条件。公开母幅目录未提供所需的逐行注释，真实 RD 模型分数待测。

- [SSDD 第二种子短轴复验](research_round_20260925_global/SSDD_FLOAT_COMMON_DEV187_HULL_COCENTER_REPEAT5202_ACTUAL_20261112.md)。233 个细长小船相对当前原生臂的连续 IoU 差为 +1.356 点，真值短轴对齐后 +0.134，长轴对齐后 +1.279。历史强参考对照中未见相同的短轴差值收窄。

- [HRSID 短轴完整投影质量的真实复算](research_round_20260925_global/HRSID_FIT_HULL_CDF_20261112.md)。262 个固定匹配、39 个来源。相对最好的简单摘要增益 +0.080 连续 IoU 点，低于预锁门槛，停止该损失分支进入训练。

- [HRSID 双船共享像素实测](research_round_20260925_global/HRSID_FIT_SHARED_PIXEL_OWNERSHIP_20261112.md)。357 个有效匹配仅 6 对满足条件。真值归属与两项同预算简单规则的连续 IoU 相同，155 个近严格锚无新增 0.90 达标，停止此分支。

- [HRSID 三种子同预算轮廓实测](research_round_20260925_global/HRSID_FIT_CONSENSUS_CONTOUR_20261112.md)。固定 FIT36 全候选 mask AP 从 73.019 到 74.503，比同补删数单模型高 0.938 点。普通多数投票 74.241。达到复验门槛，待独立图组核验。

- [HRSID 三种子轮廓复验](research_round_20260925_global/HRSID_FIT_CONSENSUS_CONTOUR_REPEAT_20261112.md)。来源不重叠的另 36 张 FIT 裁片，mask AP 59.073→60.831；同补删量单模型 59.708，多数投票 60.807。 [单前向内部候选对照](research_round_20260925_global/HRSID_FIT_SINGLE_FORWARD_QUERY_FUSION_20261112.md)在首批裁片未达到门槛。

- [HRSID 纯二值规则同源实测](research_round_20260925_global/HRSID_FIT_RLE_VOTE_SOURCE_BRIDGE_20261112.md)。在首批 FIT36 中，纯二值多数票 mask AP 74.236，原概率排序多数票 74.241，原掩膜 73.019。[SSDD 同规则冻结诊断](research_round_20260925_global/HRSID_TO_SSDD_DEV187_RLE_VOTE_20261112.md)由 37.979 到 38.044，低于 +0.50 点门槛。

- [HRSID 与 SSDD 固定增删数的边界余量](research_round_20260925_global/HRSID_FIT_RLE_VOTE_HEADROOM_20261112.md)。SSDD 原分歧区真值上界比投票高 0.147 IoU 点，完整边界带再高 0.864；其中至少一份供体提出异议的位置占 67.7% 的额外余量。严格 0.90 最多 2 个。

- [HRSID 有符号距离同预算实测](research_round_20260925_global/HRSID_FIT_RLE_SIGNED_DISTANCE_FUSION_20261112.md)。比二值投票 +0.362 AP 点，扩大到任一供体异议与双供体版本指标相同，未过预锁门槛。

- [D-FINE 严格候选覆盖](research_round_20260925_global/DFINE_E24_DEV705_CANDIDATE_COVERAGE_20261112.md)。全部后 NMS 候选将 IoU 0.90 覆盖从 19 增至 21，仍有 1,757 个实例缺少合格掩膜。 [细长小船的真值平移上界](research_round_20260925_global/DFINE_E24_DEV705_AXIS_ORACLE_20261112.md)在 1,425 个标注上将严格达标从 2 增至 11。

- [D-FINE-seg-S 外部对照入口](research_round_20260925_global/DFINE_SEG_EXTERNAL_BASELINE_FIT1_20261112.md)固定 E24 训练与独立验收完成，17,640 次实际更新。DEV705 mask AP 48.160，AP75 51.507，原始导出及评分均已闭合。

- [D-FINE E24 FIT114 原生捕获](research_round_20260925_global/DFINE_E24_HRSID_FIT114_CAPTURE_20261112.md)。109 张核心图和 5 张压力图各做一次原生前向，11,400 个概率平面逐像素复现原掩膜，独立读取验收通过。面积修正未拟合或评分。

- [D-FINE 定额面积校准](research_round_20260925_global/DFINE_DEV705_BOX_MASK_AREA_CALIBRATION_20261112.md)。开发集五折诊断中框比例校准降低面积误差但损伤轮廓 IoU，四项推进条件均未通过。

- [D-FINE FIT109 边界概率排序](research_round_20260925_global/DFINE_E24_FIT109_PROBABILITY_RANK_20261112.md)。概率超过同额几何与置换，但相对原掩膜 IoU −0.159 点、mask AP −0.853 点。

- [D-FINE 细长小船理想掩膜网格上界](research_round_20260925_global/DFINE_DEV705_IDEAL_LATTICE_BOUND_20261112.md)。在框内自由栅格可达而原掩膜未达 0.90 的 1,120 个匹配中，理想 160 网格额外证实排除 21 个，未过分辨率训练推进门槛。

- [D-FINE FIT109 选择性删除](research_round_20260925_global/DFINE_E24_FIT109_SELECTIVE_DELETION_20261112.md)。五折来源交叉拟合，加入概率幅值的 AP 49.450，低于同动作的上下文对照 49.511。

- [D-FINE 检测框截断的原生几何上界](research_round_20260925_global/DFINE_DEV705_NATIVE_BOX_CEILING_20261112.md)。0.90 的 206 个框内排除中，176 个只受框限制，扩 2 像素有 134 个理论可达。

- [D-FINE 固定原掩膜的框外补全上界](research_round_20260925_global/DFINE_DEV705_FIXED_STOCK_COLLAR_20261112.md)。扩框内自由重选像元的 134 个严格可达样本中，只补框外为 0。

- [D-FINE FIT109 框外概率补点](research_round_20260925_global/DFINE_E24_FIT109_BOX_COLLAR_20261112.md)。连通补点 AP 49.325→45.176，固定连续 IoU −1.709 点，停止单独扩框配方。

- [D-FINE 框内同预算编辑上界](research_round_20260925_global/DFINE_DEV705_INSIDE_EDIT_MENUS_20261112.md)。同一 1,329 个固定匹配，等量增删和自由增删的 IoU 0.90 上界分别为 58 与 68 个，原掩膜 2 个。

- [D-FINE FIT109 成对边界头训练](research_round_20260925_global/DFINE_E24_FIT109_PAIRED_POINT_20261112.md)。五折实际训练，AP 49.325→50.124，独立点与打乱对照 50.043／50.077，真实配对未过增量门槛。

- [D-FINE FIT109 灰度消融](research_round_20260925_global/DFINE_E24_FIT109_GRAY_ABLATION_20261112.md)。原位置灰度相对灰度均值和同层置换分别 +0.580／+0.545 AP 点，固定严格匹配 7→6，未通过完整推进门槛。

- [D-FINE FIT109 等量灰度比较](research_round_20260925_global/DFINE_E24_FIT109_GRAY_EQUAL_COUNT_20261112.md)。逐候选共用 6,664 次交换，原位置灰度相对两对照仅 +0.027／+0.023 AP 点，未过门槛。

- [D-FINE FIT109 严格匹配保留试验](research_round_20260925_global/DFINE_E24_FIT109_STRICT_GUARD_20261112.md)。保住 7 个原严格匹配，保留 34／4,406 个候选编辑，AP +0.074 点，按预设停止。

- [D-FINE FIT109 直接交换收益监督](research_round_20260925_global/DFINE_E24_FIT109_DIRECT_UTILITY_20261112.md)。直接损失 AP 50.140，等量时低于同头 BCE 与 Brier，原严格失守 2 个。

- [D-FINE FIT109 固定端点几何上界](research_round_20260925_global/DFINE_E24_FIT109_PAIR_SUPPORT_ORACLE_20261112.md)。固定配对、等量重选、自由增删的严格达标上界为 11／27／38 个。

- [D-FINE FIT109 独立边界端点选择](research_round_20260925_global/DFINE_E24_FIT109_FREE_ENDPOINT_PAIRING_20261112.md)。等量相对固定配对 +1.577 AP，按正收益独立选择相对原掩膜 +3.969 AP，7 个原严格匹配全保留，训练侧门槛通过。

- [D-FINE 点头全 FIT 冻结重训](research_round_20260925_global/results/DFINE_E24_FIT109_FINAL_BCE_REFIT_INDEPENDENT_SAFE_20261112.json)。实际 200 次更新并由独立执行复现，用于后续 DEV705 原模型对照。

- [D-FINE DEV705 裁剪前概率捕获](research_round_20260925_global/DFINE_E24_DEV705_PROBABILITY_CAPTURE_20261112.md)。705 次原前向和 70,500 份原二值复现均已验收。此次捕获未读取标签。

- [D-FINE DEV705 冻结端点评估](research_round_20260925_global/DFINE_E24_DEV705_FREE_ENDPOINT_20261120.md)。原掩膜 AP 48.160，独立选点 50.715，预锁门槛通过，复算逐项一致。

- [TGRS 投稿评议与剩余实验](research_round_20260925_global/SAR_SHIP_TGRS_SUBMISSION_REVIEW_20261120.md)。英文审阅稿已完成。汇总几何误差、同编辑量机制、两种架构与跨库实测，给出强基线、正式评价和成本核验的最少补证据。

- [边界修正论文审阅稿 PDF](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.pdf) · [LaTeX 源码](research_round_20260925_global/paper_boundary_refinement_20261120/boundary_refinement.tex)。保留作者占位，收录 HRSID 同量机制和 PSeg-SSDD 冻结复验。

- [PSeg-SSDD 冻结跨库实测](research_round_20260925_global/DFINE_HRSID_TO_PSEG_SSDD_DEV187_FROZEN_TRANSFER_20261120.md)。浮点 mask AP 17.897→18.234，较同头固定配对 +0.278 点，低于预设推进门槛。[RF-DETR 强载体同量对照计划](research_round_20260925_global/paper_boundary_refinement_20261120/RFDETR_MATCHED_POINT_REFINEMENT_PLAN.md)和[初版对照源码](research_round_20260925_global/code/RFDETR_MATCHED_POINT_REFINEMENT_20261120/README.md)已完成。[真实 FIT 四图接入](research_round_20260925_global/RFDETR_CENTER5202_MATCHED_POINT_REAL_SPOT_20261120.md)已独立复跑。185 个面积合格掩膜逐位重建，两种头各完成两次相同样本更新，真实栅格非零等量写回核验通过。[完整 FIT109 载体](research_round_20260925_global/results/RFDETR_CENTER5202_FIT109_CAPTURE_PUBLIC_SAFE_20261120.json)已验收，6,738 张原掩膜逐位复核。[三种子源端训练](research_round_20260925_global/results/RFDETR_CENTER5202_FIT109_MATCHED_TRAINING_PUBLIC_SAFE_20261120.json)已验收 7,200 次更新。DEV705 原始输出逐字节重放，三种子八策略读出和 67,386 个候选的独立核验已通过，[固定评分已闭合](research_round_20260925_global/RFDETR_CENTER5202_DEV705_MATCHED_RESULT_20261120.md)。三种子主方案均优于原生，平均 +0.794 mask AP 点。同头同量独立选点较固定配对 +0.906 AP 点。与普通同量逐点写回的两项预锁判据未通过，[等预算几何诊断已闭合](research_round_20260925_global/RFDETR_CENTER5202_DEV705_OCCUPANCY_BOUND_ACTUAL_20261120.md)。等面积情况下选点余量 +2.111 连续 IoU 点，放开增删数量额外 +1.001 点。 [下一轮源端对照](research_round_20260925_global/RFDETR_QUERY_CHANNEL_RESIDUAL_FIT109_PRELOCK_20261120.md)固定四种输入、原候选和等量增删，查询贡献投影已通过合成复核。 [FIT109 稀疏编码等价与成本](./research_round_20260925_global/RFDETR_SPARSE_RLE_ENCODING_COST_20261120.md)覆盖 32 个结构分层样本，逐字节等价，编码时间中位数为 90.23 μs 对 988.15 μs。

- [HRSID 裁片近远边缘诊断](research_round_20260925_global/HRSID_FIT_SEAM_CONTEXT_20261112.md)原随机试点完整配对不足，新 40 组已评分，远边缘连续 IoU 高 2.732 点，但严格达标仅多 1 个，按原门槛停止。

- [RD 首轮迁移判别实验](research_round_20260925_global/RD_TRANSFER_PILOT_DECISION_20261112.md)。用同架构三种初始化检验海面 RD 定位迁移。新增局部复数 RD 的失焦轮廓修正方案，包含运动补偿重聚焦、同容量和错配对照。真实 RD 模型分数待测。

- [SSDD DEV187 历史原生平移诊断](research_round_20260925_global/SSDD_DEV187_NATIVE_TRANSLATION_PROTOCOL_20261109.md)。同规则下 248 个近严格配对中 29 个可由 ±2 像素平移恢复，72 个受面积比限制。固定上移新增 13 个并损失 37 个，与 HRSID 的净值方向相反。

- [HRSID FIT 的原生 164 查询与候选保留对照](research_round_20260925_global/HRSID_FIT_NATIVE_QUERY_RETENTION_PROTOCOL_20261109.md)。实测全查询严格匹配 37→39，等量非空保持 37。密集压力图在 0.50 多 36 个，0.90 仍为零。独立复算后按预设门槛停止筛选分支。

- [HRSID FIT 固定查询轮廓几何](research_round_20260925_global/HRSID_FIT_FIXED_CONTOUR_GEOMETRY_PROTOCOL_20261109.md)。主层放宽整体恢复 51/234，局部同预算恢复 37/234，密集层分别为 0/59 与 19/59。按预设门槛优先验证整体平移的预测信号。

- [HRSID 同一查询的框掩膜中心偏差](research_round_20260925_global/HRSID_FIT_BOX_SHIFT_PROTOCOL_20261109.md)。实测框差、掩膜差与常量的严格匹配均为 51，原生为 37；拟合组均失守 15/37，框差未过门。原生掩膜重采样有合成像素中心偏移证据，真实增强重放待检验。

- [HRSID FIT 训练标签采样相位](research_round_20260925_global/HRSID_FIT_RESIZE_PHASE_REPLAY_PROTOCOL_20261109.md)。114 图、456 个配对视图实测，小目标纵向偏差 +0.876→−0.120 原图像素，参考 IoU 0.795→0.952。保留行变动 3 失 1 增，独立复算通过，进入配对训练资格。

- [HRSID DEV705 等量候选覆盖实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#关闭模型的候选覆盖与图内分配诊断)。逐图非空候选等量后，三种子的 IoU 0.90 最大匹配数分别增加 98、70、113。[5203 独立读回](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#5203-实测及源域与外部域比较)。

- [HRSID DEV705 跨图分数交叉对照](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#等量候选的跨图分数排序对照)。两种供体分数固定后，中心候选 mask AP 仍高 4.526 至 5.062 点。固定候选换分数的最大绝对变动为 0.298 点。

- [HRSID 共同检出船舶的掩膜方向实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#固定-iou-050-实例的掩膜几何与方向核验)。两个种子的 y 质心偏差分别由 +0.696、+0.517 收敛到 −0.079、−0.098 像素。原生掩膜上移的收益在中心臂消失。

- [单次中心的真实 FIT 审计](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#dgx-实测与共同行资格)。DGX 原始 SSDD 741 视图和 HRSID 456 视图闭合并独立复算。直缩 3,571 条共同行掩膜一致。裁剪在 SSDD 改变 639／644 条，HRSID 主层改变 635／638 条。自然 C 在 HRSID 多 3 条非空监督。新的共同行加载器通过 4 个真实 FIT 视图。短训监督入口已通过源码预检并在当前占用下拒绝启动。直缩复用候选经 456 个真实 FIT 视图双臂逐值验收；16 个固定视图的开启审计计时中，主层与压力层直缩耗时中位比减少 59.0% 和 72.0%。

- [HRSID FIT 与 SSDD DEV 图像内容筛查](research_round_20260925_global/HRSID_SSDD_CROSSSET_VISUAL_CONTENT_SCREEN_PROTOCOL_20261111.md)。两个已核对集合的编码与 RGB 精确重复均为零。近似筛查未通过变换正对照，采集独立性待核。

- [独立外部数据核验](research_round_20260925_global/HRSID_CROSSSET_EVIDENCE_BOUNDARY_20261108.md#2026-11-10-独立外部数据入口与标签边界)。实际读回 Schwegmann 的 23 条影像掩膜配对，核对 UEIKAP 来源预留和 AIR-SARShip 标签边界。[OSSDD 训练分片](research_round_20260925_global/HRSID_CROSSSET_EVIDENCE_BOUNDARY_20261108.md#ossdd-训练分片的实际标签读回)的旋转框派生掩膜已完成三个样本核验。

- [HRSID 漏分的面积与触边分层实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#面积加权漏分的失败范围)。两个种子的全体像素错误合计下降，大型贴边小样本组的净错误均增加。

- [HRSID 训练掩膜相位的配对训练](research_round_20260925_global/HRSID_FIT_RESIZE_PHASE_PAIRED_TRAIN_PROTOCOL_20261109.md)。同机两臂各通过 32 次访问、8 次 AdamW 和 EMA 的真实资格。图像与框配对一致，29 批掩膜不同。首组两臂各通过 24 轮、17,640 次 AdamW 和 EMA 更新及 E1/E8/E24 档案验收。DEV705 原始 GT 的 mask AP 为 A **50.434**、B **55.551**，相对较强原生参考 **+5.117 点**，独立复算通过。[后续种子 5202、5203 已预锁](research_round_20260925_global/HRSID_FIT_RESIZE_PHASE_REPEAT_SEEDS_PROTOCOL_20261109.md)，四个真实短窗已通过独立验收。5202 两臂均独立验收 E24，访问顺序相同。固定 DEV705 的 A 为 **51.333**、B 为 **56.131**，首个确认种子提升 **+4.799 点**，正式 TEST 未开启。 首组与首个确认组均为正，5203 两臂各独立验收 E24，固定 DEV705 的 A 为 **50.661**、B 为 **55.411**。三组平均提升 **4.888 点**，通过预锁的开发集效用门。三种子汇总规则的 9 项合成测试通过。 [共同行对照、方向合成实测及 SSDD 预案](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md)。 共同行训练、短窗与 E24 验收、DEV705 准入及配对几何入口通过 56 项合成测试。真实共同行短窗已验收。每臂 32 次访问、8 次更新，29 次访问中实际入训掩膜不同。原生臂 E24 已独立验收，共 70,560 次访问、17,640 次 AdamW 和 EMA。原中心臂在第 22 轮中断，已核对 21 个完整轮次，原退出回执缺失。新中心臂从相同 COCO 初值重新运行，第 1 轮已完成，各记录 735 次 AdamW 与 EMA 更新。E24 验收与配对评价待完成。B/C 长训、固定 DEV705 准入、配对几何和关闭计划均已通过各自合成测试。真实 B/C 短窗待资源交接。 [DEV705 组构成敏感性实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#dev705-文件名前缀组敏感性实测)显示，[5201–5203 三个种子](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#第三个种子的来源组敏感性实测)的 AP 和 AP75 在全部 2,048 次抽样与逐一移除 28 组时均为正。 [纵向三臂 FIT 实测](research_round_20260925_global/HRSID_FIT_VERTICAL_DIRECTION_REPLAY_PROTOCOL_20261109.md)通过方向门槛，原生与反射相对纵向中心分别为 +0.988 与 −0.718 原图像素。

- [SSDD FIT 损失采样复验](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-fit-固定匹配后的损失采样)。裁剪 B/C 标签 304／404,352 变化，约为均匀参照 3 倍。固定预测下整体加权损失 −0.011095，小目标 +0.012432。

- [SSDD FIT 匹配点标签复验](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-fit-冻结匹配点的标签变化)。原 30 个非空视图逐值通过。裁剪 B/C 完整掩膜 24／24 改变，原匹配点标签只改变 6／31,104。模型效用待同预算实测。

- [Windows PSeg-SSDD 独立长训](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#windows-pseg-ssdd-短训通过及独立长训)。 两臂 GPU 短训均通过独立验收，正式 E24 两臂已通过独立验收。首个 DEV 导出在前向前触发 CUDA 初始化错误，修复后的独立复跑待评分。[固定 DEV187 阶段入口](research_round_20260925_global/code/SSDD_DEV187_STAGE_WORKER_20261111/ssdd_dev187_stage_worker.py)已通过合成测试，实际评价待两臂关闭及验收。

- [SSDD 相位迁移入口和 Q100 初始化实测](research_round_20260925_global/HRSID_MASK_PHASE_COMMON_SUPPORT_AND_SSDD_TRANSFER_DESIGN_20261109.md#ssdd-迁移入口与-q100-初始化实测)。已核验完整初始张量，FIT741 隔离目录实际完成并独立读回。长训验收、导出和评分候选已联测，DGX 已完成 741 个真实增强视图，两臂保留同一 1,445 条非空监督，裁剪小目标纵向偏移 +0.582→−0.026 原图像素。DGX Q100 差异定位至一项位置编码，独立副本已恢复原完整初值摘要。正式装配的 DGX CPU 初值验收已通过，GPU 短窗等待显存准入。独立纵向三臂通过反转门槛，连续面积下裁剪小目标 IoU 为原生 0.845、逐步中心 0.933、单次中心 0.955。HRSID FIT114 原账本复现，主层裁剪小目标同指标为 0.687→0.814→0.882。 [DGX 实测回执](research_round_20260925_global/results/SSDD_FIT741_DGX_CPU_REPLAY_ACTUAL_SAFE_20261110.json)。Windows CPU 复验正常关闭，21 个共享字段数值一致，未执行模型前向或评分。[Windows 实测回执](research_round_20260925_global/results/SSDD_FIT741_WINDOWS_CPU_REPLAY_ACTUAL_SAFE_20261110.json)

- [SSDD 训练匹配的采样归因](research_round_20260925_global/RFDETR_E24_FIT_MATCHER_COST_ATTRIBUTION_PROTOCOL_20261109.md)。DGX 30 图精确重放，分层降幅 0.321 点，按预设门槛停止；后续诊断高 IoU 候选。

- [SSDD 双相位掩膜几何](research_round_20260925_global/RFDETR_E24_FIT_DUAL_PHASE_MASK_GEOMETRY_PROTOCOL_20261109.md)。首组 42/55 缺严格候选，最优标量阈值双相位恢复 3/42，按门槛停线。

- [SSDD 冻结空间基底的嵌套掩膜拟合](research_round_20260925_global/RFDETR_E24_FIT_NESTED_MASK_BASIS_ORACLE_PROTOCOL_20261109.md)。固定基底的系数拟合双相位恢复 18/42，标量对照 3/42。

- [SSDD 原生 BF16 系数回放](research_round_20260925_global/RFDETR_E24_FIT_NATIVE_COEFFICIENT_REPLAY_PROTOCOL_20261109.md)。保持共享偏置，仅改系数恢复 19/42，系数相对范数偏大，下一项检验有限改动。

- [SSDD 有界系数实测](research_round_20260925_global/RFDETR_FIT_BOUNDED_COEFFICIENT_ORACLE_PROTOCOL_20261109.md)。迭代 20/42、一步 15/42、偏置 3/42，进入冻结原生推理的同预算全候选试验。

- [SSDD 冻结系数读出学习对照](research_round_20260925_global/RFDETR_FIT_FROZEN_COEFFICIENT_SCOUT_PROTOCOL_20261109.md)。各 484 步，内外侧差 mask AP 70.902，原生 72.563。交叉读出显示严格损失来自原匹配行的扩张。

- [SSDD 原图有界系数教师](research_round_20260925_global/RFDETR_FIT_ORIGINAL_GRID_TEACHER_PROTOCOL_20261109.md)。学生 AP 72.495，原生 72.563；真值保护未过门槛。训练点拟合消除 60.52% 教师差距，恒等目标仍有漂移。

- [SSDD 教师修正与严格保持的局部梯度诊断](research_round_20260925_global/RFDETR_FIT_TEACHER_DIRECTION_PROBE_PROTOCOL_20261109.md)。两半方向均冲突。普通投影保留 61.84% 拟合改善并新增 1 个严格失守，未过门。

- [SSDD 固定候选的有界掩膜收益诊断](research_round_20260925_global/RFDETR_FIT_BOUNDED_ACTION_HEADROOM_PROTOCOL_20261109.md)。111 图真值引导拟合将 AP 72.563 提到 80.659，统一偏置为 73.081，保留全部原严格配对。仅用于确定下一条无真值预测机制。

- [SSDD 边界双侧局部证据](research_round_20260925_global/RFDETR_FIT_LOCAL_SIGNED_EVIDENCE_PROTOCOL_20261109.md)。五组各 96 次实际更新。114 张历史校准图上局部 logits 的固定匹配净裕量领先，法线配方按规则停止。

- [SSDD 局部 logits 全候选编辑与弃权](research_round_20260925_global/RFDETR_FIT_SELECTIVE_LOGIT_ACTION_PROTOCOL_20261109.md)。预设风险门未找到合格阈值。全强制次要对照较原生 +1.621 AP 点，[固定归因](research_round_20260925_global/RFDETR_FIT_FORCED_LOGIT_CROSSREAD_PROTOCOL_20261109.md)中仅原匹配 +1.686 点，进入前瞻强对照准备。

- [SSDD DEV187 固定局部 logits 前瞻实测](research_round_20260925_global/RFDETR_DEV187_FIXED_LOGIT_PROSPECTIVE_PROTOCOL_20261109.md)。有序局部 logits 较 E24 +1.127 AP 点，较 E100 +0.405 点，固定配方停线。[严格保护诊断](research_round_20260925_global/RFDETR_DEV187_STRICT_RETENTION_CROSSREAD_PROTOCOL_20261109.md)恢复 AP90，但相对 E100 的 AP 差仍低于 1 点。

- [SSDD 同八像素预算的补删比例](research_round_20260925_global/RFDETR_FIT_ASYMMETRIC_EDIT_PROTOCOL_20261109.md)。真值比例机会门通过，预测分配 AP 低 0.178 点。[固定归因](research_round_20260925_global/RFDETR_FIT_ASYMMETRIC_CROSSREAD_PROTOCOL_20261109.md)显示下降主要出现在原匹配行。

- [SSDD 候选条件的配额结果估计](research_round_20260925_global/RFDETR_FIT_QUOTA_OUTCOME_PROTOCOL_20261109.md)。多阈值头停线。[同预算机会诊断](research_round_20260925_global/RFDETR_FIT_RANK_QUOTA_ORACLE_AP_PROTOCOL_20261109.md)中真值排序较四补四删 +3.016 AP 点，[同预算点前缀实测](research_round_20260925_global/RFDETR_FIT_PREFIX_RANK_LOSS_PROTOCOL_20261109.md) 主组相对普通成对排序 AP +0.366 点，相对 BCE AP90 +1.081 点、AP75 −0.557 点，未通过前瞻扩展门槛。[固定 COCO 匹配归因](research_round_20260925_global/RFDETR_FIT_AP75_MATCH_ATTRIBUTION_PROTOCOL_20261109.md) 已实际完成。主组 AP75 的 −0.557 点来自达标边变化，只换 IoU 优先顺序的差值为零。[失守来源和拟合普查](research_round_20260925_global/RFDETR_FIT_AP75_ANCHOR_CENSUS_PROTOCOL_20261109.md) 的五条直接失守边均仅 BCE 后达标，拟合侧对应可控支持为 7 个配对、4 个内容组。[484 图双头五折对照](research_round_20260925_global/RFDETR_FIT_AP75_BROAD_SUPPORT_PROTOCOL_20261109.md) 中，扩展训练只多救回 1 个固定配对，难例支持筛查未通过。[固定多阈值动作实测](research_round_20260925_global/RFDETR_FIT_COCO_ACTION_UTILITY_OOF_PROTOCOL_20261109.md) 略高于 BCE，低于全样本前四排序，未过保持与推进门槛。[候选分侧秩实测](research_round_20260925_global/RFDETR_FIT_SIDE_CONTEXT_RANK_PROTOCOL_20261109.md) 在 96 步与原输入高阈值总数持平，384 步少 13 次，未推进。[翻转对齐实测](research_round_20260925_global/RFDETR_FIT_ALIGNED_FLIP_EVIDENCE_PROTOCOL_20261109.md) 增加 117 个正确翻转，高阈值通过较原 38 维头少 2 次，未通过推进门。固定配对中新增 38 次、失守 40 次，两动作真值选择的上限较原头多 38 次。[嵌套五折选择实测](research_round_20260925_global/RFDETR_FIT_NESTED_VIEW_SELECTION_PROTOCOL_20261109.md) 中高阈值通过比原头少 4 次，未过安全与收益门。

- [SSDD 原生掩膜网格诊断](research_round_20260925_global/RFDETR_E24_FIT_NATIVE_GRID_CANCELLATION_PROTOCOL_20261109.md)。真实错分抵消下降 2.249 个百分点，低于预设 5 点准入。

- [HRSID 原生 FIT 首轮](research_round_20260925_global/HRSID_NATIVE_FIT_FIRST_EPOCH_PROTOCOL_20261109.md)。已完成并独立验收 735 次更新和完整原生检查点。

- [SSDD 预测轮廓的切向对应](research_round_20260925_global/RFDETR_E24_FIT_CONTOUR_CORRESPONDENCE_PROTOCOL_20261109.md)。对齐未胜出，按预设五项图像配对门槛停线。

- [SSDD 小船的有符号错分诊断](research_round_20260925_global/RFDETR_E24_FIT_SIGNED_BOUNDARY_EVIDENCE_20261109.md)。两种秩候选均未过预设门槛，保留补删分项和实际覆盖。

- [等像素预算的实例间分配](research_round_20260925_global/RFDETR_E24_FIT_EQUAL_EDIT_ALLOCATION_PROTOCOL_20261109.md)。三组各 14,864 次翻转，估计交并比组低于原生与置信度，按规则停止。

- [严格掩膜排名实测与 FIT 预锁检验](research_round_20260925_global/RFDETR_FIXED_MASK_RANK_WITNESS_AND_FIT_PROTOCOL_20261109.md)。学习秩较原生 AP 低 0.217 个百分点，按规则停止。固定前缀的完美 16 像素编辑上限仅覆盖约四成小目标候选。

- [HRSID 真实空目标与稠密 FIT 输入资格](research_round_20260925_global/HRSID_REAL_FIT_NATIVE_MATCH_PROTOCOL_20261109.md)。空目标与稠密目标的反向均通过，164 查询逐组覆盖全部 163 个实例。

- [HRSID 原生 COCO FIT 目录资格](research_round_20260925_global/HRSID_FIT_NATIVE_COCO_LAYOUT_PROTOCOL_20261109.md)。2,937 张 FIT PNG 与 9,260 条派生标注已落盘并独立核验。

- [HRSID E24 的 DEV705 固定评分](research_round_20260925_global/HRSID_COCO_E24_DEV705_NATIVE_EVALUATION_PROTOCOL_20261109.md)。完成 E24 后使用冻结预测和原始 GT 评价。

- [HRSID DEV705 输入审计](research_round_20260925_global/HRSID_OFFICIAL_PNG_DEV705_AUDIT_PROTOCOL_20261109.md)。705 图和 1,782 条原始标注已核验，保留 4 条空栅格记录。

- [HRSID 官方 PNG FIT 审计实测](research_round_20260925_global/HRSID_OFFICIAL_PNG_FIT_PIXEL_LABEL_AUDIT_PROTOCOL_20261109.md)。全量 FIT 固定增强后有 8,505 个非空目标和 99 个无目标视图。

- [AdamW 历史状态对照实测](research_round_20260925_global/RFDETR_E24_STRICT_OPTIMIZER_PAIR_ACTUAL_20261109.md)。F/S 各 372 次更新，首梯度完全一致。S 严格覆盖净增 10，AP 低 0.573 个百分点，按规则停线。

- [严格反向路径的 AdamW 等预算对照](research_round_20260925_global/RFDETR_E24_STRICT_OPTIMIZER_PAIR_PROTOCOL_20261109.md)。固定 F/S 首步门槛、每组 372 次更新和 DEV187 分支规则。

- [严格反向首步实测](research_round_20260925_global/RFDETR_E24_STRICT_BACKWARD_REPLAY_ACTUAL_20261109.md)。两组真实 FIT 复验全梯度逐元素一致，允许推进同反向路径的公平优化器对照。

- [DINO 高效注意力反向实测与确定性控制](research_round_20260925_global/RFDETR_E24_EFFICIENT_ATTENTION_BACKWARD_ACTUAL_20261108.md)。骨干外部反向边界精确一致，内部高效注意力节点局部复现分歧。 首次严格反向复验维持原 cuBLAS 环境。

- [HRSID 跨数据集证据范围](research_round_20260925_global/HRSID_CROSSSET_EVIDENCE_BOUNDARY_20261108.md)。官方 PNG 归档全量字节和成员 CRC 已核验，保留 JPG、空栅格和历史测试接触记录。

- [双算子联合反向控制实测](research_round_20260925_global/RFDETR_E24_COMBINED_SAMPLING_BACKWARD_CONTROL_ACTUAL_20261108.md)。已观测骨干首特征边界逐字节稳定，patch 入梯度仍分叉，完整配对暂缓。

- [同图反向节点及同梯度 AdamW 首步实测](research_round_20260925_global/RFDETR_E24_SAME_GRAPH_NODE_AND_ADAMW_STEP_ACTUAL_20261108.md)。定位 9 个网格采样和 2 个双线性上采样分叉。固定梯度后历史状态改变首步幅度和方向。

- [双线性采样反向控制实测](research_round_20260925_global/RFDETR_E24_GRID_BACKWARD_CONTROL_ACTUAL_20261108.md)。原生 CUDA 前向逐字节一致，全部受控反向交给 CPU 后仍观察到 1.096% 梯度差。

- [四次首窗复放与反向差异](research_round_20260925_global/RFDETR_E24_FIRST_GRADIENT_REPLAY_ACTUAL_20261108.md)。同臂差异落在跨臂范围内，已核验的前向及损失一致。下一项只控制采样反向。

- [AdamW 配对实测及首梯度资格失败](research_round_20260925_global/RFDETR_E24_OPTIMIZER_FIRST_GRADIENT_GATE_ACTUAL_20261108.md)。每臂 372 次真实更新，首梯度差异集中在骨干，停止 DEV 评价并锁定首窗复放。

- [固定 E24 的 AdamW 历史状态对照协议](research_round_20260925_global/RFDETR_E24_OPTIMIZER_PRESERVATION_PROTOCOL_20261108.md)。等在线权重、EMA、学习率和增强序列，预锁首梯度资格及短程停走规则。

- [DGX 四端点保留掩膜几何实测](research_round_20260925_global/RFDETR_DGX_FOUR_ENDPOINTS_GEOMETRY_ACTUAL_20261108.md)。E100 严格覆盖较同运行 E24 净增 17 个，较独立 E24 少 19 个。

- [DGX 连续 E100 四端点实际评分](research_round_20260925_global/RFDETR_NATIVE_E100_DGX_FOUR_ENDPOINTS_ACTUAL_20261108.md)。同运行 E24/E50/E100 的 mask AP 为 67.866/67.729/68.165。E100 相对 E24 的 AP75 +1.648，小目标 AP −0.339。

- [优化器状态分支的原文及源码](research_round_20260925_global/RFDETR_OPTIMIZER_STATE_PRIMARY_PRIOR_20261108.md)。固定检查点保留与重置已有先例，可用于排查短热启动的几何回落。

- [FIT 冻结教师边界诊断实测](research_round_20260925_global/RFDETR_FIT_TEACHER_BOUNDARY_ACTUAL_20261108.md)。3/26 符合可配对几何回落，净改善见于 2 个图组，依预注册规则停止固定软教师分支。

- [DGX 评估资源预检与重新准入](research_round_20260925_global/RFDETR_NATIVE_E100_DGX_ALT_EVAL_RESOURCE_ADMISSION_20261108.md)。首次预检退出 1，未前向。新运行按长期服务共存与更低资源上限准入。

- [连续端点 DGX 同机补充评估协议](research_round_20260925_global/RFDETR_NATIVE_E100_DGX_ALT_EVAL_PROTOCOL_20261108.md)。受限于归档传输速率，四个端点另用同一 DGX 数值路径，端点选择不变。

- [DGX 连续 E100 闭合与三端点评估协议](research_round_20260925_global/RFDETR_NATIVE_E100_REMOTE_CLOSED_EVAL_PROTOCOL_20261108.md)。已完成 18,600 次更新。远端 OS 退出与归档通过独立核对，保留本机原 SSH 回执缺口。

- [FIT 增强图冻结教师边界可行性协议](research_round_20260925_global/RFDETR_FIT_TEACHER_BOUNDARY_PROTOCOL_20261108.md)。预锁真实增强、掩膜配对和继续门槛。

- [DGX 首次 E100 闭合及新 E100 启动](research_round_20260925_global/RFDETR_NATIVE_E100_FAILURE_RECOVERY_ACTUAL_20261108.md)。首次运行最后记录 E32，已独立闭合。修复进程扫描后，从相同初始权重新启动并核对 GPU 进程。

- [数学、物理、雷达与近期分割方法原文源码续查](research_round_20260925_global/PRIMARY_METHODS_SOURCE_AUDIT_CONTINUATION_20261108.md)。包含可微分水岭、复极化和去斑、结构预训练、可复训分割对照，以及可证伪的候选重叠诊断。

- [RF-DETR E24 邻船重叠实测](research_round_20260925_global/RFDETR_E24_FIT_CANDIDATE_OVERLAP_ACTUAL_20261108.md)。516 张 FIT 拟合图上，857 个低 IoU 匹配实例中有 33 个涉及邻船预测重叠，已用独立算法复算。

- [等点数边界采样诊断协议](research_round_20260925_global/RFDETR_E24_FIT_POINT_SAMPLING_RISK_PROTOCOL_20261108.md)。先核查原生覆盖和同一均匀 BCE 目标的估计方差，达到预锁门槛后再进入真实训练式验证。

- [等点数边界采样固定 E24 实测](research_round_20260925_global/RFDETR_E24_FIT_POINT_SAMPLING_RISK_ACTUAL_20261108.md)。96 图、178 个匹配实例。小实例 357/744 次原生采样未命中边界错分，分层方差通过门槛，进入训练式验证。

- [E24 训练式点覆盖复核协议](research_round_20260925_global/RFDETR_E24_TRAIN_STYLE_POINT_SAMPLING_PROTOCOL_20261108.md)。采用真实训练增广、五层匹配和 13 个查询组，单列成本与训练效用。

- [E24 真实训练式点覆盖与方差结果](research_round_20260925_global/RFDETR_E24_TRAIN_STYLE_POINT_SAMPLING_ACTUAL_20261108.md)。2,535 次匹配验证降方差门槛。39 个增强后 GT 在并集上均有错分点命中。

- [等点数采样成本协议与实现](research_round_20260925_global/RFDETR_E24_POINT_SAMPLER_FULL_STEP_COST_PROTOCOL_20261108.md)。测真实前反向并检查 Dice 一致，计入边界准备成本。

- [分层采样 V2 前反向成本实测](research_round_20260925_global/RFDETR_E24_POINT_SAMPLER_COST_V2_ACTUAL_20261108.md)。Dice 完全一致，时延略超预锁上限，V2 停在成本验证。

- [分层采样 V3 批量抽样与复测协议](research_round_20260925_global/RFDETR_E24_POINT_SAMPLER_COST_V3_PROTOCOL_20261108.md)。按真值分组批量抽样，沿用 V2 时延门槛。

- [分层采样 V3 前反向成本实测](research_round_20260925_global/RFDETR_E24_POINT_SAMPLER_COST_V3_ACTUAL_20261108.md)。同会话配对中位数通过成本门槛、Dice 完全一致。整轮训练耗时和 AP 待配对训练。

- [E24 等目标 B/D 热启动配对训练协议](research_round_20260925_global/RFDETR_E24_EQUAL_RISK_WARM_BD_SCOUT_PROTOCOL_20261108.md)。每臂 372 次更新，固定同机 E24 和 DEV187 评价。

- [B/D 首次导入退出与实际启动](research_round_20260925_global/RFDETR_E24_WARM_BD_IMPORT_RECOVERY_ACTUAL_20261108.md)。恢复版通过依赖检查并进入实际更新。

- [E24 等目标 B/D 实训与 DEV187 固定评价](research_round_20260925_global/RFDETR_E24_EQUAL_RISK_WARM_BD_SCOUT_ACTUAL_20261108.md)。D 相对同预算 B 的 AP 增加 1.091 点，相对同机 E24 低 0.188 点，按预锁规则停止此短训配方扩展。

- [E24 原生损失 A 热启动对照协议](research_round_20260925_global/RFDETR_E24_NATIVE_WARM_A_CONTROL_PROTOCOL_20261108.md)。固定原预算与数据，验证高 IoU 覆盖是否也在原生损失下回落。

- [原生 A 实测与固定共同查询交叉](research_round_20260925_global/RFDETR_E24_NATIVE_WARM_A_CONTROL_ACTUAL_20261108.md)。A 的 AP 与 D 接近，严格覆盖也回落，预锁解释落在混合区间。

- [全部 100 个原始查询覆盖协议](research_round_20260925_global/RFDETR_WARM_RAW100_COVERAGE_PROTOCOL_20261108.md)。区分候选筛选遗漏与原始掩膜覆盖缺失。

- [全部 100 个原始查询实测](research_round_20260925_global/RFDETR_WARM_RAW100_COVERAGE_ACTUAL_20261108.md)。A/B/D 严格覆盖丢失分别有 36/37、39/39、41/42 在原始查询中也缺失。

- [FIT 匹配状态交叉读出实测](research_round_20260925_global/RFDETR_E24_FIT_MATCH_CROSSREAD_ACTUAL_20261108.md)。秩的匹配候选独立编辑未改变 AP 或 AP75，停止判定保持。

- [FIT 等结构选择器实测与停止判定](research_round_20260925_global/RFDETR_E24_FIT_EQUAL_HEAD_SCOUT_ACTUAL_STOP_20261108.md)。同预算秩相对排序略好，校准后未达到锁定的 AP/AP75 门槛，停止进入 DEV。

- [完整 FIT741 CUDA 原生采集实测](research_round_20260925_global/RFDETR_E24_FIT741_NATIVE_CUDA_CAPTURE_ACTUAL_20261108.md)。741 图已独立验收，60,881 个船舶候选、19,917,672 个带内 logits；固定匹配与等结构头协议已锁。

- [同图 CUDA 接线验收与 FIT 主采集设备](research_round_20260925_global/RFDETR_E24_FIT_NATIVE_WINDOWS_CUDA_ACTUAL_20261108.md)。本机实际 CUDA 原件通过独立复核，完整 CUDA 采集锁为选择器的主输入。

- [第一张真实 FIT 图的原生捕获已独立验收](research_round_20260925_global/RFDETR_E24_FIT_NATIVE_CPU_PILOT_ACTUAL_20261108.md)。90 个船舶候选、19,363 个原图带内 logits；完整 FIT 采集路径已冻结。

- [FIT 选择器的冻结划分与原生采集协议](research_round_20260925_global/RFDETR_E24_FIT_NATIVE_CAPTURE_AND_SCOPE_20261108.md)。FIT741 分为 516/114/111 张，同字节图像成组；候选采集与等支持灰度特征已通过合成测试。

- [E24 实际预测边界带的限额编辑上限](research_round_20260925_global/RFDETR_E24_PRODUCTION_BOUNDARY_ORACLE_ACTUAL_20261108.md)。K=16 新增 90/377 双达标，超过预设的 20/377 机会门，下一步进入 FIT 选择器试验。

- [E24 双标注限额修边上限实测](research_round_20260925_global/RFDETR_E24_SIGNED_EDIT_ORACLE_ACTUAL_20261107.md)。每实例最多改 16 或 32 像素，GT 边界带联合编辑分别新增 53 或 103 个双达标实例，下一项锁定实际预测支持。

- [DGX 连续 E100 已启动与等预算修边诊断方案](research_round_20260925_global/RFDETR_E100_ORIGINAL_START_AND_SIGNED_EDIT_ORACLE_PLAN_20261107.md)。E100 固定为主要端点，限额编辑上限的整数计算已通过合成穷举对照，实际数据待执行。

- [E24 双标注边界误差定位实测](research_round_20260925_global/RFDETR_E24_BOUNDARY_LOCALIZATION_ACTUAL_20261107.md)。224 个双标注严格阈值未达标实例中，2 像素共同边界带聚集 64.69% 的漏分与 71.96% 的溢出。

- [RF-DETR E24 的真实 DEV187 双标注评价与误差诊断](research_round_20260925_global/RFDETR_E24_DEV187_ACTUAL_EVALUATION_20261107.md)

- [全部原始查询覆盖实测与高 IoU 缺口](research_round_20260925_global/RFDETR_E24_RAW_QUERY_GEOMETRY_ACTUAL_20261107.md)

- [E24 原始查询诊断首次资源失败及后续核验](research_round_20260925_global/RFDETR_E24_RAW_QUERY_FIRST_ORIGINAL_FAILURE_20261107.md)

- [RF-DETR 连续 E24 实测与原生断点](research_round_20260925_global/RFDETR_NATIVE_CONTINUOUS_E24_STATUS_20261107.md)

- [E24 固定 DEV187 的原生导出与 CPU 评价协议](research_round_20260925_global/RFDETR_E24_DEV187_EVALUATION_CHAIN_20261107.md)

- [HRSID 与既有像素核验的输入字节对齐及跨集重复检查](research_round_20260925_global/HRSID_U43_V04_INPUT_IDENTITY_ACTUAL_20261107.md)

- [RF-DETR E2 原生接续，第 187 次更新已验收](research_round_20260925_global/RFDETR_NATIVE_E2_ACTUAL_ACCEPTED_20261107.md)

- [RF-DETR BF16 E1 实测与原生断点验收](research_round_20260925_global/RFDETR_NATIVE_E1_ACTUAL_ACCEPTED_20261107.md)

- [RF-DETR E1 的两次实际退出、根因和完整指纹修正](research_round_20260925_global/RFDETR_NATIVE_E1_FIRST_ATTEMPT_ACTUAL_FAILURE_20261107.md)



- [完整外部基线的初始化和预算设计：教师上游成本不能省略](research_round_20260925_global/U57_DIFFSAR_FULL_BASELINE_BUDGET_INITIALIZATION_DESIGN_20261107.md)

- [原生完整预测的CPU COCO薄适配器：源码候选，尚未执行AP](research_round_20260925_global/code/DIFFSAR_NATIVE_CPU_COCO_ADAPTER_DRAFT_20261107_01/README.md)

- [CPU COCO适配器有限独立审阅：运行仍待](research_round_20260925_global/U57_DIFFSAR_NATIVE_CPU_COCO_ADAPTER_INDEPENDENT_REVIEW_20261107.md)

- [DEV187候选完整内容覆盖：187逻辑/183原字节对象，仍待Root准入](research_round_20260925_global/DEV187_ORIGINAL_IMAGE_CANDIDATE_COMPOSITION_STATUS_20261107_03.md)

- [DiffSAR端点预测有限独立审阅：未确认具体阻断，运行仍待](research_round_20260925_global/U57_DIFFSAR_ENDPOINT_PREDICTION_INDEPENDENT_REVIEW_20261107.md)

- [DiffSAR完整端点预测代码候选：仅源码与有限测试，未执行](research_round_20260925_global/U57_DIFFSAR_ENDPOINT_PREDICTION_SOURCE_STATUS_20261107.md)

- [GLDet作者复现来源：500轮设置、初始化与可训练代码仍未取得](research_round_20260925_global/U57_GLDET_AUTHOR_REPRODUCTION_PRIMARY_REVIEW_20261107.md)

- [DiffSAR正式512：实际完整状态接续，尚无端点AP](research_round_20260925_global/U57_DIFFSAR_FORMAL_CONTINUATION512_ACTUAL_20261107.md)

- [DiffSAR原始来源：初值未知、500训练／1000测试／maxDets100](research_round_20260925_global/U57_DIFFSAR_PAPER_INITIALIZATION_PRIMARY_REVIEW_20261107.md)

- [HRSID标注版本差异：净差18涉及26张、原划分保留](research_round_20260925_global/HRSID_ANNOTATION_PROTOCOL_DIFF_STATUS_20261107_05.md)

- [外部DiffSAR首256次正式更新：完整状态已保存，尚无AP](research_round_20260925_global/U57_DIFFSAR_FORMAL_FIRST256_ACTUAL_20261107.md)

- [DiffSAR恢复状态与原生数值方差：旧失败保留、同起点重复实证](research_round_20260925_global/U57_DIFFSAR_STATE_AND_NUMERICAL_VARIATION_ACTUAL_20261107.md)

- [完整外部训练的新前向协议及证据边界](research_round_20260925_global/U57_DIFFSAR_FORMAL50_STATE_CONTINUITY_FORWARD_PROTOCOL_20261107.md)

- [HRSID5604图本地原字节、CRC、header与跨划分重复聚合](research_round_20260925_global/HRSID_JPG_INPUT_AUDIT_STATUS_20261107_04.md)

- [DiffSAR真实32步原生训练健康结果：第6步激活掩膜信号](research_round_20260925_global/U57_DIFFSAR_NATIVE_HEALTH32_ACTUAL_20261107.md)

- [完整FIT输入已传DGX的安全聚合](research_round_20260925_global/U57_FIT_DGX_INPUT_TRANSFER_20261107.md)与[作者原优化器/采样/学习率来源核对](research_round_20260925_global/U57_DIFFSAR_NATIVE_RECIPE_SOURCE_REVIEW_20261107.md)

- [原DEV187人口/尺寸/顺序核验：真实读取原GT，仅输入范围](research_round_20260925_global/DEV187_ORIGINAL_GT_POPULATION_BRIDGE_STATUS_20261107_04.md)

- [原DEV187字节已私有暂存DGX：数据准入不等于预测](research_round_20260925_global/DEV187_DGX_RAW_INPUT_STAGE_STATUS_20261107_06.md)

- [质量评分与标注约定直接先例：Mask Scoring R-CNN及边界文献](research_round_20260925_global/MASK_QUALITY_ANNOTATION_CONVENTION_PRIMARY_REVIEW_20261107_01.md)

- [N26冻结排名两GT诊断：预绑定源码，真实评价尚未运行](research_round_20260925_global/code/N26_FROZEN_RANKING_GT_DIAGNOSTIC_DRAFT_20261107_01/README.md)

- [N26诊断有限独立静态审阅](research_round_20260925_global/N26_FROZEN_RANKING_GT_DIAGNOSTIC_INDEPENDENT_REVIEW_20261107_01.md)

- [N26首次实际诊断失败：可选bbox检查错误，0个COCO案例，无新AP](research_round_20260925_global/N26_FROZEN_DUALGT_ATTEMPT01_FAILURE_STATUS_20261107.md)

- [N26冻结输入已私有暂存DGX：字节阶段没有数值JSON解析](research_round_20260925_global/N26_FROZEN_DUALGT_DGX_INPUT_STAGE_STATUS_20261107_02.md)

- [N26诊断02最小实现修复：原输入/评分/评价门槛保持，实际未执行](research_round_20260925_global/code/N26_FROZEN_RANKING_GT_DIAGNOSTIC_DRAFT_20261107_02/README.md)

- [排序、边界与栅格化三项原始来源短记：单一条件性负对照](research_round_20260925_global/MASK_QUALITY_RASTERIZATION_PRIMARY_RESEARCH_NOTE_20261107_09.md)

- [N26两GT真实8例结果：排序增益整数+1.438、浮点+1.602，非几何创新](research_round_20260925_global/N26_FROZEN_DUALGT02_ACTUAL_RESULT_20261107.md)

- [N26两GT有限独立结果/完整性范围复核：指定Codex审阅待补](research_round_20260925_global/N26_DUALGT02_LIMITED_RESULT_CLAIM_REVIEW_20261107.md)

- [N26结果后研究取舍：先检验排序/ignore解释，不追加尺度模块](research_round_20260925_global/N26_POST_DUALGT_RESEARCH_DECISION_20261107_01.md)

- [质量后校准直接先例：2024 mask-IoU校准与2025折衷记录](research_round_20260925_global/SCALE_CONDITIONED_MASK_QUALITY_PRIMARY_REVIEW_20261107_01.md)

- [官方COCO尺度分组的竞争解释：未执行的新诊断设计](research_round_20260925_global/COCO_SCALE_GROUP_RANKING_ALTERNATIVE_REVIEW_20261107_01.md)

- [RF-DETR首次真实检查：原始strict失败、资源已闭合、主训接回](research_round_20260925_global/RFDETR_RAW_STRICT_PROBE_ACTUAL_RESULT_20261107_01.md)

- [RF-DETR限定schema兼容与真实CPU前向结果](research_round_20260925_global/RFDETR_SCHEMA_COMPAT_CPU_FORWARD_ACTUAL_RESULT_20261107_02.md)

- [形状、拓扑、OT与等变性六项原文及作者源码](research_round_20260925_global/SHAPE_TOPOLOGY_OT_EQUIVARIANCE_PRIMARY_SUPPLEMENT_20261107_01.md)

- [单类迁移的boat分类行、强初始化与公平对照](research_round_20260925_global/RFDETR_SINGLE_CLASS_TRANSFER_INITIALIZATION_REVIEW_20261107_01.md)

- [canonical预测导出候选：原GT、类别与top100顺序](research_round_20260925_global/code/RFDETR_CANONICAL_EXPORT_DRAFT_20261107_01/README.md)

- [完整训练环境实际清单、两次解析失败与离线准备](research_round_20260925_global/RFDETR_FULL_TRAIN_PREPARATION_ACTUAL_STATUS_20261107_01.md)

- [主实验 36,864 传输失败及有界恢复](research_round_20260925_global/U57_36864_SSH_CAPTURE_FAILURE_AND_RECOVERY_20261107.md)

- [RF-DETR 原生 BF16 两步候选](research_round_20260925_global/RFDETR_TWO_UPDATE_BF16_QUALIFICATION_DRAFT_20261107_01/README.md)

- [RF-DETR 真实数据两步 FP32 优化器实测](research_round_20260925_global/RFDETR_NATIVE_FP32_TWO_UPDATE_ACTUAL_20261107_01.md)

- [RF-DETR 真实数据两次 FP32 优化器更新候选](research_round_20260925_global/RFDETR_TWO_UPDATE_FP32_QUALIFICATION_DRAFT_20261107_01/README.md)

- [RF-DETR 原生 SSDD DataModule 两样本实测](research_round_20260925_global/RFDETR_NATIVE_SSDD_DATA_ENTRY_ACTUAL_20261107_01.md)

- [RF-DETR SSDD 原生目录实际字节验收](research_round_20260925_global/RFDETR_SSDD_NATIVE_INPUT_LAYOUT_ACTUAL_20261107_01.md)

- [RF-DETR 原生 CLI 首次实测与修正](research_round_20260925_global/RFDETR_CLI_CODEC_ACTUAL_RESULT_20261107_01.md)

- [RF-DETR 官方 CLI 与编解码检查候选](research_round_20260925_global/RFDETR_CLI_CODEC_QUALIFICATION_DRAFT_20261107_01/README.md)

- [576训练资格接口：原生加载、更新计数、EMA及canonical导出](research_round_20260925_global/RFDETR_TRAINING_QUALIFICATION_INTERFACE_DRAFT_20261107_01/README.md)

- [完整train/CLI依赖候选与实际执行缺口](research_round_20260925_global/RFDETR_FULL_TRAIN_CLI_DEPENDENCY_READINESS_20261107_01.md)

- [RF-DETR v02空schema兼容、离线诊断与待执行真实验证](research_round_20260925_global/RFDETR_V02_CANDIDATE_STATUS_20261107_02.md)

- [RF-DETR实际基础依赖安装、数据接口与待执行CPU探针](research_round_20260925_global/RFDETR_RUNTIME_PREPARATION_STATUS_20261107_02.md)

- [2026-11-07数学、物理与雷达方法溯源、30条原文源码索引和后续实验](research_round_20260925_global/PRIMARY_METHODS_SOURCE_AUDIT_AND_NEXT_TEST_20261107.md)

- [完整双标注复评：FULL相对PLAIN从−0.166点变为+0.786点](research_round_20260925_global/MAIN_E50_DEV187_DUAL_GT_ACTUAL_RESULT_20261107.md)

- [固定 374 个配对的共同区误差诊断预分析](research_round_20260925_global/MAIN_E50_DUAL_GT_FIXED_PAIR_PREANALYSIS_20261107.md)

- [固定50轮整集DEV187实测：PLAIN 68.423，FULL 68.256，停止FULL自动扩训](research_round_20260925_global/MAIN_E50_DEV187_ACTUAL_RESULT_20261107.md)

- [分片恢复和逐步验收记录](research_round_20260925_global/MAIN_E50_FIRST_SHARD_CORRECTED_PREDICTION_20261107.md)

- [主线固定50轮已验收，首片原始失败和根因记录](research_round_20260925_global/MAIN_E50_ENDPOINT_AND_FIRST_SHARD_IMPORT_FAILURE_20261107.md)

- [主线恢复段和 RF-DETR 原生BF16两步历史记录](research_round_20260925_global/U57_RECOVERY36864_AND_RFDETR_BF16_ACTUAL_20261107.md)

- [2026-11-07研究决策：数学/物理/雷达/最新模型原始证据与RF-DETR新基线](research_round_20260925_global/RESEARCH_DECISION_20261107.md)

- [RF-DETR五块公平实验计划：100轮候选、诊断和停止规则（未运行）](research_round_20260925_global/RFDETR_BASELINE_AND_DIAGNOSTIC_PLAN_20261107.md)

- [R101真实加载与CPU模型factory候选：代码冻结，实际执行仍待](research_round_20260925_global/R101_REAL_LOADING_CANDIDATES_STATUS_20261107.md)

- [R101逐键覆盖候选：520项完整规范、14项有限合成测试，未加载模型](research_round_20260925_global/code/R101_EXPLICIT_BACKBONE_COVERAGE_DRAFT_20261107_01/README.md)

- [R101覆盖候选有限独立审阅：metadata通过不授真实加载资格](research_round_20260925_global/R101_BACKBONE_COVERAGE_CANDIDATE_REVIEW_20261107.md)

- [已接收19段的两臂部分成本：5.59小时及限定ETA](research_round_20260925_global/MAIN_E50_PARTIAL_PAIRED_COST_20261107_01.md)

- [外部DiffSAR公开预训练新入口：ImageNet/COCO与迁移边界](research_round_20260925_global/DIFFSAR_INITIALIZATION_GAP_NEW_EVIDENCE_20261107_02.md)

- [R101 V1候选已私有取得：仅字节核验，未加载模型](research_round_20260925_global/PUBLIC_R101_INITIALIZER_BYTE_INTAKE_STATUS_20261107.md)

- [31232严格接收：旧UNKNOWN保留、新同算法观察通过，无重训](research_round_20260925_global/U57_STRICT_CENSUS_UNKNOWN_AND_FRESH_OBSERVATION_20261107.md)

- [主E50评价资源衔接候选：有限验证完成，真实运行待](research_round_20260925_global/MAIN_E50_ENDPOINT_RESOURCE_CLOSURE_SOURCE_STATUS_20261107.md)

- [原参考数据人口/顺序/角色桥：真实I/O通过，无新AP](research_round_20260925_global/MAIN_E50_REFERENCE_ORDER_ROLE_BRIDGE_STATUS_20261107.md)

- [最后186次更新的普通源码静态合同核查](research_round_20260925_global/MAIN_E50_FINAL186_STATIC_CONTRACT_REVIEW_20261107.md)

- [回答“跟其他方法比”：实测表、论文值、尚未完成的对照](research_round_20260925_global/OTHER_METHODS_COMPARISON_USER_BRIEF_20261107.md)

- [当前与其他方法的对比：已测数字、不同预算和外部缺口](research_round_20260925_global/U57_EXTERNAL_METHOD_COMPARISON_20261107.md)

- [DiffSAR两次限定梯度观察：原失败保留与解释边界](research_round_20260925_global/U57_DIFFSAR_MASK_GRADIENT_DIAGNOSTICS_20261107.md)

- [完整FIT原图字节恢复](research_round_20260925_global/U57_FIT_RAW_RECOVERY_20261107.md)与[私有输入包组装聚合](research_round_20260925_global/U57_FIT_INPUT_ASSEMBLY_20261107.md)

- [完整DiffSAR首FIT实际执行：梯度覆盖失败与待定位范围](research_round_20260925_global/U57_FULL_DIFFSAR_SINGLE_FIT_FAILURE_ACTUAL_20261106.md)

- [作者运行环境、真实D2算子及完整模型准备的实际结果](research_round_20260925_global/U57_AUTHOR_RUNTIME_AND_D2_OPERATOR_ACTUAL_20261106.md)

- [作者Detectron2 CUDA扩展：实际构建与资格边界](research_round_20260925_global/U57_AUTHOR_D2_BUILD_ACTUAL_20261106.md)

- [11月6日重新连接与一次限定恢复](research_round_20260925_global/U57_RECONNECT_AND_BOUNDED_RECOVERY_20261106.md)

- [CARAFE真实CUDA输出与梯度检查](research_round_20260925_global/CARAFE_ACTUAL_OPERATOR_PROBE_20261106.md)

- [标注版本敏感性的实际结果：R优势反转](research_round_20260925_global/U57_INTEGER_FLOAT_GT_SENSITIVITY_ACTUAL_20261025.md)

- [DiffSAR作者实现的CARAFE依赖与实际mapper](research_round_20260925_global/U57_DIFFSAR_CARAFE_AND_MAPPER_EXECUTION_GAPS_20261025.md)

- [全380实例、all-100 oracle覆盖诊断的实际结果](research_round_20260925_global/U57_ALL100_ORACLE_COVERAGE_ACTUAL_20261025.md)

- [固定native几何诊断：实际FP/FN与解释范围](research_round_20260925_global/U57_FIXED_NATIVE_GEOMETRY_DIAGNOSIS_ACTUAL_20261025.md)

- [最新精修直接先例：基础SAM、++与局部保留](research_round_20260925_global/U57_HIGH_IOU_REFINEMENT_PRIOR_UPDATE_20261025.md)

- [实际DEV187标注来源补核](research_round_20260925_global/U57_DEV187_GT_PROVENANCE_SUPPLEMENT_20261025.md)

- [完整187图SAMRefiner强对照：实际结果与统一评价](research_round_20260925_global/U57_SAMREFINER_FULL187_COMPARISON_EXECUTION_20261025.md)

- [其他方法对比：实测范围、论文值与复现缺口](research_round_20260925_global/U57_COMPARISON_EVIDENCE_SNAPSHOT_20261025.md)

- [20736原会话采集失败与一次限定接续](research_round_20260925_global/U57_20736_CAPTURE_RESET_AND_BOUNDED_RECOVERY_20261025.md)：严格前缀保持20480；失败额外计算不作父产物，新接续尚未接收。



- [SAMRefiner真实单图功能/资源探针已合格](research_round_20260925_global/U57_SAMREFINER_ONE_IMAGE_FUNCTIONAL_PROBE_ACCEPTED_20261025.md)：原工具/SSH/worker均0，清理后allocated/reserved=0/0；仅首图100候选，无AP或全187图结论，v02原失败保留。



- [SAMRefiner首次真实模型返回与清理失败](research_round_20260925_global/U57_SAMREFINER_FIRST_REAL_MODEL_FAILURE_AND_CLEANUP_HYPOTHESIS_20261025.md)：100候选的真实FP32精修已返回，原作业清理未通过，失败保留且无AP；[v03清理候选](research_round_20260925_global/code/U57_SAMREFINER_REAL_ONE_IMAGE_CLEANUP_FIX_DRAFT_20261025_03/README.md)尚未执行。



- [SAM权重已到达DGX及共享GPU单图探针范围](research_round_20260925_global/U57_SAMREFINER_SHARED_GPU_PROBE_SCOPE_20261025.md)：完整字节与独立全摘要已验证；已有推理服务保留，真实SAM精修尚未执行。



- [RGB400首图真实比较与首端点前输入敏感性补充规则](research_round_20260925_global/U57_PROSPECTIVE_RGB400_INPUT_SENSITIVITY_POLICY_20261025.md)：比较完成但数值与字节不相等；不推定AP影响，不换主输入。



- [与其他方法的最新对比快照](research_round_20260925_global/U57_COMPARISON_EVIDENCE_SNAPSHOT_20261025.md)：内部实测、PointRend结构适配及外部方法复现缺口分别列明；[19456步独立安全标量](research_round_20260925_global/results/U57_FORMAL19456_ACTUAL_SCALARS_20261021.json)。尚无外部同协议完整AP。



- [15616→15872单次恢复的严格接收结果](research_round_20260925_global/results/U57_CAPTURE_RECOVERY15616_15872_SAFE_RESOLUTION_20261025.json)：失败原段保留，新恢复从合格父状态执行；通信根因和物理修复仍未证明。

- [FastGeodis固定CPU/CUDA算子检查源码与结果](research_round_20260925_global/code/U57_FASTGEODIS_CPU_CUDA_SMOKE_20261025_01/README.md)：两个9×9样例、四次明确调用实际通过；软件/合成检查独立记账，不计完整训练、重复种子或AP。

- [官方ViT-H权重获取状态](research_round_20260925_global/results/U57_SAM_VITH_OFFICIAL_ASSET_ACQUISITION_SAFE_STATUS_20261025.json)：文件已在本机获取并记录本地摘要，尚未加载模型；权重不上传Git。

- [SAMRefiner真实单图驱动候选](research_round_20260925_global/code/U57_SAMREFINER_REAL_ONE_IMAGE_TRIAL_DRAFT_20261025_01/README.md)：3项纯元数据测试与静态审阅通过，完整模型未执行；[独立资源方案](research_round_20260925_global/U57_SAMREFINER_FP32_MEMORY_AND_PROSPECTIVE_RESOURCE_PLAN_20261025.md)尚未绑定。

- [GLDet原PDF指标核查](research_round_20260925_global/U57_GLDET_ORIGINAL_PDF_METRICS_AUDIT_20261025.md)：确有实例分割，作者mask AP与本项目内部DEV不直接排名。

- [SAMRefiner首张原图与100候选输入核对](research_round_20260925_global/code/U57_SAMREFINER_FIRST_INPUT_CHECK_20261025_01/README.md)：真实CPU单图、像素及候选顺序核验通过；没有SAM推理或AP。

- [SAMRefiner实际运行依赖与未闭合条件](research_round_20260925_global/U57_SAMREFINER_RUNTIME_READINESS_AND_BUILD_GAPS_20261025.md)：作者定制SAM包已隔离安装并通过GPU隐藏的真实入口导入；原生GPU算子仅在两固定样例通过，SAM模型及AP仍待。

- [SAMRefiner作者API桥接候选源码](research_round_20260925_global/code/U57_SAMREFINER_REAL_BRIDGE_DRAFT_20261025_01/README.md)：7项小NumPy边界测试及独立源码审阅通过；按作者图像路径接口批量调用，真实作者函数/模型/图像、内部候选顺序及AP仍未执行或验证。

- [SAMRefiner固定候选适配器候选源码](research_round_20260925_global/code/U57_SAMREFINER_FIXED_CANDIDATE_ADAPTER_DRAFT_20261025_01/README.md)：13项有限标准库测试及独立静态审阅通过；真实SAM桥接、推理与AP尚未完成。

- [SAMRefiner同粗掩膜强对照的实际接口核查](research_round_20260925_global/U57_SAMREFINER_PREDICTED_MASK_INTERFACE_AUDIT_20261025.md)：默认5轮、共享编码、候选/评分及空mask适配边界；未运行。

- [本地候选归档与整数标签转换的实际补证](research_round_20260925_global/U57_INTERNAL_DATASET_PROTOCOL_TRACE_20261024.md) · [首端点前新增的标签敏感性规则](research_round_20260925_global/U57_PROSPECTIVE_ANNOTATION_SENSITIVITY_POLICY_20261025.md)

- [DiffSARShipInst作者配置的实际执行缺口](research_round_20260925_global/U57_DIFFSAR_AUTHOR_CONFIG_EXECUTION_GAPS_20261025.md) · [单次诊断恢复的合格结果](research_round_20260925_global/results/U57_CAPTURE_RECOVERY13824_14080_SAFE_RESOLUTION_20261025.json)

- [External method comparison: actual results, literature scope and missing fair controls (2026-10-25)](research_round_20260925_global/U57_EXTERNAL_METHOD_COMPARISON_STATUS_20261025.md)

- [Original E24 actual training roster audit](research_round_20260925_global/results/U57_E24_TRAINING_ROSTER_SAFE_AUDIT_20261025.json) · [Latest capture failure and unchanged formal prefix](research_round_20260925_global/results/U57_13824_CAPTURE_FAILURE_SAFE_STATUS_20261025.json)



- [Current internal dataset lineage and protocol evidence (2026-10-24)](research_round_20260925_global/U57_INTERNAL_DATASET_PROTOCOL_TRACE_20261024.md)

- [Conditional ordinary capacity control: design only, not implemented](research_round_20260925_global/U57_CONDITIONAL_PLAIN_CAPACITY_CONTROL_DESIGN_20261024.md)

- [Trained metrics and comparisons with other models (2026-10-24)](research_round_20260925_global/TRAINED_METRICS_COMPARISON_20261024.md)

- [Current progress and complete method explanation (2026-10-24)](research_round_20260925_global/U57_CURRENT_PROGRESS_AND_METHOD_EXPLANATION_20261024.md)

- [原始终态丢失、ESRCH失败与最小修复](research_round_20260925_global/U57_OWNER_ESRCH_FAILURE_AND_FIX_20261021.md) · [修复候选源码与测试范围](research_round_20260925_global/code/U57_OWNER_ESRCH_FIX_DRAFT_20261021_01/README.md)

- [本轮真实训练、CPU恢复及证据边界](research_round_20260925_global/U57_U60_ACTUAL_TRAINING_AND_CPU_RESTORE_20261021.md) · [实测标量](research_round_20260925_global/results/U57_U60_ACTUAL_SCALARS_20261021.json)

- [研究路线与证据范围核对](research_round_20260925_global/U57_EXPERIMENT_LINEAGE_AND_EVIDENCE_SCOPE_20261021.md)：旧24＋48实验已闭环，当前E50属于独立结构实验，总目标及证据要求保持不变。

- [GCIE-Net直接先例补记](research_round_20260925_global/U57_GCIE_DIRECT_PRIOR_DELTA_LIMITED_20261021.md)：补充SAR跨尺度门控先例，保留全文/代码未核边界。

- [GCIE查询读出与H/4特征窄补证](research_round_20260925_global/GCIE_QUERY_READOUT_EVIDENCE_LIMITED_20261021.md)：出版社索引§3.2式1–2显示同任务已有该组合，不单列首创；全文/代码未核，保留整体差异和效用待证。

- [RSI4EO新预印本协议核查](research_round_20260925_global/U57_RSI4EO_PREPRINT_PROTOCOL_CHECK_20261021.md)：区分作者报告与内部实验，检查几何启示，不直接排名。

- [GB10 CPU offload性能可行性备忘](research_round_20260925_global/U57_GB10_OFFLOAD_PERFORMANCE_FEASIBILITY_20261021.md)：仅未来瓶颈假设，尚未开展性能试验，不改变正式E50配方或训练。

- [CUDA初始化失败与定向缓存观察](research_round_20260925_global/U57_CUDA_INIT_FAILURE_AND_TARGETED_CACHE_OBSERVATION_20261021.md)：22:29:44 UTC的pending为历史观察，后续接续已严格接收4352；原0更新失败、MemFree/MemAvailable差异及因果不确定性保留，未证明速度提升。

- [U60恢复检查源码](research_round_20260925_global/code/U60_DGX_SMOKE_RESTORE_ENTRY_DRAFT_20261020_01/README.md)：7项有限测试及静态审阅后另经上述真实执行。目录UNEXECUTED标签为成稿时状态；E50恢复、完整预测及AP仍待验证。

- [U61完整候选导出入口](research_round_20260925_global/code/U61_DEV_FULL100_SINGLE_EXPORT_DRAFT_20261021_01/README.md)已真实通过单图100候选导出与CPU重载；已与U63拼齐187图；DGX完整CPU读取已另经U65通过，零残差校准仍待完成。[查新与直接先例](research_round_20260925_global/U57_NEAREST_PRIOR_NOVELTY_CHECK_20261018.md)。



- [U62剩余186图导出入口](research_round_20260925_global/code/U62_DEV_REMAINING186_EXPORT_DRAFT_20261021_01/README.md)：有限测试和静态审阅通过，尚未绑定或执行；此前资源观察未达到其准入门槛，旧版未执行；后续独立U63已完成剩余导出。



- [U63独立CPU8G导出配置](research_round_20260925_global/code/U63_DEV_REMAINING186_CPU8G_EXPORT_DRAFT_20261021_01/README.md)：已实际通过剩余186图18600候选的导出、保存后重载及Root验收；与首图拼成完整187图索引。独立U65完整CPU读取已通过，零残差RLE校准仍待验证。



- 既有读取证据：187/187包最终远端字节inventory已核验，原传输任务真实退出0；[U65完整CPU读取入口](research_round_20260925_global/code/U65_DGX_DEV187_CPU_READER_VALIDATION_DRAFT_20261021_01/README.md)随后独立实际读取并释放187图/18700候选，198项直接来源闭合、失败与残留均0，已由Root严格接收，摘要另行stage成功。它不证明E50恢复、模型forward、RLE或AP，历史Windows原始来源未重验。8192阶段历史原训练与输入验证管线DGX账户38正常/3失败/41总计包含独立CPU验证和更新前失败，不是纯训练计数。旧2048磁盘故障的额外512次更新及未知SSH/owner退出保持未合格；成功重算不按loss/AP选优，也不宣称逐bit复现或独立种子。

- [U65纯metadata接收器](research_round_20260925_global/code/U65_ROOT_ACCEPTANCE_METADATA_DRAFT_20261021_01/README.md)：原5项有限标准库测试及静态审阅之外，本次另有真实退出、187条audit和来源/日志字节核验并完成Root接收；替身测试本身不构成执行证据。

- [U66固定E50薄预测核心](research_round_20260925_global/code/U66_DGX_FIXED50_PREDICTION_CORE_DRAFT_20261021_01/README.md)：4项有限标准库替身测试、AST及独立静态审阅通过，修正两处真实ABI接线；仍未绑定、未执行，不构成GPU/reader/恢复/forward、owner、CPU指标或AP资格。

- [U67固定E50完整人口薄指标核心](research_round_20260925_global/code/U67_DGX_FIXED50_POPULATION_METRICS_CORE_DRAFT_20261021_01/README.md)：7项有限标准库JSON/替身测试、AST及有限静态审阅通过；尚未绑定或实际读取数据/运行COCO/AP，没有owner或运行资格，不替代真实完整人口评价。

- [U68固定E50单shard薄worker](research_round_20260925_global/code/U68_DGX_FIXED50_SINGLE_SHARD_WORKER_DRAFT_20261021_01/README.md)：3源码文件已发布并核验，6项有限标准库/替身接线测试及静态审阅通过；真实GPU/模型路径未执行；成稿时encoder来源待核的本机起源层已另经U69追溯确认，外部GPU监督/终态与运行资格仍待核，不授owner、预测或AP资格。后续补核确认旧U68/U69有限来源并集漏掉恢复所需FIT reader，旧源码的有限审阅不表示完整预测就绪。

- [U69原encoder起源追溯](research_round_20260925_global/U69_ORIGINAL_DEV_ENCODER_PROVENANCE_LIMITED_20261021.md)：仅确认本机原DEV元数据/读出源码身份，不是teacher权重、特征新提取或运行资格。

- [U69监督入口源码](research_round_20260925_global/code/U69_DGX_FIXED50_SINGLE_SHARD_SUPERVISION_DRAFT_20261021_01/README.md) · [未来评价源码就绪边界](research_round_20260925_global/U69_FUTURE_EVALUATION_SOURCE_READINESS_LIMITED_20261021.md)：五份目录文件冻结，6+7项有限替身测试及静态集成审阅通过；五份未来运行源码已独立DGX暂存并核字节，原mask pin通过独立overlay保留、原环境未改。运行spec未绑定，源码/真实库/模型未执行；全部21个科学源码角色闭合、E50、标定、四分片和CPU COCO及外部Root资格仍待完成。

- [U70总体评价I/O追溯](research_round_20260925_global/U70_POPULATION_EVALUATION_IO_TRACE_AND_NEXT_ADAPTER_20261021.md) · [薄CPU worker源码](research_round_20260925_global/code/U70_DGX_FIXED50_POPULATION_METRICS_WORKER_DRAFT_20261021_01/README.md)：3份源码/说明文件已冻结、同步并核验；7项有限标准库/合成JSON及import边界替身测试、AST与Root/独立静态审阅通过，未见具体阻断。7份未来科学源码、6份原JSON（14004851字节输入）及五文件库候选已独立DGX字节暂存；未绑定、未import、未真实运行或取得ABI/AP/Root资格；实际CPU监督资格及四份真实E50分片仍缺，U71另补未执行监督源码。未来AP三态为源码约定，合成结果不是真AP。

- [U71薄CPU监督入口](research_round_20260925_global/code/U71_DGX_FIXED50_CPU_METRICS_SUPERVISION_DRAFT_20261021_01/README.md)：4文件冻结，7项有限标准库/替身测试、AST及作者外独立与Root静态审阅通过，未见具体阻断；未来entry/owner两份源码已DGX字节暂存。未绑定、未导入或真实运行，不授ABI/AP/Root资格，四份真实E50分片及实际外部门禁仍待。

- [U71窄范围直接先例补查](research_round_20260925_global/U71_TARGETED_DIRECT_PRIOR_UPDATE_20261021.md)：补记9月27日UnfoldCRF预印本对容量/计算控制和个体退化解释的约束；不是10月17日后新发表，不更改当前主判据或增训练臂，也不证明本方法创新或外部代码已复现。

- [U72–U74来源闭合缺口与修复](research_round_20260925_global/U72_U73_PREDICTION_SOURCE_CLOSURE_GAP_AND_FIX_20261021.md) · [U73 worker](research_round_20260925_global/code/U73_DGX_FIXED50_PREDICTION_SOURCE_CLOSURE_DRAFT_20261021_01/README.md) · [U74监督入口](research_round_20260925_global/code/U74_DGX_FIXED50_SINGLE_SHARD_SUPERVISION_DRAFT_20261021_01/README.md)：旧U68/U69遗漏的原FIT代码引用现有独立22角色接口，保留原12整ref/14关闭门，投影原21来源及19模块给U66。作者5+6项有限新测试与独立集成静态审阅未见剩余具体阻断；7份旧候选源码及3份新源码已字节暂存，14份原路径候选仍来自非最终6144端点、须E50重核。未绑定、未执行、无真实恢复/预测/AP资格；训练和模型数学不改。



- [U75/U76外部接收与人口准入边界](research_round_20260925_global/U75_U76_EXTERNAL_ACCEPTANCE_AND_POPULATION_ADMISSION_LIMITED_20261021.md) · [U75单片接收](research_round_20260925_global/code/U75_ROOT_FIXED50_SHARD_ACCEPTANCE_DRAFT_20261021_01/README.md) · [U76修订02完整人口准入](research_round_20260925_global/code/U76_ROOT_FIXED50_POPULATION_ADMISSION_DRAFT_20261021_02/README.md)：源码冻结，作者7+8项有限合成测试及独立集成静态审阅未见剩余具体阻断；01漏共同manifest的源码门已在独立02最小修复，01保留。六份新源码与本备忘已另经远端核验；新helper本轮未DGX字节暂存，未绑定或真实调用；成稿时Root结果保存/CAS及U71 CPU prelaunch语义门尚未接线；后续U78/U79已补源码调用点，真实E50运行仍未接通，不授预测、ABI、Root或AP资格。

- [U77—U79实际调用点与证据范围](research_round_20260925_global/U77_U79_ROOT_INTEGRATION_LIMITED_20261021.md)：保留U77旧01快照缺口及02通用零字段兼容问题，独立03保持原owned身份严格性；新有限测试为U77五项+两次各新增一项、U78六项、U79四项，未重复旧suite。03的进程观察函数已仅用于本次U57终态补强并真实通过；未执行真实E50 COLLECT/ENVELOPE、预测接收/CAS或CPU评价。

- [U80—U81原启动与已保存配置消费](research_round_20260925_global/U80_U81_ORIGINAL_LAUNCH_AND_SAVED_SPEC_LIMITED_20261021.md)：共享真实预检/Popen/wait/二进制日志源码，CPU原样消费U78保存的SPEC；保留01的三处缺口，02最小修复后与U81真共享实现合成联调通过。有限测试为U80六项＋02新增三项、U81五项；未实际启动真实E50预测或CPU评价。Windows与POSIX混合宿主须可信RootAPI的显式字节reader，默认同宿主CLI不能称即用；实际部署和后续post/active回收/接收仍待落实。

- 连接与本机资源（8192阶段历史）：此前7168→7424的连接失败后已恢复并接收；本次8192→8448的连接中断也已恢复，原配置检查通过后仅启动一次，尚未接收。05:59 UTC本机历史空闲32535512KiB低于原门槛，整卡1329MiB，未启动本机训练或新增科学失败。



<details>

<summary>历史阶段记录（以顶部当前状态为准）</summary>



<!-- U57_PROGRESS_20261020_01 -->



### 2026-10-20 阶段记录



DGX PLAIN/FULL 已各完成并接收 **768/37050 次正式更新**（完整一轮后再27图）；本机各2816次保持独立，不能相加。最新本机成对资源检查未全部达标，未放宽限额。**尚无最终AP、已证实涨点或TGRS就绪结论。**



- [训练进展、成本、评估缺口与下一步](research_round_20260925_global/U57_TRAINING_PROGRESS_AND_EVALUATION_READINESS_20261020.md) · [实测标量记录](research_round_20260925_global/results/U57_DGX_PROGRESS_ACTUAL_20261020.json)

- [U58模型恢复草稿](research_round_20260925_global/code/U58_DGX_FIXED50_RESTORE_DRAFT_20261018_01/README.md) · [U59全候选输入草稿](research_round_20260925_global/code/U59_DGX_DEV_FULL_QUERY_PACKAGE_DRAFT_20261018_01/README.md)：18项有限合成测试及独立静态审阅通过，真实恢复、序列化、搬运和零残差校准仍未执行。

- [直接先例查新](research_round_20260925_global/U57_NEAREST_PRIOR_NOVELTY_CHECK_20261018.md) · [风险与否证设计](research_round_20260925_global/U57_FIXED_QUERY_REFINEMENT_RISK_AND_DIRECT_PRIORS_20261018.md)







<!-- U57_ACTUAL_FORMAL_20261018_01 -->



### 2026-10-18 首段历史记录



全741图输入已在DGX实际校验通过；两段接续测试通过；独立正式训练已接收**PLAIN/FULL各256/37050步**。本机保持**各2816/37050步**，当前资源不满足原准入门槛。两条训练记录独立，不能相加。**无新增AP或已证实涨点，尚无TGRS投稿就绪结论。**



- [本轮真实结果、限制及下一步](research_round_20260925_global/U57_ALL741_DGX_TRAINING_ACTUAL_20261018.md) · [结构化实测摘要](research_round_20260925_global/results/U57_DGX_ORIGINAL_TRAINING_ACTUAL_20261018.json)

- [直接先例查新](research_round_20260925_global/U57_NEAREST_PRIOR_NOVELTY_CHECK_20261018.md) · [固定query风险与否证设计](research_round_20260925_global/U57_FIXED_QUERY_REFINEMENT_RISK_AND_DIRECT_PRIORS_20261018.md)

- [训练实现与协议](research_round_20260925_global/code/U57_DGX_ORIGINAL_UPDATE_TRAINING_DRAFT_20261018_01/README.md)：源码成稿时的“未执行”标签保留为历史；当前实际执行状态以上述结果为准。







<!-- U57_NEAREST_PRIOR_20261018_01 -->



[最近直接先例查新（含2026已发表来源）](research_round_20260925_global/U57_NEAREST_PRIOR_NOVELTY_CHECK_20261018.md)：保留5项直接相关先例，区分原文/作者代码/仅索引可得；U形网络+实例条件及图像+粗mask精修不能作为宽泛首创。当前整合效用仍待公平训练，容量/计算匹配为优先解释对照；未核线索明确保留。



<!-- ROOT_U54_U57_ACCEPTANCE_CODE_20261018_01 -->



[全量输入接收元数据草稿](research_round_20260925_global/code/U54_ROOT_ACCEPTANCE_METADATA_DRAFT_20261018_01/README.md) / [DGX训练接收元数据草稿](research_round_20260925_global/code/U57_ROOT_ACCEPTANCE_METADATA_DRAFT_20261018_01/README.md)：辅助将真实退出、回收与逐项字节核验组织为下一段输入；合计5项微型标准库测试通过，尚未用于真实接收。函数不观察外部进程、不读取数据、不自行推进训练，不替代真实执行证据。



<!-- U57_ORIGINAL_UPDATE_CODE_20261018_01 -->



[DGX 独立原更新训练源码草稿](research_round_20260925_global/code/U57_DGX_ORIGINAL_UPDATE_TRAINING_DRAFT_20261018_01/README.md)：保留原数值更新，新增全状态断点接续和配对提交；5项微型标准库测试及独立静态审查通过，修复输入摘要字段不一致。尚未运行模型/训练，必须先真实接收全741图验证，再执行一次独立SMOKE与全新E50；不计入本机2816步，不构成涨点或速度结论。



<!-- U57_STATIC_TRAINING_PLAN_20261018_01 -->



[DGX 原更新全量成对训练设计](research_round_20260925_global/U57_DGX_ORIGINAL_UPDATE_FULL_FIT_TRAINING_PLAN_20261018.md)：独立新环境从零计数，沿用已有结构与原数学更新；先验收741图实际读取，再完成一次接续全链检查，随后固定E50。当前仅设计，训练实现与执行尚未完成。



<!-- U54_ACTUAL_INPUTS_AND_BASELINE_CONTROL_20261018_01 -->



**2026-10-18 最新状态：** 全741图/1661实例的本机CPU便携导出已通过；DGX全量传输与实际读取尚未完成。本机接续因RAM低于原限额实际停止，正式进度仍为2816/37050步/臂，严格失败资格存在原输出捕获缺口。DGX严格诊断中PLAIN原法自重放通过，候选参数超出预锁容差；FULL遇到不支持的确定性反向，未完成比较。候选未采纳，无新增AP。见[最新真实结果及下一步](research_round_20260925_global/U56_ACTUAL_STRICT_CONTROL_AND_MAIN_RESOURCE_STOP_20261018.md)、[全量导出汇总](research_round_20260925_global/results/U53_ALL741_CPU_EXPORTS_ACTUAL_20261018.json)和[严格诊断摘要](research_round_20260925_global/results/U56_DGX_STRICT_EQUIVALENCE_ACTUAL_FAILURE_20261018.json)。





<!-- U53_INPUT_PREPARATION_20261018_01 -->



**2026-10-18 当前状态：** 主训练已核验2816步，下一段中断且退出未知；已保留原件、不计完成。DGX试跑6次真实更新；便携输入64/741图已核验。U53合并导出及U52数值比较尚未执行；无新增AP。见[中断记录及输入准备](research_round_20260925_global/U40_INTERRUPTION_AND_FULL_INPUT_EXPORT_20261018.md)。新增内容远端待同步。





<!-- U51_ACTUAL_AND_U40_RESOURCE_RESUMED_CURRENT_20261018_01 -->



**2026-10-18 当前进度：** 本机已按原限额接续2816→3072，最后已核验端点仍2816/37050（7.60%预算），新段运行中。DGX已实际完成两臂各3次更新的兼容性试跑；全量输入首批32/741图（43匹配实例，约117.78MB）也已导出核验。[实际记录及后续](research_round_20260925_global/U50_DGX_PAIRED_PILOT_ACTUAL_AND_FULL_INPUT_NEXT_20261018.md)、[首批数值](research_round_20260925_global/results/U51_MATCHED_FIT_0000_0032_EXPORT_ACTUAL_20261018.json)。[保留结构的训练计算候选](research_round_20260925_global/code/U52_SHARED_ENCODER_GRADIENT_ACCUMULATION_DRAFT_20261018_01/README.md)已保存源码，梯度等价和速度尚未实测，当前训练未替换。尚无新增AP或创新成立结论；GitHub传输错误仍待恢复，不能称已同步。





<!-- U50_DGX_ACTUAL_ACCEPTED_CURRENT_20261018_01 -->



**2026-10-18 DGX已实际跑通训练：** FULL/PLAIN各完成3次真实更新，共6次，2图/28不同匹配实例；约45秒，Torch分配峰值2.17GiB、进程组RSS11.43GiB，原任务退出0并核验接收。[实际结果及下一步](research_round_20260925_global/U50_DGX_PAIRED_PILOT_ACTUAL_AND_FULL_INPUT_NEXT_20261018.md)、[标量摘要](research_round_20260925_global/results/U50_DGX_PAIRED_PILOT_ACTUAL_20261018.json)。这只是兼容性与资源试点，无AP或加速结论；主训练仍每臂2816/37050（预算7.60%）。[分批导出入口](research_round_20260925_global/code/U51_MATCHED_CPU_EXPORT_DRAFT_20261018_01/README_ENTRY.md)已完成源码，尚未实际导出；下一步按批准备全部741图输入。普通源码及摘要已本地保存，GitHub仍待传输恢复和远端核验。





<!-- U49_ACTUAL_EXPORT_ACCEPTED_CURRENT_20261018_01 -->



**2026-10-18 DGX输入导出已实测：** 2图/28匹配实例已完成原值、紧凑存储和CPU重载核验；私有输入约43.37 MB，worker4.609秒。仅导出，不是训练或AP；[核验摘要](research_round_20260925_global/results/U49_MATCHED_CPU_EXPORT_ACTUAL_20261018.json)。主训练保持每臂2816/37050（预算7.60%）；资源满足原门限后续训。DGX实际运行尚未完成，GitHub传输错误下新增内容仍待远端同步。





<!-- U40_2816_ACTUAL_ACCEPTED_20261018_01 -->



**2026-10-18 主训练已接收2816：** 原2560→2816任务实际退出0并核验接收，两臂各256次更新、各561次匹配实例训练访问；主训现2816/37050（预算7.60%），无新增AP。原任务1060.828秒，资源未越限、检查点恢复及重载核验通过。FULL/PLAIN平均总训练损失0.03616286/0.03624759，仅为优化监测，不能称精度提升。[本段结果及下一步](research_round_20260925_global/U40_U02560_02816_ACCEPTED_AND_DGX_EXPORT_STATUS_20261018.md)、[正式数值](research_round_20260925_global/results/U40_FORMAL_U02560_02816_ACTUAL_20261018.json)。[U49导出入口](research_round_20260925_global/code/U49_MATCHED_CPU_EXPORT_DRAFT_20261018_01/README.md)与[U50 DGX试点核心](research_round_20260925_global/code/U50_DGX_PAIRED_PILOT_BODY_DRAFT_20261018_01/README.md)已完成普通源码，尚未实际导出/远端运行；新环境试点不计U40。此前“本段运行中/2560”记录是历史状态。新改动已保留本地，GitHub传输故障仍待恢复。





<!-- U40_POST_U48_ACTUAL_RESUMED_20261018_01 -->



2026-10-18 接续实况更新：09:09:57 UTC 与09:11:48 UTC两次资源观察均达标，free RAM分别38350995456/38238998528 B、整卡2065/1963 MiB。Root已实际启动并登记原配对2560→2816接续任务，17份训练来源及原配方/限额不变，恢复原2560检查点。当前为运行中，尚无该段终态或新配对预算；有效端点仍2560/37050。此前资源不足描述保留为当时观察，不能据启动记为已完成。 DGX的[独立配对试点可行性](research_round_20260925_global/DGX_PAIRED_PILOT_PORT_FEASIBILITY_20261018.md)已保存：matched-only导出可避开完整教师环境，仍需实际导出与核验；尚无DGX数值试点或速度结论。本轮本地提交待传，GitHub连接传输故障尚未恢复。





<!-- U48_NATIVE_SINGLE_IMAGE_ACTUAL_20261018_01 -->



**2026-10-18 单图原生推理实测：** 原 E24 教师在预选 HRSID TRAIN 图像的全部 100 查询推理已实际退出 0 并接收；原生掩膜/分数/标签校准通过，26.453 秒，分配器峰值约 2.11GiB，显存已释放。原 2GiB 后处理 OOM 失败单独保留，独立修正版只把分配预算改为 3GiB。无新增训练、AP 或全人口资格；主训仍每臂2560/37050，资源余量未达接续门。[实测与下一步](research_round_20260925_global/U48_SINGLE_HRSID_NATIVE_CAPTURE_ACTUAL_AND_NEXT_STEP_20261018.md)、[成功摘要](research_round_20260925_global/results/U48_HRSID_TRAIN0_NATIVE_CAPTURE_3G_ACTUAL_20261018.json)、[失败摘要](research_round_20260925_global/results/U48_HRSID_TRAIN0_NATIVE_CAPTURE_2G_OOM_ACTUAL_20261018.json)、[资源修正版](research_round_20260925_global/code/U48_EXTERNAL_NATIVE_CAPTURE_GPU3G_DRAFT_20261018_01/README.md)。[完整查询覆盖假设](research_round_20260925_global/U40_FIXED50_QUERY_COVERAGE_ERROR_HYPOTHESIS_20261018.md)仅为E50后检验设计。GitHub 连接传输仍失败，本轮及此前待传改动尚未核验远端同步。





**2026-10-18教师恢复实测：** U47原任务退出0并核验接收，原E24教师完整610项状态/451个参数与加载证明一致；worker21.5秒、采样RSS峰值约1.52GiB，CUDA未初始化、模型及anchor已释放。无图像前向或外部AP。[实测及剩余接线](research_round_20260925_global/U47_TEACHER_CPU_RESTORE_ACTUAL_AND_DGX_STATUS_20261018.md)、[恢复代码](research_round_20260925_global/code/U47_EXTERNAL_TEACHER_CPU_RESTORE_DRAFT_20261018_01/README.md)、[数值摘要](research_round_20260925_global/results/U47_EXTERNAL_TEACHER_CPU_RESTORE_ACTUAL_20261018.json)。DGX已实际只读连接；其既有Torch2.10/Python3.12环境不同于原U40锁定环境，不能直接拼接训练，尚无迁移或速度结论。主训有效端点仍2560，下面的历史“teacher未加载”描述以本条更新为准；新图预处理来源、无GT实际前向和E50全人口评价仍待完成。新增本地改动因GitHub连接传输异常标记待同步，未报告远端成功。



<!-- U40_RESOURCE_RECOVERY_CURRENT_20261018_01 -->



**2026-10-18最新状态：** [2560,2816)独立接续尝试因整卡显存8398 MiB超过8192 MiB受控退出；可用内存未低于16 GiB，800.078秒未到时限。[中断记录](research_round_20260925_global/results/U40_U02560_02816_WHOLE_GPU_ABORT_ACTUAL_20261018.json)已核验保存。有效配对进度仍为2560/37050。主训需两次相隔30秒观察整卡基线≤3584 MiB、可用RAM≥32 GiB，原运行限额保持，目前未重启。原版CPU实测确认morph0两个端点AD/FD不一致；独立三行候选U46两方向局部VJP/FD均符合完整累计预期，两次actual0均已核验接收。[实际结果与下一步](research_round_20260925_global/U45_U46_DSC_COORDINATE_ACTUAL_FINDING_AND_NEXT_STEP_20261018.md)。均无真实影像、全网训练或新AP，且端点完整累计已有作者先例，不作为新采样方法或创新成立。



**2026-10-18资源中断补记：** 第11段[2560,2816)原任务因可用RAM低于原16GiB下限受控退出，实际终态与失败记账已接收；整卡峰值8165MiB没有超过8192MiB，775.453秒也未到1800秒期限。正常配对进度仍为每臂2560，失败段不计入已接收预算。原检查点与部分输出保留，未将单臂部分结果当成配对完成。触发低内存的具体进程尚不能归因；并行全人口合成测试亦不能排除干扰，后续训练期间仅做小fixture验证。[实际失败](research_round_20260925_global/results/U40_U02560_02816_RESOURCE_ABORT_ACTUAL_20261018.json)。用户已授权资源充足时按原限额独立接续；总50轮/37050、17科学源、共同顺序和实例读出配方不改。



**外部推理函数层已补齐，均未科学执行：** [E50严格CPU恢复](research_round_20260925_global/code/U44_EXTERNAL_FIXED50_RESTORE_DRAFT_20261018_01/README.md)、[三模型小窗口轮换](research_round_20260925_global/code/U44_EXTERNAL_STREAM_WINDOW_DRAFT_20261018_01/README.md)、[原TEST全人口合并与逐method COCO](research_round_20260925_global/code/U44_EXTERNAL_SPLIT_METRICS_DRAFT_20261018_01/README.md)。分别2/2/3项标准库元数据行为测试通过，Root静态审与窗口独立互接审未发现确定阻断；真实CP恢复、无GT图像前向、资源稳态及外部AP均未运行。teacher实际构造/加载、外部owner入口、来源准入与原片接收仍未实现；强R缺项仍须显式处理，不因这些函数存在宣称跨集可运行。





**2026-10-18实际进展：** 自研完整UNet++与普通对照已接收每臂2560次更新（3轮+337图），[2560,2816)后续原尝试已资源中断，模型进度仍为2560；固定50轮/37050预算不变。第10段每臂614次匹配GT训练访问，训练标量均有限、两臂loss接近，尚无新增实例AP。[第10段实测](research_round_20260925_global/results/U40_FORMAL_U02304_02560_ACTUAL_20261017.json)、[匹配训练监测](research_round_20260925_global/results/U40_U02304_02560_TRAINING_LOSS_MONITOR_20261017.json)。HRSID路径修复后已完整访问5604图/16969实例：全图RGB解码成功，16956实例非空栅格通过、13实例为空（train9/test4），原非空门未满足，actual1失败已保留；未删图或改标注。[实际失败](research_round_20260925_global/results/U43_CANONICAL_POPULATION_EMPTY_RASTER_FAILURE_ACTUAL_20261018.json)、[COCO协议核查](research_round_20260925_global/U43_EMPTY_RASTER_COCO_PROTOCOL_REVIEW_20261018.md)。



**外部单图接线已保存：** [U44薄桥](research_round_20260925_global/code/U44_NEW_IMAGE_ITEM_BRIDGE_DRAFT_20261017_01/README.md)将U41自然e/M/L、原100查询及S0接到U40逐图残差预测，沿原RGB400与几何；两项标准库元数据测试和独立静态ABI审通过，未运行真实像素、张量、窗口、模型或外部AP。窗口/恢复与全TEST COCO的函数层已在本轮补充，均未科学执行；teacher实际加载、完整owner与来源准入仍待接线，强R缺项须显式处理。旧187图包装不能直接用于外部人口。





**完整自主UNet++主线：** 按用户要求以复合编码、H/4语义/双方向融合及完整嵌套解码作为主体，新增每图共享一次的实例读出；[方案与最少对照](refine-logs/UNETPP_FULL_METHOD_20261017_01/EXPERIMENT_PLAN.md)、[执行跟踪](refine-logs/UNETPP_FULL_METHOD_20261017_01/EXPERIMENT_TRACKER.md)、[接口草稿](research_round_20260925_global/code/UNETPP_FULL_INSTANCE_ADAPTER_DRAFT_20261017_01/README.md)。已核历史语义正信号：HRSID单seed F1约+2.40点、SSDD三seed均值约+1.03点；这些不归因给full/new1全部模块或实例AP。共享接口三项tiny真实nn CPU合约已实际通过并经Root接收；[原完整主干feature wrapper](research_round_20260925_global/code/UNETPP_FULL_FEATURE_BACKBONE_DRAFT_20261017_01/README.md)及[真实full CPU64入口](research_round_20260925_global/code/U30_FULL_FEATURE_CPU_DRAFT_20261017_01/README.md)已实际通过原完整卷积主体特征精确等价和eval反向两项；245个有效参数张量梯度均有限，四个旧语义头零调用。真实100查询M/F已实际补采并接收；U36两臂均通过400真实影像两步更新，U38完整FIT读取和共同初始化也已通过；U39跨图资源已通过，正式50轮主训练已启动：前十段两臂各累计2560次已接收（3轮+337图），第11段资源中断已保留，待充足余量独立接续；尚无新增实例AP。[实际结果](research_round_20260925_global/U30_REAL_FULL_FEATURE_CPU64_ACTUAL_RESULT_20261017.md)。[本轮实测与范围](research_round_20260925_global/UNETPP_SHARED_ADAPTER_CPU_RESULT_AND_FULL_FEATURE_STATUS_20261017.md)。



**真实400主干资源试点已通过：** U36两臂统一使用FP32中间激活CPU暂存，普通与自主FULL均完成真实9实例影像两次AdamW更新；FULL第二步245个有效参数张量梯度均有限且非零，峰值GPU分配约1.97GiB、采样RSS约13.00GiB。小模型另做普通/暂存各两步，梯度与Adam状态精确相同。合计8次一次性试点更新，不计入主训练。此前U33/U35显存失败保留；单图通过不代表741图稳定、AP改善或加速。[实际结果与范围](research_round_20260925_global/U36_REAL400_TRAINING_RESOURCE_ACTUAL_RESULT_20261017.md)、[数值摘要](research_round_20260925_global/results/U36_REAL400_CPU_SAVED_ACTIVATIONS_ACTUAL_20261017.json)。



**全量输入与共同初始化已通过：** U38原任务退出0且外部接收，完成全部FIT741图/1661匹配实例的原JPEG、EXIF、RGB400/整数几何及原缓存/GT关联检查；实际完成公共104状态与共享实例头同源初始化。CUDA未初始化，无训练或AP。原尺寸572种、G范围1–29，不能以此前9实例单图代替全部负载。[实际结果](research_round_20260925_global/U38_FULL_FIT_RGB_AND_COMMON_INITIALIZATION_ACTUAL_RESULT_20261017.md)、[脱敏摘要](research_round_20260925_global/results/U38_FULL_METHOD_CPU_READER_INIT_ACTUAL_20261017.md)。后续[U39跨图检查](research_round_20260925_global/code/U39_FULL_METHOD_CROSS_IMAGE_RESOURCE_DRAFT_20261017_01/DESIGN.md)已实际完成并接收；正式训练状态见下段，DEV全100候选输入与评价准备并行推进。



**跨图训练实测与正式实现：** [U39原始试点](research_round_20260925_global/results/U39_CROSS_IMAGE_RESOURCE_ACTUAL_20261017.md)实际退出0并接收：两臂各3次连续更新，覆盖27实例图，状态图间保留；6次丢弃更新不计正式预算。[主方法衔接](research_round_20260925_global/U39_CROSS_IMAGE_RESOURCE_AND_FINAL_METHOD_CONTINUATION_20261017.md)继续沿用已有自定义UNet++卷积骨架。[U40连续训练代码](research_round_20260925_global/code/U40_FULL_METHOD_CONTINUOUS_TRAIN_DRAFT_20261017_01/DESIGN.md)已进入正式训练，当前两臂各累计2560次更新已接收，[2560,2816)原尝试已资源终止并保留；总预算每臂50轮/37,050更新，完整保存恢复模型、Adam、BN、RNG及共同顺序。尚无新增AP。



**正式训练接线：** 原首三段[0,256)、[256,512)、[512,768)均实际退出0并接收；[首段](research_round_20260925_global/results/U40_FORMAL_U00000_00256_ACTUAL_20261017.json)、[第二段](research_round_20260925_global/results/U40_FORMAL_U00256_00512_ACTUAL_20261017.json)、[第三段](research_round_20260925_global/results/U40_FORMAL_U00512_00768_ACTUAL_20261017.json)。第四段[768,1024)也已正常结束，两臂各累计1024更新（第1轮+283图），worker模型/Adam/BN/RNG恢复与保存回读检查通过；[第四段实测](research_round_20260925_global/results/U40_FORMAL_U00768_01024_ACTUAL_20261017.json)。第五段[1024,1280)已实际退出0并接收，每臂604次匹配GT训练访问、worker恢复和回读检查通过；[第五段实测](research_round_20260925_global/results/U40_FORMAL_U01024_01280_ACTUAL_20261017.json)。第六段[1280,1536)已实际退出0并接收，每臂568次匹配GT训练访问、worker恢复和保存回读检查通过；[第六段实测](research_round_20260925_global/results/U40_FORMAL_U01280_01536_ACTUAL_20261017.json)。第七段[1536,1792)已实际退出0并接收，每臂563次匹配GT训练访问、worker恢复和保存回读检查通过；[第七段实测](research_round_20260925_global/results/U40_FORMAL_U01536_01792_ACTUAL_20261017.json)。第八段[1792,2048)已实际退出0并接收，每臂574次匹配GT训练访问、worker恢复和保存回读检查通过；[第八段实测](research_round_20260925_global/results/U40_FORMAL_U01792_02048_ACTUAL_20261017.json)。第九段[2048,2304)已实际退出0并接收，每臂550次匹配GT训练访问、worker完整恢复和保存回读检查通过；[第九段实测](research_round_20260925_global/results/U40_FORMAL_U02048_02304_ACTUAL_20261017.json)。第十段[2304,2560)也已实际退出0并接收，每臂614次匹配GT训练访问、恢复和保存回读检查通过；[第十段实测](research_round_20260925_global/results/U40_FORMAL_U02304_02560_ACTUAL_20261017.json)。该段原尝试已受控资源终止，完成数仅计2560；下一次须在原限额及充足余量下独立接续。固定每臂50轮/37050更新才完整DEV评价；不以中途AP选型，不额外加pilot。



**训练拟合监测：** [前1280更新摘要](research_round_20260925_global/results/U40_FIRST1280_TRAINING_LOSS_MONITOR_20261017.json)由第5段实际终止并接收后、下一任务启动前，对五段已接收原JSON trace作标准库标量汇总，未重放tensor/图像/GT/模型。loss/BCE/softDice均有限；第五段同图平均loss普通0.038416、自主0.038289，差异很小。它只反映匹配训练实例的拟合，不能判定AP、全部候选假阳性、收敛或创新，不据此选轮次或改配方。第6段[匹配训练loss监测](research_round_20260925_global/results/U40_U01280_01536_TRAINING_LOSS_MONITOR_20261017.json)同图均值为普通0.035898、自主0.035758，仍非常接近；全部有限，没有开发评价或配方调整。第7段[训练拟合监测](research_round_20260925_global/results/U40_U01536_01792_TRAINING_LOSS_MONITOR_20261017.json)同图均值普通0.037304、自主0.037189，仍接近，未用于改配方或选择端点。第8段[训练拟合监测](research_round_20260925_global/results/U40_U01792_02048_TRAINING_LOSS_MONITOR_20261017.json)同图均值普通0.035317、自主0.035126，全部有限且差距小，没有新增AP或选型。第9段[训练拟合监测](research_round_20260925_global/results/U40_U02048_02304_TRAINING_LOSS_MONITOR_20261017.json)同图均值普通0.037823、自主0.037617，仍只支持匹配训练拟合、没有AP或收敛结论。



**固定端点评价研发：** [E50完整DEV评价设计](research_round_20260925_global/U40_FIXED50_DEV_EVALUATION_DESIGN_20261017.md)已有[预测核心](research_round_20260925_global/code/U40_FIXED50_DEV_PREDICTION_DRAFT_20261017_01/DESIGN.md)和[完整人口CPU评价核心](research_round_20260925_global/code/U40_FIXED50_DEV_METRICS_DRAFT_20261017_01/README.md)草稿，各3项纯元数据测试通过；[数值外层入口](research_round_20260925_global/code/U40_FIXED50_DEV_ENTRY_DRAFT_20261017_01/README.md)也已实现，另3项纯元数据测试与独立静态接口审阅通过，均未实际数值执行；[RGB读取桥](research_round_20260925_global/code/U40_FIXED50_DEV_RGB_READER_IMPLEMENTATION_DRAFT_20261017_01/README.md)已完成源码、静态与3项纯元数据测试，真实读取和数值路径尚未执行。仅在每臂37,050更新完成并接收后评价187图/18,700查询；保留原查询映射、S0及全部候选。187个原JPEG候选引用已从四份原JSON采集清单精确提取，桥的真实metadata函数已通过；[准备摘要](research_round_20260925_global/results/U40_FIXED50_DEV_METADATA_PREPARATION_ACTUAL_20261017.json)。尚未读取JPEG/tensor/GT/权重或执行NN/COCO，实际文件/数值准入仍待固定端点；不补teacher、不用中途AP选型。



**直接先例更新：** [O2Former与DACF-net查新](research_round_20260925_global/U40_DIRECT_PRIOR_UPDATE_20261017.md)区分正式发表与arXiv证据、离岸/近岸与整体AP，以及结构/骨干/后处理版本；方向、跨层调制和残差融合已有直接先例，当前结构收益与差异仍待同预算和机制对照。[固定query精修与点提示比较范围](research_round_20260925_global/U40_FIXED_QUERY_REFINEMENT_AND_PROMPT_PROTOCOL_PRIORS_20261017.md)补核ReSAM正式索引/v1/作者代码及CascadePSP先例，不改正在运行的配方。



**新图采集接口研发：** [U41单图原生采集草稿](research_round_20260925_global/code/U41_UNBOUND_NEW_IMAGE_NATIVE_CAPTURE_DRAFT_20261017_01/README.md)复用原观察、渲染、评分函数，区分最终e与旧pre-hook输入h；纯影像流程沿实际库data_samples=None分支保留原training=True预处理/固定补边，不读取标注或伪造GT。3项标准库接口测试与独立静态审阅通过，尚未执行像素/NN或取得新人口资格；HRSID1962、SSDD232及模型接触来源仍待独立核验，不改当前U40。[U42单图像素/COCO栅格检查](research_round_20260925_global/code/U42_UNBOUND_HRSID_PIXEL_MASK_CHECK_DRAFT_20261017_01/README.md)也已形成未绑定草稿，3项标准库接口/失败注入测试与独立静态审阅通过；保留原实例分组、连续/栅格面积差异和有限越界坐标，没有真实解码、GT栅格或人口资格。来源/数据边界见[跨集准备度](research_round_20260925_global/N16_FORMAL_TEST_AND_CROSS_DATASET_EVIDENCE_READINESS_20261014.md)。



**HRSID全集输入检查研发：** [固定执行计划](research_round_20260925_global/U43_HRSID_FULL_PIXEL_MASK_INPUT_CHECK_PLAN_20261017.md)、[U43完整人口核心](research_round_20260925_global/code/U43_HRSID_POPULATION_PIXEL_MASK_CHECK_DRAFT_20261017_01/README.md)与[CPU入口/工作体](research_round_20260925_global/code/U43_HRSID_POPULATION_CHECK_ENTRY_DRAFT_20261017_01/README.md)已完成6项标准库元数据/失败路径测试和一次独立静态互接审。固定原train3642/11047、test1962/5922，全5604图/16969原实例调用U42，不合并ID命名空间、不去重或过滤失败项；全程不导入Torch、不执行模型。首次原任务已actual1并完成Root失败保留：在PIL库引用核验处4.844秒提前退出，未像素解码/原split记录解析/COCO栅格，0逐图记录；入口此前已核编码Source字节。[实际失败](research_round_20260925_global/results/U43_HRSID_POPULATION_LIBRARY_PATH_FAILURE_ACTUAL_20261017.json)、[路径原因](research_round_20260925_global/results/U43_LIBRARY_CANONICAL_PATH_DIAGNOSTIC_20261017.json)。十二库的物理路径与入口别名不同、bytes/SHA相同；[独立修复计划](research_round_20260925_global/U43_CANONICAL_LIBRARY_REFERENCE_REPAIR_PLAN_20261017.md)保留原代码与严格门，尚未绑定或重新执行。没有取得完整输入资格、外部AP或盲测证明。



**外部推理接线设计：** [U44固定HRSID外部路线](research_round_20260925_global/U44_HRSID_FIXED_EXTERNAL_PREDICTION_DESIGN_20261017.md)采用固定小CPU窗口、teacher/普通/自主主干逐臂轮换上卡，仅保存最终RLE及必要身份，避免全1962图dense logit缓存。仍待主E50效用、真实输入检查及新图接口闭合，不改主训练或宣称已运行外部AP；强R缺项不得临时用内部RLE冒充。



**教师初始化来源核对：** 已在第7段实际终止接收后、下一段启动前，沿当前FIT/N13/N16原JSON加载回执核对，五处native0 E24 teacher引用一致，并追到原COCO initializer。其本地完整SHA与绑定ref相等、官方文件名校验前缀/响应长度/首4MiB SHA一致，MD5字串与ETag相同；[实际多指纹摘要](research_round_20260925_global/results/M2F_COCO_INITIALIZER_ENDPOINT_FINGERPRINT_LINKAGE_20261017.json)。[官方全流读取尝试](research_round_20260925_global/results/M2F_OFFICIAL_COCO_REMOTE_BYTES_WITNESS_20261017_01.json)90秒仅读4MiB，仍保留未完成状态；ETag不被假定为服务端MD5，未完成全量远端SHA256，也不声称独立训练谱系或消除历史TEST暴露。[范围与原始来源](research_round_20260925_global/N16_FORMAL_TEST_AND_CROSS_DATASET_EVIDENCE_READINESS_20261014.md)。



**U38执行源码：** [CPU入口与工作体](research_round_20260925_global/code/U38_FULL_METHOD_CPU_ENTRY_DRAFT_20261017_01/DESIGN.md)和[组合资格函数](research_round_20260925_global/code/U38_FULL_METHOD_CPU_QUALIFIER_DRAFT_20261017_01/DESIGN.md)已实际执行并接收；完整原JPEG引用有序摘要一致、公共初始化已实际构造/核对后释放，Root接收没有重放像素或神经计算。



**完整主干后续安排：** [U38原最小验证方案](research_round_20260925_global/U38_FULL_METHOD_READER_AND_RESOURCE_GATE_DESIGN_20261017.md)的CPU部分已实际完成；U39保持相同FP32/400/chunk1/CPU暂存与AdamW，验证跨图状态保留及资源。普通和自主完整主干仍拟同50轮/37050更新，不从试点loss选型、不增加训练不需要的全FIT候选补采。



**完整主干的真实输入（U32已完成）：** 冻结模型在一张9实例FIT影像上真实取得100查询M/F，原L、查询、类别、GT/匹配、分数及输出顺序与既有锚点精确一致。实际退出0并接收；无优化器、DEV、TEST或AP。U36已完成普通/自主400主干每臂两次一次性更新；仅该真实单图范围，见上方最新结果。[结果和具体试点](research_round_20260925_global/U32_NATIVE100_CAPTURE_ACTUAL_AND_U33_REAL400_PLAN_20261017.md)。



**最新实测（N26，三预锁种子完成）：** 固定R掩膜，仅学习质量乘分；AP为69.423613 / 69.637142 / 69.551345，均值**69.537367 ± 0.107449**（样本SD），相对原R 68.099385平均**+1.437982 AP点**。各624次更新及完整187图/380GT/18700query COCO均实际结束并经Root接收，qhat1原COCO12精确复现。**这是已有质量回归适配的评分效用，掩膜未改善，核心创新尚未成立。** [完整结果](research_round_20260925_global/N26_FIXED_R_QUALITY_THREE_SEED_RESULT_20261017.md)、[全指标与成本](research_round_20260925_global/results/N26_FIXED_R_QUALITY_THREE_SEED_AGGREGATE_20261017.json)、[主张评议](research_round_20260925_global/N26_RESULT_TO_CLAIM_20261017/findings.md)、[执行前计划](refine-logs/N26_QUERY_MASK_QUALITY_BASELINE_20261017_01/EXPERIMENT_PLAN.md)、[训练评价源码](research_round_20260925_global/code/N26_QUALITY_TRAIN_EVAL_SOURCE_ONLY_20261017_01/README.md)。



**当前结构研发（N28，固定E24完整DEV已完成）：** 两臂各17784更新；187图/380GT/18700查询统一COCO已实际完成并接收。SELECTIVE **67.021271 AP**，WHOLE_NODE **66.655257**、强R **68.099385**；配对+0.366014，预锁强参考门槛Delta−2.516096。Root决定停止本路由配方扩展，不加种子/预算/融合；[结果、几何与主方法接续](research_round_20260925_global/N28_FIXED24_FULLDEV_RESULT_AND_FULL_METHOD_CONTINUATION_20261017.md)、[全部指标](research_round_20260925_global/results/N28_FIXED24_COMPLETE187_COCO_ACTUAL_20261017.json)。该试验不代替完整自研UNet++主干验证；主方法已从每臂1792更新接续，固定50轮预算不变。



**N28查新与评价研发：** [五项直接先例核查](research_round_20260925_global/N28_DIRECT_PRECEDENT_REVIEW_20261017.md)明确分支门控已有先例；[固定24轮评价设计](research_round_20260925_global/N28_FIXED24_DEV_EVALUATION_DESIGN_20261017.md)及[评价源码](research_round_20260925_global/code/N28_FIXED24_DEV_EVAL_DRAFT_20261017_01/README.md)已用于原固定端点评价。四个GPU分片与完整CPU COCO、几何诊断均已实际完成并接收，范围及停止判断见上段；文件名中的DRAFT保留原源码身份，不表示本次仍未运行。



**N28恢复预锁与源码：** [恢复预锁](refine-logs/N28_DENSE_ROUTING_20261017_01/RESOURCE_RECOVERY_PLAN.md)、[CPU检查源码](research_round_20260925_global/code/N28_CHECKPOINT_RECOVERY_SOURCE_ONLY_20261017_01/README.md)与[单轮修订训练源码](research_round_20260925_global/code/N28_SINGLE_EPOCH_TRAIN_SOURCE_ONLY_20261017_01/README.md)均在执行前发布。CPU恢复检查及第6至24轮原GPU训练已实际结束并接收；原8轮任务的超时仍保留为失败。训练接续成功不代表方法已经涨点。



**最新机制诊断（N27，完整FIT741/1661已实际完成）：** R剩余错误73.8521%在固定Ω外。IoU0.90/0.95当前未达标实例中，即使域内用GT完美纠正，仍无法达标的分别为424/581、1101/1304。该结果支持检验具备域外写入能力的结构，不证明门控有效、AP上界或核心创新。对应N28路由两臂保持同输入、同写入权限、同预算，固定第24轮完整DEV已完成；SELECTIVE相对WHOLE_NODE +0.366014AP点，但低于强参考，按规则停止该路由配方。[结果及下一项约束](research_round_20260925_global/N27_MATCHED_SUPPORT_CENSUS_RESULT_20261017.md)、[全部阈值与成本](research_round_20260925_global/results/N27_MATCHED_SUPPORT_CENSUS_AGGREGATE_20261017.json)、[预锁计划](refine-logs/N27_MATCHED_SUPPORT_CENSUS_20261017_01/EXPERIMENT_PLAN.md)、[源码](research_round_20260925_global/code/N27_MATCHED_SUPPORT_CENSUS_SOURCE_ONLY_20261017_01/README.md)。正式TEST、跨集和完整结构验证仍待完成。



**UNet++ 模块复核（2026-10-17）：** 已重新核对自定义 CBAM_block 内部的卷积、注意力、残差及 SimAM 增强，H/4 方向融合和 up_x 传输路径；补核发现解码块前置 BN/ReLU 结果被 `conv1(x)` 覆盖，已纠正此前的顺序描述并记录独立修复对照方案。这是实际源码确认，尚非完整公平训练证据。当前 N26 未直接训练这套 UNet++。[具体改动与验证边界](research_round_20260925_global/UNETPP_MODULE_MODIFICATIONS_CONFIRMED_20261017.md)。



**前轮结构训练（N23，当前配方STOP）：** 三臂均完成固定新增24轮、每臂39864次更新；完整187图/380GT/18700query统一COCO已实际完成并经Root接收。B mask AP **67.807324**，A_COMMON **67.788929**、A_ACTIVE **67.603337**，强R **68.099385**；主Delta **−0.292061 AP点**，不追加本配方种子/预算/调参/融合。原native/R的全部预测及COCO12精确复现。[完整结果与范围](research_round_20260925_global/N23_FIXED24_FULLDEV_RESULT_AND_STOP_20261017.md)、[全部指标与成本](research_round_20260925_global/results/N23_FIXED24_FOURHEAD_COCO_AGGREGATE_20261017.json)、[结果到主张](research_round_20260925_global/N23_RESULT_TO_CLAIM_20261017/findings.md)。



**最新诊断（N24已完成）：** 完整187图/380GT/18700query、五组预测的原COCO12全部精确复现。所有已检阈值/top10/100下均无贪心匹配数量差；强R在IoU0.90/0.95仅112/4个GT有达标候选，确认高精度轮廓空间，但不能排除score排序损失。[完整结果与限制](research_round_20260925_global/N24_FULLDEV_ERROR_CENSUS_RESULT_20261017.md)、[五组聚合](research_round_20260925_global/results/N24_FULLDEV_ERROR_CENSUS_AGGREGATE_20261017.json)、[预锁原文](refine-logs/N24_FULLDEV_ERROR_CENSUS_20261017_01/EXPERIMENT_PLAN.md)、[源码](research_round_20260925_global/code/N24_FULLDEV_ERROR_CENSUS_SOURCE_ONLY_20261017_01/README.md)。



**最新诊断（N25已完成，GT oracle）：** 五组×三评分完整COCO已actual0并Root接收；R固定mask的S0×GT质量由68.099385到73.396406（+5.297021 AP点），仅GT质量为3.380706。全部几何不变，原5组COCO12精确复现。**这是不可部署诊断，没有新模型涨点。** [完整结果](research_round_20260925_global/N25_FIXEDMASK_SCORE_ORACLE_RESULT_20261017.md)、[15组指标](research_round_20260925_global/results/N25_FIXEDMASK_SCORE_ORACLE_AGGREGATE_20261017.json)、[判断范围](research_round_20260925_global/N25_RESULT_TO_CLAIM_20261017/findings.md)。







**已保存的研发与证据：** [固定训练方案](refine-logs/N23_ANCHORED_DOMAIN_TRAIN_20261017_01/EXPERIMENT_PLAN.md)、[训练源码](research_round_20260925_global/code/N23_ANCHORED_DOMAIN_TRAIN_SOURCE_ONLY_20261017_01/README.md)、[固定评价方案](refine-logs/N23_FIXED_E24_FOURHEAD_DEV_20261017_01/EXPERIMENT_PLAN.md)、[评价源码](research_round_20260925_global/code/N23_FOURHEAD_FIXED_E24_DEV_SOURCE_ONLY_20261017_02/README.md)、[N22实际机会诊断](research_round_20260925_global/N22_FIT_FULLC_QUALIFIED_DIAGNOSTIC_RESULT_20261017.md)、[真实全FIT覆盖](research_round_20260925_global/N23_REAL_FULLFIT_CACHE_COVERAGE_RESULT_20261017.md)、[2026最新直接先例及监督边界](research_round_20260925_global/N23_DIRECT_SUPERVISION_AND_2026_STRUCTURAL_PRIOR_CHECK_20261017.md)。



论文、方法源码、协议和研究记录的工作快照，更新至 **2026-10-17**。研究仍在进行；当前没有可直接投稿的最终论文，也没有经过正式测试和跨数据集验证的 SOTA 结论。







**自主设计与作者基线归属补充：** 团队自定义UNet++按完整结构评估；历史D目录的单个FPN文件与DiffSARShipInst作者固定版本统一换行后完全一致，SCJE-FPN及其中采用的CARAFE/ACmix须按作者基线引用。两份本地R535配置声明启用SCJE，不能仅改builder构造普通FPN对照；这不认证当前E/N20调用。[归属、实际路由与对照要求](research_round_20260925_global/UNETPP_OWN_DESIGN_AND_DIFFSARSHIPINST_BASELINE_ATTRIBUTION_20261016.md)。



**自定义 UNet++ 历史训练证据：** full 版本有明确训练入口；SamplingBoundary 的 HRSID、SSDD 配置与各 5 轮、每轮 64 批的历史日志对应。未确认历史模型源码及权重身份，也不据此推断实例 AP 收益。[入口、短训记录与证据边界](research_round_20260925_global/UNETPP_HISTORICAL_TRAINING_ROUTE_EVIDENCE_20261017.md)。



**当前状态（N20）：** 第二种子全187图统一COCO及独立Root接收均已完成，阶段结果冻结为`STOP_CURRENT_RECIPE`。固定主终点E24-atmost下，seed201 LOCAL/CENTER/强R仍为68.297126/67.978791/68.099385 AP，seed202仍为67.991722/67.697705/68.099385 AP；平均主差值为+0.045039 AP点（精确值+0.04503879895506202），未达到预锁1点门槛，不启动seed203、追加预算或融合。恢复原执行任务实际退出0，exactheld已保存，fresh221 FIRST实际退出0后，Root外部接收实际完成；N20接收时为221正常终态+27保留失败=248、legacy pins229。原post19115实际退出1作为failure27保留，恢复只修复metadata的JSON键比较，没有重训或重算十组COCO。独立N21几何结果见下，不改变本阶段停止结论。旧独立审阅仍为WARN/provisional partial；本阶段不证明总体胜过强R、创新成立或TGRS就绪，总目标未完成。[两seed全部结果与阶段判定](research_round_20260925_global/N20_TWO_SEED_MAIN_RESULTS_20261017.md)。



**已完成（N21）：** 预锁32张FIT图×64个唯一整数中心、共2048组的理想插值几何诊断已实际0并完成Root外部接收。主分母2002/2048满足50%覆盖要求，同一原生2×2单元为0/2002，按原80%判据为`SHARED_FOUR_PREMISE_REJECTED`；主分母的理想系数矩阵均rank9。撤回“普遍同四角→低秩瓶颈”前提，不据此启动原生邻域训练。当前全局222正常+27失败=249、legacy pins230；不更改N20停止规则，不推实际F/LN rank、训练点分布、AP或总体模型有效性，总目标未完成。[完整结果](research_round_20260925_global/N21_NATIVE_SUPPORT_GEOMETRY_RESULT_20261017.md)、[结果前预锁原文](research_round_20260925_global/N21_NATIVE_SUPPORT_GEOMETRY_PRELOCK_20261017.md)、[机器可读摘要](research_round_20260925_global/results/N21_NATIVE_SUPPORT_GEOMETRY_SUMMARY_20261017.json)。接收前的失败及恢复时间线保留在两seed主结果说明和Git历史中。



**复核开销测量：** 第二批外部接收实际完成分段计时，共297.468秒，其中原来源及保存证明核验293.453秒；不能进一步归因于某一具体检查，也不作为模型FPS或加速收益。当前32范围、科学入口与核验规则保持。[实测分项与后续工程候选](research_round_20260925_global/N20_CPU_REVIEW_COST_AND_FUTURE_PROTOCOL_20261016.md)。



**首种子201的全量汇总状态：** 已按32份固定范围执行全187图统一COCO，并完成独立post与Root实际终态核验；静态审阅仅保留为执行前历史。[静态审阅记录](research_round_20260925_global/N20_FINAL32_ENTRY_STATIC_READINESS_REVIEW_20261016.md)。



**跨集数据准备：** 本地5604个JPG的train/test实例标注，与已核官方PNG对应split按文件stem、ID及全部标注字段精确相等；完整文本SHA不同。5604文件编码哈希/头部检查实际0，均800×800三分量JPEG，尚未解码像素/mask。发现两组跨train/test相同编码图、一组test内部重复，其标注多重集均不同；原协议保留，未来另预锁去重敏感性补充。合并标注16951实例与split合计16969不等，不能互换。官方JPG归档身份、掩膜空间对齐和母景独立未确认，不恢复盲TEST；不继续等待PNG下载，不改变N20。[本地数据完整补充](research_round_20260925_global/HRSID_LOCAL_JPG_METADATA_AND_VERSION_BOUNDARY_20261015.md)。



**增量查新：** [O²Former与DACF-net先例核查](research_round_20260925_global/DIRECT_SAR_INSTANCE_SEGMENTATION_INCREMENTAL_PRIOR_CHECK_20261015_01.md)分别标记全文和官方域索引证据，不与当前DEV跨协议排名；方向、多尺度和上下文模块已有直接先例；已补记v1实现需澄清的形状与对齐边界，不将自行适配称作完整作者复现。



**采样与精修直接先例补查：** LIIF已包含原生3×3、相对坐标及解码后局部集成；I-MedSAM展示先插值到目标网格再作连续精修的另一条路线。条件rank上界不是本项目实测瓶颈；原生邻域本身不能算新原语。七项有限证据区分代码、正文与索引摘录，不宣称穷尽2026研究。[有限补查与设计边界](research_round_20260925_global/N20_NATIVE_GRID_VS_RENDERED_F9_DIRECT_PRIOR_REVIEW_20261016_01.md)。



**自主UNet++与历史资产扩展审阅：** 按用户说明记录自主设计，已还原13组实际前向结构；重点保留选择性跨尺度传输、H/4语义与方向互补、采样重建协同三条候选。扩展登记1009个源码/配置/示例项；D内260个模型候选中222个关联数值训练记录，另20个pth是评价缓存。Mamba100轮/MSCK160轮等检测成绩与实例mask AP分开；旧full骨架与clean50轮不能混同，来源未接上不等于未训练。[扩展总评与下一步](research_round_20260925_global/UNETPP_EXPANDED_MODEL_ASSET_REVIEW_AND_NEXT_DESIGN_20261015.md)、[自主结构还原](research_round_20260925_global/UNETPP_SELF_DESIGNED_STRUCTURE_RECONSTRUCTION_20261015.md)、[全部源码目录](research_round_20260925_global/UNETPP_COMPLETE_MODEL_SOURCE_CATALOG_20261015.md)、[训练资产目录](research_round_20260925_global/UNETPP_COMPLETE_TRAINED_ASSET_CATALOG_20261015.md)、[有界先例核对](research_round_20260925_global/UNETPP_SELF_STRUCTURE_BOUNDED_PRIOR_CONTEXT_20261015.md)。三条均尚未确认学术新颖性或当前实例效用，不改N20端点。



**UNet++模块内部改造复核（10月17日）：** 已重新核到编码与解码复合注意力、抗混叠下采样、门控细节上采样四组内部设计及实际forward；full有`trainer_coco.py:5/62`训练入口。full的未使用BlurPool结果、前置BN旁路及DSConv批次索引问题仍为静态证据，尚未张量回归；当前N20不是这套UNet++整网试验。[具体实现、问题与验证范围](research_round_20260925_global/UNETPP_MODULE_INTERNAL_CHANGES_SOURCE_CHECK_20261016.md)。



**UNet++末端门控机制补充：** 本地SimAM核心公式与作者公式相同，外层 `h + SimAM(h)` 构成带恒等项的空间选择增益；需用固定增益等对照区分选择作用与整体放大，尚未执行验证。[公式、适用条件与候选对照](research_round_20260925_global/UNETPP_SIMAM_RESIDUAL_MECHANISM_STATIC_NOTE_20261016.md)。



**采样候选直接先例补查（10月16日）：** 已核BlurPool、FADE、DySample、FreqFusion，以及2025遥感双向重采样和2026抗混叠分割先例；模块内部改造已确认，联合机制与实例效用待验。记录聚合/相位、普通残差容量、外部skip及共享BN的替代解释；不改当前N20。[有限查新与可否定假设](research_round_20260925_global/UNETPP_SAMPLING_DIRECT_PRIOR_TARGETED_REVIEW_20261016.md)。



**自主传输路由的近年先例补查（10月16日）：** 新读ICUnet++（2023）、RPAU-Net++（2025）及两篇遥感分割作者稿，补充直接门控位置对照；不以“UNet+++CBAM”称新。Root确认原model_new1为先门控后上采样，后续需区分运算顺序与被门控支路，所列对照尚未执行。[有界查新与源码顺序校核](research_round_20260925_global/UNETPP_UPSAMPLE_TRANSPORT_RECENT_DIRECT_PRIOR_20261016.md)。



**旧自主结构的权重来源补查：** 222已定位writer/reader代码声明；111/222/两份ALL_NEW完成只读ZIP与pickle操作码元数据登记，未加载模型或tensor。不同前向、开关与完整训练身份仍需核对；部分旧AP50/AP75实际是整幅掩膜IoU阈值通过指标，不能用于COCO mask AP排名。[来源与结构线索](research_round_20260925_global/UNETPP_LEGACY_PROVENANCE_AND_CONTAINER_EVIDENCE_20261015.md)、[有界只读工具](tools/legacy_weight_metadata_intake.py)、[两项合成回归](tests/test_legacy_weight_metadata_intake.py)。



**已完成（N16）：** 同24轮配对训练及完整187图/380GT/18700自然query/12策略GPU、独立数值CPU、统一全量COCO与Root资格均完成。主Utility AP **67.666732**，同训Error **67.895932**，强参考 **68.099385**；Delta **−0.432653** AP点，按预锁STOP，不补旧162/163。原生67.071057的局部收益不能替代强参考。原受控截止/接口失败均保留，不改主端点；单首初始化内部DEV，没有跨集、核心创新或TGRS结论。[完整结果和范围](research_round_20260925_global/N16_FULLDEV_QUALIFIED_FIXED24_RESULT_AND_STOP_20261015.md)、[独立质疑](research_round_20260925_global/N16_RESULT_TO_CLAIM_AND_LOCAL_CONTEXT_INDEPENDENT_CHALLENGE_20261015.md)。



**最近已完成的单模块结果（N14）：** 固定新stage24训练与完整DEV187/all100 GPU、独立CPU及ROOT资格均通过（每臂39,864更新，全18,700 query同GPU输入sign/RLE/COCO12一致）。BASE AP67.686612、MEMORY67.683479；模块−基线−0.003132点、相对原较强E24端点−0.415905点，C1未通过，按预锁规则停止该配方追加seed/预算和融合。训练BCE下降约1.41%没有转为AP收益；不推断方法总体失效或充分收敛。[完整合格结果与停止决定](research_round_20260925_global/N14_FIXED24_FAIR_COMPARISON_QUALIFIED_RESULT_AND_STOP_20261014.md)、[首次AP前规则](research_round_20260925_global/N14_FIXED24_FIRST_SEED_DECISION_CLARIFICATION_20261014.md)。下一轮[固定强E24行动机会诊断](refine-logs/N15_FIXED_ACTION_OPPORTUNITY_20261014_01/EXPERIMENT_PLAN.md)已于UTC04:31:14预登记，[真实GPU、独立CPU与ROOT诊断现已全部合格](research_round_20260925_global/N15_FIXED_E24_ACTION_OPPORTUNITY_QUALIFIED_RESULT_AND_NEXT_STEP_20261014.md)：同K的C行动oracle相对Omega平均+1.461603 IoU点，286/374>=.5点，高IoU实例增加39，预锁机会门通过。当前是GT理想行动选择上界，没有学习选择器的AP结果，[N16唯一公平scout协议现已锁定](research_round_20260925_global/N16_FAIR_UTILITY_SELECTOR_LOCKED_TRAINING_DESIGN_20261014.md)，已核原matcher负query不受mask监督，双方共同扩展背景代理target并纠正分层采样比例；完整缓存已通过GPU、独立CPU和ROOT核验，两scout已完成相同固定24轮训练及E8/E24端点资格；两个实现失败和原641/741受控时限失败均保留。固定无GT候选C、相同K预算和374匹配条件人口，区分实际PR可修补机会、避免伤害及理想GT上界。GO门提前锁定，没有新AP或核心创新结论。原[下一假设](research_round_20260925_global/N15_ACTION_UTILITY_SUPPORT_SELECTION_NEXT_HYPOTHESIS_20261014.md)保留提出时状态。



**当前研发（N17已完成）：** 同预算24轮LOCAL/CENTER、全187图/380GT/18700query、五GPU与七数值CPU、统一全量官方COCO及post实际退出后Root资格均完成。主E24-atmost LOCAL **67.786531**、CENTER **68.103370**、强R **68.099385**，Δ **−0.316840 AP点**，按预锁STOP当前配方，不补172/173、不融合。正常136/失败21/157终态身份；没有运行中的N17科学任务。N18诊断已实际完成并核验，见下一段；没有创新/TGRS就绪结论。[完整结果](research_round_20260925_global/N17_FULLDEV_QUALIFIED_FIXED24_RESULT_AND_STOP_20261015.md)、[全部10端点原始stats](research_round_20260925_global/results/N17_FIXED24_ALL10_COCO_STATS_20261015.json)、[claim判定](research_round_20260925_global/N17_RESULT_TO_CLAIM_20261015/findings.md)。



**N18已核诊断：** 原374固定配对，LOCAL可修选中4574/有害3651，强Ω6564/8528；LOCAL同时减少纠正和误改，漏选率58.140%高于Ω39.929%。PR可修11146/65423（17.037%）与N15一致，不能据此认定主要AP瓶颈。原CPU实际0/472.219秒，正常137/失败21/158身份，无科学任务运行。下一项先研究FP/FN的非对称修补取舍，再锁定公平强对照；没有新训练/AP/创新结论。[完整统计和下一假设](research_round_20260925_global/N18_QUALIFIED_ROUTING_CAPABILITY_RESULT_AND_NEXT_HYPOTHESIS_20261015.md)、[像素数与AP边界](research_round_20260925_global/N18_PIXEL_COUNTS_VERSUS_AP_INTERPRETATION_20261015.md)。



**最新完成（N19）：** 固定1/2方向评分DIR AP **67.726509**，普通偏置67.816800、反向偏置67.789369、强R68.099385；主Δ **−0.372876点**，当前方案STOP，不补评分参数/质量头/种子。全187图/18700query及Root资格完成，正常138/失败21/159身份，无科学任务运行。后续真实feature邻域同容量/同预算检验N20已完成缓存资格并启动原训练任务，见顶部当前状态。[全部结果与范围](research_round_20260925_global/N19_FIXED_HALF_FULLDEV_QUALIFIED_RESULT_AND_STOP_20261015.md)、[原始stats12](research_round_20260925_global/results/N19_FIXED_HALF_ALL6_COCO_STATS_20261015.json)。



**机会与指标的边界：** [条件IoU机会不能保证全量AP](research_round_20260925_global/N17_CONDITIONAL_IOU_OPPORTUNITY_VERSUS_FULL_AP_20261015.md)给出结果后最小诊断：区分实际选点漏掉可修位置与固定PR本身不可修；N18统计已完成，不改变主端点/停止规则，不把未匹配query当真实背景。



**新增直接先例（GLDet）：** 用户提供的TGRS2025论文含实例分割，原文SSDD/HRSID mask AP71.3/58.6、整网500轮。已核全文/表格；完整作者代码尚未确认。空间扫描/邻域卷积/方向pool需要新空间载体，当前点头不能原样接入；N14无空间memory首试已按负结果停止，GLDet的完整空间结构迁移仍未执行，不直接比较不同划分AP。[原论文综述](research_round_20260925_global/GLDET_PRIMARY_PAPER_REVIEW_AND_SEGMENTATION_TRANSFER_20261014.md)、[代码现况和单项局部信息检验设计](research_round_20260925_global/GLDET_CODE_RECHECK_AND_MINIMAL_LOCAL_INFORMATION_TEST_20261015.md)。其局部信息检验已演变为N17：完整FIT邻域缓存和固定24轮训练已合格，DEV全量验证完成且主结果负收益停止；这是低成本信息检验，尚非完整GLDet复现或新创新。不能使用DEV捕获训练。



**局部特征与细化的直接先例：** 新增[五项定向核查](research_round_20260925_global/N20_DIRECT_REFINEMENT_PRECEDENT_FOCUSED_REVIEW_20261015_01.md)，覆盖RefineMask、Mask Transfiner、SegRefiner、SAMRefiner（ICLR 2025）与UnfoldCRF（2026预印本）。普通3×3真实邻域即使涨点，也先支持当前配方的信息效用；稀疏点交互、多阶段细化和通用条件修正均有先例，尚不能宣称结构创新或SOTA。



**当前已核验结果（N13）：** 三种子固定E48 LOG/GEO均值67.768660/67.579076 AP，配对差−0.189583点，三组均负，已停止该GEO联合配方扩展。全部E24曲线已核验，LOG/GEO均值67.992117/67.781883。真实诊断CPU失败9保留；image113四路探针实际0并ROOT核验，仅支持此例CPU/GPU特征渲染差异，同GPU F的CPU PR满足原容差，全374对尚未qualified。[局部探针结果](research_round_20260925_global/N13_IMAGE113_NUMERICAL_PROBE_RESULT_20261014.md)。无正式TEST、跨集或核心创新/TGRS结论。





新[CPU恢复入口](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N13_completed_epoch_artifact_recovery_source_20261013_03/ABI.md)已实际通过独立端点检查；原GPU失败与缺失报告保留。



后续[冷启动训练源码](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N13_qualified_endpoint_training_source_20261013_03/ABI.md)已静态审阅并保存，702/703首段训练及独立CPU核验已通过；当前入口只允许702/703首段。后续[连续48轮接续源码](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N13_continuous48_adopted_endpoint_training_source_20261013_04/ABI.md)已通过静态审阅，三个种子第9–16轮、第17–24轮、第25–32轮及第33–40轮均已通过核验，三个固定E48均已通过独立CPU和ROOT核验，原固定DEV评价失败保留，修复版GPU/CPU及ROOT已通过，701 E08曲线及三条E48主端点均已合格；三个E08曲线已完成独立CPU和ROOT核验，全部三条E24已完成独立CPU/ROOT核验，真实固定PR诊断GPU原59604实际0，独立CPU原4404实际1，数值故障定位中。见[训练与接续状态](research_round_20260925_global/N13_SEED702_COLD_TRAINING_AND_CONTINUOUS48_SOURCE_STATUS_20261013.md)及[完整DEV评价接口](research_round_20260925_global/N13_FIXED_DEV_EVALUATION_INTERFACE_CONTRACT_20261013.md)。



新[原栅格固定PR适配器草案](research_round_20260925_global/code/N13_original_raster_fixed_PR_adapter_draft.py)实现已知F/L算术及独立候选分块；无GT、K或最终选集合输入。已有CPU合成验证；新[非零残差/非连续栅格逐点检查](research_round_20260925_global/code/N13_original_raster_fixed_PR_nonzero_strided_check.py)实际通过，真实权重映射、渲染/导出及固定配对的源码规则已完成[文字核对](research_round_20260925_global/N13_FIXED_PR_ACTUAL_SOURCE_INTERFACE_REVIEW_20261014.md)，真实输入/端点绑定、域定义、科学运行时及大栅格资源资格仍待核验。见[诊断方案和验证范围](research_round_20260925_global/N13_FIXED_PR_COVERAGE_REPAIRABILITY_DIAGNOSTIC_DRAFT_20261014.md)。 已补入条件IoU诊断进入完整AP检验的两个必要条件：自然全部query的GT无关策略，以及明确固定候选/exact-K或拒绝写入的行动范围；当前未执行新方法评价。新增[纯诊断统计](research_round_20260925_global/code/N13_fixed_PR_diagnostic_statistics_draft.py)及[独立手算检查](research_round_20260925_global/code/N13_fixed_PR_diagnostic_statistics_independent_hand_check.py)已通过host合成检查，仅SYNTHETIC_ONLY。 已核对外部作者width2函数的严格邻域计数规则及空/满/孤点静态含义；本地作者函数及N12 v02调用/计数规则已在任务间隙完成ROOT文字核对，真实诊断输入/域重建和运行资格仍待核验。



新[候选—原LOG重建—统计连接层](research_round_20260925_global/N13_FIXED_PR_PIPELINE_SYNTHETIC_INTEGRATION_CHECK_20261014.md)已保存；72项首次合成检查与独立106项halo/域外补查均实际退出0。新增域真实翻转、非空域外保持和完整C冒充原参考的统计前拒绝已验证，仅SYNTHETIC_ONLY，未取得真实SAR诊断资格。



新[显式区域装配接口](research_round_20260925_global/N13_FIXED_PR_NATIVE_DOMAIN_ASSEMBLY_SYNTHETIC_CHECK_20261014.md)连接native L、CPU作者回调与互斥旧域/halo；49项字面回调检查及13项拒绝实际通过，尚未验证真实作者数值、来源、CUDA或SAR域。



新[诊断接口补齐](research_round_20260925_global/N13_FIXED_PR_PRECOMPUTED_POPULATION_AND_DISTANCE_INTERFACE_CHECK_20261014.md)复用同一人口汇总，允许保留逐对JSON后释放栅格，并在原LOG重建后透传显式距离分层。59项/10拒绝和35项有限检查实际通过；不认证预计算数值、距离来源或真实SAR效果。



</details>



## 从这里开始



- [GLDet附件定向复核与loss边界](research_round_20260925_global/GLDET_ATTACHMENT_TARGETED_RECHECK_AND_LOSS_SCOPE_20261015_01.md)：确认实例分割直接先例；式(7)10/3/10属于标签分配cost，不能写成联合训练loss权重。

- [HRSID官方PNG编码文件获取试点](research_round_20260925_global/HRSID_OFFICIAL_PNG_ENCODED_IMAGE_BYTES_PILOT_20261015_01.md)：两文件真实字节/SHA/ZIP及PNG容器CRC/IHDR通过；未解码像素、未取得完整数据集或评价模型，原header解析失败保留。

- [HRSID官方PNG同包TRAIN/TEST实核](research_round_20260925_global/HRSID_PNG_OFFICIAL_ARCHIVE_DIRECTORY_AND_TEST_METADATA_20261015_01.md)：Root独立核TRAIN3642图/11047实例、TEST1962图/5922实例，文件名无交集且覆盖5604 PNG目录；数值ID跨split复用，不能裸ID合并。仅元数据，尚无影像/mask/AP资格。

- [N20渲染F9条件性信息分析](research_round_20260925_global/N20_RENDERED_F9_CONDITIONAL_INFORMATION_AND_CONTROL_SCOPE_20261015_01.md)：明确±1为最终栅格像素；仅在同一有效双线性单元等条件下有四基表示，尚无实际秩/覆盖率或效用结论。

- [HRSID作者固定版本标注实文件核验](research_round_20260925_global/HRSID_OFFICIAL_ANNOTATION_INTAKE_20261015_01.md)：取得3573图/9870实例的Git候选JSON并独立核对，215图无标注关联；该候选的配套TEST及母景独立未认证，与同包PNG的具体差异见上方实核，不能混配。



- [YOLO11n路口微调实测](docs/edge_traffic/xavier_nx_20261015/training_20261015/TRAINING_REPORT.md)：完成1022/128/128、30轮训练；四类mAP50 17.53%→48.12%，行人AP50仅16.33%；公开视频仍有小车误报公交/广告牌误报卡车，不具备五类高精度部署结论；NX与电动自行车未验证。



- [N20真实F邻域实验](refine-logs/N20_TRUE_FEATURE_NEIGHBOR_20261015_01/EXPERIMENT_PLAN.md)：固定24轮E8/E24实验方案；首种子（201）GPU清理失败后的保存产物恢复过程见[恢复核验](research_round_20260925_global/N20_SAVED_E8_E24_CPU_RECOVERY_QUALIFIED_STATUS_20261015.md)。各个种子的统一评价与重复实验进展见[执行状态](refine-logs/N20_TRUE_FEATURE_NEIGHBOR_20261015_01/EXPERIMENT_TRACKER.md)。



- [N20当前32份核验合同](research_round_20260925_global/code/N20_FIXEDDEV_FEATURE_ERROR_CPU_FRONT_UNBOUND_CONTRACT_20261015_02.md)与[全187统一评价合同](research_round_20260925_global/code/N20_FIXEDDEV_FULL187_COCO_CPU_FRONT_UNBOUND_CONTRACT_20261015_02.md)：规定分批核验、全量统一评价及独立复核流程；实际进展见[执行状态](refine-logs/N20_TRUE_FEATURE_NEIGHBOR_20261015_01/EXPERIMENT_TRACKER.md)。旧八份合同保留为历史。主端点与继续规则不变，合成检查不是实际AP或发表依据。



- [N20真实F邻域结构原型与训练设计](research_round_20260925_global/N20_TRUE_FEATURE_NEIGHBOR_SCOUT_DESIGN_AND_IMPLEMENTATION_STATUS_20261015.md)：18,851参数适配器的结构原型与训练设计，文档保留提出时状态。普通DW结构仅为信息基线，不列为新创新；统一评价与重复实验进展见[执行状态](refine-logs/N20_TRUE_FEATURE_NEIGHBOR_20261015_01/EXPERIMENT_TRACKER.md)。



- [N20原生网格取点先例与诊断候选](research_round_20260925_global/N20_NATIVE_GRID_SAMPLING_DIRECT_PRIOR_CANDIDATE_20261016.md)：补充LIIF、Deformable DETR、IFA与Implicit PointRend的直接先例，区分单次四角条件与两次插值、LN后的适用范围。仅为尚未预锁或执行的诊断候选，不改变当前实验。



- [路口五类检测数据集核查（2026-10-15）](docs/edge_traffic/xavier_nx_20261015/DATASET_SHORTLIST.md)：Intersection-Flow-5K、MIO-TCD、BDD100K与电动自行车专项候选；明确类别/视角/许可/获取状态及部分标注问题。



- [Xavier NX 路口预训练检测选型与公开实测（2026-10-15）](docs/edge_traffic/xavier_nx_20261015/REPORT.md)：三模型各完整719帧；权重来源、可复跑工具、误报失败例与NX待验收条件。尚未满足电动自行车独立识别/五类高准确率/NX30FPS。



- [N19固定方向代价探针](refine-logs/N19_FIXED_HALF_DIRECTIONAL_READOUT_20261015_01/EXPERIMENT_PLAN.md)：只用已有同头概率、固定1/2评分及普通/反向偏置对照，协议已事前锁定；body手算与outer接口检查通过，源码及一次独立定向审阅完成。原CPU实际0/426.812秒，三份完整AP及Root资格完成，主DIR67.726509，Δ−0.372876点，按预锁STOP；[完整结果](research_round_20260925_global/N19_FIXED_HALF_FULLDEV_QUALIFIED_RESULT_AND_STOP_20261015.md)。[查新](research_round_20260925_global/N19_IOU_DIRECTIONAL_ACTION_RISK_TARGETED_PRIOR_20261015.md)判为低新颖性/效用待检验，保持旧STOP，不称新理论或质量估计效应。



- [N18最小机制诊断计划](refine-logs/N18_FIXED_PR_ROUTING_CAPABILITY_20261015_01/EXPERIMENT_PLAN.md)：固定374配对复用已存动作，区分路由漏选与PR纠错能力；纯计数手算及单项接口检查已通过；新读取源码完成一次独立静态审查。真实CPU诊断实际退出0并通过Root整数/来源核对；结果见[N18诊断](research_round_20260925_global/N18_QUALIFIED_ROUTING_CAPABILITY_RESULT_AND_NEXT_HYPOTHESIS_20261015.md)。



- [N17局部粗mask、错误估计和选点直接先例](research_round_20260925_global/N17_LOCAL_NATIVE_L_ERROR_SCOUT_TARGETED_PRIOR_CHECK_20261015.md)：SEED/QuBER/MagNet/PointRend重叠与具体差异，现阶段只做信息探针，不确认创新。



- [N16预锁主结果解释器](research_round_20260925_global/code/N16_FIRST_SEED_RESULT_INTERPRETER_UNBOUND_DRAFT_20261014_01.md)：仅E24主端点触发复验/停止；6项合成检查通过，真实AP解释待完整独立资格。



- [N16四CPU证明后的最终完整核验合同](research_round_20260925_global/code/N16_FIXED_E24_ALL100_SCOUT_CPU_NUMERIC_SHARDS_QUALIFIER_CONTRACT_20261014_01.md)：代码/最小合成/静态审阅已准备，尚未实际执行，不替代完整资格。



- [N15下一单一公平选择器草案](research_round_20260925_global/N15_SINGLE_FAIR_UTILITY_SELECTOR_MINIMAL_UNBOUND_DESIGN_20261014.md)：相同容量/输入的修补效用与错误概率，两者共有真实目标/负query及成本规则；ROOT指出均匀all100采样的稀释风险，尚未正式登记或训练。



- [N15完整机会诊断合格结果与下一步](research_round_20260925_global/N15_FIXED_E24_ACTION_OPPORTUNITY_QUALIFIED_RESULT_AND_NEXT_STEP_20261014.md)：实际固定头存在扩域修补机会；GT oracle、学习能力和部署AP分开，3个提前门通过。



- [N15行动效用的五项直接先例查新](research_round_20260925_global/N15_ACTION_UTILITY_TARGETED_PRIMARY_PRIOR_CHECK_20261014.md)：PointRend、MagNet、Mask Transfiner、PromptMoE与SAM-Veteran；已知效用监督与新的工程假设分开，当前N15机会诊断已合格，不能等同AP或选择器效用。

- [N15固定E24行动机会预登记](refine-logs/N15_FIXED_ACTION_OPPORTUNITY_20261014_01/EXPERIMENT_PLAN.md)：同C动作、同K、原强预测核对、实际GPU输入CPU回放及预锁GO门。



- [真实诊断CPU数值失败与单图定位](research_round_20260925_global/N13_REAL_FIXED_PR_CPU_COMPATIBILITY_FAILURE_AND_SINGLE_IMAGE_PROBE_20261014.md)：第9实际失败保留，不放宽原容差，探针区分特征重渲染与算术，原GPU33452单次执行中。



- [全部三种子E24曲线与真实固定PR诊断启动](research_round_20260925_global/N13_FIXED24_THREE_SEED_CURVE_RESULT_AND_REAL_DIAGNOSTIC_START_20261014.md)：全部固定曲线核验完成，当前701 LOG E48的374＋6真实诊断GPU原59604实际0，独立CPU原4404实际1，数值故障定位中，尚无核验后新效用。



- [合格曲线与三种子主结果](refine-logs/N13_SAMEK_PR_20261013_01/findings.md)：三条E48已核验并执行当前联合配方停止决定；三个E08仅作固定学习曲线，全部三条E24已完成独立CPU/ROOT核验，真实固定PR诊断GPU原59604实际0，独立CPU原4404实际1，数值故障定位中。



- [固定DEV执行错误与独立修复版](research_round_20260925_global/N13_FIXED_DEV_SERIALIZATION_REPAIR_STATUS_20261013.md)：原实际失败及未完成产物保留；修复版已通过GPU、独立CPU和ROOT核验，完整三种子主结果及当前曲线见最新状态。



- [固定48轮训练资格与稳定性结果](research_round_20260925_global/N13_FIXED48_TRAINING_QUALIFIED_RESULT_20261013.md)：六头各79,728更新，全部端点核验通过；六头43–48轮平均可编辑BCE较37–42轮均下降超过1%，尚不支持充分收敛；训练资格与实际AP评价分别核验。

- [HRSID官方协议与发布范围核查](research_round_20260925_global/HRSID_OFFICIAL_PROTOCOL_AND_RELEASE_SCOPE_CHECK_20261013.md)：原文支持65/35裁片协议；补核固定作者提交与未回应许可issue，场景独立与数据再发布许可仍未确认；未打开数据包。

- [Poly-BRBLE 原论文全文核查](research_round_20260925_global/N13_POLY_BRBLE_FULLTEXT_CHECK_20261013.md)：直接先例已包含边界buffer、不确定选点与点精修；明确当前sameK差异、联合处理限制和后续强对照。

- [SAR提示式基础模型全文核查](research_round_20260925_global/SAR_PROMPTED_FOUNDATION_MODELS_FULLTEXT_REVIEW_20261013.md)：核对监督范围、指标与可复现性，并明确它与当前残差点头实验的可比边界。

- [学习选择器的监督目标与完整模型边界](research_round_20260925_global/N13_LEARNED_SELECTOR_TARGETS_AND_FINE_FEATURE_PRIOR_CHECK_20261014.md)：Mask Transfiner的GT缩放损失目标与固定作者重实现、RefineMask的可训练P2/SFM及Simple版本；明确后续强对照与创新措辞。

- [固定K二值IoU oracle与概率代理边界](research_round_20260925_global/N13_FIXED_K_BINARY_IOU_ORACLE_AND_PROBABILISTIC_PROXY_LIMIT_20261014.md)：更正真实标签与预测概率的适用范围，给出证明、人工反例及固定权重强对照；不是新SAR实验。

- [固定预算行动选择的两项直接先例查漏](research_round_20260925_global/N13_FIXED_BUDGET_ACTION_UTILITY_DIRECT_PRIOR_GAPS_20261014.md)：MagNet候选置信排序、PromptMoE执行质量监督，以及待登记的错误预测/实际翻转、MagNet式排序和固定权重强对照；当前实验不改。

- [预计算人口与距离分层接口补齐](research_round_20260925_global/N13_FIXED_PR_PRECOMPUTED_POPULATION_AND_DISTANCE_INTERFACE_CHECK_20261014.md)：保留原数组路径、避免重复逐对统计；公开有限复现，科学资格仍未认证。

- [固定PR显式区域装配及有限检查](research_round_20260925_global/N13_FIXED_PR_NATIVE_DOMAIN_ASSEMBLY_SYNTHETIC_CHECK_20261014.md)：固定CPU FP32作者回调接口和标签1域，不实现或替换作者width2；只有合成装配证据。

- [固定PR连接层及新增域/域外独立合成补查](research_round_20260925_global/N13_FIXED_PR_PIPELINE_SYNTHETIC_INTEGRATION_CHECK_20261014.md)：必需原预测参考、只写旧域的完整重建和统计前拒绝；公开便携源码及四路径复现命令，尚无真实SAR效用。

- [固定PR候选的覆盖、纠正能力与选择余量诊断草案](research_round_20260925_global/N13_FIXED_PR_COVERAGE_REPAIRABILITY_DIAGNOSTIC_DRAFT_20261014.md)：四项嵌套oracle、原输出重建、独立候选及exact-K强制伤害门；纯布尔代码人工穷举已通过，真实SAR适配/执行尚未登记。

- [固定48轮三种子完整主结果与下一诊断](research_round_20260925_global/N13_FIXED48_THREE_SEED_PRIMARY_RESULT_AND_NEXT_DIAGNOSTIC_20261014.md)：配对均值为负，按原规则停止当前联合配方；保留所有指标、成本、失败与适用范围，下一行动oracle只是草案。

- [实测区域成本的归因边界](research_round_20260925_global/N13_MEASURED_REGION_COST_ATTRIBUTION_PLAN_20261014.md)：聚合计时含两臂选择、排序校验和摘要；列明遗漏的传输/导出成本及主评价后最小补测，未认定子阶段瓶颈或取得加速。

- [共享投影与成本公平性审阅](research_round_20260925_global/N13_SHARED_PROJECTION_COST_FAIRNESS_REVIEW_20261013.md)：稠密强对照应同样共享特征投影；列明计算、内存和数值等价的边界，实际加速与质量收益仍待检验。

- [当前研究目标与执行要求](RESEARCH_GOAL.md)：问题、公平比较、重复实验、机制验证和停止规则。

- [修补行动收益与计算分配的直接先例](research_round_20260925_global/N13_ACTION_UTILITY_AND_ALLOCATION_DIRECT_PRIOR_ADDENDUM_20261013.md)：六项原始工作、近期SAR有限补核、像素收益与IoU的区别，以及待检验的质量与成本方案；出版核验限制明确保留，当前训练不改。

- [论文版本索引](docs/PAPER_INDEX.md)：各代正文、补充材料与历史稿的关系。

- 可阅读历史修订稿：[正文 PDF](paper_tgrs/revision_tgrs_20260905/main.pdf)、[补充 PDF](paper_tgrs/revision_tgrs_20260905/supplement.pdf)、[说明](paper_tgrs/revision_tgrs_20260905/README_CN.md)。它们属于旧融合主线，未重写成 10 月当前研究；PDF 与当前源码的对应关系未重新编译核验。

- [数据获取与版本说明](docs/DATA_ACCESS.md)、[上游数据索引](docs/upstream_data_index.json)：PSeg-SSDD 与 HRSID 的官方入口。

- [掩膜残差读出与校准先例核查](research_round_20260925_global/CALIBRATION_PRECEDENT_REVIEW_20261012.md)：PointRend、Implicit PointRend、质量评分及 SAR 直接先例；机制假设仍待检验。

- [完整实验计划](refine-logs/EXPERIMENT_PLAN.md)、[实验跟踪](refine-logs/EXPERIMENT_TRACKER.md)、[下一研究批次](refine-logs/NEXT_RESEARCH_BATCH.md)。这些记录保留历史合同；有日期的最新状态优先。



## 当前证据和决定



所有下表结果均来自历史内部 **DEV187 / 380 GT**，不是官方 TEST。AP 使用百分制；“+1 AP 点”表示 67 到 68。没有把本项目的内部指标与外部论文数值直接排名。



| 固定比较 | mask AP | 能支持的结论 |

|---|---:|---|

| 预选强 E24 原生参考 | 67.071057 | 同协议固定参考 |

| A：原生模型 + 同样点监督，24 轮再追加 48 轮 | 64.686168 | 当前续训配方的端点 |

| B：联合残差读出，同样预算 | 66.797068 | B 高于 A，但低于强 E24；结束该配方扩展 |

| C：冻结 E24，粗 F/e/L 点头，两个下游种子均值 | 68.166136 | 相对 E24 +1.095079 AP 点的开发集效用 |

| R：相同点头加真实 JPEG 7×7 patch，两个下游种子均值 | 68.153211 | 与 C 几乎持平；未支持新增 patch 的作用 |



详见 [固定长预算 A/B 结果](docs/fixed_endpoint_joint_native_E24warm48_result_20261012.md)与 [N07 全部种子及固定端点评价](docs/N07_fixed8_fullDEV_point_refinement_result_20261012.md)。N07 每头固定 8 轮、13,288 更新；两个下游种子共享同一个教师初始化，不能替代多教师重复或充分收敛证据。R−C 配对均值为 −0.012924 AP 点，未满足结果前锁定的跟进规则；保留效用，停止当前 patch 配方扩展。



N09已完成简单全局logit偏移控制：仅在FIT缓存点拟合、只在原生 |L|≤2 内应用、保持query和原生分数。首个DEV评价在原生精确一致性检查处退出1；已保留[历史失败状态](docs/N09_global_offset_runtime_state_20261012.md)，完整修复与合格结果如下。



2026-10-13 已修复原始 all100 评分路径；完整 DEV 的 GPU 评价和独立 CPU 核验均真实退出 0，原生 18,700 候选输出精确复现。全局偏移 AP 为 **67.1466401**，比原生仅高 **0.0755834** 个百分点、比 C 均值低 **1.0194955**；未达到预登记近似替代规则。这只限定本次全局偏移，不证明新颖性或 F/e 因果作用。[完整核验结果](research_round_20260925_global/N09_FIXED_GLOBAL_OFFSET_RESULT_20261013.md)。已进入 [PointRend 式公平结构对照](research_round_20260925_global/FAIR_POINT_HEAD_CONTROL_DESIGN_20261013.md)，实际执行状态见下文 N10 更新。



当前核心创新、正式 TEST、跨集收益和 TGRS 投稿依据仍未成立。失败结果和停止原因保留，不将局部提升包装为最终成功。



## 目录导航



| 目录 | 内容 |

|---|---|

| `paper/`、`paper_tgrs/` | 多代论文 LaTeX / BibTeX、作者说明、历史正文和补充 PDF |

| `carrier/`、`mne/`、`seeding/`、`losses/` | 历史模型扩展、配置与候选组件 |

| `protocol/`、`benchmark/`、`diagnostics/` | 数据转换、评价和误差诊断源码 |

| `research_round_20260925_global/` | 当前及历史训练、固定评价和独立核验 SOURCE |

| `docs/`、`refine-logs/` | 审阅、先例分析、实验计划和研究范围 |

| `autodl/`、`tools/` | 历史环境准备与辅助工具 |



最新 SOURCE 位于 `research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/` 下：



- `N07_frozen_E24_original_detail_point_refinement_source_20261012_01/`：FIT 缓存、点头训练、GPU 评价、独立 CPU 核验。

- `N09_FIT_only_global_logit_offset_control_source_20261012_01/`：全局偏移数学、FIT 求解及独立 CPU 核验；历史首个评价失败保留。

- `N09_FIT_only_global_logit_offset_control_source_20261013_02/`：恢复原始 all100 评分路径的完整 DEV 评价器。

- `N06_fixed_E24_one_to_one_error_audit_source_20261012_01/`、`N01_uniform_point_supervision_gradient_probe_source_20261012_01/`：固定误差和监督诊断。



## 数据与复现范围



本仓库包含数据获取说明和转换/审计源码，**不包含原始数据、全量标注、权重及运行缓存**，不能称为完整数据镜像。官方 SSDD 的 PSeg 多边形与 BBox/RBox 检测框版本不同；内部 FIT741/DEV187 不等于官方 TEST232。HRSID 的 JPG/PNG、场景协议和纯背景补充版本也必须分别记录。数据及其许可入口见 [DATA_ACCESS.md](docs/DATA_ACCESS.md)。



历史环境记录为 PyTorch 2.0.1+cu118、torchvision 0.15.2、MMEngine 0.10.4、MMCV 2.1.0、MMDetection 3.3.0，并依赖 NumPy、SciPy、OpenCV、Pillow、pycocotools。最新本机资格环境与历史环境不可直接混用；没有声称全仓库在新机器完成重跑。



历史入口示例：`python protocol/pseg_to_coco.py`（需配置数据路径）及 `python protocol/seal_eval.py --preds ... --gt ...`。当前科学入口采用 `--spec ABS --owner-execute`，依赖本地冻结数据、初始化和来源资格链。本次保存源码，不包含全部绑定输入，**尚不能下载后一键复现最新实验**；不得删除检查以冒充已验证的可移植版本。







**2026-10-13 / N10 已闭合：** 四头各固定8轮/13,288次更新，完整DEV GPU评价及独立CPU核验均正常结束并完成ROOT核验。C均值AP **68.166136**，PointRend结构适配PR均值 **67.927378**；C−PR两组均正，平均 **+0.238757 AP点**，未达到预锁+0.30开发优先线，不自动延长此结构。两臂均高于原生67.071057，但不能据此确认创新或充分收敛。原生IoU≥.90固定配对上四臂平均IoU均小幅下降，下一步检验可编辑区域的误差覆盖与修复上限。见 [完整合格结果](docs/N10_fixed8_C_PR_fullDEV_qualified_result_20261013.md)、[全DEV状态](research_round_20260925_global/N10_FULLDEV_STATUS_20261013.md)、[固定协议](refine-logs/N10_PR_FL91_20261013_01/EXPERIMENT_PLAN.md)、[实际状态](refine-logs/N10_PR_FL91_20261013_01/EXPERIMENT_TRACKER.md)及 [研发代码](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N10_PR_FL91_direct_precedent_control_source_20261013_01/)。



当前C实例条件偏置属于已知原语，不能单独宣称创新；定向先例与最小反证方案见 [查新备忘录](research_round_20260925_global/C_CONDITIONED_POINT_HEAD_NOVELTY_MEMO_20261013.md)。



下一方向依据 [既有误差证据](docs/N01_N06_N07_N09_ERROR_EVIDENCE_FOR_NEXT_DECISION_20261013.md)与 [固定区域/采样风险定向查新](research_round_20260925_global/FIXED_BAND_SAMPLING_RISK_PRECEDENT_MEMO_20261013.md)。区域监督、MIS和控制变量均有先例；候选全图几何目标尚未执行或确认，不能用新名称替代实证。



**2026-10-13 / N11：** GPU及独立CPU均已实际退出0并完成ROOT资格。原生.50固定374对中，当前区域只覆盖 **22.53%错分像素**；仅改带内损失/容量无法覆盖多数排除错误。见 [限定范围的完整结果](docs/N11_original_editable_band_qualified_result_20261013.md)，下一方向优先强几何区域对照与可否证的新选择规则；尚未建立新方法效用或创新。见 [当前状态与范围](research_round_20260925_global/N11_EDITABLE_REGION_COVERAGE_STATUS_20261013.md)及 [诊断SOURCE](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N11_native_editable_region_coverage_source_20261013_01/SOURCE_ABI.md)。



## 持续同步



本仓库是后续研究的持续记录入口。总结、综述、方法设计、研发源码与配置、论文更新及实质对话研究总结形成后，在当前工作任务内及时提交；实验成功、失败和未完成的验证均按实际状态保留。只有核验远端提交与目标文件后才记为已同步，失败则标为待同步；应用关闭或离线时不承诺自动上传。具体范围与流程见 [持续同步规则](docs/CONTINUOUS_SYNC.md)。



## 发布范围与许可



首次发布快照及完整性验证见 [publication_manifest_20261012.json](docs/publication_manifest_20261012.json)（限定于其中记录的提交；后续版本以 Git 提交历史为准），历史工作区盘点见 `docs/workspace_inventory_20261011.csv.gz`（元数据，非原始数据）。[发布范围](PUBLICATION_SCOPE.md)明确哪些内容未随仓库提供。



作者、单位、日期和其他提交元数据保留占位符。自有项目尚未指定统一开源许可；第三方实现使用原始来源链接与各自许可证，不把第三方代码改授为本项目许可。外部下载的文献全文、第三方参考仓库、凭据、运维配置、无关工程以及整个工作区 Git 历史不随本快照发布。



**以下为历史形成记录；当前训练进度以顶部和最新状态段为准。**



当时下一项仅作为待检验假设：同一冻结模型、点头、编辑与训练预算下，先比较几何边界选择与不确定性选择，完整训练采用至少三个配对种子。强先例、反证条件及执行边界见 [区域选择设计备忘录](research_round_20260925_global/N11_REGION_CHOICE_NEXT_HYPOTHESIS_20261013.md)；尚未新增训练或确认创新。



**N12 实验前登记：** [同预算区域覆盖诊断协议](refine-logs/N12_REGION_COVERAGE_20261013_01/EXPERIMENT_PLAN.md)已锁定主比较与反证规则；[执行跟踪](refine-logs/N12_REGION_COVERAGE_20261013_01/EXPERIMENT_TRACKER.md)记录实际状态：首个GPU运行在依赖文件来源核验处退出1，尚未开始区域计算；修正实际包树绑定后，GPU及独立CPU均真实退出0并完成ROOT核验。失败源码与修正版均保存，见[运行状态](docs/N12_region_diagnostic_runtime_status_20261013.md)。只有真实GPU及独立CPU核验完成后才报告新覆盖/距离结果；并非新方法效用。





**N12 已核验诊断：** 相同K下，主固定374配对的错误覆盖22.53%→24.67%，条件oracle IoU仅增加0.000728650；.75固定集合覆盖略降，两臂oracle≥.90/.95主槽位计数未增加。通过预登记的有限跟进条件，将登记匹配FIT缓存与至少三个配对种子的公平训练，尚无新训练提升或创新。见[完整限定结果](docs/N12_sameK_region_qualified_result_20261013.md)。





**历史快照（首轮缓存核验失败时，后续进展见顶部当前状态）：** 下一项[N13训练准备](research_round_20260925_global/N13_REGION_TRAINING_PREPARATION_20261013.md)已完成缓存/门控静态盘点：旧FIT采样缓存不足以构造新区域，旧头内部门控必须统一外移。采用相同PR骨架和三个冷初始化配对种子，已在新缓存计算前登记48轮固定预算、评价和停止规则；新缓存和训练源码均通过一次独立静态审阅；GPU缓存已正常退出并完成生成阶段ROOT核验；首个独立CPU核验在第4图原生L重算检查处退出1，正在调查；缓存尚未资格，未开始训练。失败原件保留，不改判据追求通过。缓存源码已经保存，见[执行状态与代码入口](docs/N13_sameK_region_execution_status_20261013.md)。见[固定协议](refine-logs/N13_SAMEK_PR_20261013_01/EXPERIMENT_PLAN.md)和[实际跟踪](refine-logs/N13_SAMEK_PR_20261013_01/EXPERIMENT_TRACKER.md)。



N13核验失败后，已在新的数值执行前保存[固定单图诊断登记](research_round_20260925_global/N13_NATIVE_L_REPLAY_DIAGNOSTIC_PLAN_20261013.md)及[原生L数值验证审阅](research_round_20260925_global/N13_NATIVE_L_NUMERIC_VALIDATION_REVIEW_20261013.md)；新[诊断源码](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N13_cache_L_replay_diagnostic_source_20261013_01/ABI.md)仅用于定位重算差异，不改变容差或放行未资格缓存。



**N13有限诊断已结束：** 第4图原FP32重算有1/536571个值超过原容差，FP64有3个；该图P与原边界区域未变。原判据仍失败，未产生缓存Q或开始训练。见[限定调试观察](research_round_20260925_global/N13_NATIVE_L_REPLAY_DIAGNOSTIC_OBSERVATION_20261013.md)；不以单图数值差或源码审阅宣称方法效用、创新或全缓存资格。



- [N13 全样本 GPU 关系与 CPU v2 资格修订](research_round_20260925_global/N13_CANONICAL_GPU_RELATION_AND_CPU_QUALIFICATION_AMENDMENT_20261013.md)：GPU关系与CPU v2资格实际通过，原失败及固定训练配方保留。



- [N13 CPU v2 与固定48轮训练源码接口](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N13_sameK_region_qualified_relation_training_source_20261013_02/SOURCE_ABI.md)：CPU v2实际资格通过，种子701配对训练1–8轮已启动。



- [N13 全体冻结 M→L GPU 关系实际通过](research_round_20260925_global/N13_CANONICAL_GPU_RELATION_OBSERVATION_20261013.md)：741图/1661query逐字节一致，原执行157.109秒；已获CPU v2资格并启动首段配对训练。



- [N13 直接先例定点更新（六项）](research_round_20260925_global/N13_POINT_REGION_DIRECT_PRECEDENT_UPDATE_20261013.md)：含2026年SeSAM近邻；同K几何区域是待检验差异，已有采样/点头/带外继承不算独立创新。当前训练配方保持不变。



- [N13 CPU v2实际合格结果与训练准入范围](research_round_20260925_global/N13_CACHE_CPU_V2_ACTUAL_QUALIFIED_RESULT_20261013.md)：全部区域/监督/采样强门通过；原full-L CPU容差在6图失败保留为诊断。种子701首段配对训练运行中。





**本轮研发更新：** [完整DEV评价源码](research_round_20260925_global/multimodal_data_pilot_20260928/native_geometry_paired_mask_readout_preparation_20261009/N13_sameK_fixed_DEV_evaluation_source_20261013_01/EVALUATION_SOURCE_ABI.md)已静态审阅，尚未实际评价；[几何与点精修定向查新](research_round_20260925_global/N13_GEOMETRIC_POINT_REFINEMENT_TARGETED_PRIOR_UPDATE_20261013.md)补充五项论文及更接近的Poly-BRBLE技术披露，创新主张需以具体支持分配差异和强对照效用为依据。



- [后续候选：预测实际修补的正负收益](research_round_20260925_global/N13_LEARNED_EDIT_UTILITY_NEXT_HYPOTHESIS_20261013.md)：与同容量错误概率选择器比较；待登记、未执行，不改变当前三种子48轮实验。像素收益不等于IoU/AP提升。



- [N13三个首段端点完整核验及连续48轮进度](research_round_20260925_global/N13_ALL_THREE_E08_ENDPOINTS_AND_CONTINUOUS48_STATUS_20261013.md)：701原报告失败保留；三个固定E48均已核验（各79,728更新/臂），首个固定DEV评价执行失败待修复。完整DEV实际载荷约10.95GiB，尚无新AP。



单图探针元数据原44062实际0（9,975来源、94成功、原8失败及新增1失败、总103身份）；ROOT准入后，原GPU33452已单次启动。比较原容差不变，不生成Q／AP，数值原因尚待实际结束和ROOT读回。



最新执行状态：[N16全FIT缓存已实际完成、待独立CPU核验](research_round_20260925_global/N16_FULLFIT_CACHE_EXECUTION_STATUS_20261014.md)。正常退出0，741图/3035136点/611.937秒；完整独立CPU核验及ROOT最终准入均已实际通过；固定24轮配对scout训练已原实际退出0，独立端点核验与ROOT最终资格已通过，尚无新增AP。



[独立机制与结果解释矩阵](research_round_20260925_global/N16_FIXED_PROTOCOL_MECHANISM_RESULT_INTERPRETATION_20261014.md)：净纠错不等于AP；背景代理监督、dense-flip强对照及完整部署成本的主张边界。训练端点与部署选点的独立CPU核验源码已保存为未绑定草稿，合成通过不等于实际资格。



**N16正式训练准入：** GPU和独立CPU全部741图/3035136点实际通过，combined最大绝对误差1.52587890625e-5、实际修正符号精确；ROOT闭合通过后已启动固定24轮Utility/Error配对训练任务。E24主评价尚未执行。



**固定24轮已完成：** 两臂各17784更新、72843264点暴露，原GPU任务正常退出0；端点独立CPU核验已启动，完整DEV AP尚未执行。训练完成不等于方法涨点或投稿资格。



**固定端点完整资格通过：** E8/E24模型、实际AdamW状态与计数、私有图序、完整训练记录和独立CPU前向/固定损失均通过，原GPU/CPU/ROOT均实际0。当前准备完整DEV187/all100的固定E24主评价；尚无新AP、部署选点或SOTA/TGRS结论。



[固定24轮完整DEV评价协议与状态](research_round_20260925_global/N16_FIXED_E24_FULLDEV_EVALUATION_PROTOCOL_AND_STATUS_20261014.md)



[完整DEV固定分段执行补充](research_round_20260925_global/N16_FIXED_FULLDEV_EXECUTION_PARTITION_SUPPLEMENT_20261014.md)





[正式TEST与跨集证据准备度](research_round_20260925_global/N16_FORMAL_TEST_AND_CROSS_DATASET_EVIDENCE_READINESS_20261014.md)：定位既有测试暴露与HRSID旧TEST选型历史，区分固定配方外部评价与独立确认性证据；实际包、真mask、ID/场景与许可覆盖仍须执行前闭合。本次仅普通历史/元数据审阅，未新增科学验证。



[补充跨集候选：Instance-RSDD（尚未入场）](research_round_20260925_global/INSTANCE_RSDD_PUBLIC_DATA_CANDIDATE_AND_MASK_SCOPE_20261016.md)：已核对论文的人工逐实例像素标注说明与作者入口，并实际看到 `annotation_coco` 目录及标称1KB的 `readme.txt`；目录名不认证COCO格式，包内编码、实际划分、历史使用、独立性与许可仍待核验。未新增跨集AP，不改变N20。



[历史TEST用途台账补充（2026-10-16）](research_round_20260925_global/HISTORICAL_TEST_USE_LEDGER_TEXT_EVIDENCE_20261016.md)：从已发布实验稿定位HRSID融合设置/BPR种子与PSeg-SSDD对比checkpoint的测试选型披露，补齐具体已知用途；原始运行、权重与时间链未重新核验，不推及当前N20，不恢复盲测身份。





[scout条件重复的初始化编号登记](research_round_20260925_global/N16_SCOUT_INITIALIZATION_REPEAT_PROSPECTIVE_LOCK_20261014.md)：在ROOT查看本轮完整AP前，固定后续202610140162/163；只改变配对scout初始化，原停止门不变，没有开始新增训练，结论限固定载体下初始化稳健性。



[后续最少必要实验与验证边界](research_round_20260925_global/N17_MINIMAL_SCIENTIFIC_EVIDENCE_NEXT_ACTIONS_20261015.md)：先完成主AP，有收益按锁复验，无收益先分析已有全量错误；只在新改动、失败或具体疑点出现时重复工程检查。



[统一COCO后的独立后置ROOT入口](research_round_20260925_global/code/N17_FIXEDDEV_FULL187_POST_ACTUAL_ROOT_CPU_UNBOUND_DRAFT_20261015_01.py)：已冻结/接口fixture通过，独立静态审阅READY、真实执行未开始；不重复计算COCO。





[保留第21次失败的统一COCO03](research_round_20260925_global/code/N17_FIXEDDEV_FULL187_CPU_COCO_FINAL_ROOT_UNBOUND_DRAFT_20261015_03.py) · [独立后置ROOT02](research_round_20260925_global/code/N17_FIXEDDEV_FULL187_POST_ACTUAL_ROOT_CPU_UNBOUND_DRAFT_20261015_02.py)：均已冻结/接口检查通过，待五段独立CPU实际证据和原终态后执行，不是新AP。



[独立CPU重复计算的静态观察](research_round_20260925_global/N17_CPU_REDUNDANT_COMPUTATION_STATIC_OBSERVATION_20261015.md)：两个只读缓存候选，未测耗时、未实现，不改变当前核验。





N20后续未执行源码：[独立CPU端点核验入口](research_round_20260925_global/code/N20_PAIRED_TRAIN_CPU_ENTRY_UNBOUND_DRAFT_20261015_01.py)、[真实邻域全候选评分](research_round_20260925_global/code/N20_ALL100_LOCAL_CENTER_FEATURE_ERROR_SELECTOR_EVAL_BODY_UNBOUND_DRAFT_20261015_01.py)、[分段DEV入口前门](research_round_20260925_global/code/N20_FIXEDDEV_FEATURE_ERROR_GPU_FRONT_UNBOUND_DRAFT_20261015_01.py)。CPU入口只通过语法检查；评分body通过语法和一次独立静态核对，尚未数值执行；DEV前门尚需接真实legacy/prior carrier hook，不可直接启动。已有common-C精修仅作固定参考，新选中点仍fresh计算并保留原数值/符号门，不把缓存读取当部署计时。



原正常GPU0路径下的CPU141/23和DEV142前门保留为未执行历史草稿；收尾失败24后当前改用CPU恢复140/24/164，原GPUactual0保持False。后续DEV需消费新恢复资格，不能直接套用旧前门或补写缺失GPU报告。



已另存[消费恢复资格的DEV前门v02](research_round_20260925_global/code/N20_FIXEDDEV_FEATURE_ERROR_GPU_FRONT_UNBOUND_DRAFT_20261015_02.py)：GPU失败只保留为失败记录，四个模型从原快照取，后续首DEV141/24；仍需真实legacy/priorcarrier hooks和CPU恢复实际资格，未绑定、未执行。



**完整主线接线更新：** 已选plain64原结构作更贴近的普通对照；新几何/plain包装已实现仅AST，FIT全部查询M100真实补采源已完成但尚未执行。历史clean32/GN、plain64与full64分别注明，不把它们混成同一基线。[当前研发与输入缺口](research_round_20260925_global/U31_MAIN_CONTROL_AND_NATIVE100_INPUT_PROGRESS_20261017.md)。



- 2026-10-25：新增[U57首次端点AP前效用与复验规则](research_round_20260925_global/U57_PROSPECTIVE_UTILITY_AND_REPEAT_POLICY_20261025.md)；首次训练途中明确，不追溯预锁。对比表补入固定R 68.099 AP和N26质量排序三种子均值69.537 AP，历史参考预算与本轮分列。



- 2026-10-25：[SegS-YOLO官方原文增量核查](research_round_20260925_global/U57_DIRECT_PRIOR_INCREMENT_20261025.md)：确为SAR实例分割与上下文/多尺度/动态蛇形结构先例；LS-SSDD仅定性，不改变当前训练或已有晋级规则。



- 2026-10-25：[最近直接先例差异表已补核SegS-YOLO](research_round_20260925_global/U57_NEAREST_PRIOR_NOVELTY_CHECK_20261018.md)，保留原访问日期并另标本轮补核日期；当前未形成外部复现或新AP结论。



- 2026-10-25：[教师身份与数据接触核查](research_round_20260925_global/U57_TEACHER_IDENTITY_AND_DATA_EXPOSURE_SCOPE_20261025.md)：当前原生教师为项目Mask2Former/R50 E24，纠正与DiffSAR外部先例混称；[官方COCO初始化完整摘要关联](research_round_20260925_global/results/U57_OFFICIAL_COCO_INITIALIZER_FULL_STREAM_AUDIT_20261025.json)已补齐，DEV排除仍需实际历史清单核查。历史D目录FPN归属记录不等于当前载体身份。



2026-10-25接续更新：原18688→18944的TCP连接失败保持失败、0更新；新的单次30秒连接接续已通过原工具/SSH/worker0、771项字节和严格进程核验，正式前缀18944。下一18944→19200实际运行中。不同预算/预训练与数据划分的外部数字不直接排名，SAM完整模型候选仍未执行。

