# 公开海事 SAR→原生 RD 的实测成效与验收差距

311802 真包核出实际扫频 1,409 PRI。原 32 脉冲未为三条船位提供稳定共同主瓣支撑。在轴角与水高敏感性下，时间更早的模型窗口为三条参照各给出 58 个 −3 dB 共同支持脉冲。后续中心 32 脉冲比较已登记，新窗波形待实读。 [主瓣与真包时](horten_311802_beam_support_audit/RESULT_ZH.md) · [后续已登记](horten_moss_311802_native_main_beam_recheck/PROTOCOL_ZH.md)

在 311802 真实原始 IW1 VH 32 脉冲中，3 条独立船位参照有 2 条在几何预测的距频窗同时强于六个定长对照，主原点对同频侧窗的功率中位差 +1.56 dB。生产等效原点同为 2／3。含未通过的一条和时标复核，正式独立整景评分仍为 0 km²。 [原生复回波对照](horten_moss_311802_native_reference_contrast/RESULT_ZH.md)

311802 的三个独立渡轮参照均进入实际 32 脉冲的全斜距支撑，原中央 512 格无一覆盖。生成三个独立位置预定的 32×257 RD 窗，SLC 独立有效掩膜同样全覆盖。原始与生产等效距离原点分开核验，天线和散射归属待定。 [真实距离支撑](horten_moss_311802_projected_support/RESULT_ZH.md) · [距时标](horten_311802_range_clock_audit/RESULT_ZH.md) · [聚焦几何](horten_moss_slc_annotation_geometry/RESULT_ZH.md)

挪威 NBS 匿名精确范围实读并解码 0C85 的 32 个连续目标 IW1 VH 回波，产出 32×512 原生 RD，真实包头 UTC 与 SAFE 注记吻合。同期 IW2 作为独立波束负对照。与三条 AIS 插值参照的实际格点配准未建立，正式水面仍为 0 km²。 [首次同窗实测 RD](horten_moss_311802_native_transform/RESULT_ZH.md)

IW3 单独校准加入 64 个拟合外明确非船。两个内部母景少误报 3–8 个，但漏原来 1–3 艘。Horten–Moss 两次实际 Sentinel-1 全突发时间均有渡轮实际离港及对端到港记录夹住，分别支持 2、3 个航次；船位和原始回波尚无。 [IW3 阈值](opensar_iw3_explicit_calibration/RESULT_ZH.md) · [渡轮实际正例](horten_moss_entur_burst_backtest/RESULT_ZH.md)

西非既有实际双极化背景支持在 30,606 个候选中，标签辅助的最小可变阈带为 520 条，±1 时其中至少要纠正 162 个原决定。Øksfjord 三次已编目突发与 22 条实到离港核查，最近一条仍差 450.605 秒，原始波形读取为零。ESA 计划另有 12 月 7–10 日候选时段，正式独立面积不变。 [二级判别量](west_bounded_second_pass_workload/RESULT_ZH.md) · [挪威时钟](oksfjord_entur_prospective_iw/RESULT_ZH.md)

同频侧带中值归一与 CNN 合取，在两个内部 IW3 地点保住原已检船，每中心分别减少 2、1 个明确非船。全频与同频高分位对照均无减量。作者 TEST 4681/IW1 未复现，原有绝对峰在该景的候选幅度分布也更低。无新增正式海域。 [局部背景与幅度诊断](opensar_repeat_peak_gain_transport/RESULT_ZH.md)

作者 TEST 4681 的冻结复验中，中央重复峰及两个邻组竞争未改变原 CNN，仍为 3／11 船，两个中心误判 2／16、1／16。西非两个历史开发日的 NASA 和 Copernicus 六类目录及配准照片无近时可裁决范围。 [4681 原锁复验](opensar_4681_crossfit_range_replay/RESULT_ZH.md) · [西非独立时钟](west_independent_swath_clock/RESULT_ZH.md)

西非最低计费的历史混合点保留 132 艘、25 条明确非船、148 条未关联及 1 条重复，计费查准 43.14%。复算显示，直接叠加原位浅水删行门后最多保住 94 艘；即使无损去掉全部 25 条已知非船，仍有 149 条计费告警待处理。 [误报分层与保船容量](west_mixed_final_nuisance_bounds/RESULT_ZH.md)

OpenSAR 的跨半窗联合位置在 7727 的事后 3 非船预算检出 8／15 艘，两中心一致。作者验证将原位支路停用。等边际跨半窗与 CNN 联合在 ABAE 检出 13 艘、明确非船 9 个，原 CNN 为 9、8 艘，各误判 9 个。武汉与青岛岸基资料未和已核可读母景同期同位。 [跨半窗实验](opensar_crosshalf_joint_support/RESULT_ZH.md) · [岸机实读](wuhan_qingdao_shore_sensor_pair_admission/RESULT_ZH.md)

在相同的作者验证误报预算下锁定原生 RD 的 CNN 或浓度。两个内部留区的 IW3 两个实测中心均增加 1–2 艘检出，明确非船数与原 CNN 相同。用留区标签事后择阈，达到八成召回仍至少误判 11–28 个明确非船。正式独立整景评分仍为 0 km²。 [联合阈值结果](opensar_iw3_score_pair_frontier/RESULT_ZH.md)

**同链斜距带的对应已在保留采集中复验。真实 RD 原型已能检出多数历史参考船，仍受误报制约。** 本记录沿用 Sentinel‑1 IW 的斜距 × 方位多普勒定义。工程目标预先固定为查准率 ≥90%、召回率 ≥80% 和每千平方公里至多 1 次已核误报，最终确认需要预锁工作点和同期独立完整船舶参照。有效独立整景评分面积目前为 **0 km²**。 [验收原登记](GOAL_ZH.md)

## 哪些特征有效

在 3 个保留日期、154 幅真实同次 SAR/RD 配对中，正确图与正确斜距带的预测误差在全部 9 个日期×种子组合中低于错图和反向距离带对照。扣除整图平均值及各日期子波束共有的距离带样式后，顺序保持。九月的真实变化幅度接近零残差参照能达到的误差。这给出了可以约束迁移的物理坐标，也限定了定量重建和物体级迁移的证据。 [距离带复验](native_rd_band_alignment/PAIR_CHECK_ZH.md)

## 实际检测做到了哪一步

西非两晚日历史开发回放，合计 3,207.8956 km²，参考船舶 165 艘。计费查准率的分母包括已匹配船及规则计入的明确非船、未关联报警与重复，未关联身份单列。两路使用各自的历史开发流程。

| 输入与证据范围 | 检出 | 召回率 | 计费查准率 | 明确非船 |
|---|---:|---:|---:|---:|
| 纯 RD，历史工作点复现 | 136／165 | 82.42% | 24.16% | 189 |
| RD 加较近一次聚焦 SAR 重访，局部短谱事后等删诊断 | 132／165 | 80.00% | 43.14% | 25 |
| 同一较近重访，局部短谱固定平均的历史对照 | 132／165 | 80.00% | 42.58% | 25 |

这批历史面积对应最多 3 条计费误报。较近重访的事后诊断保留 25 条明确非船、148 条未关联和 1 条重复。即使无损删除全部明确非船，仍有 149 条待处理计费告警，其中未关联告警的真值身份未知。固定平均沿用此前规则。两种混合开发点仍需独立确认。 [纯 RD 历史复算](west_branch_specific_native_apertures/RESULT_ZH.md) · [两个混合工作点](west_mixed_three_look_replay/RESULT_ZH.md) · [误报与保船容量](west_mixed_final_nuisance_bounds/RESULT_ZH.md)

在 OpenSAR 的 2228 母景给定对象窗，原冻结点的三段平均谱比亮度多检 11–12 艘、少误判 37–42 个明确非船，1D44 没有复现这一收益。这两个中心相差一个脉冲，用于同一对象的敏感性核查。 [两留区母景实测](opensar_2228_targeted_intake/FROZEN_RESULT_ZH.md)

## 训练预算与论文证据

一个纯 RD 排序头按 ESA OpenSAR 公开轨迹实际结束轮数对齐到 103 等效轮，与本项目 300 和 500 等效轮的七月锁定高召点相同。ESA 第 73 轮的验证成绩最高，实际停在 103 轮，配置上限 300 轮。项目只对齐经历轮数，优化步数、训练数据和慢时间／多普勒输入分别记录。另一组 300／500 轮局部蒸馏在部分对象排序有收益，固定工作点均未改善。 [训练轮数复验](west_rd_equal_103_epochs/RESULT_ZH.md) · [ESA 公开记录](esa_opensar_student_training_trace/RESULT_ZH.md) · [蒸馏对照](native_rd_distillation_length/RESULT_ZH.md)

目前可以成稿的主张是同链物理坐标的跨日期验证，以及真实 RD 筛查在高召回下的误报限制。要形成检测性能优势的论文主张，还需要同一数据划分、相当初始化与更新预算、统一阈值规则及独立过境上的可比强对照。接下来的有效增量是分辨已确认的强杂波和真实船，将目标地区未参与模型选择的完整搜索域与同期船舶真值对上。 [全部实测与负结果](RD_EFFECTIVENESS_20261207_ZH.md)
