# SAR 到同链原生 RD 船舶检测的实测成效

联合工作点复算：西非纯 RD 双筛查 132／165 艘、408 条计费，仍有 179 条明确非船和 1 条重复，面积容许最多 3 条。波兰 3,153.75 km² 条件实扫仅六个候选；点指标要求六条皆为独立真船且总船数至多七艘，身份和独立面积仍待核。 [联合约束与复现](rd_joint_acceptance_budget_audit/RESULT_ZH.md)

基尔民用 DOP20 候选的六顶点与中心共有 51 个稳健主瓣 PRI，真实参数地面散射窗 17:00:22.291738–22.320974 UTC。州 LoD2 实查三个同高屋角约束不足，四种小残差配准的水域投影面积相差近一倍。地图水面与光学轮廓未成立共同定位，正式面积 0 km²。 [地图候选主瓣](kiel_a9f3_map_roi_support/RESULT_ZH.md) · [相机校准实测](kiel_a9f3_camera_calibration_review/RESULT_ZH.md)

实际解码 A9F3 原生 60 对 VV/VH、2,220,184 B。在三个预登记港池锚，换共主瓣后两个斜距原点的 VV 固定门均由 1→2，错频对照均为零。候选身份未知，尚无正式独立可评分水域。 [真实回波对照](kiel_a9f3_three_anchor_echo/RESULT_ZH.md)

基尔港 EB63 实读 VH 包头，确认 1,409 个接收脉冲，17:00:21.123070–21.943046 UTC。左、右画面整秒标签分别晚 0.056954 和 1.056954 秒，且实际曝光未校准。VV 与 VH 的注解首末一致、逐项最大差 15 µs，双路同脉冲尚待核实。4641 真实清单明确同源，三处地理锚均是双极化聚焦有效像元。正式独立水域仍为 0 km²。 [包头与原产品实测](kiel_eb63_physical_clock/RESULT_ZH.md)

Warnemünde 97AF 的 357 个预登记水格真实盲扫已完成，覆盖 13.531170 km²，实读 347 对 VV/VH、12,418,300 B。逐格主窗使 VV 固定门在两个原点均增加 9 个候选，六对照余量中位变化接近零，候选身份未知。基尔港白天画面显示时间与另一过境名义重合，实际绝对曝光仍待校准。正式可评分仍为 0 km²。 [盲扫实测](warnemunde_97af_positioned_blind_scan/RESULT_ZH.md) · [基尔独立真值线索](kiel_july_daylight_camera_native_join/RESULT_ZH.md)

97AF 三个地理主窗和中央对照实际读取 128 对 VV/VH。地理选窗后 12 个组合中 11 项绝对功率提高、7 项相对六对照提高，中央严格门 0、主窗 2 个组合过门。独立船位和正式误报仍待核查。 [实波形选窗](warnemunde_97af_positioned_aperture/RESULT_ZH.md) · [公开独立档案](warnemunde_97af_independent_clock_sources/RESULT_ZH.md)

97AF 用实际双极化原生距压校准后，中央 32 脉冲在三处固定民用锚点仍无稳健 −3 dB 主瓣覆盖。每处有 57 个连续全扫频脉冲，三处共同覆盖为零。单时窗不足以验证跨港区搜索。 [实际参数孔径](warnemunde_97af_311771_focused_geometry/NATIVE_GATE_ZH.md)

Warnemünde 97AF 的两路岸机在相同近时帧实见载车民用渡船与近岸停泊船体，相机冬令时解释获实际季节回拨档证。真实原始扫描实读 32 对同脉冲 VV／VH，按 CET 无硬件偏差的后侧曝光晚于原始接收 7.219658 秒。仍缺同期绝对船位与完整覆盖。 [岸机双视角](warnemunde_97af_optical_truth/RESULT_ZH.md) · [真实距频](warnemunde_97af_native_echo/RESULT_ZH.md)

第三次过境 A8BD 在 750 格真实盲扫中，主窗固定 8 dB 的 VV 在两原点均找到 2／2 艘，VH 与同频合取为 1／2。共同域各取前 10 条时三者均为 1／2；稳健主瓣按 VH 固定候选量时 VV 保全两船。正式独立评分仍为 0 km²。 [A8BD 双极化盲扫](horten_a8bd_092712_dualpol_blind/RESULT_ZH.md)

194F 第二过境重现全量双极化盲扫，再回读同期已知渡轮。主窗固定 8 dB 的 VV 两原点均找到此前 VH 漏掉的一船，各出 26 或 22 条候选，VH 各 10 条。同频固定门仍漏检。候选量各限 10 条时，VV、VH 与同频三者均关联一船；正式独立评分仍为 0 km²。 [第二过境正参照实测](horten_194f_vv_vh_positive_check/RESULT_ZH.md)

A8BD 第三过境实读并解码 64 对同脉冲 VV／VH，新增 VV 1,029,244 B。意大利作者协调海试的 11 个 Sentinel-1 窗有 10 个存在 RAW 目录候选，两处双极化当地时钟已实读。波士顿 MIT 与克罗地亚实地资料均无可核同刻船舶普查，新增正式评分 0 km²。 [A8BD](horten_a8bd_092712_vv_vh_pair/RESULT_ZH.md) · [意大利](ueikap_controlled_campaign_rd_admission/RESULT_ZH.md) · [MIT](boston_philos_reference_admission/RESULT_ZH.md) · [克罗地亚](cres_losinj_soundscape_native_join/RESULT_ZH.md)

194F 第二次过境复核 64 对同脉冲 VV／VH，并固定盲扫共同支撑 739 格。主窗固定 8 dB 下，VH 10 条，VV 26 或 22 条，同时通过为 10 或 8 条，两个折叠错频更少。未使用该轮的船舶标签，新增正式面积 0 km²。 [第二过境实测](horten_194f_vv_vh_synchronous/RESULT_ZH.md)

311802 的 2,153 个盲格和 239 对实读 VV／VH 在固定 8 dB 门下，主瓣 VV 由 VH 的 0／3 提至 3／3，候选由 14 或 15 增至 34 或 38。同频合取宽门降至 106 或 105 条且保留三船，但固定门仍为零；高 3 格错频控制亦可保船并更少报。身份未知单列，正式可评分 0 km²。 [双极化盲扫](horten_311802_native_dualpol_blind/RESULT_ZH.md)

0C85 实测 239 对同脉冲 VV／VH，双通道接收注解零偏差，实包注解最大差 1 µs，两个通道均实际有效距压。丹麦 Helgenæs 从公开作者文件精确取读 11 个人工观测窗，与 3 次候选 Sentinel-1 采集零重合。 [双通道实包](horten_311802_native_dualpol_access/RESULT_ZH.md) · [丹麦独立参考时钟](helgenaes_theodolite_native_join/RESULT_ZH.md)

同轨 146 的 311802 三日期独立精确 NBS SLC 实读 12,558,860 B 元数据。同平台 11/24 与当前使用同三份生产辅助文件，三个事先固定水域锚在各日期有效掩膜均无完整 5×5 窗。11/30 另实核一条独立渡轮。 [逐物理条带和航次核查](horten_311802_same_track_history/RESULT_ZH.md)

Prince Rupert 从绝对岸机时钟反查了 10 个独立同地 Sentinel-1 突发，找到 60 条独立照片登记，0 张在雷达窗内。最近只晚 11.285562 秒，实际原生公开读取仍为 0。 [照片时钟与原始入口](prince_rupert_onc_still_first_native_join/receipt.json)

Horten 311802 两期同轨历史原位扣分在共同 1703 格、16.945872 km² 内，主 PDU 宽门 141→143、严格 6→7，200 m 已知船匹配 3／3→2／3、240 m 仍 3／3。生产等效宽门少两条但低于东、西错位减量。历史原位未建立特异减报。 [历史同址实测](horten_311802_history_rerank/RESULT_ZH.md)

Horten 311802 实读两期同平台同轨 146 历史 VH/VV GRD，共 9,842,274 B。原位历史场共同有 2,126 格，原位和东西错位三臂共同 1,703 格。历史输入不使用船位，实际排序范围和结果单列。 [历史影像和几何支撑](horten_311802_historical_grd_access/RESULT_ZH.md)

加拿大 Prince Rupert 两路 ONC 公开岸机实读近时相片目录及 HLS 视频。两机位目录均只在对应公开 Umbra CPHD 真实时窗前 193.000685 秒和后 84.360978 秒有绝对时间照片。日视频无逐帧 UTC。新增正式完整评分面积 0 km²。 [独立岸机实读](prince_rupert_onc_surface_umbra_clock/receipt.json)

西非同一四模型用全域无标签候选经验秩重新跨日期固定工作点。原功率晚日从 0 到 3 船／0 明确非船，功率条件形状保持 0 船，置换对照 11 船／6 明确非船。给定位置的 80% 召回负担没有实质改善。 [无标签百分位实测](west_conditional_shape_quantile_lock/RESULT_ZH.md)

311802 完全重现 100 m 原盲扫后，严格主瓣告警近其他固定构筑（240 m）为主 PDU 6／14、生产处理等效 9／15，高于同岸距/湿格背景期望 2.47、2.41。两处有过境前实测的固定灯各只邻近一条，实际回波身份仍待核查。 [海图候选关联](horten_311802_chart_alarm_join/RESULT_ZH.md)

西非真实 317 训练中心与 391 晚日参考中心已完成 3 种子等容量功率条件形状实训。合并 AUROC 条件形状 0.653、等容量功率 0.566、置换 0.470、原两维功率逻辑 0.693。七月各法锁阈在晚日均 0 船，范围限已知中心，独立正式整景仍未评分。 [冻结身份排序实测](west_conditional_shape_tail_rank/RESULT_ZH.md)

第三次过境 140336 正式盲扫 739 格、网格水面交叠 28.423536 km²，其中稳健主瓣子域 3.950373 km²。固定门尾窗→主瓣 PDU 8→10、生产等效 9→10，已知渡轮的匹配均为零。相同候选数量下主瓣关联一次、尾窗零。两次实测逐字节一致，正式独立评分为 0 km²。 [第三次过境实际盲扫](horten_dec07_194f_140336_blind_water/RESULT_ZH.md)

311802 完成实际 100 m 海面盲扫。2153 格对应 21.094355 km²，仅增加 1 个真实 PRI。和相同波形内的 200 m 对照相比，PDU 主瓣宽门 156→177 条、三条正参照在 240 m 内保持，前13从2／3到1／3。生产处理等效 157→184 条，前13保持1／3。8 dB 仍均漏掉三条正参照。 [密网实测](horten_311802_dense_blind_grid/RESULT_ZH.md)

德国 BfG 的易北河口官方航空资料实读。Otterndorf 最近测线与同期 IW3 差 497.732305 秒；Neufeld 总飞行横跨 RAW 时刻，公开档仅有拼合正射与分钟时间图，缺逐帧原始曝光。独立正式评分 0 km²。 [德国航空时段核验](elbe_bfg_uav_native_time_audit/RESULT_ZH.md)

311802 实际 541 格盲扫的连续半窗交叉在主瓣宽门把 PDU 156→38、生产处理等效 157→48 条，240 m 正参照分别从 3／3 到 2／3、3／3 到 3／3。等候选前 13 条没有超过同半窗控制，8 dB 两种原点各为 0／3。±50 m 的 4,328 个几何偏移都落在原 ±16 斜距格内，最薄余量 1.96 m。无新增官方独立整景面积。 [原生跨半窗复验](horten_311802_split_pulse_blind/RESULT_ZH.md) · [半格范围](horten_311802_subcell_100m_bound/RESULT_ZH.md)

311802 的 200 m 盲网中，4,328 个固定格边／角对照仅 1,082 进入 ±16 斜距格，最大偏差 70.63 m，连续多普勒偏移均小于 0.729 格。12 月 7 日第三次过境 140336 实读主瓣／尾窗各 32 个 VH 脉冲，单条独立船位的两原点局部对比提高 6.74–7.09 dB。两项均无新增独立整景评分。 [定位几何](horten_311802_subcell_geometry/RESULT_ZH.md) · [第三过境实际回波](horten_dec07_194f_140336_fixed_recheck/RESULT_ZH.md)

DLR Bremerhaven 岸基 ShipSG 两份完整公开 COCO 实读 3,505 个图像条目，绝对曝光时间字段全空。三个实际 JPEG 的 EXIF 未提供时钟。无法建立 Sentinel-1 同次配对，新增正式独立评分为 0 km²。 [独立岸基标签准入](dlr_shipsg_absolute_time_audit/RESULT_ZH.md)

311802 盲扫汇总复现后才回放三条独立 AIS 正例。固定 8 dB 门在两种原点及三个关联半径下均为 0／3。仅六对照的主 PDU 在 240 m 下保持 3／3，但主瓣增至 156 条候选，其中 153 条身份未知。主瓣选窗的局部功率收益没有转为此固定检测门的有效收获。正式独立评分仍为 0 km²。 [盲后关联](horten_311802_blind_water_rd/ASSOCIATION_RESULT_ZH.md)

311802 在不读取 AIS 的情况下，对 541 个固定水格的真实 238 脉冲、3,681,584 B 完成盲扫，覆盖网格与官方海面交 20.790359 km²。固定门下主 PDU 9→13 个候选、生产等效 10→12 个候选。该计数无完整独立船舶真值，正式可评分面积 0 km²。 [实测盲扫](horten_311802_blind_water_rd/RESULT_ZH.md)

311802 固定海面的 541 个 200 m 网格均有共同主瓣和实测范围边界资格，网格覆盖官方湿面 20.790359 km²，计划去重 238 PRI。另一次 12 月 7 日 194F 的 140335 匿名实读 412,904 B 原生波形；同一条独立正参照在 140335 聚焦有效掩膜 0／9，在相邻 140336 为 9／9，后者原始波形待实读。三项均未形成正式独立整景评分。 [盲网几何](horten_311802_blind_grid_geometry/RESULT_ZH.md) · [第三次过境](horten_dec07_194f_native_admission/RESULT_ZH.md)

第二个独立 Sentinel-1C 过境 092712 主瓣内真回波已实读 426,088 新字节，复算逐字节相同。两种原点下，超过六个固定对照分别都从尾窗 1／2 增至主瓣窗 2／2。第一个过境主标定同向改善，生产等效原点的等级次数保持。两次均为已知船位信号比较，整景独立评分仍为 0 km²。 [跨过境实测](Horten_two_overpass_beam_rd_ZH.md)

挪威公路 R19 的三个目标历史请求返回与当前对照相同的实际 JPEG 和同一个 12 月 7 日秒级 EXIF。Horten VTS 公开可查为事件数据，未提供同期水域普查。CDSE 和挪威 NBS 复核 12 月 7 日新 RAW 41A3、194F，两件匿名 ZIP 前缀均返回 206。新增正式可评分面积 0 km²。 [独立来源和新雷达时窗](horten_moss_official_clock_sources/RESULT_ZH.md)

另一次独立 A8BD 过境核验 4283 聚焦图的直接母产品及 1,410 个真实原生 IW3 脉冲的边界。两条船位的原短窗均有斜距支撑，稳健主瓣支撑为 0／2。全扫模型给出两船共有 48 个连续 −3 dB 脉冲，后续中心 32 的功率实验已登记。正式独立整景仍未评分。 [A8BD 同链与支撑](horten_a8bd_092712_geometry/RESULT_ZH.md)

311802 预登记主瓣窗已实读新增 69 个去重原生脉冲、1,066,248 B。主 PDU 原点在原尾窗 2／3 的基础上达到 3／3 同时超过六个等尺寸对照，生产处理等效原点保持 2／3。两原点的三条参照同频和异频功率对比均提高。该同次三船参照复查未形成新增正式可评分面积。 [主瓣内实际对照](horten_moss_311802_native_main_beam_recheck/RESULT_ZH.md)

311802 真包核出实际扫频 1,409 PRI。原 32 脉冲未为三条船位提供稳定共同主瓣支撑。在轴角与水高敏感性下，时间更早的模型窗口为三条参照各给出 58 个 −3 dB 共同支持脉冲。后续中心 32 脉冲比较已登记，新窗波形待实读。 [主瓣与真包时](horten_311802_beam_support_audit/RESULT_ZH.md) · [后续已登记](horten_moss_311802_native_main_beam_recheck/PROTOCOL_ZH.md)

同次 24FB 聚焦复数图实读 111,248 B。3 条独立船位的目标窗口均有效，2 条具备两侧同尺寸水面对照。在主窗，VH 峰值 0／2、VV 1／2 超过两侧，双极化同时超过为 0／2。对照只有地理水面支持，正式独立评分仍为 0 km²。 [聚焦复数像元对照](horten_moss_311802_slc_ferry_controls/RESULT_ZH.md)

Horten 港两次过境的三个官方摄像机位实际解码 30 张近时帧，局部泊位可辨认船体。水印只有本地分钟，夜间外水域昏暗且缺少地面视域标定。摄像新增可评分海面 0 km²。 [官方岸基回放](horten_moss_cid_camera_archive/RESULT_ZH.md)

在 311802 真实原始 IW1 VH 32 脉冲中，3 条独立船位参照有 2 条在几何预测的距频窗同时强于六个定长对照，主原点对同频侧窗的功率中位差 +1.56 dB。生产等效原点同为 2／3。含未通过的一条和时标复核，正式独立整景评分仍为 0 km²。 [原生复回波对照](horten_moss_311802_native_reference_contrast/RESULT_ZH.md)

311802 的三个独立渡轮参照均进入实际 32 脉冲的全斜距支撑，原中央 512 格无一覆盖。生成三个独立位置预定的 32×257 RD 窗，SLC 独立有效掩膜同样全覆盖。原始与生产等效距离原点分开核验，天线和散射归属待定。 [真实距离支撑](horten_moss_311802_projected_support/RESULT_ZH.md) · [距时标](horten_311802_range_clock_audit/RESULT_ZH.md) · [聚焦几何](horten_moss_slc_annotation_geometry/RESULT_ZH.md)

Horten–Moss 311802 名义共极化海面 21.504 km²，三渡轮外另有两条独立同期公开 AIS 证据，都在航道外，并由官方 FKB 水面填色复核。名义研究海面没有完整可观测船舶普查。 [边界和同期轨迹](horten_moss_311802_water_scope/RESULT_ZH.md)

MET Norway NBS 公开字节范围另取得 A8BD 的正确 IW3 突发，并在 379E 重叠母景逐字节复现 0C85 IW1。两个独立过境共 917,840 B 去重原生回波，另有两期聚焦对照，其中 S1D GRD 不覆盖原生短窗实际起时。无全水域独立评分。 [精确原生包与聚焦对照](horten_moss_exact_native_focus_access/RESULT_ZH.md)

挪威 NBS 匿名精确范围实读并解码 0C85 的 32 个连续目标 IW1 VH 回波，产出 32×512 原生 RD，真实包头 UTC 与 SAFE 注记吻合。同期 IW2 作为独立波束负对照。与三条 AIS 插值参照的实际格点配准未建立，正式水面仍为 0 km²。 [首次同窗实测 RD](horten_moss_311802_native_transform/RESULT_ZH.md)

原生 RD 同频物理撤回门在同时保全作者及 EA99 原船条件下，两个内部留区未少报明确非船。只用 EA99 保船时，均值在 7727 少 5 条且保原船，ABAE 漏 1 艘。西非固定高召点的朝向分区、交错及合并背景都未通过七月保船锁。 [IW3 船身份保全](opensar_iw3_identity_preserving_veto/RESULT_ZH.md) · [西非方向控制](west_sector_background_repeat/RESULT_ZH.md)

西非阈带二级门先在七月锁阈，晚日实际复核 788 条候选，保住 136／165 艘，计费 631→628。真、平、反三种背景决定完全相同。舟山独立标注的 MarScenes3D 两个采集日经两官方原始目录检索无同期 IW，最近同地产品晚 87,881 秒。 [西非真实二级门](west_band_two_gate_replay/RESULT_ZH.md) · [舟山同期筛查](marscenes3d_native_clock_admission/RESULT_ZH.md)

IW3 单独校准加入 64 个拟合外明确非船。两个内部母景少误报 3–8 个，但漏原来 1–3 艘。Horten–Moss 两次实际 Sentinel-1 全突发时间均有渡轮实际离港及对端到港记录夹住，分别支持 2、3 个航次；船位和原始回波尚无。 [IW3 阈值](opensar_iw3_explicit_calibration/RESULT_ZH.md) · [渡轮实际正例](horten_moss_entur_burst_backtest/RESULT_ZH.md)

Planet 实读 25 个场景且比较 145 个 IW 母景，3,625 个时间比较均未落入 ±180 秒。Copernicus EMS 唯一同地可读任务的最近一项 SPOT-6 晚约 3.70 日。正式独立评分面积仍为 0 km²。 [独立光学档](rfinject_planet_ems_optical_clock_join/RESULT_ZH.md)

西非既有实际双极化背景支持在 30,606 个候选中，标签辅助的最小可变阈带为 520 条，±1 时其中至少要纠正 162 个原决定。Øksfjord 三次已编目突发与 22 条实到离港核查，最近一条仍差 450.605 秒，原始波形读取为零。ESA 计划另有 12 月 7–10 日候选时段，正式独立面积不变。 [二级判别量](west_bounded_second_pass_workload/RESULT_ZH.md) · [挪威时钟](oksfjord_entur_prospective_iw/RESULT_ZH.md)

同频侧带中值归一与 CNN 合取，在两个内部 IW3 地点保住原已检船，每中心分别减少 2、1 个明确非船。全频与同频高分位对照均无减量。作者 TEST 4681/IW1 未复现，原有绝对峰在该景的候选幅度分布也更低。无新增正式海域。 [局部背景与幅度诊断](opensar_repeat_peak_gain_transport/RESULT_ZH.md)

JRC SUMO 的 965A 聚焦整景确认三份同批原始产品，CEA9 完整覆盖 24.999 秒目录时段，名义几何覆盖 90.17%。九次匿名范围请求均未获波形。作者同期插值 AIS 报位 32、关联 25，仍有 51 个疑似身份与非 AIS 查全缺口。 [整景与公开来源核验](jrc_sumo_full_scene_exact_parent_admission/RESULT_ZH.md)

作者 TEST 4681 的冻结复验中，中央重复峰及两个邻组竞争未改变原 CNN，仍为 3／11 船，两个中心误判 2／16、1／16。西非两个历史开发日的 NASA 和 Copernicus 六类目录及配准照片无近时可裁决范围。 [4681 原锁复验](opensar_4681_crossfit_range_replay/RESULT_ZH.md) · [西非独立时钟](west_independent_swath_clock/RESULT_ZH.md)

Øksfjord 民用渡轮的实际到离港有新的秒级公开正对照，已知覆盖渡口的 6669 当日档案为空。 [实读](oksfjord_entur_realtime_reference/RESULT_ZH.md)

两内部留区的相邻斜距竞争门未减少原 CNN 冻结点误报。中央重复峰与 CNN 并用，在相同明确非船数下补检 2–3 艘。ABAE 同频控制在留区标签辅助下可达 19／23 船、3／4 个明确非船，另一母景未复现。 [相邻斜距读出](opensar_crossfit_range_competition/RESULT_ZH.md)

官方相机档实读覆盖四个原始母景名义范围的挪威 25 个站点，25 个匿名相机集合均返回需认证。威尔士三个可读相机图册的 75 个公开时标均晚于 82C1 雷达过境。无同期图像与新增正式面积。 [挪威与威尔士官方相机档](kystverket_camera_iw_archive/RESULT_ZH.md)

西非最低计费的历史混合点保留 132 艘、25 条明确非船、148 条未关联及 1 条重复，计费查准 43.14%。复算显示，直接叠加原位浅水删行门后最多保住 94 艘；即使无损去掉全部 25 条已知非船，仍有 149 条计费告警待处理。 [误报分层与保船容量](west_mixed_final_nuisance_bounds/RESULT_ZH.md)

OpenSAR 的跨半窗联合位置在 7727 的事后 3 非船预算检出 8／15 艘，两中心一致。作者验证将原位支路停用。等边际跨半窗与 CNN 联合在 ABAE 检出 13 艘、明确非船 9 个，原 CNN 为 9、8 艘，各误判 9 个。武汉与青岛岸基资料未和已核可读母景同期同位。 [跨半窗实验](opensar_crosshalf_joint_support/RESULT_ZH.md) · [岸机实读](wuhan_qingdao_shore_sensor_pair_admission/RESULT_ZH.md)

在相同的作者验证误报预算下锁定原生 RD 的 CNN 或浓度。两个内部留区的 IW3 两个实测中心均增加 1–2 艘检出，明确非船数与原 CNN 相同。用留区标签事后择阈，达到八成召回仍至少误判 11–28 个明确非船。正式独立整景评分仍为 0 km²。 [联合阈值结果](opensar_iw3_score_pair_frontier/RESULT_ZH.md)

OpenSAR 同频强侧护带四臂实训，两地点 IW3 主点均未减已知误报，ABAE 等容量错频控制保船与减误报较好。HearMyShip 1,149 条实读过船记录未与 145 RAW 同期同位。 [训练复核](opensar_simultaneous_flank/RESULT_ZH.md) · [克罗地亚岸机时钟](adriatic_hearmyship_optical_clock_admission/RESULT_ZH.md)

OpenSAR 已核两侧总功率相近时仍有复协方差形状分歧，船与非船均出现。拉韦纳 D584、2BBA 核至共享 12/5 港区 IW1，匿名精确分极化回波仍 0 字节。 [双侧测量](opensar_flank_background_disagreement/RESULT_ZH.md) · [源与港时](ravenna_d584_2bba_native_access/RESULT_ZH.md)

OpenSAR 双侧护带学习已先登记同频较大背景、同频平均与错频等容量对照。保留两个内部地点和验证冻结规则。 [协议](opensar_simultaneous_flank/PROTOCOL_ZH.md)

边际浓度在另两历史母景完成 220 VH 裁片实读，原锁零明确非船收益未迁移。2228 IW3 检出 8–9／60，误判 38／359，原亮度检出 23 并误判 35。无正式评分。 [双景复验](opensar_marginal_concentration_replay/RESULT_ZH.md)

实读 ESA Sentinel-1C/D 最新两份计划，拉韦纳港 12/9 的 015641 是有两港点名义覆盖的最近未来段；12/5 两个过去同条带 RAW 目录覆盖港点，日期超现有港务回看。未取得科学回波或整景真值。 [实际计划和目录](ravenna_december_iw_prospective_join/RESULT_ZH.md)

意大利公开港务 API 取得拉韦纳 12/6 的 7 条实到和 5 条实离，11 条带泊位名。时钟仅实测到分钟；2022 过境请求未取得。现有接口可供后续新采集做旁证。 [实读与访问窗](italy_mnsw_public_actual_port_call/RESULT_ZH.md)

真实二维支路四臂完成等预算小规模训练。IW3 少误报伴随漏船，同容量完全去联合关联的对照在 ABAE 低误报端领先，7727 不能复现。两次全量复算逐字节一致。 [两地点实测](opensar_joint_rd_shape/RESULT_ZH.md)

挪威公开航拍档对四个有实测原生回波的完整母目录足迹返回 1,598 条项目记录。最近项目日期差三天；无合格原片时钟。新增正式面积 0。 [航拍目录复核](norway_airborne_frame_archive_admission/RESULT_ZH.md)

无需训练的斜距–多普勒边际浓度在 OpenSAR 7727 与 ABAE 的 IW3 预锁点分别检出 2、12 艘且零明确非船误判；真实联合 JS 距离在低误报端较弱。已登记两历史母景实读。Ravenna 仅找到邮轮计划和多个小时之后的证据。 [标量实测](opensar_range_doppler_dependence_readout/RESULT_ZH.md) · [历史复验协议](opensar_marginal_concentration_replay/PROTOCOL_ZH.md) · [Ravenna 证据](e642_ravenna_harbour_observation/RESULT_ZH.md)

预先登记可学习的二维斜距–多普勒形态与两项等边际控制。固定八个拟合母景，两处地理留区。 [测量及等容量设计](opensar_joint_rd_shape/PROTOCOL_ZH.md)

OpenSAR 实读同一对象的五个真实中心位置，132 个共同支持。四类分数均无两地同时保住原船且少误报的固定偏移。五窗最大提高局部召回也放出更多明确非船。 [真实中心敏感性](opensar_measured_center_sensitivity/RESULT_ZH.md)

直布罗陀 LS-SSDD 原始 8D3A 的 CREODIAS 和 EODC 现行精确目录均实际可读。四个分极化匿名数据请求均需认证，原始回波 0 字节。既有 234 标注仍为名义足迹内。 [目录和访问边界](ls_ssdd_8d3a_modern_repositories/RESULT_ZH.md)

ADC5 和 5996 实查 NASA 公开地理配准航天照片目录八张足迹瓦片，±180 s 及 ±24 h 都无时空共面；5996 两条赛事时钟也晚逾三小时。 [同期独立来源核查](adc5_5996_nasa_civil_clock/RESULT_ZH.md)

已登记原生距压实测的中心偏差压力测试，同一裁片的 ±4 脉冲、±2 斜距列无填补偏移。仅对已有冻结小头诊断，不加入正式面积。 [协议](opensar_measured_center_sensitivity/PROTOCOL_ZH.md)

Valencia 1F23 精确足迹内五处官方航摄档 2025 均无框。五处 2024 同址及两处 2025 年异地均实读阳性记录。目录局部结果未形成同期船位或已核验海水面。 [航摄档核验](valencia_1f23_cnig_airframe_admission/RESULT_ZH.md)

IW3 召回边界五臂完成 3 种子、同批同预算实训。ABAE 全条带事后三误报档改善，7727 退步；预锁点无双方位同时保船减误报。两次相同输入独立复现，正式可评分面积 0。 [完整结果](opensar_recall_margin_loss/RESULT_ZH.md)

由已发布两地点标准化 5% 部分 AUC 复算保守零误报上界。7727 IW3 七个分数全为零船，ABAE IW3 两中心的最宽上界为 3、2 艘。 [推导和匿名上界](opensar_iw3_pauc_ceiling/RESULT_ZH.md)

IW3 弱船与强非船比较已锁定五臂，现比较 80% 召回边界上的船排序和等数量随机船对照。 [登记](opensar_recall_margin_loss/PROTOCOL_ZH.md)

周期多普勒四臂完成真实两采集和 220 裁片。整数频移数值不变，但 1D44 低误报收益未在 2228 复现；补 IW3 少误报伴随漏船。工程验收 0 km²。 [固定点与压力回放](opensar_cyclic_doppler/RESULT_ZH.md)

实训验证更改 IW3 对象抽样权重可挽回部分漏船。对象等权比母景等权在两个内部居地和两中心均多检船，但误报也上升，弱船排序收益未稳定。正式面积 0。 [实测、种子与边界](opensar_iw3_exposure_weighting/RESULT_ZH.md)

已登记相同训练预算的 IW3 新负例抽样对照，保留八景及两个内部地理留区，检验单例过采样的影响。状态为设计已锁。 [权重补充试验](opensar_iw3_exposure_weighting/PROTOCOL_ZH.md)

福建 14 个手工光学产品扩大到官方全球所有 Sentinel-1 RAW，9 个真实曝光时刻前后各 180 秒有 51 个近时产品对，全部空间不交。公开 Figshare 只有月度矩阵，新增正式海面 0。 [官方目录核验](fujian_manual_global_raw_clock/RESULT_ZH.md)

芬兰休闲船光学旧版五个 GeoPackage 实读。15 个旧物理采集瓦片已全部在此前核验的新版，新增同期原生海域为 0。 [版本核查](finnish_recreational_optical_version_check/RESULT_ZH.md)

四臂训练采样已按三个原种子序列复核。新增 128 个对象均有呈现，四个单例母景占新增负例槽的 42.6%–44.4%。首次历史归档未齐，已增大传输时限并从固定阈值复算，试验口径不变。 [实际曝光](opensar_cyclic_doppler/EXPOSURE_AUDIT_ZH.md)

IW3 在两个与拟合和验证皆无裁片足迹重叠的内部留区复验。补 71 负例后，主读出 5% 锁点的名义 IW3 从 2／14 到 1／3、从 6／8 到 0／3，数字为船／明确非船误判。减误报伴随漏船，排序收益未跨地点复现。 [独立地理留区](opensar_iw3_geo_holdout/RESULT_ZH.md)

IW3 输入独立核验逐样本复现原 351 条和五组模型指纹，128 条新增明确非船均有两个实测中心。7727 与 ABAE 地点可作内部留区，EA99 与其余四景相交。 [样本及地点核验](opensar_train_iw3_nonship_intake/RESULT_ZH.md)

OpenSAR 作者训练区新增 128 个有双中心真实支持的 IW3 明确非船，完成 4 臂×3 种子同容量核验和两景锁阈。所有臂无验证双景联合 90%／80% 阈，历史回放待核验。Satlas 光学档和巴塔哥尼亚 C426 海事记录均未增加同期整景真值。 [模型与锁](opensar_cyclic_doppler/calibration.json) · [光学档](satlas_marine_infrastructure_signal_admission/RESULT_ZH.md) · [智利海道](patagonia_c426_pilotage_incident_scope/RESULT_ZH.md)

OpenSAR 低误报剩余排序缺口转为同容量周期多普勒卷积与 IW3 非船增量的独立对照，尚未得到效果。 [四臂方案](opensar_cyclic_doppler/PROTOCOL_ZH.md)

OpenSAR 子波束校准完成两留区实读。两场主档未见稳定收益；2228 即使用标签逐束任选三个读出与阈值，80% 召回仍至少误判 240–247 个明确非船，查准最高 32.70%–33.33%。这约束已测评分族，正式面积仍为 0。 [完整结果](opensar_swath_false_budget/RESULT_ZH.md)

公开 SAR→同链 RD 共享距离带、历史检测实效、同预算训练以及工程验收差距已有简明账本。爱尔兰 D3C7 的独立 RNLI 记录最近差 7 小时 8 分，新增可评分水面 0 km²。 [成效总账](RD_RESEARCH_OUTCOME_20261207_ZH.md) · [公开时钟核对](ireland_d3c7_rnli_incident_clock/RESULT_ZH.md)

OpenSAR 三个原生读出已在两个开发验证母景复算并锁定子波束偏移对照。IW3 在验证无明确非船，依预登记保持零校正。留区真实回放及排序上界待核验。 [协议](opensar_swath_false_budget/PROTOCOL_ZH.md) · [阈值](opensar_swath_false_budget/calibration.json)

Iffezheim 同一窗口引入生产原点改正，真实重算名义频带为5.57与5.60 dB，均低于同窗两个错频对照。此前40DA的名义频带优势对校准敏感。 [生产修正的验证范围](iffezheim_production_range_recheck/RESULT_ZH.md)

Iffezheim 确知局部波形，但公开影像的曝光或闸室覆盖无法提供占用真值。40DA 名义分数对远近侧背景敏感，停航日错频更亮。 [独立来源限制](iffezheim_independent_witness/RESULT_ZH.md)

Iffezheim 从一般中心窗推进到覆盖两个闸室名义距离的原生回波。79BF的名义频带对比低于两个等支持错频，不能判占用。 [两景与控制](iffezheim_targeted_native_windows/RESULT_ZH.md)

Iffezheim 加入精轨、实际原始块宽和闸门端点几何，排除了将已读两张中心距离短窗直接当闸室真值的做法。 [距离区间](iffezheim_lock_geolocation/RANGE_CHECK_ZH.md)

E642 同次固定物的原生与聚焦已补齐优先22处。测试的正负频率不足以稳定区分本组固定地物；该结果属于实际波形物理对照。 [五处实读扩展](adriatic_e642_fixed_support_extension/RESULT_ZH.md)

实测 OpenSAR 同址聚焦特征能改部分难对的排名，但两地点留区没有超过同组同类错配中位，也未达到每景8对。全验证两景前5%部分AUC均低于原生读出。 [验证范围](opensar_teacher_hard_pair_audit/RESULT_ZH.md)

Iffezheim 细化了两个母景的官方突发和实际包时，保存了可复算的公开入口和同期通航证据，正式区尚无船体占用标签。 [原生与时标](iffezheim_rhine_closed_reach_native/RESULT_ZH.md)

Iffezheim 公布过境候选完成两个独立母景短窗真实波形实读。历史航段限制、测量实际支持及闸室无船真值尚需分别核对。 [限行与实读](iffezheim_rhine_closed_reach_native/ECHO_INTAKE_ZH.md)

同容量邻列功率相似性、保端点错距和原边错频对比，真实邻接未能同时减明确非船和保船，亦未稳定提高近亮度对象排序。 [同窗阈值与排序](opensar_range_adjacency/RESULT_ZH.md)

民用航拍参照补充核查 DFO 和 MEDOBS，获取实际观测表和年度层目录，未取得同次原生观测及完整船舶分母。 [航拍核验](civil_aerial_boat_census_admission/RESULT_ZH.md)

原生相邻列功率特征已与同秩控制完成两个验证母景锁阈。真实邻接的局部低误报收益在验证未建立，待完成真实归档复验。 [记录](opensar_range_adjacency/PROTOCOL_ZH.md)

Kattegat 再实读两份作者公开场景索引，联合71个母景均与已知可读原始母景时间不相交，公开实景目视及AIS比较未给全域船舶分母。 [档案覆盖核验](kattegat_public_reference_raw_join/ARCHIVE_SCOPE_FOLLOWUP_ZH.md)

确证新小头的低误报收益不能跨场稳定。103更新时，在1D44难负例多4船且多1非船，在2228多3–6船且多33–34非船。原场景的平均谱后验高召回收益与低误报目标分别保留。 [整齐口径的全量与随机对照](opensar_spectral_tail_holdout/RESULT_ZH.md)

44A7 夜间候选追加加拿大官方目录与欧盟事件原表实测，33 条同空间年度记录没有时钟和足迹，均未增加独立海面评分。 [官方档案证据](baltic_44a7_eodms_emsa_reference/RESULT_ZH.md)

同预算全量配对、难负例与随机同量小头在两个作者验证母景锁定0%、5%、10%误判。当前所有臂均无两景同步达对象查准90%、召回80%的阈值。Marconi 同期录制只公开派生图件，未增加正式评分。 [预先固定](opensar_spectral_tail_holdout/PROTOCOL_ZH.md) · [Marconi续核](marconi_coastcam_s1_native_join/RECORDING_FOLLOWUP_ZH.md)

44A7 的 604.5625 km² 历史实扫范围按固定密度最多 0 条误报，现有 95 条待判。夜间独立雷达新核未补到同期图像，同 RAW 的可盲审聚焦图材为 178.236 km²。 [补源与工程缺额](baltic_44a7_night_reference_frontier/RESULT_ZH.md)

在 OpenSAR 两个留区母景，复算原锁并对 224 船和 580 明确非船的真实 128×33 双中心窗做固定阈回放。2228 平均三段谱的对象查准 25.56%／26.02%、召回 83.89%／85.23%，并较亮度多检 11–12 个、少误判 37–42 个明确非船。1D44 同一平均谱未改善，正式整景未评分。 [两母景固定阈回执](opensar_2228_targeted_intake/FROZEN_RESULT_ZH.md)

OpenSAR 1D44 新台账在距作者训练／验证 25 km 外实测 55 船和 26 明确非船。真实局部亮度的两个脉冲中心 AUC 约 0.48；严格同突发均为 0.427。范围为给定框，新增工程面积 0 km²。 [留区复验](opensar_2228_targeted_intake/RESULT_ZH.md)

风机真实剖面的预测侧比镜像侧高 ≥2 dB 的为 664／812，反向 14，5 个降轨中不复现，不能用作通用减误报。Marconi 实拍时钟已读，最近公开首帧距覆盖场景 298 秒。两个独立来源都未形成工程评分。 [设施读数](deepowt_look_side_negative/RESULT_ZH.md) · [岸机时钟](marconi_coastcam_s1_native_join/RESULT_ZH.md)

OpenSAR 1D44 由公开标签候选推进至 8 张真实 VH 距压阵列和 302 个 RD 窗，未另存回波。合格船舶标签逐片计 7 条，明确非船为 0。该早段未逐片重核地理隔离，2228 仍无真实阵列。 [流式实读](opensar_streaming_evaluation_intake/RESULT_ZH.md)

OpenSAR 2228 的 405 个作者测试裁片通过 25 km 地点隔离，有 159 个船舶和 578 个高／中置信明确非船源编号可作为读取前候选。尚未实读这一景或 1D44 的距压阵列。Oulu 同次邻切片名义重叠 7.400 秒，晚 12 天同轨聚焦实测出现明显变化的离岸对照，缺原生回波和同刻完整船体真值。两项均未新增正式独立评分。 [留区标签](opensar_region_heldout_nonship_intake/RESULT_ZH.md) · [同轨对照](oulu_6c9d_adjacent_revisit/RESULT_ZH.md)

Oulu OR 申报几何中心实测 +9.85–9.93 dB，申报船轴比两个水侧错位控制有更多过门站点。但高分水点、岸线位置不确定及速度敏感性仍使船体未独立核验。 [同窗真回波](oulu_or102_hull_axis_rd_comparison/RESULT_ZH.md)

Oulu 同轨邻片 6093 的 OR 水带最大 VV/VH 幅值均低于各自两个移位水区。中心亮团与岸角相连，实际 4E82 产品又未覆盖两处参考岸线，保留正式零评分。 [聚焦控制与产品沿革](oulu_focused_grd_boundary/RESULT_ZH.md)

Oulu OR 在严格双侧报位天线处的预测频距得到 11.16–11.32 dB 同频背景反差。原岸侧固定点更亮，且速度小扰动影响判定，故未把响应直接入评。 [波形定位和频率对照](oulu_eb0c_ais_native_support/RESULT_ZH.md)

Oulu 港务、原生真实 64 脉冲测量及同期报位现已在两个局部窗关联到各自参照。OR 有严双侧报位，修正锚点 +13.05 dB，但对距离原点变化敏感；NS 的固定附近对照可强于锚点。独立完整评分仍待。 [同次局部实测](oulu_eb0c_berth_native_windows/RESULT_ZH.md) · [报位时钟](oulu_eb0c_ais_berth_reference/RESULT_ZH.md)

64×33 真频距谱的峰到外侧连通，在保持频距边际的两控制下仍未找到七月可用的保船拒警点，晚日固定 136／427。事后 0.20 档仅少 2 条明确非船，同时少 3 艘。 [阈值、同量和实复算](west_native_rd_peak_connectivity/RESULT_ZH.md)

芬兰 Oulu 取得两个不同 Portnet 同期泊位登记及相同 IW2 突发首段真实回波。样窗尚未定址两个泊位，也不能确认船心。 [独立实录及波形](oulu_eb0c_portnet_presence/RESULT_ZH.md)

已把原 64×17 侧轨复预测扩到纯 RD 136／427 父名单上的 64×33 支持和固定四轨。七月未找到可减明确非船且保住船的点。晚日预留比较保持父点，事后同删量未验证同步附加价值。 [实测父名单](west_rd_flank_complex_prediction/RESULT_ZH.md)

丹麦十月 14 条固定报警的真双极化局部支撑，0 条同时具有旋转、平移和原 RD 核。两个不重叠 64 脉冲的相对预测斜距在一格内、且内峰条件同时满足的仅 1 条。当前不能用该分支主张地面移动收益。 [G10 真信号支持](baltic_44a7_g10_wake_inputs/RESULT_ZH.md)

圣托里尼 DD75 已从母景可解码推进至定位后的 Fira 旧港固定水点原生回波，名义锚点相对同频背景为 −3.25 dB。该诊断没有提供在港船的定位或召回。 [定址回波与控制](aegean_dd75_fira_native/RESULT_ZH.md)

实际三幅同次聚焦 VH 裁片上，偏轴尾迹搜索 0／3 通过未参与选线的中段与旋转、横移对照。两幅方向误差小于 2°，但所选线段仍没有命中作者尾迹轮廓。名义斜距只作候选几何诊断。 [可见性与误差](wake_axis_crosscheck/RESULT_ZH.md)

频距亚格双轴及反号均未改变丹麦两组 101 条固定同频报警在 120、200、240 m 的历史地面匹配。局部的峰精度提升未转化为新增关联，说明当前静止地面投影要另找有独立证据的约束。 [固定报警与误差分布](baltic_44a7_fixed_alarm_subbin/RESULT_ZH.md)

Klaipėda 同次聚焦双极化的三处较大强散射块在同阈值下均连到正式泊位线 20 m 内，无法据此确定曝光船心。另有一处近岸零响应，存在较远强散射。 [同次聚焦对照](klaipeda_5996_focused_berth_reference/RESULT_ZH.md)

Klaipėda 四处同期港务登记泊位以出版目录和连续包时钟核验，同一公开 5996 母景实得四个相互不重合的复波形窗。暂无可核船心，正式独立面积仍为 0 km²。 [同期真实回波](klaipeda_5996_iw1_berth_echo/RESULT_ZH.md)

同一北欧宽域实测细格选窗未改善预定前 280、200 m 的地面匹配。官方扫频点固定 z 门的报警 246→113，明确船匹配仍 1，全部候选可匹配 12→10，未关联身份未知。结论限于细格经典局部对比。 [相同海域和等量对照](october_subcell_window_gate/RESULT_ZH.md)

北欧宽域仅 2／14 个历史参考能跨两个突发获取，想达到 12 艘，至少 10 艘需凭单突发检出。扩大局部复扫至前 560 仍无法纳入第 12 艘，说明资源应优先用在入口排序或地面关联。 [真实曝光的预算复算](baltic_44a7_wide_candidate_budgets/RESULT_ZH.md)

**实测支持共享斜距带、降低部分报警和改善局部定位。独立整景验收仍未评分。** 西非历史纯 RD 点找到 136／165 艘，召回 82.42%、计费查准 24.16%；在 3,207.8956 km² 内仍有 189 条明确非船。同址重访与短谱联合的历史混合诊断找到 132／165 艘，召回 80.00%、计费查准 42.72%，仍有 25 条明确非船。按同一面积最多 3 条的预算，混合诊断还需至少消除 22 条明确非船且不损失已检出的 132 艘。 [纯 RD 复现](west_branch_specific_native_apertures/RESULT_ZH.md) · [历史混合诊断](west_mixed_cross_track_missing_32/RESULT_ZH.md)

丹麦 44A7 七段的 200 m 一对一匹配中，原经典与 CNN 候选并集至多覆盖 9／14。保留真实约 60 m 子点后，全候选可覆盖 12／14。放开旧粗格局部极大值要求的另一支可覆盖 13／14。这两支各自的前 280 条均只匹配 1 艘。完整候选池的覆盖量与固定报警量的检测效果应分别报告。三支沿用同一次历史采集与 14 条参考。 [原联合池](scandinavia_candidate_union/RESULT_ZH.md) · [细子点](october_subcell_sampling/RESULT_ZH.md) · [粗格提议](october_external_proposal_order/RESULT_ZH.md)

已核三段小头的日期和场区隔离。4681 是未见采集和已见名义地点，西非晚日参与该头拟合。 [隔离及覆盖算术](west_rd_held_acquisition_and_location_audit/RESULT_ZH.md)

CAB1 补齐第 19 组真实跨块照射后，三个行政地点都具备固定 64 个连续脉冲。新读 NOAA 与民事档案尚未确认同刻船体或正式评分面积。 [实读及身份边界](manche_cab1_secmar_cross_chunk_support/RESULT_ZH.md)

CAB1 筛掉三个旧首段波束外位置，并在第 22 组两处静态事件地点实读共同照射原生窗。正式船舶评分待曝光位置和完整搜索分母。 [真实采样范围](manche_cab1_secmar_beam_support/RESULT_ZH.md)

CAB1 三处行政事件地点在同一真实过境有补读的预测斜距窗。已获取复波形并复算原生 RD；事件登记无法确认曝光船体，未形成正式评分。 [三个实测窗口](manche_cab1_secmar_event_columns/RESULT_ZH.md)

法国 CAB1 两个原生窗口同次时钟首包与名义聚焦 burst 各差 4 与 13 μs。有三份独立登记的同期商业船事件关联，尚无船体曝光点和完整独立搜域。 [海峡同次波形及其范围](manche_cab1_secmar_operational_raw_join/RESULT_ZH.md)

当前纯 RD 父点在历史两处航海固定点的同次复波形上核对。晚日设施静止门诊断为 136／426，少 1 条明确非船。七月无合格点因而保持 136／427；工程主指标没有变化。 [复验和证据边界](west_chart_asof_current_gate/RESULT_ZH.md)

中心相对近轨谱峰漂移的真回波对照未建立减误报收益。同删量的错序控制保船更多，真实分支亦仅覆盖晚日 23／189 条明确非船。冻结结果维持 136／427。 [双半窗峰漂移](west_local_peak_drift_control/RESULT_ZH.md)

同频谱中特异峰的追加筛查未建立冻结收益。实际原生 VH 双半窗中，真同频相对±8、±16频格与半 PRF 对照均未通过七月预先固定的保船减非船规则。晚日事后同删 10 条，真臂漏 3 艘、去 1 条明确非船，半 PRF 对照保住原船、去 5 条明确非船。 [实测与逐日匹配](west_native_flank_spectral_specificity/RESULT_ZH.md)

纯 RD 剩余 189 条明确非船中至少 187 条不因 120–280 m 的五档关联而改类。在全数未关联皆为不同真船的乐观历史算术下，计费查准上界为 66.25%；物源仍待独立判定。 [明确非船分层](west_rd_confirmed_nonship_evidence_bounds/RESULT_ZH.md)

纯 RD 在相同波形、阈值与候选上，用短双侧和原峰门逐报警复现历史工作点，136／165 艘，427 条计费报警，计费查准 24.16%、召回 82.42%。双侧 FFT 有效输入少 47.0%，两分支输入合计少 23.6%。原回波读取保留，正式独立面积仍为 0 km²。 [分支窗长实测](west_branch_specific_native_apertures/RESULT_ZH.md)

Hovden 固定航标附近实读同期 VV/VH 两极化科学像元。比水对照最强峰，目标邻域 VH/VV 高 6.02/7.35 dB；比陆对照最强峰分别低 4.64、高 4.44 dB。背景和极化会改变固定位置相对亮度，尚未确认独立散射体，正式整景仍未评分。 [实体与当地背景控制](norway_2bcb_hovden_focused_controls/RESULT_ZH.md)

2BCB 养殖调查的历史聚焦定位程序将影像行数当作海面高度，局部取样中心偏移约 19.02 km。已修复并实读校正像元，原 +3.79/+7.54 dB 替换为 +9.89/+11.88 dB；原生 RD 未走该函数。 [聚焦结果更正](norway_2bcb_hovden_focused_controls/HEIGHT_CORRECTION_ZH.md)

挪威 2BCB 七艘 VMS 有真实前后报位，但两边各在 180 秒内的为零。两艘推算落第 12 组，其约一小时端点间隔的同日插值经验只有 58.5% 在 200 米内，未做原生命中判定。 [位移范围与目标身份](norway_2bcb_vms_bracket_geometry/RESULT_ZH.md)

CSIRO 新航次 BB9E 获得独立 5 秒 GPS 夹逼与同批 GRD 9,409 个有效像元。中心比等面积背景峰中位高 10.01 dB，仍低于最强背景 9.96 dB；匿名 RAW 0 字节，正式未评分。 [独立高频 GPS](csiro_hobart_additional_ownship/RESULT_ZH.md)

挪威渔业局公开 VMS 实读 3,741,753 行。2BCB 母窗前后各 180 秒有 6 艘，第 12 组有 1 艘但与实测 64 包相差约 2 分 11 秒、距 LoVe 站 47.48 km，精确时窗零记录。VMS 仅覆盖档案所收对象，正式评分面积仍为零。 [真实船位与窗口差](norway_2bcb_vms_native_join/RESULT_ZH.md)

LoVe 官方站位较整分坐标差约 887 米。第 12 组实测定出站上方 64 脉冲窗口，六种条件的峰均低于同窗最高对照；2016 年建成 Hovden 航标同突发另测 64×183，同样未确认亮点身份。 [实际原生支撑](norway_2bcb_love_surface_geometry/RESULT_ZH.md)

CSIRO 另两次 GPS／SLC 夹逼的聚焦实读中，1430 的中心峰相对等面积背景中位仅 +0.47 dB，2E66/D235 同次中心比最高对照高 4.89 dB。背景及亮点身份未核验，正式原生 RD 面积仍为零。 [等面积实际控制](csiro_cross_take_focused_control/RESULT_ZH.md)

CSIRO 的独立船载 5 秒 GPS 与三次澳洲过境、五个名义母切片匹配，按 UTC 去重 29 条。8603 同批 IW1 的局部时窗由相邻 GPS 夹逼，实读同批聚焦 VH 9,409 个像元。局部未定标功率对比 11.068 dB，尚未作亮点身份匹配。原始回波匿名 0 字节，正式面积仍为零。 [独立船位和同批聚焦实读](csiro_public_ownship_iw_admission/RESULT_ZH.md)

挪威 2BCB LoVe 站匹配一物理 IW3 突发。第 12 组真实首包与官方突发相差 9 μs，实读 657,906 B 压缩回波并计算 16×512 原生 RD。站位目前只建立名义足迹对应，LoVe 与 SmartBay 均未取得同期可读声学文件，正式仍未评分。 [独立原始产品实测](norway_2bcb_love_acoustic_admission/RESULT_ZH.md)

纯 RD 同一波形最多 64 脉冲时双侧仍 136／430，旧两门联合变为 135／426。最多 32 脉冲联合变 98／404，沿用原阈会少 38 艘。要求最长与短窗同时支持复现 136／427，正式整景仍未评分。 [窗长稳健性实测](west_pooled_ridge_nested_aperture/RESULT_ZH.md)

在同一批 592 个原生波形候选上，同侧、异侧和功率平衡控制均未通过七月保船减报门。原合并近轨联合点 136／427 精确复现。中心分支多去 1 条明确非船并漏 1 艘原船。 [真实同侧与异侧](west_directional_flank_holdout/RESULT_ZH.md)

澳大利亚 Port Phillip 查询锚点的三个 2025 年 10 月 RAW 母景中，5A44 名义采集期间有一条民船 AIS 实报。全月 1,473,761 条民船记录的同船相邻间隔最短一小时，无法用作过境双侧连续见证。三个原始档案均无匿名回波，独立评分面积仍为零。 [新独立参照候选](aodn_amsa_australasia_iw_admission/RESULT_ZH.md)

西非纯 RD 的七月双侧门保持 136 艘并把固定名单计费从 439 降至 430，与原峰门联合为 136／427。联合比原峰门再少的五条均未关联。三个早期名册未重现旧全谱的四艘错删，双侧也未减少已知非船。历史计费查准 24.16%，正式独立整景仍未评分。 [双侧与原峰并行验证](west_adaptive_two_flank_transfer/RESULT_ZH.md)

比雷埃夫斯改用与主要港区突发完整同时间窗的 12 月 3 日相邻 RAW。两次主突发的局部空间和时间内实读 10／4 个直接报告的 AIS 键，中心两侧各 30 秒实报 29／24 个，完整月表 CRC 验证通过。匿名 RAW 仍无回波，独立评分面积仍为零。 [独立采集的局部时窗](harbor_piraeus_burst_pairing/RESULT_ZH.md)

三景同轨 VH 在西非 39 条缺测报警中复现五景同轨门。保住原 133 艘，计费 207→189，明确非船 29→26，实际公开读取从 167.77 MB 降到 110.61 MB。两景的进一步减报均为未关联，独立评分仍为零。 [三景实读、两景消融和复算](west_mixed_three_look_replay/RESULT_ZH.md)

**已验证跨域距离带对应和历史报警筛查收益。独立整景评分面积仍为 0 km²。**

- **物理对应。** 三个较晚日期、154 幅同次 SAR／RD 配对的真图真距离带，在全部 9 个日期与种子组合上的误差都低于错图和反带。扣除整图平均和公共带样式后，顺序不变。该证据直接支持共享斜距表征，九月可恢复的残差幅度仍有限。 [配对对照](native_rd_band_alignment/PAIR_CHECK_ZH.md)
- **真实回波筛查。** 丹麦约 605 km² 的同次过境中，斜距门令 141 条 OS-CFAR 告警降到 101 条，保住 240 m 内原来同一批 4 条 AIS 关联。余下多数报警身份未确定。西非历史混合系统在 39 条短窗缺测上使用同轨重访筛查，保住原来同一批 133 艘，计费 207→189，明确非船 29→26。 [丹麦实测](baltic_44a7_cross_group_alarm_union/RESULT_ZH.md) · [西非历史重配](west_mixed_cross_track_missing_32/RESULT_ZH.md)
- **迁移收益的范围。** 在相同的 96 更新预算下，大规模 SAR 自监督预训练相对冻结随机骨干，在事后同检 132／165 艘时将西非历史计费从 752 降到 476。明确非船 186→189，合并 AP 0.3839→0.3011。300 等效轮的同址蒸馏在四个历史留出母景的已定位窗口中，事后同检 96 艘的明确非船误判从 30 降到 26，预锁点两边均为 119 艘、36 次误判。500 等效轮时该诊断为 29→27，整海面正确配对的受控分支也未建立收益。 [大规模预训练对照](dense_ssl_probe/RESULT_ZH.md) · [300／500 轮蒸馏](native_rd_distillation_length/RESULT_ZH.md) · [整海面教师对照](paired_dense_teacher/RESULT_ZH.md)
- **独立参照。** 比雷埃夫斯两次不同母采集期间，在各自名义足迹与港区的交集内分别有 49 和 34 个船舶键实际报位。当前匿名入口尚未取得对应原始回波，正式验收还需有效 RD 覆盖和未广播船的核验。 [两景 AIS 与 RAW 访问](harbor_piraeus_brest_actual_ais_admission/RESULT_ZH.md)

西非最强混合点实测补齐 39 条短窗缺测的五期 VH。只在缺测域使用同轨硬门，保持 133 艘且去掉 3 条明确非船和 15 条未关联。与已测域短谱诊断联合为 132 艘、177 条计费，仍余 25 条明确非船和 1 条重复。 [补足观测实测](west_mixed_cross_track_missing_32/RESULT_ZH.md)

短谱和异轨在 23 条可测筛除对象上的逐报警交集实证。真实交集保住全部 133 艘，仅去掉 2 条未关联，29 条明确非船不变。 [双机制对照](west_mixed_cross_track_short_overlap/RESULT_ZH.md)

在同一西非混合母点的七族 357 个实测分支上核验，早期冻结门在召回 ≥80% 时至少 199 条计费，历史固定等量最少 195。该回顾仍余 28 条明确非船和 1 条重复。 [跨族达标边界](west_mixed_empirical_operating_frontier/RESULT_ZH.md)

同源长短窗共同可测 347 条。在八个早期母景折外锁定保船门后，西非高召分支均未减少明确非船。最少计费只由 207 降至 206，减少项未关联。 [高保留率撤回诊断](west_mixed_aperture_selective_confirmation/RESULT_ZH.md)

用真实共同候选和同一源裁片复查了 8、16、32、64 脉冲的闭合。64 脉冲在 331 条共同支持的冻结对照中多保留 4 艘、增加 16 条计费。357 条最长窗自适应及 132 个历史账本检验均未找到满足召回门槛的分支。 [相位孔径预算对照](west_mixed_aperture_phase_transport/RESULT_ZH.md)

已用八个早期母景拟合三路相同容量的 8×9 读出。真实闭合固定门历史召回 64.24%，额外 158 条，留出历史结果未保住原 133 艘中的 27 艘。等删 5% 时，相比亮度的检出和总计费相同，明确非船少 1 条。 [相位闭合对照](west_mixed_8x9_phase_closure/RESULT_ZH.md)

西非新实测 8×9 父级窗口覆盖 357／359，末两条未关联；全部 29 条明确非船有实际窗口。按评估身份假设完美删除可测计费项，历史账本下界为 2 条，真实固定点仍为 207 条。现在可以在几乎相同的整队列上考查短窗判别力。 [覆盖与局限](west_mixed_nested_window_oracle/RESULT_ZH.md)

最新西非短窗复查在原始 VH 回波上实测 320／359 个候选。相比 64×33，多获得 31 个候选的实测窗口，其中有 7 个明确非船。冻结平均门只在新增范围应用时，历史工作点由 133 艘、207 条计费改为 132 艘、199 条计费，明确非船由 29 降到 28。等量删 20% 时，三段、时间平均与亮度均保住原 133 艘、剩 202 条计费和 28 条明确非船。三段排掉的是九月的一条，两个对照排掉的是八月的一条。该局部差异待更多独立身份复验，独立整景仍未评分。 [短窗回放与对照](west_mixed_32x17_spectral/RESULT_ZH.md)

2026 年 12 月 7 日整合已复核证据。可复现的成效包括在 Sentinel‑1 真实原始回波上减少报警候选、改善 AIS 空间关联，以及在两次西非历史开发过境减少计费报警。正式整海域验收仍未评分，超过外部方法的结论未建立。

## 真实波形与位置

丹麦 44A7 的两组条件实扫海面为 604.5625 km²。在同一去重规则下，固定同频斜距门把 OS-CFAR 的 141 条报警降到 101 条，减少 28.4%，保留原格心 240 m 内同一批 4 条严格 AIS 关联。再保持报警、原分和窗不动，只改地面投影，6 条严格 AIS 参照在 200 m 的关联从 2 条增至 6 条，在 240 m 从 4 条增至 6 条。95 条剩余报警身份待核。未广播船和其他身份尚无完整清单。实际原生回波组与对应的聚焦图 603.963125 km² 盲审覆盖采用各自面积口径。已有模型试阅，正式人工判读尚无回执。 [报警与去重](baltic_44a7_cross_group_alarm_union/RESULT_ZH.md) · [位置对照与独立复算](baltic_44a7_two_group_native_location/RESULT_ZH.md) · [盲审覆盖](baltic_44a7_offline_blind_review/RESULT_ZH.md)

## 西非历史开发回放

| 输入及工作点 | 检出／参考 | 召回 | 按现有规则计费的查准 | 每千平方公里计费额外 |
| --- | ---: | ---: | ---: | ---: |
| 仅原生 RD，七月锁定侧轨筛查 | 136／165 | 82.42% | 23.94% | 134.67 |
| 原生 RD＋历史设施资料与卫星重复观测相干图，七月锁定原位覆盖 | 133／165 | 80.61% | 39.12% | 64.53 |

纯 RD 的侧轨筛查在保留同一批 136 艘的情况下把计费额外从 439 降到 432。反向斜率对照得到同样总量，真实斜率的独立贡献未确认。混合方法在同一批 133 艘上把计费额外从旧目录点的 264 降到 207，其中有 29 条明确非船、177 条未关联和 1 条重复。即使把未关联全部免计，30 条也超过这 3,207.8956 km² 对应的 3 条预算。未关联报警继续保留单独计数。作为混合分支的新增观测来自外部资料，部署时可得性和独立泛化待核。 [纯 RD 锁点](west_adaptive_guard_ridge_prediction/RESULT_ZH.md) · [混合历史账本](ordinary_progress_west_20261206_ZH.md) · [原位覆盖增量](west_coherence_support_release/RESULT_ZH.md)

## 特征迁移与工程结论

共享表征已有直接验证。用 5 次较早过境拟合，在 3 个其他日期的 154 幅同次实测配对上，正确图和正确斜距带的误差在 9 个日期与种子组合中全部低于同束错图和同图反带。去掉图幅整体变化与同日同束的公共带样式，顺序仍然成立。九月重建误差接近零残差基线，共享斜距特征具有可测的对应，可恢复的幅度有限。该实验的评价单位是距离带特征。 [共享距离带对照与拆分](native_rd_band_alignment/PAIR_CHECK_ZH.md)

同位置聚焦教师、窗内错配教师和仅中心标签训练的 RD 学生，在历史事后同检 132／165 艘时的额外报警分别为 372、368、370。这是一个具体配方及预算的对照，真实配对尚无整域优势。按 ESA 学生公开运行长度对齐到 103 等效轮，并与同一 RD 排序头的 300、500 等效轮比较，七月预锁高召点在两次历史开发日均为 136／165 艘、538 条计费额外。这是排序头分支的独立实验口径。 [配对与错配](paired_dense_teacher/RESULT_ZH.md) · [训练长度对照](west_rd_equal_103_epochs/RESULT_ZH.md)

当前可将原生 RD 原型用于研究性候选筛查。正式验收须在独立母采集和预锁工作点上同时达到查准率 ≥90%、召回率 ≥80%、每千平方公里至多 1 次经核实的误报。当前的已知非船计数已足以证明历史混合工作点超过面积预算。独立整景需要完整目标清单及对未知报警的同期归因。 [工程状态](STATUS_ZH.md)

## 还差多少才能通过整景验收

更新后的混合历史回放中，短谱诊断和同轨筛查联合达到 132／165 艘、177 条计费，召回 80.00%，计费查准 42.72%。两路组合在 3,207.8956 km² 上仍余 25 条明确非船和 1 条重复，面积预算最多 3 条。即使免计所有未关联报警与重复，也至少还须消除 22 条明确非船，同时保住至少 132 艘。固定平均短谱的联合点为 132／181，明确非船同为 25 条。两个组合均用于历史开发回放。 [联合重配与预算](west_mixed_cross_track_missing_32/RESULT_ZH.md) · [独立整景规则](GOAL_ZH.md)

同链原始回波的测量与筛查已有可复现的实测收益。下一项验证集中在同一报警队列中区分确认的固定散射、已匹配船及未关联信号，同时扩大能完整核验的同期整景海面。西非现有混合回放可以提供研究证据，独立整景查准率和误报密度目前无可用评分。

## 最新的同母选窗检查

丹麦组 4 的 **178.2361 km²** 双极化共同区域内，沿用原波束时，在原实扫的候选起点中没有可换的 64 脉冲窗。原 56／35 条报警完全复现。放开波束后，近时窗增加约 **24.02 km²** 字面时标重合并改变报警数量，比较区域无严格 AIS 参考，照射与检测效果未评分。源目录另外证实邻景 E717 的原始切片是 A86F，当前匿名入口未取得回波。 [真实回波复读](baltic_44a7_focus_window_detector/RESULT_ZH.md) · [A86F 官方配对](baltic_a86f_e717_archive_admission/RESULT_ZH.md)

当前 Mamba 对比中，历史事后同检 132 艘时，原序 300→500 轮的计费额外由 651→496，原检测器为 370。各自预锁点未取得优势，现有训练配方与数据范围未能验证替换收益。 [500 轮对照](west_mamba_500_extension/RESULT_ZH.md)
