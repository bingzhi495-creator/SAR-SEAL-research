# 公开海事 SAR → 同链 RD 检测的工程进度

瑞典 Älvsborgsbron 原生档索引看似与 ASF 目录同期，但实际帧烧录偏差达 686 秒，最近可见图像仍晚于 CDSE 精确突发 28.09 秒。挪威 Kristiansand 港实读水面直播和三份匿名 RAW 归档头，发现标签与分片时钟相差 4 秒，近期计划全在民用曙暮光之外。两条正式评分仍 0 km²。 [哥德堡时标](goteborg_alvsborgsbron_aisaux_independent_clock/RESULT_ZH.md) · [Kristiansand 公开取证](kristiansand_road_camera_prospective_iw/RESULT_ZH.md)

联合工作点复算：西非纯 RD 双筛查 132／165 艘、408 条计费，仍有 179 条明确非船和 1 条重复，面积容许最多 3 条。波兰 3,153.75 km² 条件实扫仅六个候选；点指标要求六条皆为独立真船且总船数至多七艘，身份和独立面积仍待核。 [联合约束与复现](rd_joint_acceptance_budget_audit/RESULT_ZH.md)

基尔民用 DOP20 候选的六顶点与中心共有 51 个稳健主瓣 PRI，真实参数地面散射窗 17:00:22.291738–22.320974 UTC。州 LoD2 实查三个同高屋角约束不足，四种小残差配准的水域投影面积相差近一倍。地图水面与光学轮廓未成立共同定位，正式面积 0 km²。 [地图候选主瓣](kiel_a9f3_map_roi_support/RESULT_ZH.md) · [相机校准实测](kiel_a9f3_camera_calibration_review/RESULT_ZH.md)

浦项民用航道 PoLaRIS 导航档 6 组经校验实读 66,878 条。ASF／CDSE 同地 IW 原始目录均无同时观测，论文标注时段中最接近仍相差 12,802.716 秒。新增正式独立可评分面积 0 km²。 [韩国公开独立源准入](pohang_poLaRIS_native_clock_admission/RESULT_ZH.md)

基尔 A9F3 NikolaiKam 单机 25 张相邻实帧复查，9,076 px 固定水带未辨明船体。按 :18／:27 两帧夹住局部地面回波，所需曝光误差上界 <4.298727 s；6 点地图水带仅条件侵蚀，地理对应和实际船型可查性仍待验，正式可评分 0 km²。 [25 帧复查](kiel_a9f3_optical_water_sequence/RESULT_ZH.md) · [夹持条件](kiel_a9f3_truth_bracketing/RESULT_ZH.md)

基尔官方 DOP20 与单机图分别确认民用渡轮码头间的局部开水候选，正射圈选 0.011397 km²；相机水面像区与正射尚无可复核的透视地理变换。远岸红色候选未定为民用船，所以正式可评分面积仍为 0 km²。 [候选水域与光学空间边界](kiel_a9f3_optical_geometry/RESULT_ZH.md)

实际解码 A9F3 原生 60 对 VV/VH、2,220,184 B。在三个预登记港池锚，换共主瓣后两个斜距原点的 VV 固定门均由 1→2，错频对照均为零。候选身份未知，尚无正式独立可评分水域。 [真实回波对照](kiel_a9f3_three_anchor_echo/RESULT_ZH.md)

基尔 7 月 14 日四艘常规大型民用渡轮的同时段 AIS 双侧排除，最近离内港仍为 23.3 km；另有 15 个定向民用标识未获目标秒 ±60 秒内港报告。当前岸机目标身份及全水域仍未定。 [定向身份核验](kiel_july14_ferry_identity/RESULT_ZH.md)

A9F3 三处预定港池锚在实际轨道与双极化校准下共有 49 个稳健主瓣脉冲。地面散射包络 17:00:22.298727–22.326798 UTC，名义相机时点所对应的 32 脉冲均无此主瓣支撑。固定物理基线已离线复核，正式独立评分仍为 0 km²。 [主瓣测算](kiel_a9f3_mainlobe_timing/RESULT_ZH.md) · [固定对照准入](kiel_a9f3_frozen_control_readiness/RESULT_ZH.md)

A9F3 基尔港已实读 1,409 个连续计数范围，接收窗 17:00:21.888985–22.708962 UTC，单机名义标签位于其中。实际核对 20 对 VV/VH 原始包头同脉冲，两路聚焦注解也明确同源，三处港池锚点均有效。局部主瓣和独立曝光仍待核验。 [A9F3 实读包时钟](kiel_a9f3_physical_clock/RESULT_ZH.md)

7 月 14 日基尔 A9F3 的同地单机白昼帧钟面 17:00:22 UTC 落入 CDSE 0.874134 秒窗口，且前后实拍均能复见远岸贴泊船形。独立相机曝光偏差、目标的地理位置与 A9F3 原生包仍待核验。新增 0 km² 正式可评分水面。 [7 月 14 日候选](kiel_july14_unstitched_daylight_time/RESULT_ZH.md)

基尔港 EB63 实读 VH 包头，确认 1,409 个接收脉冲，17:00:21.123070–21.943046 UTC。左、右画面整秒标签分别晚 0.056954 和 1.056954 秒，且实际曝光未校准。VV 与 VH 的注解首末一致、逐项最大差 15 µs，双路同脉冲尚待核实。4641 真实清单明确同源，三处地理锚均是双极化聚焦有效像元。正式独立水域仍为 0 km²。 [包头与原产品实测](kiel_eb63_physical_clock/RESULT_ZH.md)

基尔港全景实际拆回左右两个同索引源画面，其中左侧标签为 19:00:22、右侧晚一秒。实际曝光与可见水面仍未校准。Hunte 河 71 次秒级岸基 LiDAR 记录与 24 件 IW 原始母片在 ±180 秒内无配对，最接近相差 475.990 秒。两条路线均新增 0 km² 正式可评分水域。 [基尔双机实测](kiel_daylight_optical_time_bound/RESULT_ZH.md) · [Hunte LiDAR 核验](hunte_lidar_iw_clock_admission/RESULT_ZH.md)

同等告警数审计以每景前 10 条比较，VV 的已知船增量只在 0C85 得到确认，另外两次过境持平；西非四期真位历史 SAR 与错位均只能夹定为 132–134 艘。基尔港两目录识别同一 4641 IW1 突发，但标签 17:00:22 相对 CDSE 停止时刻晚 2.804 ms，曝光时钟未知，仍无独立可评分面积。 [等量告警证据](RD_MATCHED_ALERT_AUDIT_20261207_ZH.md) · [基尔双目录实测](kiel_eb63_physical_clock/CATALOGUE_ZH.md)

Warnemünde 97AF 的 357 个预登记水格真实盲扫已完成，覆盖 13.531170 km²，实读 347 对 VV/VH、12,418,300 B。逐格主窗使 VV 固定门在两个原点均增加 9 个候选，六对照余量中位变化接近零，候选身份未知。基尔港白天画面显示时间与另一过境名义重合，实际绝对曝光仍待校准。正式可评分仍为 0 km²。 [盲扫实测](warnemunde_97af_positioned_blind_scan/RESULT_ZH.md) · [基尔独立真值线索](kiel_july_daylight_camera_native_join/RESULT_ZH.md)

97AF 三个地理主窗和中央对照实际读取 128 对 VV/VH。地理选窗后 12 个组合中 11 项绝对功率提高、7 项相对六对照提高，中央严格门 0、主窗 2 个组合过门。独立船位和正式误报仍待核查。 [实波形选窗](warnemunde_97af_positioned_aperture/RESULT_ZH.md) · [公开独立档案](warnemunde_97af_independent_clock_sources/RESULT_ZH.md)

97AF 公开海面有 481 个满足逐格主瓣及中央窗控制域的 200 m 格。以两极化实际包大小对称限预算后保留 357 格、13.531170 km²，含中央对照两路共 347 对物理 PRI、计划 12,418,300 B。此为实际注解和几何读取计划。 [逐格计划](warnemunde_97af_200m_blind_plan/RESULT_ZH.md)

97AF 用实际双极化原生距压校准后，中央 32 脉冲在三处固定民用锚点仍无稳健 −3 dB 主瓣覆盖。每处有 57 个连续全扫频脉冲，三处共同覆盖为零。单时窗不足以验证跨港区搜索。 [实际参数孔径](warnemunde_97af_311771_focused_geometry/NATIVE_GATE_ZH.md)

Warnemünde 97AF 的两路岸机在相同近时帧实见载车民用渡船与近岸停泊船体，相机冬令时解释获实际季节回拨档证。真实原始扫描实读 32 对同脉冲 VV／VH，按 CET 无硬件偏差的后侧曝光晚于原始接收 7.219658 秒。仍缺同期绝对船位与完整覆盖。 [岸机双视角](warnemunde_97af_optical_truth/RESULT_ZH.md) · [真实距频](warnemunde_97af_native_echo/RESULT_ZH.md)

97AF 真实接收时钟与同次相邻 IW1 暂定斜距常数下，固定中间窗在三个民用地理锚点均无稳健 −3 dB 脉冲，各点全扫频单独约有 57 个连续脉冲。之后以实际距压字段复核。 [收窗与主瓣边界](warnemunde_97af_311771_focused_geometry/NATIVE_GATE_ZH.md)

97AF 原生 IW1 实读 58 个包头，核出 1,409 个连续物理脉冲，接收时长 0.819977 秒。固定 32 PRI 两路的原始注解时钟已锁，完整载荷读取仍在复核。 [包头时间和范围](warnemunde_97af_native_echo/PREFLIGHT_ZH.md)

Warnemünde 97AF 与实际读取的 5A1C 聚焦 SAFE 注解严格同源，确认 IW1 双极化秒钟。官方 ATKIS 港池和海水面共同名义覆盖 19.286798 km²，正式评分待同期完整可见性。 [同源与公用水面地理](warnemunde_97af_311771_focused_geometry/RESULT_ZH.md)

美国 USGS Oregon 海岸白昼航空调查实核 3,930 个相机点、三份真实 JPEG GPS 时间和邻近 Sentinel-1D 目录。最乐观亦差 8 小时 16 分 42 秒。没有新完整船舶真值或正式面积。 [白昼航空档核查](oregon_usgs_aerial_clock_native_join/RESULT_ZH.md)

Warnemünde 两岸机有可匿名解码的近时原片，三份匹配原始档案均实读有效前缀。按当地冬令时解释，97AF 的 3.09 秒突发夹在两张实际照片之间，末侧差 4.954 秒。夜雾、照明、UTC 校准和水面足迹仍不支持整景独立评分。 [近时原片和雷达时钟](warnemunde_dual_shore_camera_native/RESULT_ZH.md)

Warnemünde 近九日 5 个 ESA 官方 IW 计划的当地太阳高度均在 −18.47° 到 −13.96°，以实际图像验证夜间可判水面。 [规划与日照复算](warnemunde_prospective_iw_light/RESULT_ZH.md)

单 VV 在三个开发过境固定门均找到更多已知船，0→3、0→1、1→2，也增加固定门候选。同等候选量只有 0C85 两预算下稳定多于 VH，194F 和 A8BD 的共同域前 10 条持平。 [三过境主窗实测对照](native_rd_three_pass_polarisation/RESULT_ZH.md)

Saltstraumen 实读三份近期 NBS RAW 的合法 ZIP 前缀及该地双极化目录秒钟。官方新岸机有直播但缺已核验的回看帧 UTC 与连续视域。2016 年 NRK 同地实况六节可识别，窄水道当天 RAW 目录为零。正式可评分 0 km²。 [现场和卫星时钟](saltstraumen_live_native_prospective/RESULT_ZH.md)

第三次过境 A8BD 在 750 格真实盲扫中，主窗固定 8 dB 的 VV 在两原点均找到 2／2 艘，VH 与同频合取为 1／2。共同域各取前 10 条时三者均为 1／2；稳健主瓣按 VH 固定候选量时 VV 保全两船。正式独立评分仍为 0 km²。 [A8BD 双极化盲扫](horten_a8bd_092712_dualpol_blind/RESULT_ZH.md)

A8BD 第三过境固定 200 m 盲网共 750 个完整距频对照格，水面交叠 28.789142 km²，稳健主瓣子层 100 格、3.820136 km²。真实注解、两极化覆盖及海图已复验。 [固定水域与复算](horten_a8bd_092712_blind_water_geometry/RESULT_ZH.md)

194F 第二过境重现全量双极化盲扫，再回读同期已知渡轮。主窗固定 8 dB 的 VV 两原点均找到此前 VH 漏掉的一船，各出 26 或 22 条候选，VH 各 10 条。同频固定门仍漏检。候选量各限 10 条时，VV、VH 与同频三者均关联一船；正式独立评分仍为 0 km²。 [第二过境正参照实测](horten_194f_vv_vh_positive_check/RESULT_ZH.md)

194F 的 PDU 主窗同频合取 10 个候选与漏掉已知船的 VH 固定门完全重合，据冻结汇总确认同频合取也漏掉该船。另一斜距原点和单 VV 等分支待逐候选复演。 [固定门已知范围](horten_194f_vv_vh_positive_check/PENDING_ZH.md)

A8BD 第三过境实读并解码 64 对同脉冲 VV／VH，新增 VV 1,029,244 B。意大利作者协调海试的 11 个 Sentinel-1 窗有 10 个存在 RAW 目录候选，两处双极化当地时钟已实读。波士顿 MIT 与克罗地亚实地资料均无可核同刻船舶普查，新增正式评分 0 km²。 [A8BD](horten_a8bd_092712_vv_vh_pair/RESULT_ZH.md) · [意大利](ueikap_controlled_campaign_rd_admission/RESULT_ZH.md) · [MIT](boston_philos_reference_admission/RESULT_ZH.md) · [克罗地亚](cres_losinj_soundscape_native_join/RESULT_ZH.md)

194F 第二次过境复核 64 对同脉冲 VV／VH，并固定盲扫共同支撑 739 格。主窗固定 8 dB 下，VH 10 条，VV 26 或 22 条，同时通过为 10 或 8 条，两个折叠错频更少。未使用该轮的船舶标签，新增正式面积 0 km²。 [第二过境实测](horten_194f_vv_vh_synchronous/RESULT_ZH.md)

311802 的 2,153 个盲格和 239 对实读 VV／VH 在固定 8 dB 门下，主瓣 VV 由 VH 的 0／3 提至 3／3，候选由 14 或 15 增至 34 或 38。同频合取宽门降至 106 或 105 条且保留三船，但固定门仍为零；高 3 格错频控制亦可保船并更少报。身份未知单列，正式可评分 0 km²。 [双极化盲扫](horten_311802_native_dualpol_blind/RESULT_ZH.md)

0C85 实测 239 对同脉冲 VV／VH，双通道接收注解零偏差，实包注解最大差 1 µs，两个通道均实际有效距压。丹麦 Helgenæs 从公开作者文件精确取读 11 个人工观测窗，与 3 次候选 Sentinel-1 采集零重合。 [双通道实包](horten_311802_native_dualpol_access/RESULT_ZH.md) · [丹麦独立参考时钟](helgenaes_theodolite_native_join/RESULT_ZH.md)

实测成效核对已分出 154 组同链斜距证据、真实 RD 历史高召回与误报差距，以及对齐 ESA 公开轮数的训练结果。正式独立可评分水域仍为 0 km²。 [成效与范围](RD_PROGRESS_CHECK_20261207_ZH.md)

同轨 146 的 311802 三日期独立精确 NBS SLC 实读 12,558,860 B 元数据。同平台 11/24 与当前使用同三份生产辅助文件，三个事先固定水域锚在各日期有效掩膜均无完整 5×5 窗。11/30 另实核一条独立渡轮。 [逐物理条带和航次核查](horten_311802_same_track_history/RESULT_ZH.md)

Prince Rupert 从绝对岸机时钟反查了 10 个独立同地 Sentinel-1 突发，找到 60 条独立照片登记，0 张在雷达窗内。最近只晚 11.285562 秒，实际原生公开读取仍为 0。 [照片时钟与原始入口](prince_rupert_onc_still_first_native_join/receipt.json)

Horten 311802 两期同轨历史原位扣分在共同 1703 格、16.945872 km² 内，主 PDU 宽门 141→143、严格 6→7，200 m 已知船匹配 3／3→2／3、240 m 仍 3／3。生产等效宽门少两条但低于东、西错位减量。历史原位未建立特异减报。 [历史同址实测](horten_311802_history_rerank/RESULT_ZH.md)

Horten 311802 实读两期同平台同轨 146 历史 VH/VV GRD，共 9,842,274 B。原位历史场共同有 2,126 格，原位和东西错位三臂共同 1,703 格。历史输入不使用船位，实际排序范围和结果单列。 [历史影像和几何支撑](horten_311802_historical_grd_access/RESULT_ZH.md)

加拿大 Prince Rupert 两路 ONC 公开岸机实读近时相片目录及 HLS 视频。两机位目录均只在对应公开 Umbra CPHD 真实时窗前 193.000685 秒和后 84.360978 秒有绝对时间照片。日视频无逐帧 UTC。新增正式完整评分面积 0 km²。 [独立岸机实读](prince_rupert_onc_surface_umbra_clock/receipt.json)

西非同一四模型用全域无标签候选经验秩重新跨日期固定工作点。原功率晚日从 0 到 3 船／0 明确非船，功率条件形状保持 0 船，置换对照 11 船／6 明确非船。给定位置的 80% 召回负担没有实质改善。 [无标签百分位实测](west_conditional_shape_quantile_lock/RESULT_ZH.md)

311802 完全重现 100 m 原盲扫后，严格主瓣告警近其他固定构筑（240 m）为主 PDU 6／14、生产处理等效 9／15，高于同岸距/湿格背景期望 2.47、2.41。两处有过境前实测的固定灯各只邻近一条，实际回波身份仍待核查。 [海图候选关联](horten_311802_chart_alarm_join/RESULT_ZH.md)

西非真实 317 训练中心与 391 晚日参考中心已完成 3 种子等容量功率条件形状实训。合并 AUROC 条件形状 0.653、等容量功率 0.566、置换 0.470、原两维功率逻辑 0.693。七月各法锁阈在晚日均 0 船，范围限已知中心，独立正式整景仍未评分。 [冻结身份排序实测](west_conditional_shape_tail_rank/RESULT_ZH.md)

Horten 独立官方海图实读 50 条设施，严格固定标志只两座有过境前实测与 2026 灯表旁证的固定灯。距两处 240 m 的已扫水面约 0.2644 km²。 [独立地图曝光](horten_311802_fixed_chart_audit/RESULT_ZH.md)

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

Horten–Moss 五个渡轮航次实读唯一 AIS 轨迹，在完整雷达突发两侧有 6–11 秒相隔顶点。311802 的独立位置接口实网验证成功，原生距压转换待实测。 [位置实读](horten_moss_kystverket_position_join/RESULT_ZH.md) · [独立接口](horten_moss_iw311802_position_interface/RESULT_ZH.md)

原生 RD 同频物理撤回门在同时保全作者及 EA99 原船条件下，两个内部留区未少报明确非船。只用 EA99 保船时，均值在 7727 少 5 条且保原船，ABAE 漏 1 艘。西非固定高召点的朝向分区、交错及合并背景都未通过七月保船锁。 [IW3 船身份保全](opensar_iw3_identity_preserving_veto/RESULT_ZH.md) · [西非方向控制](west_sector_background_repeat/RESULT_ZH.md)

西非阈带二级门先在七月锁阈，晚日实际复核 788 条候选，保住 136／165 艘，计费 631→628。真、平、反三种背景决定完全相同。舟山独立标注的 MarScenes3D 两个采集日经两官方原始目录检索无同期 IW，最近同地产品晚 87,881 秒。 [西非真实二级门](west_band_two_gate_replay/RESULT_ZH.md) · [舟山同期筛查](marscenes3d_native_clock_admission/RESULT_ZH.md)

IW3 单独校准加入 64 个拟合外明确非船。两个内部母景少误报 3–8 个，但漏原来 1–3 艘。Horten–Moss 两次实际 Sentinel-1 全突发时间均有渡轮实际离港及对端到港记录夹住，分别支持 2、3 个航次；船位和原始回波尚无。 [IW3 阈值](opensar_iw3_explicit_calibration/RESULT_ZH.md) · [渡轮实际正例](horten_moss_entur_burst_backtest/RESULT_ZH.md)

Planet 实读 25 个场景且比较 145 个 IW 母景，3,625 个时间比较均未落入 ±180 秒。Copernicus EMS 唯一同地可读任务的最近一项 SPOT-6 晚约 3.70 日。正式独立评分面积仍为 0 km²。 [独立光学档](rfinject_planet_ems_optical_clock_join/RESULT_ZH.md)

西非既有实际双极化背景支持在 30,606 个候选中，标签辅助的最小可变阈带为 520 条，±1 时其中至少要纠正 162 个原决定。Øksfjord 三次已编目突发与 22 条实到离港核查，最近一条仍差 450.605 秒，原始波形读取为零。ESA 计划另有 12 月 7–10 日候选时段，正式独立面积不变。 [二级判别量](west_bounded_second_pass_workload/RESULT_ZH.md) · [挪威时钟](oksfjord_entur_prospective_iw/RESULT_ZH.md)

同频侧带中值归一与 CNN 合取，在两个内部 IW3 地点保住原已检船，每中心分别减少 2、1 个明确非船。全频与同频高分位对照均无减量。作者 TEST 4681/IW1 未复现，原有绝对峰在该景的候选幅度分布也更低。无新增正式海域。 [局部背景与幅度诊断](opensar_repeat_peak_gain_transport/RESULT_ZH.md)

JRC SUMO 的 965A 聚焦整景确认三份同批原始产品，CEA9 完整覆盖 24.999 秒目录时段，名义几何覆盖 90.17%。九次匿名范围请求均未获波形。作者同期插值 AIS 报位 32、关联 25，仍有 51 个疑似身份与非 AIS 查全缺口。 [整景与公开来源核验](jrc_sumo_full_scene_exact_parent_admission/RESULT_ZH.md)

作者 TEST 4681 的冻结复验中，中央重复峰及两个邻组竞争未改变原 CNN，仍为 3／11 船，两个中心误判 2／16、1／16。西非两个历史开发日的 NASA 和 Copernicus 六类目录及配准照片无近时可裁决范围。 [4681 原锁复验](opensar_4681_crossfit_range_replay/RESULT_ZH.md) · [西非独立时钟](west_independent_swath_clock/RESULT_ZH.md)

挪威 Entur 秒级民渡近期实录正对照成立，四个已有原生母景日的历史接口均空。4681 相邻斜距重复峰锁点及新版复验尚待运行。 [渡轮实际档案](oksfjord_entur_realtime_reference/RESULT_ZH.md) · [4681 协议](opensar_4681_crossfit_range_replay/PROTOCOL_ZH.md)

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

OpenSAR 为同窗口的周期多普勒卷积×新增 IW3 明确非船登记相同预算四臂，待实际拟合。 [预先固定](opensar_cyclic_doppler/PROTOCOL_ZH.md)

OpenSAR 子波束校准完成两留区实读。两场主档未见稳定收益；2228 即使用标签逐束任选三个读出与阈值，80% 召回仍至少误判 240–247 个明确非船，查准最高 32.70%–33.33%。这约束已测评分族，正式面积仍为 0。 [完整结果](opensar_swath_false_budget/RESULT_ZH.md)

公开 SAR→同链 RD 共享距离带、历史检测实效、同预算训练以及工程验收差距已有简明账本。爱尔兰 D3C7 的独立 RNLI 记录最近差 7 小时 8 分，新增可评分水面 0 km²。 [成效总账](RD_RESEARCH_OUTCOME_20261207_ZH.md) · [公开时钟核对](ireland_d3c7_rnli_incident_clock/RESULT_ZH.md)

OpenSAR 三个原生读出已在两个开发验证母景复算并锁定子波束偏移对照。IW3 在验证无明确非船，依预登记保持零校正。留区真实回放及排序上界待核验。 [协议](opensar_swath_false_budget/PROTOCOL_ZH.md) · [阈值](opensar_swath_false_budget/calibration.json)

Iffezheim 同源正式生产时延40DA/79BF约+95.52m。相同实读短窗复验，40DA合并背景的名义频优势消失，两景均低于等量错频，实际照射及占用未判，正式0 km²。 [生产证据](iffezheim_exact_production/RESULT_ZH.md) · [真实重算](iffezheim_production_range_recheck/RESULT_ZH.md)

Iffezheim 同期独立参照已核公开视频目录及DLR原水掩膜，731格的闸区外框有704格无数据，未取得占用证据。目标原生读数的两侧参照敏感性亦已补记。 [同期档案](iffezheim_independent_witness/RESULT_ZH.md)

Iffezheim 两过境现在各实读32×512闸室名义斜距窗，停航日79BF错频较亮，东西室名义列高度重叠。新增正式面积仍0 km²。 [实际闸旁窗口](iffezheim_targeted_native_windows/RESULT_ZH.md)

Iffezheim 精轨及两处闸室门点的实际投影均排除上轮已读短窗覆盖船闸。40DA与79BF最近斜距6.416与14.522 km，无闸室原生占用或正式面积。 [几何闭合](iffezheim_lock_geolocation/RANGE_CHECK_ZH.md)

E642 既有固定设施对照从17补齐至22处。公布聚焦22/22亮于背景，原生预报与反号13/22、14/22，预报逐点仅9/22更亮。未加入正式误报，独立仍0 km²。 [实际补测](adriatic_e642_fixed_support_extension/RESULT_ZH.md)

OpenSAR 同址聚焦教师严格留区实测16船／26非船，两景只有4与2个近分难对。710B净纠错4但同组错配中位也4，CD9E净增为零。没有达到选择性蒸馏启用条件，正式仍0 km²。 [双域实读](opensar_teacher_hard_pair_audit/RESULT_ZH.md)

Iffezheim 两次已实读原始短窗现有公开复算程序和三个 ASF 突发几何及时间核查。79BF 实际首包比目录突发约晚 0.310 秒，原始窗未定址闸室。 [完整回执](iffezheim_rhine_closed_reach_native/RESULT_ZH.md)

莱茵 Iffezheim 对应两次公开母景各实读32×512局部 RD。79BF 目录时刻落在公开高水位停航期间。读数未定址到船闸，航运限制未核成无船真值，正式面积0 km²。 [实读](iffezheim_rhine_closed_reach_native/ECHO_INTAKE_ZH.md)

OpenSAR 原生邻列同频读出完整实测220张，2228少9–10次明确非船误判且少检2–5艘；1D44同误判少检0–3艘。保持原检测门，正式整景仍为0 km²。 [实测报告](opensar_range_adjacency/RESULT_ZH.md)

已实读加拿大 DFO 与法国 MEDOBS 民用航拍资源。DFO 可定位53,050行与145可读母景无地理交集；MEDOBS缺逐次时刻，同年范围也未接到。正式新增面积0 km²。 [航拍证据](civil_aerial_boat_census_admission/RESULT_ZH.md)

RD 相邻斜距真实谱、保列次错序、同列错频均已按同容量完成训练和独立场景校准。5% 明确非船预算的验证命中分别 3、11、5 艘，均零误判；旧九维为 4 艘。历史两个留区回放进行中。 [固定方案](opensar_range_adjacency/PROTOCOL_ZH.md)

Kattegat 公开补充档识别71个联合母景，新增22个 Anholt 来源，仍晚于已知145个可读母产品。未取得独立全域船表，新增正式面积0 km²。 [补充档核验](kattegat_public_reference_raw_join/ARCHIVE_SCOPE_FOLLOWUP_ZH.md)

OpenSAR 低误报实跑复现全部220张裁片和三旧模型48组计数。103更新的三段谱难负例臂在验证锁下为21船／0非船，但在2228比全部配对多报33–34个明确非船。延至300更新未解决，正式仍 0 km²。 [回放结果](opensar_spectral_tail_holdout/RESULT_ZH.md)

44A7 的加拿大 EODMS 官方目录实查在同期未给 RCM／RADARSAT‑2 区域条目；EMSA 年度表实读出外框中 33 个年度事件，缺采集时刻和完整逐船参照。正式新增面积 0 km²。 [两档实际核查](baltic_44a7_eodms_emsa_reference/RESULT_ZH.md)

OpenSAR 六个受控小头完成训练，两个作者验证母景已独立锁阈。全部分支均未在两验证母景同时达到对象查准 90% 与召回 80%。测试流式复验进行中。Marconi 两个过境与17分钟录制名义重合，但确切帧未获。 [验证协议](opensar_spectral_tail_holdout/PROTOCOL_ZH.md) · [岸机补证](marconi_coastcam_s1_native_join/RECORDING_FOLLOWUP_ZH.md)

44A7 新核四个夜间公共雷达档，未获得同时间与同海域的独立影像。101 条实扫报警有 6 艘 AIS 匹配，95 条未裁决。603.963 km² 图材只有 178.236 km² 与同 RAW 母片，正式评分仍为 0。 [夜间准入及账本](baltic_44a7_night_reference_frontier/RESULT_ZH.md)

OpenSAR 1D44／2228 共 220／220 张地理合格裁片已流式解码。冻结平均谱在 2228 名义中心把 114 船／406 明确非船误判改为 125／364，另一个中心为 115／398 改为 127／361。1D44 未复现该收益。给定框分母 75／32 与 149／548，正式独立评分仍为 0 km²。 [冻结模型实测](opensar_2228_targeted_intake/FROZEN_RESULT_ZH.md)

1D44 留区实测已得到 55 船和 26 明确非船。给定框的固定亮度 AUC 为 0.4804／0.4776，四错位校正没有恢复可靠分离。同一次网络读取在 1,050,148,864 B 后超时，2228 无实读。三模型固定复验已登记，当前正式独立评分 0 km²。 [1D44 实测](opensar_2228_targeted_intake/RESULT_ZH.md)

DeepOWT 1,482 条实际聚焦剖面补充了设施方向对照，升轨证据明显且降轨仅 5 个已建事件，不设置原生 RD 硬门。Marconi 16,212 条实拍首帧与 66 条覆盖岸机的 RAW 记录没有 ±180 秒重合，两件最近原档未获匿名波形。两项正式新增面积均为 0 km²。 [设施方向读数](deepowt_look_side_negative/RESULT_ZH.md) · [岸机同步核查](marconi_coastcam_s1_native_join/RESULT_ZH.md)

OpenSAR 固定版 1 GiB 流式实读已解码新测试母景 1D44 的 8 张 VH 距压裁片，得到 302 个完整 RD 窗。按片计有 7 条满足双索引和两种非零支持的船舶标签，明确非船 0。2228 尚未读到，正式独立评分仍为 0 km²。 [实际入场](opensar_streaming_evaluation_intake/RESULT_ZH.md)

OpenSAR 2228 留区核查确认 405 个作者测试裁片均离作者训练与验证裁片超过 25 km，159 个船舶和 578 个明确非船源编号具备高／中置信度、距压框和双索引。2228、1D44 均未实读距压阵列。Oulu 晚 12 天同轨聚焦对照已实读，原始邻片没有匿名回波。正式独立评分面积仍为 0 km²。 [OpenSAR 留区](opensar_region_heldout_nonship_intake/RESULT_ZH.md) · [Oulu 重访](oulu_6c9d_adjacent_revisit/RESULT_ZH.md)

OR/102 申报船轴在同一真实 VV 窗的五站中有 3 个通过 8 dB 和两错频门，水侧移 40/80 m 的同样五站分别为 1/0。船轴仍处岸线几何缓冲，回波归属和正式整景待核。 [固定船轴与错位](oulu_or102_hull_axis_rd_comparison/RESULT_ZH.md)

Oulu 两泊区超出真正由 EB0C 生产的4E82聚焦瓦片控制点范围。同轨紧邻的6093由6C9D原始片生产，实际 VV/VH 各读一瓦片。OR 水带仅一个像元超其错位水区各自95%阈，两极化主亮分量均连到岸侧。 [测量回执](oulu_focused_grd_boundary/receipt.json)

Oulu OR/102 同日 207 条 AIS 静态报文一致，申报矩形 188×27 m，几何中心较天线沿艏艉轴后移 80 m。附近 360 条位置精度标志均低，同日另时光学未确认船体。保持原天线实验及正式零评分状态。 [船体尺度与光学](oulu_eb0c_or102_hull_geometry/RESULT_ZH.md)

OR/102 的同期双时钟 AIS 天线在同一个真实 64×1116 窗内，距原水侧锚点 95.46 m。固定零速频距读数 +11.16–11.32 dB，原水点 +12.98–13.05 dB，换 ±1 m/s 后不通过 8 dB。未独立分辨船体，正式评分仍为零。 [同窗真实对照](oulu_eb0c_ais_native_support/RESULT_ZH.md)

Oulu 六个固定岸角配准的 OR/102 与 NS/201 岸线中点与已实测的修正先验分别差 10.43 m、7.36 m，均在原局部检查范围。地图点和实际曝光船心尚无可核等价。 [历史地理核验](oulu_eb0c_berth_georeference/RESULT_ZH.md)

Oulu 两处在泊登记附近已用实测 64×1116 VV RD 定址，并重读初值和修正两组。OR/102 的实际窗双时钟都获中央 15 秒严格夹持，NS/201 只有窗末后 0.335 秒单次接收。尚未独立识别回波船体或查全港池，旧水域分母不变。 [真实双窗](oulu_eb0c_berth_native_windows/RESULT_ZH.md) · [同期广播](oulu_eb0c_ais_berth_reference/RESULT_ZH.md)

Oulu 两个既有港区代表点所在 250 m 格均与旧 EB0C 350 m 内退后的必要水域无交。旧第 1、4 组 278.625 km² 保持自身面积；新 32 脉冲与旧首 64 窗只共有 16 个脉冲。 [旧域空间和包范围核验](oulu_eb0c_legacy_water_scope/RESULT_ZH.md)

纯 RD 原生二维谱峰连通的冻结点不增不减。0.20 档历史诊断保住 133 艘，明确非船 189→187；七月没有任何明确非船通过，故该阈未经独立验证。0.10 等删量主臂和两对照均剩 182 个明确非船，主臂历史召回仅 78.18%。 [原生谱拓扑](west_native_rd_peak_connectivity/RESULT_ZH.md)

Oulu EB0C 两个不同港务登记的泊位时段覆盖母采集，两个港区代表点进入同次 IW2 官方突发。原生组 1 实读 32×512 RD。泊位精确斜距、船心及查全率均未核，不计旧海面域，新增零正式评分面积。 [港务与实际回波](oulu_eb0c_portnet_presence/RESULT_ZH.md)

MSSWD 两包目录实读可恢复 42 个精确 Sentinel‑2 母产品，与 145 个 RFInject 原始母景的 6,090 对中 3 对同日、±180 秒 0 对。三个同日官方产品地理足迹均无交，零新增正式评分水域。 [产品与时间核查](msswd_native_clock_geo/RESULT_ZH.md)

纯 RD 四条邻距复轨跨半窗预测在七月可测 15／16 条明确非船，七档同步阈及错时、错列均未少计明确非船。两晚日固定结果仍为 136 艘、427 条计费；事后同删量错时优于同步。正式独立可评分面积 0 km²。 [实测与配对](west_rd_flank_complex_prediction/RESULT_ZH.md)

丹麦 44A7 G10 固定 14 条报警的双极化像元基本可读，但 0 条具完整旋转和平移对照及原 RD 搜索核支持。原生两个不重叠 64 脉冲只有 1 条的内部峰相对预测斜距差小于一格，严格联合定位入场仍为 0。 [真实支持与复算](baltic_44a7_g10_wake_inputs/RESULT_ZH.md)

Fira 旧港采用真 DD75 生产绑定 C50D 及同次精轨，实读模型锚点四块 794,064 B 原始回波并生成 64×2601 RD。静止零多普勒早于实收组，名义点低于同频距背景 3.25 dB。仍缺独立过境船心和完整水域真值。 [小窗实测](aegean_dd75_fira_native/RESULT_ZH.md)

DD75 全母范围及 Fira 局部突发并行核查八种同期独立记录。ICOADS 当日 178,440 行中母景有 3 条船载报告，最近仍差 2,657 秒，突发足迹为 0；同日最近 Landsat 相差约 7 小时 16 分钟。新增独立可评分海域 0 km²。 [公众资料实际检查](aegean_dd75_independent_census_frontier/RESULT_ZH.md)

四月三幅实测配对尾迹裁片，允许轴横向偏离的聚焦 VH 线检验在相同留出支撑上 0／3 通过。两幅方向接近出版轮廓却均未重合。没有候选获准定位，正式独立水面仍为 0 km²。 [尾迹横移与转向对照](wake_axis_crosscheck/RESULT_ZH.md)

44A7 两组固定 101 条同频报警，实测小数频距重投影移动 7 条的位置，保留 120／200／240 m 同两／三／六艘和同一批报警对应。原频距盒中心仍为 3／6／6。117 个公共对象独立重读逐字节复算。正式独立可评分面积仍为 0 km²。 [固定报警亚格实测](baltic_44a7_fixed_alarm_subbin/RESULT_ZH.md)

圣托里尼 DD75 在同日民用邮轮到访旁证下完成原始 VV 第 1 组的 200,560 B 实测，89×1493 个复数可解码。港务计划和相册不支持秒级船心及完整水面，正式新增 0 km²。 [原始回波及 EXIF](aegean_dd75_santorini_civil_clock/RESULT_ZH.md)

Klaipėda 四处登记泊位实读同次 VV/VH 聚焦水域并核查正式泊位线。三处最大强散射块均连到岸线邻域，第四处近带无双亮响应。现有影像无法独立确认船体，正式可评分面积仍为 0 km²。 [岸线连通对照](klaipeda_5996_focused_berth_reference/RESULT_ZH.md)

Klaipėda 5996 原生组 14 在四处同期登记泊位附近取得互不重叠的 64 脉冲 VV 局部窗。实读 4,349,578 B，双时钟 −6 dB 通过、−3 dB 无可用 64 脉冲窗。实际波形和同期泊位证据齐备，仍待曝光船心及完整独立水域核验。正式新增 0 km²。 [四窗真实回波](klaipeda_5996_iw1_berth_echo/RESULT_ZH.md)

丹麦 44A7 真实约 60 m 子格经典打分下，官方同距选 16 窗在前 56 的 200 m 地面匹配从 0 到 1，但中央 81 窗也为 1；主读前 280 保持 1／14，经验 +1 PRF 对照为 2／14。全 85 窗原基线精确复现，两次真实回放逐字节相同。正式独立评估仍为 0 km²。 [细格选窗实测](october_subcell_window_gate/RESULT_ZH.md)

立陶宛 Klaipėda 官方港务实录实读 148 条，按同船同泊位的相邻到离事件，两种时区口径均支持 4 条同期泊位旁证，均在 5996 对应 IW1 突发 264937 的双极化足迹。尚无过境船心与完整水域判读，正式新增 0 km²。格但斯克同期天气已实读，历史船舶官方目录仍与过境相隔三年。 [官方记录核对](baltic_klaipeda_actual_port_clock/RESULT_ZH.md)

丹麦 44A7 宽域复算显示，仅 2／14 个历史参照可由两个突发共同看到。局部复扫从前 280 扩到 560 个入口，多扫 239.26 km²，几何可覆盖仍为 11／14；前 883 才到 12／14。塞图巴尔组 33 实读原生 RD，实际港区在相邻原始切片 3133，未获该片回波或历史曝光船位。正式独立可评分面积仍为 0 km²。 [宽域复算](baltic_44a7_wide_candidate_budgets/RESULT_ZH.md) · [塞图巴尔查证](setubal_f2a8_port_clock_boundary/RESULT_ZH.md)

西非历史纯 RD 点检出 136／165 艘，召回 82.42%、计费查准 24.16%，仍有 189 条明确非船。混合历史诊断同样只到 42.72% 计费查准。丹麦 44A7 七段 200 m 匹配中，原经典与 CNN 候选并集至多覆盖 9／14；实际细子格或粗格全部正分分别能覆盖 12／14、13／14，前 280 条均仍只匹配 1 艘。正式独立全域可评分面积为 0 km²。 [成效与验收差距](RD_EFFECTIVENESS_20261207_ZH.md) · [实测子格](october_subcell_sampling/RESULT_ZH.md) · [粗格提议](october_external_proposal_order/RESULT_ZH.md)

OpenSAR 4681 母采集虽未进对应三段模型拟合，但 99.9999972% 名义母景范围被拟合母景覆盖。该头训练还直接含西非两晚日 44 船和 19 非船。 [采集与候选分母](west_rd_held_acquisition_and_location_audit/RESULT_ZH.md)

格但斯克 115F 当日两艘民船、十张原 JPG 实读有统一拍摄时钟。港口锚点准确落入同次 E297 突发，最有利时钟解释下照片仍早 5,668.437 秒。新增正式评分面积 0 km²。 [同日岸照与雷达时窗](gdansk_115f_shore_photo_clock/RESULT_ZH.md)

CAB1 第 19 组跨相邻存储块再实读一个 64×47、通过方位有效照射的波形窗。至此三个行政地点均有经核验的照射窗。法国和 NOAA 公共档案的独立曝光船位仍为零，正式面积 0 km²。 [跨块实读](manche_cab1_secmar_cross_chunk_support/RESULT_ZH.md) · [独立位置证据](manche_cab1_independent_exposure/RESULT_ZH.md)

CAB1 三个事件地点均未通过旧首 32 脉冲方位波束条件。第 22 组后来有两个独立 64 脉冲窗通过 −6 dB 和角度裕量，实际回波 1,309,663 B，各为 64×47。曝光船位仍缺，正式面积 0 km²。 [有效照射与真回波](manche_cab1_secmar_beam_support/RESULT_ZH.md)

CAB1 三处静态事件位置已补读与原中心窗无交集的斜距列。新增 1,628,354 字节公开复波形、三个 32×64 原生 RD 窗，直接相关与 DFT 核验。独立船位仍缺，正式面积 0 km²。 [三个事件斜距实读](manche_cab1_secmar_event_columns/RESULT_ZH.md)

CAB1 三处独立行政事件地点用精轨和同批公开生产标定投影到原生快时间。三个敏感性距离区间均与已实读的 4938–5449 格无交集。船体曝光点尚未知，正式面积仍为 0 km²。 [事件几何复算](manche_cab1_secmar_point_geometry/RESULT_ZH.md)

英吉利海峡 CAB1 公开原始回波新增两组 IW3 VH 实测，1,734,971 字节及两幅 32×512 原生 RD。法国 CROSS 同期事件表有三个货运或服务船分类关联，事件位置没有证明曝光船位。正式面积仍为 0 km²。 [事件记录和真实回波](manche_cab1_secmar_operational_raw_join/RESULT_ZH.md)

过境前归档的 NOSDRA 调查档实读 46 条海上相关事故。具明确平台字样和既有调查日期的点都不在两次的实际搜索中心域，未新增可归因固定设施点。 [调查年代与真实搜索域](west_predated_facility_nosdra_coverage/RESULT_ZH.md)

2019 年两处航海固定点在纯 RD 136／427 父名单上实测。七月没有合格配对，冻结保持 136／427。八月回顾可撤回 1 条明确非船而保原船，错频对照无撤回，真实波形与位置规则撤回同一条。正式整景仍未评分。 [航海与同次回波](west_chart_asof_current_gate/RESULT_ZH.md)

特隆赫姆公开港口资料通过匿名 Range 实际解包两个带精确 UTC 的相机帧。相机采集日与现有 145 个可读原始母景均无同日重合；对应官方目录三景均在两次相机采集之间。正式面积仍为 0 km²。 [同步与实读边界](trondheim_mut_native_clock_admission/RESULT_ZH.md)

三个同期美国船闸位置各解码 Sentinel-1D GRD VV／VH 两个 25×25 窗，合计 3,750 个有效非零像元。包含真实跨瓦片窗口，原始回波访问边界不变。该数据支持聚焦局部复核，正式原生 RD 面积仍为 0 km²。 [闸区聚焦像元](usace_gulf_florida_grd_lock_tiles/RESULT_ZH.md)

USACE 墨西哥湾和佛罗里达三个船闸的过闸实录新增 5 个闸区与过境配对，涉及三次独立 Sentinel-1D 采集。三份 Level-0 匿名访问均未交付回波。Valencia 两次同期采集各实读 625 个聚焦 VH 像元，位置以水听器为准。正式独立面积仍为 0 km²。 [美国船闸](usace_gulf_florida_independent_lock_native_join/RESULT_ZH.md) · [西班牙实际像元](portia_valencia_public_grd_tiles/RESULT_ZH.md)

纯 RD 近轨同期谱峰漂移特征用相同波形实测。七月三组峰支撑中无明确非船，晚日只覆盖 23／189 条明确非船且真实门会漏掉大量原船。冻结规则再现 136 艘、427 条计费。正式整景仍未评分。 [漂移与同删错序对照](west_local_peak_drift_control/RESULT_ZH.md)

Valencia 七景的对应原始回波均未能匿名实读。缩到覆盖水听器的官方局部突发后，三景与 4 个不同的民用声学窗重叠。波兰 VTS 当前公开港务目录不能补全 44A7 的同期独立全船参照。正式面积仍为 0 km²。 [Valencia 匿名与时钟核查](portia_valencia_all_iw_sources/RESULT_ZH.md) · [北欧与物理读数](west_rd_reciprocal_peak_phase_evidence/RESULT_ZH.md)

Ballard 同一过闸运行参照下，Sentinel-1C 同次聚焦 VV、VH 各解码 625 个闸站邻窗像元。NOAA 2026 日目录实读 181 天仅到六月末，目标日公开对象 404；当地已查摄像无同期核验帧。未取得同次原始回波，正式面积仍为 0 km²。 [聚焦瓦片](ballard_lock_coincident_grd_tiles/RESULT_ZH.md) · [AIS 和摄像核对](ballard_lock_independent_visibility/RESULT_ZH.md)

原生 RD 同频重叠减邻域的附加筛查未通过七月保船减非船门，晚日保持 136 艘、427 条计费和 189 条明确非船。相同晚日删量的半 PRF 对照在 0.10 档保住原船并去掉更多明确非船。该诊断未参与选点，正式整景仍未评分。 [真实回波对照](west_native_flank_spectral_specificity/RESULT_ZH.md)

新增两个独立同期证据。西雅图闸室作业实录给出一个有驳船的过闸区间，同次 IW2 突发落在区间内；Valencia 七个名义母时窗与 28 个民用标注声学窗重叠。西雅图对应源和 Valencia 最强同期母景的测试入口未取得匿名原始回波。正式评分面积仍为 0 km²。 [西雅图](ballard_lock_operational_native_candidate/RESULT_ZH.md) · [Valencia](portia_valencia_public_raw_admission/RESULT_ZH.md)

纯 RD 136／427 历史点的 189 条明确非船中， 至少 188 条的参考有人工来源，至少 187 条在五个关联半径内保持非船。实测 VH 有 188 条。即便 237 条未关联全视为不同真船，历史计费查准上界 66.25%；已知非船和重复超过面积预算。正式仍未评分。 [身份分层与数据边界](west_rd_confirmed_nonship_evidence_bounds/RESULT_ZH.md)

舟山、泰晤士和 Solent 的三个民用独立观测与现有 145 个公开 IW 原始母景无同时空候选。泰晤士匿名实读并核了 24 个标签文件、351 行，材料未给这批标签绝对 UTC 或完整核验水域。本轮正式面积仍为 0 km²。 [三源查询与实读](civil_lidar_rfinject_admission/RESULT_ZH.md)

纯 RD 双侧模板用最多 64 脉冲、峰门保留原窗，逐报警复现历史 136／427。双侧有效输入脉冲减 47.0%，两分支合计减 23.6%，未实测延迟或回波读量节省。加拿大 Amundsen 实测导航扫描 145 个公开母景，挪威 2BCB 精确核对 ICES 实测和 NorVTS 公开事件，均未新增同期场内船位。正式面积仍为 0 km²。 [窗长实测](west_branch_specific_native_apertures/RESULT_ZH.md) · [逐秒导航](amundsen_second_navigation_iw_roster/RESULT_ZH.md) · [挪威航管及拖采](norway_2bcb_ices_norvts_independent_join/RESULT_ZH.md)

Hovden 固定航标附近实读同期 VV/VH 两极化科学像元。比水对照最强峰，目标邻域 VH/VV 高 6.02/7.35 dB；比陆对照最强峰分别低 4.64、高 4.44 dB。背景和极化会改变固定位置相对亮度，尚未确认独立散射体，正式整景仍未评分。 [两极化水陆观察](norway_2bcb_hovden_focused_controls/RESULT_ZH.md)

2BCB 养殖调查的历史聚焦定位程序将影像行数当作海面高度，局部取样中心偏移约 19.02 km。已修复并实读校正像元，原 +3.79/+7.54 dB 替换为 +9.89/+11.88 dB；原生 RD 未走该函数。 [修正与前后实际回放](norway_2bcb_hovden_focused_controls/HEIGHT_CORRECTION_ZH.md)

Lillevik 相机旧档实际 JPEG 和第 21 组公开原始回波均实读。名义档时晚突发约 46.2 秒，照片缺独立曝光时钟，与第 12 组 LoVe 的朝向控制无交。正式面积仍零。 [另一个原生突发与民用照片](norway_2bcb_lillevik_camera_native_join/RESULT_ZH.md)

挪威 2BCB 七艘 VMS 有真实前后报位，但两边各在 180 秒内的为零。两艘推算落第 12 组，其约一小时端点间隔的同日插值经验只有 58.5% 在 200 米内，未做原生命中判定。 [真实端点与误差](norway_2bcb_vms_bracket_geometry/RESULT_ZH.md)

CSIRO 新航次 BB9E 获得独立 5 秒 GPS 夹逼与同批 GRD 9,409 个有效像元。中心比等面积背景峰中位高 10.01 dB，仍低于最强背景 9.96 dB；匿名 RAW 0 字节，正式未评分。 [新增航次和原始访问](csiro_hobart_additional_ownship/RESULT_ZH.md)

挪威渔业局公开 VMS 实读 3,741,753 行。2BCB 母窗前后各 180 秒有 6 艘，第 12 组有 1 艘但与实测 64 包相差约 2 分 11 秒、距 LoVe 站 47.48 km，精确时窗零记录。VMS 仅覆盖档案所收对象，正式评分面积仍为零。 [公开独立民船记录](norway_2bcb_vms_native_join/RESULT_ZH.md)

2016 建成与 2020 灯扇调整通告给出 Hovden 805100 的相同坐标，实读三部历史文件；同突发内另有 14 个已投运陆上风机位置待作物理对照。 [固定物存在的历史公告](norway_2bcb_hovden_fixed_aids/RESULT_ZH.md)

LoVe 官方站位较整分坐标差约 887 米。第 12 组实测定出站上方 64 脉冲窗口，六种条件的峰均低于同窗最高对照；2016 年建成 Hovden 航标同突发另测 64×183，同样未确认亮点身份。 [精确站位和固定航标](norway_2bcb_love_surface_geometry/RESULT_ZH.md)

CSIRO 另两次 GPS／SLC 夹逼的聚焦实读中，1430 的中心峰相对等面积背景中位仅 +0.47 dB，2E66/D235 同次中心比最高对照高 4.89 dB。背景及亮点身份未核验，正式原生 RD 面积仍为零。 [独立定位的跨景聚焦对照](csiro_cross_take_focused_control/RESULT_ZH.md)

CSIRO 的独立船载 5 秒 GPS 与三次澳洲过境、五个名义母切片匹配，按 UTC 去重 29 条。8603 同批 IW1 的局部时窗由相邻 GPS 夹逼，实读同批聚焦 VH 9,409 个像元。局部未定标功率对比 11.068 dB，尚未作亮点身份匹配。原始回波匿名 0 字节，正式面积仍为零。 [三次真实船载定位及近窗](csiro_public_ownship_iw_admission/RESULT_ZH.md)

挪威 2BCB LoVe 站匹配一物理 IW3 突发。第 12 组真实首包与官方突发相差 9 μs，实读 657,906 B 压缩回波并计算 16×512 原生 RD。站位目前只建立名义足迹对应，LoVe 与 SmartBay 均未取得同期可读声学文件，正式仍未评分。 [原位突发和声学范围](norway_2bcb_love_acoustic_admission/RESULT_ZH.md)

PANGAEA 三艘新增科研船的 21 张导航表实际读取 109,512 条位置。12 条近时均景外，54 条景内最接近也距过境 5.19 天。荷兰 Pelagia 公开站位未增加同期船位，独立整景未评分。 [科研船实测位置核查](pangaea_large_research_vessel_native_join/RESULT_ZH.md)

纯 RD 同一波形最多 64 脉冲时双侧仍 136／430，旧两门联合变为 135／426。最多 32 脉冲联合变 98／404，沿用原阈会少 38 艘。要求最长与短窗同时支持复现 136／427，正式整景仍未评分。 [同源窗长消融](west_pooled_ridge_nested_aperture/RESULT_ZH.md)

三组公开海事数据实读。新加坡重建 18 景官方 Sentinel‑1 身份，15 景候选均无匿名 RAW 同次；DARTIS 的 1,063 个 IW 产品无同条带且标签是油膜；MaCVi 船摄有 1,136 个实船框，公开帧索引缺 UTC/GNSS。独立工程评分保持未评分。 [元数据复接及船框范围](dartis_macvi_acquisition_label_join/RESULT_ZH.md)

巴斯海峡 2025 年 10 月官方 PDF 记载 512,595 条逐船报位及 15 分钟抽稀。与 5A44 名义足迹约 44,325 km² 几何相交，并实际读到同批次聚焦 VH 的 TIFF 首段。实际 AIS 行及可用原始回波未获得，正式评分面积未增加。 [巴斯海峡证据与名义范围](amsa_bass_strait_subarea_admission/RESULT_ZH.md)

在同一批 592 个原生波形候选上，同侧、异侧和功率平衡控制均未通过七月保船减报门。原合并近轨联合点 136／427 精确复现。中心分支多去 1 条明确非船并漏 1 艘原船。 [同侧近轨实测](west_directional_flank_holdout/RESULT_ZH.md)

HAXR 的真实岸基雷达和 AIS 可匿名取得，但公开索引缺采集日和绝对站心坐标，15 个候选 RAW 均不覆盖汉堡港宽框。另三个民用参考未找到现有匿名 RAW 时空匹配。 [HAXR 时钟与足迹](haxr_utc_native_iw_admission/RESULT_ZH.md)

澳大利亚 Port Phillip 查询锚点的三个 2025 年 10 月 RAW 母景中，5A44 名义采集期间有一条民船 AIS 实报。全月 1,473,761 条民船记录的同船相邻间隔最短一小时，无法用作过境双侧连续见证。三个原始档案均无匿名回波，独立评分面积仍为零。 [澳大利亚逐船实读与原始回波访问](aodn_amsa_australasia_iw_admission/RESULT_ZH.md)

比雷埃夫斯覆盖图层与时段内五个公开 RFInject 精确母景无交集，CEDA 四天 540 个归档不含对应的两片或同 datatake 切片。瑞典 SHARK 实读 13,400 行和 103 个时空采样点，三景无同日采样，第四景所查月档为空。独立评分面积未增加。 [比雷埃夫斯其他档案](harbor_piraeus_public_raw_catalogue/RESULT_ZH.md) · [瑞典船载采样](smhi_ship_sample_native_join/RESULT_ZH.md)

西非纯 RD 的七月双侧门保持 136 艘并把固定名单计费从 439 降至 430，与原峰门联合为 136／427。联合比原峰门再少的五条均未关联。三个早期名册未重现旧全谱的四艘错删，双侧也未减少已知非船。历史计费查准 24.16%，正式独立整景仍未评分。 [纯 RD 跨半窗同条件复算](west_adaptive_two_flank_transfer/RESULT_ZH.md)

比雷埃夫斯改用与主要港区突发完整同时间窗的 12 月 3 日相邻 RAW。两次主突发的局部空间和时间内实读 10／4 个直接报告的 AIS 键，中心两侧各 30 秒实报 29／24 个，完整月表 CRC 验证通过。匿名 RAW 仍无回波，独立评分面积仍为零。 [突发级时间与实际报位](harbor_piraeus_burst_pairing/RESULT_ZH.md)

丹麦 44A7 扩查四个光学卫星仪器及公开宇航员摄影，无同期候选。共同试阅中两处船状标记均为邻片且关联 AIS，同母 103D 未新增无 AIS 船舶参照。 [公开目录及盲阅复算](baltic_44a7_independent_optical_support/RESULT_ZH.md)

三景同轨 VH 在西非 39 条缺测报警中复现五景同轨门。保住原 133 艘，计费 207→189，明确非船 29→26，实际公开读取从 167.77 MB 降到 110.61 MB。两景的进一步减报均为未关联，独立评分仍为零。 [三景与两景实读](west_mixed_three_look_replay/RESULT_ZH.md)

拉布拉多两个真实 RAW 母景的 NAPL 与 SGBAirPhotos 近时及整日查询共八次均返回零。当地公开历史航片曝光时钟及缩略图已实际读取。 [加拿大航空档核验](labrador_eodms_aerial_admission/RESULT_ZH.md)

已复核当前研究成效。154 幅配对支持共享斜距表征，丹麦实测筛查保留原 AIS 关联，西非历史混合诊断达到 132 艘／177 条计费，仍余 25 条明确非船。预训练和蒸馏有局部排序收益，独立整景正式评分面积仍为零。 [成效、训练对照和验收差距](RD_EFFECTIVENESS_20261207_ZH.md)

比雷埃夫斯完成 2019-12 作者 AIS 全月表流读和 CRC。两个不同真实 IW RAW 母采集时窗内有 49／34 个独立报位键，中心前后各 30 秒有 31／26 个双侧实报。ASF 与 CDSE 精确产品均无匿名回波，仍缺有效 RD 覆盖及全船核验。 [两次同海域实报](harbor_piraeus_brest_actual_ais_admission/RESULT_ZH.md)

39 条严格 32×17 缺测报警全部获得五期 VH。缺测域同轨固定物硬门保住原 133 艘并将计费 207→189、明确非船 29→26。与已测域短谱事后等删组合为 132／177／25，固定平均组合 132／181／25。正式独立评分为零。 [缺测域实际重匹配](west_mixed_cross_track_missing_32/RESULT_ZH.md)

HELCOM 匿名实读 2,247 条 2019–2024 海事事故；同名义日 133 对、前后一天 373 对均无事故点在对应的 145 个 RAW 足迹。四种时区解释有 7 对钟点命中、空间交为零。 [独立事故时钟核查](helcom_casualty_native_join/RESULT_ZH.md)

法国 OpenSpot 开放 1.5 m 全色目录实读 1,718 图幅，与 5 个 RFInject 候选母景有 634 对正面积交，但同日为零。CAB1 最近实际光学图幅晚 116 日，已从匿名档案实取浏览图头部。 [实拍日和范围核查](rfinject_openspot_france_admission/RESULT_ZH.md)

短谱两路撤回并集 23 个位置经真实五视图重读。三段短谱与真实异轨只共同去掉 2 条未关联，重配仍 133／205／29，旋转与固定平均交集均为空。按原角色后验并集同时触及八月和九月各 1 艘已匹配船。本轮正式面积仍为零。 [逐报警交集](west_mixed_cross_track_short_overlap/RESULT_ZH.md)

CorpsCam 的 36 个实际站点部署地域与 145 个 RFInject 匿名 IW 母景未得交集，实读 JPEG 和原始包头作两边访问对照。Labuan 两处示意地块在 3AED 同次名义突发范围，实解 146,373 个复值，公开报道中的船事件比过境早约 40.1 小时，仍无同时真值。 [相机反向筛查](rfinject_corpscam_inverse_admission/RESULT_ZH.md) · [Labuan 实际事件时钟](borneo_3aed_labuan_actual_vessel_clock/RESULT_ZH.md)

西非 39 条严格 32×17 缺测报警中，由实测边际可推出 35–39 条具五视图支持，包括全部 3 条明确非船。原异轨有限降分在这 39 条上不能去明确非船。硬门至少触及 2 条明确非船，可能涉及 0–5 艘原匹配船，联合重配待实测。 [缺测域的已有观测界](west_mixed_existing_complement_bounds/RESULT_ZH.md)

Lynnhaven Inlet 岸基正射有 61 日实际档案与 IW L0 目录在 180 秒内，最近 45.015511 秒。三景实读正射水域约 0.718–0.742 km²，三个匿名档案请求均无波形，独立评分未增加。 [民用航道时空与档案](lynnhaven_corpscam_iw_admission/RESULT_ZH.md)

Kapisillit 已实读 68 分钟后 DMI 官方冰图与五个局部 SIGRID‑3 冰多边形，三个港图点及邻点未落入已读冰区。局部水位实测与同期公开逐船均未获得，正式面积为零。 [格陵兰海冰与观测时钟](greenland_f263_kapisillit_reference_window/RESULT_ZH.md)

西非同一混合母点的七族 357 个历史实测分支复算。保留至少 132 艘时最低 195 条计费，早期固定最低 199 条，均余 28 条明确非船和 1 条重复。即暂免全部未关联，预算至多 3 条的已测诊断最高 115／165。 [跨族联合核算](west_mixed_empirical_operating_frontier/RESULT_ZH.md)

OpenSAR 作者留出 4681 的 11 艘船、16 个明确非船实测对象重新应用四档高保留率阈。在两个相邻中心共 72 个点均未排除明确非船。95% 目标的真相位单长窗在两中心均漏同一船，其他点保留全部船。 [对象窗独立拒识复核](opensar_test_selective_phase/RESULT_ZH.md)

对 347 条同源长短窗共同可测西非报警，以八景折外 99% 已知船保留率先锁一致性撤回。真实相位保住 133 艘但仍为 207 条计费。63 项回放中 24 项保住至少 132 艘，均未去掉任何明确非船，最少计费 206。 [一致性与高召回对照](west_mixed_aperture_selective_confirmation/RESULT_ZH.md)

格陵兰 F263 同次 IW1 HH 第 3 组实际读出 64 个连续脉冲、230,208 个复值和 64×226 RD。Kapisillit 港图三处名义模型可共窗，加入 ±0.05° 指向扰动后共窗最差 −4.97 dB，且没有同期船舶查全。 [原始 HH 与港区几何](greenland_f263_kapisillit_native_support/RESULT_ZH.md)

Fishers Island MPA Watch 作者报告实读 50 次岸基巡查的起止钟与船事活动，两年 62 条 IW Level-0 目录产品只有 6 条同当地日，最近与巡查仍相隔 7,837.404 秒。正式评分面积零。 [岸基巡查时钟](fishers_mpa_watch_native_admission/RESULT_ZH.md)

实读西非九月港务局锚地、IMO 当月事件与船期媒体档。现行锚地涵盖 156 条未关联中的 1 条和 2 艘已匹配船，同面积移位未关联不减。13 条当月媒体文件没有船期，IMO 唯一当月尼日利亚事件早两天且位于有效搜索外。新增身份、正式面积均为零。 [航海参考验证](west_september_nautical_reference/RESULT_ZH.md)

Fishers Island 航空调查公开 30.469625 km² 范围和 1,551 条可见船记录，7 月 30 日两次 IW Level-0 目录过境覆盖全域。公开船表仅有日期，三个切片在 CDSE、ASF 的匿名范围请求均无原始波形。 [真实档案与时间核对](fishers_aerial_2017_native_admission/RESULT_ZH.md)

已冻结的九列相位头在独立 4681 的 11 船／16 非船实测对象上检验。64 脉冲两中心均比功率少误判 2 个明确非船，保持命中总数，船身份各换 1 个；查准 39.13%／41.67%，AUROC 未升。72 条账本对照通过，正式海面未评分。 [外部对象窗复验](opensar_test_aperture_phase_transport/RESULT_ZH.md)

西非同源九列 64 脉冲覆盖 331 条，含 25 条明确非船。共同域完整 64 的冻结相位门为 111／177／22，截成 8 为 107／161／21。等删 5% 时完整 64 少 1 艘且多 2 条明确非船。357 条最长实测窗的条件下仍无冻结或等量点达到召回，正式未评分。 [同裁片长短窗对照](west_mixed_aperture_phase_transport/RESULT_ZH.md)

8×9 复相位闭合的 357 条共同实测固定门，将历史 133 艘／207 条计费变为 106／158，少 8 条明确非船且失 27 艘已匹配船。与亮度同日等删 5% 为 125／198，已知非船少 1 条。所有冻结或定额分支都未达历史召回门槛，正式评分仍无。 [相位闭合三臂](west_mixed_8x9_phase_closure/RESULT_ZH.md)

GEBCO 对设施外 ETOPO 浅水的 17 条明确非船全部给出同一浅水带。10 条是间接来源，7 条是光学测深；仅凭浅水且间接来源的条件还会覆盖 10 艘已匹配船。九月未关联浅水标签随产品变化，身份未更新。 [测深来源核对](west_mixed_bathymetry_provenance/RESULT_ZH.md)

丹麦 VDS2RAW 的 166 个人工标注图索引均缺采集 UTC。八日实读 GeoTIFF 代表与同年 5 个可读 IW 母景的 40 次空间比较均不相交。服务限流后其余 158 幅未逐幅核查，正式面积零。 [有界光学准入核查](vds2raw_danish_optical_iw_admission/RESULT_ZH.md)

父级 SAFE 内真实 8×9 矩形原位覆盖西非 355／359 个历史候选，前后各一脉冲并集达 357／359，含全 29 条明确非船。使用事后身份的完美删除只剩 2 条未关联，实际冻结点仍为 133 艘和 207 条计费；独立评分面积不变。 [短窗覆盖与计费下界](west_mixed_nested_window_oracle/RESULT_ZH.md)

新增实读西格陵兰 F263 一块公开 IW HH 原始回波，345,990 字节解码 234,314 个有效复样本。哥本哈根发布的 Kapisillit 岸边点在名义足迹内。爱尔兰和瑞典公开船载导航未在所查母景上形成同期同海域证据，独立可评分面积未增加。 [格陵兰及船载档](greenland_f263_civil_navigation_screen/RESULT_ZH.md)

西非原位 32×17 实测覆盖 320／359，较 64×33 新增 31 条，含 7 个已知非船。冻结平均门只作用于这 31 条时为 132 艘、199 条计费、28 条已知非船。该范围等量删 20% 时，亮度、三段与时间平均均为 133／202／28，三段去除的是九月一条，而两对照均去除八月一条。36 项独立聚合核验通过，正式独立面积仍为零。 [短窗三臂对照](west_mixed_32x17_spectral/RESULT_ZH.md)

墨西哥湾 194 个标签 GRD 母产品与 145 个公开 RFInject 母切片无同采集时间交集，最近同数据带切片相隔 321 秒；五个同期官方 ZIP 无匿名科学字节。ESA 样本桶实际实读 SLC 档头且未列 L0，Kattegat 49 个公开模型输出母景同公开 RAW 零重合。独立评分面积未增加。 [墨西哥湾](gulf_ship_grd_rfinject_exact_admission/RESULT_ZH.md) · [ESA 样本桶](esa_eof_sample_bucket_iw_raw_boundary/RESULT_ZH.md) · [Kattegat](kattegat_public_reference_raw_join/RESULT_ZH.md)

西非九月 5 条已确认非船缺 128×33 的首因均为作者裁片聚焦行边缘，64 仍有 2 条行边缘和 3 条 SAFE 父掩膜限制，原位 32×17 实测补足 3 条支持。阈下补检的等量对照中，亮度、错频及移位同样补到原 1 艘，无法归因三段或同址护带。 [缺测成因](west_mixed_spectral_support_causes/RESULT_ZH.md) · [补检控制](west_mixed_narrow_joint_controls/RESULT_ZH.md)

西非阈下 0.25 分带的 310 条候选均获实测 64×33。已锁功率护带加入 227 条后保住原 133 艘并多检 1 艘，计费由 207 增到 432。等量原分从同一候选池补船 0 艘，计费 434。挪威同日港调只有预计时刻与港点，未增加独立评分水域。 [窄带补检与归因](west_mixed_narrow_guard/RESULT_ZH.md) · [官方同日港调](norway_06685c_safeseanet_port_clock/RESULT_ZH.md)

西非同一批 359 条报警真实 64 脉冲窗覆盖由 232 增到 289 条，新增 57 条中有 3 条明确非船。共同支持固定点 64 为 115／188／27，128 为 116／190／25；只在新增覆盖上再用短窗固定门，原工作点变为 128／202／29。正式独立海面未评分。 [短长窗与六十项对照复核](west_mixed_short_spectral/RESULT_ZH.md)

西非 359 条已出报警在 200 m 图内保全原身份时最多关联原 133 艘。加入原阈下 0.25 的 310 条有宽松本地 128×33 读取支持的候选，可多匹配 1 艘。全数进场计费由 207 增到 515，另行选择高质量子集的结果未测。 [候选容量与全量计费](west_mixed_canonical_recall_capacity/RESULT_ZH.md)

独立挪威 06685C 复读 179 个原始 VH 块，核对 4 艘船的 5 次观测和 29 处航标的 31 次观测。居中 128 脉冲无对象通过既有严格静态相干支持，局部亮度排序也未改善。航标为独立位置旁证，新增工程面积零。 [独立地区实测](norway_06685c_local_aperture_128_dual_reference/RESULT_ZH.md)

三段谱形通过按母景剔除两评价采集的西非回放。严格的真实 128×33 共同支撑为 232／359 条，八景冻结三段不移频为 116 艘、190 条计费、25 已知非船，亮度为 115／193／28，原混合点为 133／207／29。正式整景仍未评分。 [按采集拟合及全部重新匹配](west_mixed_spectral_frozen/RESULT_ZH.md)

西非 133／207 固定历史混合点实测 488 个公开 VH 裁片成员。340／359 条报警有实测 32 或 64 脉冲，相关共同门只有 131 条。近侧相对多普勒固定门从 133／207 变为 91／168，仅去 3 条已知非船；等删量未胜远侧控制。 [原生短窗、计费闭合与限制](west_mixed_relative_doppler/RESULT_ZH.md)

OpenSAR 作者留出 4681 的 45 幅公开实测裁片，三段不移频模型复原至原指纹。两个固定窗均由亮度 6／11 艘提高至 10／11，分别维持 11 和 10 个已知非船误判。新增 23 幅只有 2 个合格已知非船，无新增船或正式整景面积。 [固定模型与局部验证](opensar_test_frozen_spectral_readout/RESULT_ZH.md)

波兰四港公开进出港档的 10 份 CSV 实读末段，记录最晚到 2020 年，早于现有 115F 和 44A7／103D 原生回波采集。现场同期清单和可评分水域新增零。 [档案实读](polish_port_historical_csv_time_screen/RESULT_ZH.md)

OpenSAR 作者测试归档在额外 94.501 MiB 的实读预算内共解码 45 个完整裁片，均为 4681／IW1。固定目录无单裁片索引，已抽样的内部压缩段无可跳读帧起点，另两个母景的回波未读到。 [压缩与读取回执](opensar_test_archive_seek_admission/RESULT_ZH.md)

西非两次历史过境 359 条报警均完成同次 VH 高阶配对实测。二三阶真实方向和旋转各去 3 条明确非船，真向少 18 艘、旋转少 10 艘。共支撑官方 σ⁰ 校准后方向优劣仍相同；新增整景评分为零。 [功率读数、控制和复算](west_mixed_high_order_azimuth_power/RESULT_ZH.md)

OpenSAR 公开留出同一采集的 11 个船和 14 个明确非船局部窗实读固定频谱能量比，两个相邻名义中心 AUC 0.4351／0.4091。四个错位全部可测的 6＋6 个对象里，扣背景后各只多排对 2 对。两次网络复算逐字节一致，整景仍未评分。 [留出局部特征对照](opensar_test_vh_prefix_local_contrast/RESULT_ZH.md)

西非 133／207 固定混合点跨轨实读完成，355／359 条报警满足共同观测。异轨有限降分得 132／197，29 条明确非船全部保留。硬筛虽去 16 条明确非船，但少 13 艘。原生裁片高阶方向仅共同覆盖 9／29 条明确非船，同次聚焦图注记有更宽几何覆盖，实际高阶读数待完成。正式独立整景未评分。 [跨轨实测和独立验算](west_mixed_exact_cross_track_replay/RESULT_ZH.md) · [高阶方位覆盖](west_mixed_high_order_azimuth_support/RESULT_ZH.md)

OpenSAR Insight 作者留出测试的公开距压档案首次在 48 MiB 前缀实解码 22 个 VH 复数裁片，均来自 4681 的 IW1；11 艘船和 14 个明确非船名义中心有真实 64×33 支持。前缀局部实验无独立多普勒真值，正式整景新增零。 [公开留出复数和匿名回执](opensar_test_vh_prefix_rd/RESULT_ZH.md)

黄海 3244 的 531.75 km² 已有原生 RD 实扫。韩国海洋水产部可匿名读取的 AIS 附件 55 条均出自 2022 年 1 月 1 日，与 3244 原采集相差至少 16 天，同期船舶及正式评分水域新增均为零。 [匿名实读和比例核查](korea_public_ais_3244_admission/RESULT_ZH.md)

NOAA 肯奈六个 UTC 日的 19 段航拍共 59,545 个位置索引，六日同域官方 IW RAW 目录均为零；扩大日期的同区正对照有 5 景。该分支未增加可独立评分的海面。 [航拍与雷达目录](noaa_shorezone_kenai_native_iw/RESULT_ZH.md)

西非 133／207 混合工作点逐字节重放。晚日 359 条去重报警有 349 条落在旧影像测量键范围，涵盖 133 条船匹配及 29 条明确非船。旧功率临时数组已清理，新跨轨诊断已保存，影像瓦片尚未实读。 [重放及测量状态](west_mixed_exact_cross_track_replay/RESULT_ZH.md)

西非历史混合点的 133 艘距 80% 召回下限只多 1 艘。同一面积最多容纳 3 条额外；仅 29 条明确非船已有每千平方公里 9.04 条。丹麦减报与定位收益继续按稀疏 AIS 参照报告，独立整景验收未评分。 [成效与差距](RD_EFFECTIVENESS_20261207_ZH.md)

西班牙 Langosteira 港 21 艘船的 304 个小时泊位记录与 92 个同域 Sentinel‑1 IW RAW 核对。2021‑12‑01 两个切片处于同一匿名船和泊位的相邻时标内，确切时间和时区待核，两件科学档均匿名 401。新增正式海域零。 [港口实测入场](langosteira_moored_ship_raw_admission/RESULT_ZH.md)

1406／2020 原版 PDF 图例已重新渲染核对，形状与最浅深度未知的 K28 一致，另标 PA。通告未提供过境时水面暴露状态。 [原图例](west_ukho_wreck_1406_admission/CHART_SYMBOL_ZH.md)

南非 SARmaps 交互地图原始源产品元数据实读并连接 1,598 条记录，25 个母产品中 22 个 Sentinel-1 全为 EW，其余 3 个 RADARSAT-2。作者公开下载档只有 README，无新 IW 评分。 [模式实读](sarmaps_za_mode_admission/RESULT_ZH.md)

Escravos 1406 沉船位九月 120 m 上的原位 RD 仅胜过 7 个同覆盖位移对照中的 3 个。独立公开 VH 精确实读 17,658,211 B，三组同轨重复均无 8 dB 加 20 m 共址，旧最近提议两日相隔 216.33 m。未将报警归到通告沉船，新增可评分海域零。 [实测明细](west_ukho_wreck_1406_measured_echo/RESULT_ZH.md)

西非 133／207 固定混合点重建，明确非船 29 条中设施 50 米内 11、外 18。外层 17 条为 −25 至 0 m，原位同支撑浅水筛查删 8 非船也丢 40 艘，东西移位丢 41／38 艘且均删 8 非船，三臂皆未通过七月阈值。另 1406／2020 沉船通告的两个历史日最近提议均超过 100 米，未确定物源。 [地形对照](west_mixed_bathymetry_recheck/RESULT_ZH.md) · [通告入场](west_ukho_wreck_1406_admission/RESULT_ZH.md)

8E49 已经从世界银行公开镜像读取 VIIRS DNB 同名义覆盖的辐亮度和标记，共 663,161 B。名义海面 51,636 格中有效 3,376 格，全属白天，48,260 格无数据。船灯与同期船舶真值未得。 [像元复查](viirs_public_nightlight_pixel_followup/RESULT_ZH.md) · [NOAA镜像覆盖](rfinject_viirs_dnb_nominal_admission/NOAA_NODD_ZH.md)

两条 VIIRS 夜光名义交会的精确 NetCDF 路径均匿名跳转后 401，OPeNDAP 描述请求终点是登录 HTML，实际科学像元仍未取得。 [实际读取状态](rfinject_viirs_dnb_nominal_admission/DATA_ACCESS_ZH.md)

三套 NASA VIIRS DNB 的 109 次公开涉海范围查询获得两条新名义交会。2BCB 整个 RAW 窗在 NOAA20 定位条带目录包络内，8E49 后 14 秒进入 Suomi NPP 目录包络。逐行采集时刻、辐亮像元与船身份未核，新增正式海域零。 [目录新交会](rfinject_viirs_dnb_nominal_admission/RESULT_ZH.md)

西非同一短 VH 共同支持下，连续块跨半窗删样在七月允许损失 0／1／2 个船身份均无可启用阈值，晚日保持 136／447。按原分同支持，允许 2 艘损失档晚日 136／437，少 10 未关联、明确非船仍 197。交错和仅功率晩日少留真船，新增正式海域为零。 [实测删样对照](west_rd_pulse_block_rejection/RESULT_ZH.md)

NASA ASF 的 ALOS‑2 ScanSAR 公共目录与现有 43 个 RFInject 名义涉海母景逐景查 ±180 秒，共 43 次成功和零候选。已知数据的同期正对照返回预期产品，任务前负对照返回零。无新增可评分海域。 [目录核查](rfinject_alos2_scansar_joint_admission/RESULT_ZH.md)

四次历史采集的实际提议中心复查，斜距重定位由一个 64 脉冲段选位置、另一个独立段读分。在最近提议共有 101 船、34 明确非船时，固定原位为 94／26，跨半窗为 85／25。同检 81 艘的明确非船 17→21，反向对照为 16。最高原分提议同检 80 艘时 16→23，反向为 15。训练为零，正式新增海域为零。 [重定位及对照](native_rd_cross_half_recenter/RESULT_ZH.md)

JRC 127 个 AIS 关联船舶的尺寸实测论文，可追溯五件原版 IW GRDH 及其中四件覆盖的八个 RAW。八个 RAW ZIP 匿名请求均 401，公开资料缺实际逐船与完整海域清单，无新正式海域。 [历史配对准入](jrc_ais_size_raw_screen/RESULT_ZH.md)

三段不重叠局部 RD 的验证对照重新读两次作者验证母景的 87 船、111 明确非船共同 128×33 窗。固定阈值由亮度 75 船／88 非船改善到真实几何补偿 77／83。跨组 AUC 0.618→0.579，等召回 70 艘时的非船为 83→81，反号为 79。几何对齐的稳定区分收益尚无证据，新增正式海域 0 km²。 [模型与冻结对照](rd_disjoint_spectral_rank/RESULT_ZH.md)

丹麦大贝尔特 01CF 整片名义时间内核对两个公开岸相机共七个文件时刻，实读六个有船框的标签和一个空表。与既有三帧区域审阅采用不同时间范围，真实曝光时间待核。VV／VH 六个 DAT 均匿名 401，正式海域仍为零。 [独立档案实读](great_belt_01cf_dual_camera_admission/RESULT_ZH.md)

公开 train／val 前缀已实解码 4 个 RAW、26 个距压复数成员。作者两次验证母景的全部 311 个 VH 裁片复算，船／明确非船 127／157 个去重中心中，104／128 有严格 64×33 支持。同母景同波束的原位亮度 AUC 0.606，四错位均有支持的同对减背景降至 0.578。全量验证 XML 的慢时及距离索引另核；新增正式海域 0 km²。 [复数实读、几何和负结果](opensar_public_signal_prefix/RESULT_ZH.md) · [验证 XML](opensar_val_coordinate_audit/RESULT_ZH.md) · [ISS 高光谱同期复查](rfinject_iss_hsi_catalogue_join/RESULT_ZH.md)

OpenSAR Insight 三套发布分区共核对 4,047 个裁片，3 个测试母景与训练和验证分离。全测试标签覆盖的名义海面为 13,026.519 km²，可见性筛选覆盖 1,337.772 km²。作者的测试 RAW 和距压复数归档均完成匿名范围实读及 TAR 前缀校验，整景匿名入口尚未交付测量数据。新增正式可评分海域 0 km²。 [分区与档案核验](opensar_full_split_end_to_end_admission/RESULT_ZH.md)

新增核对 HRSID 全部 5,604 条标签和 400 张背景索引，S1B 来源为 S3，缺逐母景标识；UEIKAP 的 162 个光学母产品、SpaceNet 6、WaterScenes、SeaDronesSee、Seatizen 的可核记录均未构成新同期真值。S1C／D 无压缩档案附录的 65 景中 IW 为 0，CDSE 匿名目录拒绝访问。 [HRSID](hrs_ship_label_provenance/RESULT_ZH.md) · [光学产品](spacenet6_ueikap_rfinject_admission/RESULT_ZH.md) · [水面航摄与标注](rfinject_public_maritime_annotation_metadata/RESULT_ZH.md) · [无压缩波形](esa_s1cd_uncompressed_mode_admission/RESULT_ZH.md)

芬兰 EB0C 两个完整 IW2 组复读 187 个公开对象，复现 278.625 km² 内原 222／169 条。新增的有日期芬兰固定航标中 5 个落入实扫，同组同窗 200 m 原位／向西／向东为 1／1／0。近邻不能确认散射身份，正式评分面积未增加。 [同窗实测对照](finland_eb0c_fixed_aid_alerts/RESULT_ZH.md)

同期 GOES‑16 实读证实 ADC5 与 C426 两次公开原始民用母景在近夜间或夜间，云况可复查，红光没有形成船舶真值。长滩旧固定 z≥4 的 3 条真实 RD 报警复读真实回波后均未与所查历史固定设施关联，真实及错频分支都出现聚焦近邻亮点。新增正式评分为零。 [GOES 实读](rfinject_goes16_optical_clock/RESULT_ZH.md) · [长滩固定阈](long_beach_feb02_fixed_alarm_chart_join/RESULT_ZH.md)

5996 的独立核验筹备中，公开 ASF 名义几何给出原地理窗同形 IW3 组的最宽面积 5,978.75 km²。若两条近邻报警最终证为误报，两次单侧 95% 上界所需 6,295.79 km²，即使纳入同母剩余三组也至少缺 317.04 km²，现有正式验收仍无分母。 [面积界](baltic_5996_false_alarm_certification_frontier/RESULT_ZH.md)

真实回波斜距空间相位实验在 3244 的 15 个风机处做固定训练及留一校准。换到 3AED 的 4 处海图设施及两个无共享脉冲的窗系列，真实相位、错相位和仅幅度臂在原阈均无设施通过，排序汇总也相同。实读 10,195,396 字节并逐字节独立复算，正式计分不变。 [跨景实测](fixed_echo_spatial_phase_transfer/RESULT_ZH.md)

西非 133／207 的固定设施双证据边界显示，局部相干与真实两期亮峰可共同覆盖 5–8 条明确非船，反射对照 0–3，七月两臂均无减量。丹麦两组实扫区未发现所查在役风机或固定海洋站登记邻近，过境期间两张 OPERA 合成在两组名义足迹无数值反射率。无新增可评分船或海域。 [西非双证据](west_mixed133_two_key_gate_bounds/RESULT_ZH.md) · [天气雷达](baltic_44a7_opera_weather/RESULT_ZH.md) · [固定物目录](baltic_44a7_dea_fixed_register/RESULT_ZH.md)

丹麦 44A7 第 4 组复读原 78 个真实回波对象。保留原波束时，103D 共同区域无可换原起点，固定两个检测臂为 56／35 条且摘要相同。波束放宽分支增加 24.0216 km² 字面重合并改变报警量，该区域无严格 AIS 参考。新增正式评分面积仍为零。 [实测换窗](baltic_44a7_focus_window_detector/RESULT_ZH.md) · [实测成效汇总](RD_EFFECTIVENESS_20261207_ZH.md)

丹麦 44A7／103D 在实测 178.2361 km² 的空间交集上遍历原 −6 dB 波束条件下的 126,949 个合格格窗，未取得字面零多普勒重合。邻景 E717 的真实 RAW 是 A86F，匿名请求未得到回波。西非另一个公开民用船舶记录早于目标过境约 48 小时。三项新增可评分面积均为零。 [格窗复算](baltic_44a7_focus_retimed_geometry/RESULT_ZH.md) · [A86F 官方档案](baltic_a86f_e717_archive_admission/RESULT_ZH.md) · [西非同期参照核验](west_september_car_cmems_archive/RESULT_ZH.md)

丹麦 44A7 组4与同母 103D 的实测聚焦共同 IW3 支撑 178.2361 km²，整体组包时钟对照 50.2302 km²，所选64脉冲窗的字面零多普勒时钟重合为零。邻母 E717 有窄时钟交集，仍缺逐像元真实照射谱系。人工及正式计分未开始。 [几何与光时分项](baltic_44a7_measured_focused_lineage/RESULT_ZH.md)

西非九月身份未核 156 条全在现有设施 50 m 邻域外，按实际日海面归一，27.33→63.95 条／千 km²，约 2.34 倍。九月母景实际光学足迹、近时验潮和港口日表均无足以归因的同期逐船证据。 [分日归一与公开核查](west_september_unknown_external_intake/RESULT_ZH.md)

安纳巴两次错频反算点由两景原始历史光学小窗复查。正向候选到历史北防波堤固定边界为 32–40 m，负向候选为 322–325 m。两者图面中心均水侧；历史影像无法核实过境占用。 [两期日期和匿名距离](annaba_473c_optical_water_context/RESULT_ZH.md)

安纳巴正向错频的静止解在同次 E297 的三窗口、两近远配准下均有高于九海侧对照的 VV／VH 尾部强度。11×11 第90分位 +9.02／+4.74 dB；负向静止解分别 −1.31／+0.42 dB 无类似响应。未归因、未评分。 [同次聚焦复读](annaba_473c_peak_focused_transfer/RESULT_ZH.md)

NOAA SOCAT 新核15个公开原始母景的时间和空间，无同域同期船载点。44A7 近时有 30 条区域船载实测，但距母片至少 111.2 km；同日仍未进入母片。无新增评分。 [独立真观测核查](44a7_socat_civil_utc/RESULT_ZH.md)

西非混合 133／207 的公开分角账本证明，仅在设施 50 m 内追加旧局部相干，历史最多按实测交叉可去 8 明确非船与 1 未关联，得反事实 133／198。七月没有减量；放宽至全域则少两艘，131／165 低于召回门槛。 [交叉量及范围](west_mixed133_overlap_counterfactual/RESULT_ZH.md)

44A7 离线盲审全部 226 张图与 132 个源格复验，图像候选覆盖 603.963125 km²；已核专业读者、正式导出及双盲已阅面积都为 0。合成双阅能拒绝错原生窗的一对表观对应，先前视觉模型结果继续单列。 [实查和盲审执行](baltic_44a7_professional_adjudication_dry_run/RESULT_ZH.md)

安纳巴南堤两次错频重复读数在同一静止、单频率分支内反算后分别距原参照约 519／612 m，两反算解释相隔 1.13 km。两个时钟、三高度及量化四角均不覆盖南堤 100 m。峰的实际身份仍未知。 [公开几何复算](annaba_473c_residual_peak_geolocation/RESULT_ZH.md)

安纳巴 473C 的两张平台同日照片经 EXIF 排除同期，IMF 当天只有日级靠泊记录，母域当日 NOAA 漂流档无观测。公开验潮未交付过境水位，OSMC 未获得有效数据。无新增评分。 [公开时钟核查](annaba_473c_external_maritime_clock/RESULT_ZH.md)

iVision-MRSSD 经 DataONE 找到 Harvard 实际匿名归档，用 2.75 MB 公开区间复核完整 23,180 个普通成员目录。无源景映射，复查 34 个可实读 Sentinel JPEG 元数据段也未发现完整产品号；未检查的压缩图保留未知。 [归档与裁片核查](ivision_archive_source_provenance/RESULT_ZH.md)

NOAA 2025 三个科研航次实读核查四个公开原始场景。4BEE 一条科学仪器定位恰在 32 秒采集窗内，仍距母片约 6,256 km，四景均无同期同域。复核 44A7 去重条件面积，正式误报仍无可评分分母。 [航次与面积审计](reverse_0315161_false_alarm_audit/RESULT_ZH.md)

安纳巴两套时钟的中央原位亮峰在两侧独立脉冲未同时过九对照。南堤正、负两频偏各有一组在两侧保持原固定格，对应最强侧读数达 20.50 dB。已逐字节独立复读，峰归属与正式评分不变。 [相邻脉冲复算](annaba_473c_native_wrong_bin_repeat/RESULT_ZH.md)

NOAA 公共商船科研 GPS 与中美洲 8693 原生窗前后 ±180 秒有 2 条报位，均距名义足迹约 2,838 km。当日反向目录查零件，邻日对照有 2 件。iVision 官方记录未取得十景完备产品号，交集保留未知。 [时空负对照](noaa_0315137_8693_science_clock/RESULT_ZH.md) · [iVision 目录结果](embed2scale_rfinject_annotation_join/ivision_access.json)

Embed2Scale 的 2,010 条人工核验单船元数据及两列公开标签完整实读，与 145 个公开 RFInject RAW 名义足迹的点和船框相交均为零。最近时差 3,613 秒，两个公开日期口径也无时空重合。 [完整联表](embed2scale_rfinject_annotation_join/RESULT_ZH.md)

安纳巴 E297 在和原生完全同一组 11 地面中心补读 VH。11×11 两堤第 90 分位振幅仍列九对照之上，反差由原 VV 8.95／10.38 dB 到同极化 VH 4.98／2.77 dB。与原生诊断的孔径、统计量仍分别记录。 [双极化匹配实测](annaba_473c_dualpol_grd/RESULT_ZH.md)

安纳巴同极化真实嵌套 64／128／256 脉冲及等脉冲分段功率已独立复读，256 脉冲粗格南堤多 1 次超过九对照，细格未重复，南堤等宽错频峰在各孔径持续。未改变正式检测评分。 [等支撑孔径对照](annaba_473c_native_aperture_control/RESULT_ZH.md)

LS‑SSDD 直布罗陀第 15 景同次 RAW 8D3A 在 NASA、CODE-DE 和 CDSE 官方目录均可核，实际匿名测量请求分别返回 403／401／401。xView3 可识别的 200 个验证及公开榜单场景均已查同次源。无新增评分。 [机构实测](ls_ssdd_gibraltar_institutional_routes/RESULT_ZH.md)

安纳巴 473C 第 25 组用 18 个公开清洁 VH 对象复查九海侧对照和两处防波堤。两个时钟在主读数下精确预测 0／3 与 0／3、局部峰 1／3 与 0／3，南堤错频一次反差达 18.10 dB。两次独立复算逐字节，未新增正式评分。 [真实原生与错频实测](annaba_473c_native_jetty_controls/RESULT_ZH.md)

安纳巴 E297 同次 VV 聚焦图的 11×11 窗口中，两处历史防波堤的第 90 分位振幅分别高出九个等支撑海侧对照中位值 8.95 和 10.38 dB。7／17 像元和两种位置解均保留局部排名。 [同次聚焦实读](annaba_473c_grd_fixed_check/RESULT_ZH.md)

DSSDD BA1E 在相同五个校准裁片、相同四个连续参数下消融固定行阶跃，五个可匹配留验的残差中位数 419.3→22.6 m，另一个未匹配。同次三段 RAW 的六个 VV／VH RFInject 目录前缀为空，通过已知公开产品正对照。 [等校准与精确原始目录](dssdd_equal_calibration_20261207/RESULT_ZH.md)

安纳巴 473C 公共母景新增两处历史民用防波堤邻域，经雷达日前后实际光学小窗证实。精确同次 E297 聚焦图 VV 和注释匿名区间响应已核验。单塔真值、同次散射和正式水域未评分。 [固定非船入口](annaba_473c_historical_fixed_reference/RESULT_ZH.md)

波兰 5996 第 31 组在原 1,576.75 km² 条件水面复现 6 条固定告警。两条有日期固定基础近邻在两个时钟下的峰均隔预测零频一格，严格静态门为 0／2，放宽又触及身份待核 3／4。正式整域误报仍未评分。 [真实拆窗与双复核](baltic_5996_fixed_alarm_phase_split/RESULT_ZH.md)

SARFish 三分区 753 个 GRD／SLC 对与 145 个匿名 RFInject RAW 零同次匹配，补齐先前未核的 603 个训练及验证产品。OSSDD ZIP64 目录及元数据限量实读，未发现公共原产品号或精确时钟字段。暂无新增可评分面积。 [全分区与匿名元数据](sarfish_ossdd_full_scope/RESULT_ZH.md)

DSSDD BA1E 用公开轨道与五个裁片固定共用几何，修正大裁块首个行边界。另六个裁片有五个双极化留验通过，其残差中位 712.2→22.6 m；另一个未匹配。Level-0 未实读，暂无新增 RD 评分面积。 [轨道配准和留验](dssdd_third_geo_control/RESULT_ZH.md)

Kattegat／Hesselø 与 Kriegers Flak II 的 9 个剩余公开航摄日全部实读，17 件同日同区 IW RAW 无一进入 ±180 秒同期参照。13 份即使放宽两小时仍超限，另外四份由官方调查表的明确 UTC 排除，最近 226 秒。新增正式评分为零。 [实测时钟](rfinject_danish_additional_clock/RESULT_ZH.md)

丹麦固定报警的聚焦等面积错位检验共同可测 63／101 条。150 m 半径双极化原位在 5 条可比 AIS 关联上均胜两侧，但 6 dB 门只保住 1 条。58 条未关联有 21 条原位也胜两侧，身份及正式整域仍未评分。 [等面积与独立复算](baltic_44a7_focus_shift_control/RESULT_ZH.md)

墨西哥湾 SPLASH 两个近时独立船载 X 波段文件已匿名实读。一个原点在 B6A3 母片内，内部时标在雷达结束后 182.228 秒，曝光区间未确认；两件卫星 RAW 匿名请求返回 401。无新增评分。 [原始档案与实测](splash_nonais_reference/RESULT_ZH.md)

DSSDD BA1E 的两张裁片在同次公开双极化 RTC 找到相距约 17 km 的局部地理对应，遮盖作者船框后的留验相关为 0.320–0.378，八个异地对照为 −0.029–0.039。局部仿射跨裁片偏差 185–540 m，整景坐标与正式 RD 真值未建立。 [局部对应](dssdd_crop_geo_tiepoints/RESULT_ZH.md)

截至 12 月 7 日的核验汇总覆盖丹麦真实原生报警减量与定位、西非历史的纯 RD 和混合锁点，以及配对蒸馏与训练长度的受控结果。历史混合误报仍超预算，独立整海域待正式评分。 [当前成效](RD_EFFECTIVENESS_20261207_ZH.md)

丹麦 41 个实际数字航测日与 145 个公开 RFInject 母景没有同日同域候选。另核官方新 RAW 目录和 Bornholm 128 份相机关联 GPS，即使扩宽时钟两小时，公开可配相机的最短雷达时差仍为 39 分 18 秒。 [航摄时间实读](rfinject_danish_digital_ecology_aerial/RESULT_ZH.md)

丹麦 603.963125 km² 的专业双人全域离线工具已实测，精确有效掩膜和 226 张原图逐项核验。浏览、草稿、越界阻断与两份结果复核均可离线。当前无人类正式判读回执。 [离线工具与校准](baltic_44a7_offline_blind_review/RESULT_ZH.md)

DSSDD BA1E 的 138 个有来源裁片可还原作者处理栅格内的相对位置，9 组真实 RGB 重叠逐像素相同；另实读 27 个原 SLC burst 目录及同次匿名 RTC 小窗。作者栅格到地理的控制点仍缺。 [裁片和配对几何](dssdd_crop_geometry/RESULT_ZH.md)

丹麦 101／101 条固定 RD 报警均取得准确双极聚焦中心和同域背景环。6 个匹配 AIS 的中心共同反差中位 −1.63 dB，95 个未关联为 −0.79 dB。两档 6／10 dB 无阳性，未改变报警类别或正式盲验。 [双极化反差](baltic_44a7_focused_alarm_audit/RESULT_ZH.md)

DSSDD 全部 2,472 个公开标注 XML 中追溯 50 个 SLC，三件裁片最多的母景在 ASF 和 Copernicus 有同次 RAW，匿名波形仍要求认证。已公开 RFInject 无同次匹配。 [四来源实查](sar_ship_public_source_lineage/RESULT_ZH.md)

丹麦试阅 200 m 三方复核得到 3 条对应同一同组同窗 AIS 与 RD 的聚焦标记，其中 2 条为两位共同判船状。当前结论为点级空间对应，独立整域仍未评分。 [同一三方复核](baltic_44a7_paired_reader_pilot/RESULT_ZH.md)

丹麦聚焦图两次分开的模型试阅共同覆盖 148.1370 km²。50 m 内配对 10 个图像标记，2 个同时判船状。两两空间检查中在 200 m 有 2 处各自接近原生报警和严格 AIS，是否为同一三方对应另行核验。 [试阅汇总](baltic_44a7_paired_reader_pilot/RESULT_ZH.md)

丹麦实扫海面的同轨 103D 和 E717 聚焦 VV／VH 有效像元实读合计 603.9631 km²，占条件海面 99.90%。已建独立判读的本地影像与空白表；E717 由同轨 A86F 原始切片生产，实际照射一致性和独立目标仍需核。 [图件与来源](baltic_44a7_focused_blind_corpus/RESULT_ZH.md)

CNES VENµS 151 次曝光范围请求均成功返回零项。Planet Tanager 23 对同日候选均无足迹交集。Ancona 新找到八个真正的 20 cm 航摄图幅，但公开记录仍缺逐图曝光时刻。 [独立光学路径](rfinject_geodes_venus_and_planet_tanager/RESULT_ZH.md)

11 份 ICES 同期水声月档支持邻域实际监测。最接近的现行站号在波罗的海 5996 第 31 组名义足迹外 2.406 km，单通道平均无可定位的逐船参考。 [水声时空核实](baltic_independent_ices_noise/RESULT_ZH.md)

丹麦 44A7 联合回放保留原 101 条报警及同组同窗规则。归一化频距盒中心在 200／240 m 均配对 6 条同次 AIS，原格心为 2／4，零速精轨为 3／6。第 4 组原未配对的唯一民船进入匹配，95 条报警身份仍未定。 [实际定位对照](baltic_44a7_two_group_native_location/RESULT_ZH.md)

ESA 另一公开入口实读内陆 IW 样例双极化的 10 个完整包。OSSDD 当前发布版四个可核母产品前缀跨训练与测试，本项目实际选用的 14 个源产品均排除这四个。未新增海事工程入场。 [样例与来源隔离](esa_mpc_raw_samples_admission/RESULT_ZH.md)

丹麦 44A7 实读 117 个回波块，在旧 101 条联合报警中，单侧源复距压旁瓣的 3／6 dB 两档均未剔除报警，240 m 保留同 4 条严格 AIS 配对，97 条报警身份未定。 [单侧旁瓣实测](baltic_44a7_chirp_sidelobe_control/RESULT_ZH.md)

CONAE 实采目录对 E642、44A7、5996 共 9 次核查全成功，近时无候选。同日的两次 SAOCOM 成像相隔至少 26 分钟，海面交集为零。公开人工和自动标注入口也未新增正式参照。 [跨频与船标核查](rfinject_adriatic_crossband_and_human_labels/RESULT_ZH.md)

Ancona E642 已完整独立复读原 AIS 档案和六块回波，几何锁与配对输出均逐字节复现。报位窗同频反差约 −5.3 dB，水面对照约 +0.9 dB。过境实位和正式评分依然缺证据。 [配对复读](ancona_e642_paired_transport_replay/RESULT_ZH.md)

145 个 RFInject 母景与 DLR TerraSAR-X SUPERSITES 时空联查全部成功，无近时同地候选。NOAA 航摄 12 对同日候选与对应官方事件地理范围均分离，另有 15 个预航摄目录缺具体日。 [新公开目录核查](rfinject_terrasar_noaa_flight_admission/RESULT_ZH.md)

波罗的海 5996 两个 MPC 公开重发档的 IW3 扫速完全相同，生产版三路目录仍未命中，3,153.75 km² 实扫的绝对照射仍待核。长滩 Umbra 用两版 USCG 和 NOAA 验证两处共同搜索水域的固定航标，未增加独立船舶分母。 [方位版本](baltic_5996_aux_ins_archive_check/RESULT_ZH.md) · [长滩民用背景](long_beach_independent_chart_scope/RESULT_ZH.md)

Ancona E642 两次独立从公开源复读同一六块回波，拼接字节摘要一致，重现 64×1,105 原生 RD。地理对应、AIS 和一对一反差没有纳入本次复读，独立整域仍未评分。 [回波复读](ancona_e642_public_echo_replay/RESULT_ZH.md)

Ancona E642 的近时报位在独立海深图纳入一对一条件测量，已取得六块原始回波和 64×1,105 原生 RD。该报位同频对比约 −5.3 dB，唯一匹配水面对照约 +0.9 dB，身份未确认。 [近时原生实测](ancona_e642_native_tight_window/RESULT_ZH.md)

RFInject 145 个普通母景新增 EnMAP、NASA、Carbon Mapper 和 INPE 同期查询共 526 个，全为成功无元数据候选。岸基、卫星观测与真实搜索水域仍需匹配。 [公开新目录](rfinject_new_optical_flightline_admission/RESULT_ZH.md)

Ancona 唯一近时报位位于突发前 4.914 秒。假设传输时标加 5 秒可进入官方突发，只有接收端时间、当前船台注册与相隔 360 秒的两端点读数，仍缺采集日时钟及民船类型核验。 [独立时钟复核](ancona_reference_clock_support/RESULT_ZH.md)

全谱门迁移到三个早期历史采集时，142 艘已知船中去掉 4 艘，54 个明确非船无减量。旧峰门逐项复现，保住 142 艘并去掉 1 个明确非船。 [原阈迁移](west_early_full_spectrum_guard/RESULT_ZH.md)

外侧轨全谱门锁后，晚日 132／165 艘、410 次计费。与旧峰门取任一拒警为 132／408，九月损失 4 艘，旧保全点 136／432 仍单列。 [实测全谱](west_adaptive_full_spectrum_guard/RESULT_ZH.md)

首次读取独立 Ancona 岸基站 E642 同日位置。母景包头时窗有两条报位，但对 37 个实际包头关联组逐突发严格空间时刻相交为 0；一个组 ±30 秒内有两条，最近距边界 4.914 秒。 [同次岸基档案](ancona_e642_terrestrial_ais/RESULT_ZH.md)

巴塞罗那民用水声观测站存在同日官方 IW 649D 名义覆盖。公开样例未证实同时，匿名 Level‑0 响应停在 401。NTNU UTC 时标五个样本实际可读，两个采集日无同地 IW RAW。 [独立非 AIS 入场](nonais_harbor_archive_admission/RESULT_ZH.md)

丹麦十月 14 艘历史民船的同距率对照中，移动与静止的理论四窗差一半低于 0.658 Hz，实际同孔径半窗峰差中位 50.78 Hz；14 艘均有超出各自信号跨度的差值。 [原生定位可测性](october_quarter_residual_resolution/RESULT_ZH.md)

同频侧轨原封阈迁移到三个早期母采集的 196 条实测名册读数。真斜与反斜都保住 142／142 艘，各只去掉 1／54 个明确非船。 [早期迁移](west_early_native_guard_ridge/RESULT_ZH.md)

两次历史开发的同频侧轨门保住原 136／165 艘，计费 439→432，其中少 4 次明确非船、3 次未关联。反斜率臂有相同计数，等删控制不支持斜率独立收益。 [锁定回放](west_adaptive_guard_ridge_prediction/RESULT_ZH.md)

西非两次历史同测仅 328.92 km²，共同范围的 90 次明确非船及 33 次未关联即使全部完美扣除，仍保留 316 次计费。新实读民用导航档案未新增明确非船归属。 [双日实测与公开参照](west_retained_public_nonship_admission/RESULT_ZH.md)

希腊 R-BAD 港口记录的 7 个实际原生会话与名义重合的可公开 RFInject 过境错开两年以上。EOPF 实读目录的 5 个 Sentinel-1 集合没有 Level-0；公开渡轮位置清单也没有时间交集。 [独立档案入场](rbad_eopf_independent_admission/RESULT_ZH.md)

同对象有序蒸馏完成 103 等效轮及独立复算。已定位历史窗同检 96 艘时，有序、乱序、均值分别误判 24、28、27 个明确非船，固定护带误判 12 个。冻结点未达联合门槛。 [同长度蒸馏](native_rd_range_order_control_103/RESULT_ZH.md)

三种自适应实测短窗复中心覆盖 592／594 条晚日报警。七月未获兼顾原船及明确非船的有效阈，晚日冻结仍为 136／165 艘及 439 次计费额外。 [稳健滤波试验](west_adaptive_complex_robust_location/RESULT_ZH.md)

按 ESA 公开实跑长度匹配的排序头对照已完成。103 等效轮为每臂每种子 717 步，历史晚日冻结点仍是 136／165 艘、538 次计费额外，与 100／300／500 轮相同。 [同长度对照](west_rd_equal_103_epochs/RESULT_ZH.md)

ESA OpenSAR Insight 学生的实际训练记录为 103 轮，八项验证指标匹配第 73 轮。正式对照分别记 103／300／500 等效轮及实际更新。独立整域验收仍未评分。 [公开权重核验](esa_opensar_student_training_trace/RESULT_ZH.md)

格丁尼亚 115F 实读实测 64×2,581 VV，档案及乘客旁证确认航次到港。站址同频约 +10.5 dB，邻水约 +10.3 dB，时刻船体位置及回波身份未确证，独立整域无新评分。 [泊位读数](gdynia_115f_cruise_call_native/RESULT_ZH.md)

Ålesund 新公开高频民用 AIS 日档已实际和六个同日 Sentinel-1 IW 母景相交。8AD9 名义足迹内最近报告距过境 44 秒，接收站未同步且官方匿名 RAW 请求返回 401。没有取得正式可评分水域。 [挪威日档](alesund_2020_native_clock_admission/RESULT_ZH.md)

136／439 历史保留报警的几何与实读覆盖审计完成。五档半径 191 个明确非船恒定。范围限定在 128×33 时完美筛查仍残留 94 次，按实测缩至 8 脉冲时覆盖 592／594，完美筛查的反事实剩 2 次。没有新增准确率或正式评分。 [实读审计](west_retained_alarm_audit/RESULT_ZH.md)

单格复斜距曲率七月减少 3 次计费但冻结晚日损失 13 艘，召回 74.55%。保留父历史点 136／439。已登记剩余报警的几何与实测孔径审计。 [真实曲率](west_native_range_curvature/RESULT_ZH.md) · [剩余报警预案](west_retained_alarm_audit/PROTOCOL_ZH.md)

NOAA 船载热盐六个名单核读，八个过境均无支持 ±180 s 的母景内直接报位。威尔士一艘渡轮的 10 分钟插值进 G25 名义突发，夹持约 399／201 s，实际波形搜索格覆盖未知。 [民船档案](sumd_civil_trajectory_admission/RESULT_ZH.md)

爱尔兰 D3C7 两处官方波况时序均夹持实际过境窗。实读 12 块，共 2,337,185 B，两组各 64×2,581 原生 RD。名义站址读数受原点影响，尚无实位或独立回波归属，工程评分未变。 [爱尔兰实测](ireland_d3c7_wave_buoy_native/RESULT_ZH.md)

原样迁移七月右侧提前错时门，5 月 11 日和 14 日各损失 2 个原本已关联的船，三早期母采集合计只减 2 个明确非船。原四时块门损失 9 个船且减去相同两非船。保住 136 艘的历史读数限定八、九月；正式未评分。 [早期跨景复核](west_quarter_early_transport/RESULT_ZH.md)

在具有错时护带的历史 136／439 继承点上，奇偶交错、成对交错、连续分半与全窗四臂未获得七月门，晚日船和计费均保持。八、九月的区分能力方向反转。早期名册另登记固定错时门迁移。 [等样本时间对照](west_interleaved_native_look/RESULT_ZH.md) · [早期迁移预案](west_quarter_early_transport/PROTOCOL_ZH.md)

威尔士 82C1 新实测两组连续各 64 脉冲。11 块公开回波 2,194,360 B，两个名义波浪浮标站比同频背景约 +2.14 至 +2.27 dB。固定响应受距离原点影响，Scarweather 部分近水对照更强。无独立回波归属和整域评分。 [双站原生实测](wales_82c1_wavenet_native_control/RESULT_ZH.md)

英国 BODC 的公开 OG1 镜像三个早期部署均在威尔士 82C1 和英吉利海峡 CAB1 之前结束。两景前后各 24 小时无档内定位候选，保留为时间覆盖限制。 [档案回查](bodc_og1_celtic_channel_admission/RESULT_ZH.md)

西非对称侧带复积的四臂七月无合格门，历史晚日均维持 136／446。Scripps 与 Argo 九个已实测 IW 母景均无 180 秒内满足规则的近表面非船定位，未产生评分。 [侧带对照](west_rd_mirror_product/RESULT_ZH.md) · [漂流参照](svp_argo_native_reference_admission/RESULT_ZH.md)

双侧同一时块门在七月不具启用资格。预设错时对照在两历史晚日保住原 136 艘、计费 446→439，明确非船 197→193。另一侧错时未通过七月。正式独立整域未评分。 [双护带对照](west_quarter_splitguard_consensus/RESULT_ZH.md)

同链 300 等效轮蒸馏完成前 30 轮损失权重预热的配对测试。用 137 个拟合对象、每臂每种子 1,713 步，历史已定位窗同检 96 艘时明确非船 23→28，固定功率护带为 12。冻结点同址多检 1 艘且明确非船仍为 37。独立整域仍未评分。 [训练结果](native_rd_distillation_warmup/RESULT_ZH.md) · [公开训练配置](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)


Cardiff 独立日级港务参照和 82C1 IW3 第 3 组首次实读 64 脉冲。两块公共波形 663,568 B，固定水点零多普勒晚于公开组末约0.48秒。日期档不能定位过境船体，地面比对未达评分资格，保持正式未评分。 [实测回执](cardiff_82c1_berth_witness/RESULT_ZH.md)



联合长窗保护在七月未启用。但晚日回看 3 dB 保护恢复四时块门唯一漏船，136／435、188明确非船；等补数短窗同结果，不能把差异归于孔径。原强纯RD 136／446和正式未评分状态保持。 [条件保护实测](west_guard_block_long_protection/RESULT_ZH.md)



登记把 128 脉冲护带用于先前四时块门拟删除报警的保护，和短孔径同支持对照。与旧开发结果分开，七月锁后再回放晚日，不改变正式评分。 [预登记](west_guard_block_long_protection/PROTOCOL_ZH.md)



按护带变化停用四个时块之一，七月冻结 6 dB。两次晚日 136／446→135／431，少9明确非船和6未关联，漏1艘九月船。等删17条时真实块优于两个错时及全窗分支，但其他力度不一致。保136身份的主线不变，正式未评分。 [四时块实测](west_quarter_guard_exchange/RESULT_ZH.md)



NOAA OMAO 两艘民用科研船精确逐秒定位与 Savannah 和 Houston 的三个名义 IW 母片交会。各母片时窗有 32 条实际定位，均距相应母片数百千米以上，不计作独立同期目标。 [逐秒导航核验](noaa_daily_gga_public_iw_admission/RESULT_ZH.md)



西非冻结告警有 497／602 条实读 128×33 VH，完整回退再补 103 条。12 个只用128或最长至128／64的池化门均未通过七月保船和减非船约束，晚日仍 136／165 艘、446 次计费。 [长窗护带](west_long_aperture_physical_guard/RESULT_ZH.md)



NOAA Okeanos EX1605L3 匿名读导航档及 9 个有效 UTC 航迹样本。正式航期的两个官方目录在含关岛及北马里亚纳的限制海域均为零 IW 原始场，次季同域正对照有两个过境。没有新增可评分真值。 [航次核查](noaa_ex1605l3_ship_navigation_raw_admission/RESULT_ZH.md)



登记固定西非全告警的 33 距离列、最长 128 实测脉冲护带，比较 64 上限回退和固定物理多普勒带宽。保留旧候选与身份排序，先用七月锁门。 [预登记](west_long_aperture_physical_guard/PROTOCOL_ZH.md)



相同对象固定物理多普勒池化之后，八脉冲相较128脉冲在事后同96艘多误判16–18个明确非船。原生两类对照的十个锁和结果精确回放。未改原海面评分。 [固定带宽对照](native_rd_equal_object_bandwidth/RESULT_ZH.md)



EVHOE 的公开航迹点进入 82C1 母景但无逐点时钟，实读 156 条 ICES 作业未取得目标日同期记录。SeePerSea 民用视觉／GNSS 小样本实读并核对官方 Sentinel-1 IW 目录，无同期同地母景。两路均未新增可评分独立海域。 [EVHOE](evhoe_civil_navigation_admission/RESULT_ZH.md) · [SeePerSea](seepersea_native_clock_admission/RESULT_ZH.md)



追加登记固定 3／12／48 个 128 点网格频格的实际多普勒池化宽度，重放上轮 306 个实测对象，并核验上轮原生峰与护带阈完全复现。固定物理频宽用于解释短窗效应。 [预登记](native_rd_equal_object_bandwidth/PROTOCOL_ZH.md)



同对象 8／16／32／64／128 脉冲实际训练完成。池化护带在同检 96 艘历史候选窗时的明确非船误判为 30／19／14／15／12，短时宽学习与长度混合未超过护带。另一个使用聚焦共支持掩膜的 RD 派生背景实验 136／446→136／444，有近环及反向同期控制同读数。 [等对象孔径](native_rd_equal_object_aperture/RESULT_ZH.md) · [背景径向对照](west_radial_pedestal_calibration/RESULT_ZH.md)



登记针对同一 128 脉冲母窗的 8／16／32／64／128 脉冲实测裁取，按原母采集划分做 300／500 等效轮分长度和多长度增强，比较固定功率护带。结果限已知位置和历史普通数据。 [预登记](native_rd_equal_object_aperture/PROTOCOL_ZH.md)



Harmaja 精确联结可覆盖岸机名义区域的日间 IW 过境，匿名波形不可取，视频需登录与科研合同。Jarosławiec 公开岸机进入 44A7 IW2 第18组，实查11个历史索引未获目标日。两处均未增加整景真值、净空面积或检测评分。 [Harmaja](harmaja_civil_camera_raw_coverage/RESULT_ZH.md) · [Jarosławiec](civil_shore_camera_new_admission/RESULT_ZH.md)



西非冻结 602 条晚日报警均得到五列实测原生窗口，其中 21 条用八脉冲、六条实际后移一脉冲。196 个早期对象各做 300／500 等效轮，所有 16 档均在七月回退，晚日 136／165 艘、446 次计费不变。 [短窗训练](west_adaptive_short_phase_training/RESULT_ZH.md)



西非以实测 RD 派生双极化功率做阈上／阈下等数替位，沿用聚焦共同支持掩膜，30,426／30,606 候选可读。所有联合尾率控制在七月关闭，两个历史晚日无新匹配船身份。共同候选可替位的几何上界单列。 [实测全候选替位](west_empirical_polarimetric_admission/RESULT_ZH.md)



登记早期独立母采集上的 300／500 等效轮短脉冲训练。用原生距离五列、非重叠八脉冲块构造同步关系，以原信号、错时、仅幅度和功率对照在七月锁阈。八九月仍为开发回放。 [预登记](west_adaptive_short_phase_training/PROTOCOL_ZH.md)



波士顿 MIT Sea Grant 20 段有码头或河港区域的民用船载影像时钟，联结官方九个独立 UTC 日的全部匹配位置产品。9 个官方 Sentinel‑1 IW 原始条目中无 ±180 秒同窗，最近差 17,397.351 秒。第二进程独立复查科学字段一致。 [公开岸近参照](mit_civil_video_level0_join/RESULT_ZH.md)



以 MIT Sea Grant 民用船载近岸视频的公开 UTC 秒为独立入口，登记对已核验 RFInject 清单和官方 Sentinel‑1 IW Level-0 目录做波士顿位置及时序核验。 [预定规则](mit_civil_video_level0_join/PROTOCOL_ZH.md)



已对 145 个有效 RFInject 原始 IW 母景完整检查独立光学近时档案。Sentinel‑2／Landsat、Maxar／Vantor 的 67 个事件集合及 104 个可疑子项，以及五景沿岸 EarthView 和福建手标 14 景，均无可用 ±180 秒同期交集。正式工程真值未新增。 [目录与独立核验](rfinject_full_optical_catalogue_join/RESULT_ZH.md)



西非同步 VV/VH 局部极化协方差白化及等支持控制均未过七月保船规则，晚日为 136／165 艘、446 次计费额外。固定 64×17 支持 481／602，协方差真实臂与对角方差、错时对照相近。 [实测和复跑](west_crosspol_covariance_holdout/RESULT_ZH.md)



西非跨半窗静止线扣除及两路错频、原功率四臂在七月未获启用，晚日均为 136／165 艘、446 次计费额外。相同候选真波形复跑逐字节一致；64 脉冲共测支持内理想删减后仍有 107 次计费。 [实测结果](west_held_stationary_line_residual/RESULT_ZH.md)



黄海 3244 与海峡 CAB1 完整实读时空核对的两份 ICOADS 日档和两星夜光目录。两个原生 RD 实扫均无 ±180 秒的新增明确船报或夜光定位图幅。最近异时记录和受登录限制的目录保留，海面真值仍未补齐。 [独立参照核验](deepowt_cab1_3244_independent_night_marine/RESULT_ZH.md)



登记西非强纯 RD 点的跨半窗静止谱线扣除，用实时 VH 原生窗比较扣线后的保护功率、正负错频和原功率。七月只启用逐日保全原船且减少明确非船的阈值，正式独立采集不评分。 [预登记](west_held_stationary_line_residual/PROTOCOL_ZH.md)



挪威 06685C 原样保留 2,686 条告警，固定地面反演使 120 m 公共参照由 2／4 至 3／4，两档宽半径保持 3／4。所有波形摘要、位置锁和匿名评分复算一致，官方 AIS 响应字节长度与散列有变动。论文工作稿已收入丹麦、挪威和黄海位置对照。独立工程工作点未评分。 [挪威结果](norway_06685c_peak_ground_transfer/RESULT_ZH.md) · [工作稿](paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)



黄海 3244 在全部 590／554／12 条原盲告警上移植固定地面反演。120 m 风机关联由 1／7 至 5／7，200 m 由 6／7 至 7／7。200 m 同时多出三条邻近备选，固定非船的散射归因仍有歧义。 [非船定位检验](deepowt_3244_native_peak_geolocation/RESULT_ZH.md)



训练主表固定 300 等效轮，500 单独重跑。新增核读 DTKDP 150／210 轮、另计 60 轮稀疏训练，以及 YOLO-RC 公开距压慢时间改版的 300 轮配置。两条按处理阶段与证据等级登记。 [训练预算](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)



西非历史目录的候选替位未获七月启用，纯 RD 仍为 136／165 艘、446 次计费额外。单日历史目录为混合输入，晚日 133／165 艘、263 次额外。向外替位事后恢复一艘但增加 100 次额外。丹麦 44A7 定位的五份运行回执已在完整复跑中逐字节复现。 [替位实验](west_history_neighbor_reassignment/RESULT_ZH.md) · [丹麦复跑](baltic_44a7_native_peak_ground_transfer/verification.json)



丹麦 44A7 第 1 组沿用原盲扫 37／29 个告警。固定静止峰位反演的 240 米公开参考匹配均由 4／5 到 5／5，简单的原生距离与频率框中点也为 5／5，并在 200 米两路均为 5／5。空间误差和速度控制按臂保留，独立整景验收未评分。 [定位对照](baltic_44a7_native_peak_ground_transfer/RESULT_ZH.md)


挪威 06685C 两实测原生组迁移既定地面反演，登记 904.875 km² 及原 2,686 盲报警，先全场锁定位再配公众同期船位。 [预案](norway_06685c_peak_ground_transfer/PROTOCOL_ZH.md)

芬兰回放固定原 111／76 个探测后，先锁地面反演，再读唯一外部船位。原格心 776.04 m、频距盒近中心代表 253.10 m、静止精轨反演 68.00 m；原固定 0/1 保留，峰归属未确认。 [地面反演](finland_native_peak_ground_inversion/RESULT_ZH.md)

原生 RD 工作稿新增地面几何遮罩及去重代表格导致的芬兰漏配、法国同口径盲扫、黄海空间归因限制和双频保护对照。 [论文工作稿](paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)

黄海后验 200 m 风机名录排除只删 6 条告警，同频门仍保留 548 条。四组同窗同保护海格的目标／两侧分别关联 3／4／2，地理共现未能单独指认散射体。 [海面镜像对照](deepowt_3244_geographic_reference_diagnostic/RESULT_ZH.md)

已登记芬兰原报警峰的两种无 AIS 地面重定位，阈值、频距峰及报警数量固定，分别核验两传播时钟与速度假设。 [预登记](finland_native_peak_ground_inversion/PROTOCOL_ZH.md)

芬兰唯一同期民船所在等积格的原频距盒上方越阈12.51 dB，地面实际格约123×508 m，最近格心253.10 m。同一原生峰六格共享，去重留存格在776.04 m。盲匹配的漏失由地面表示和去重环节约束，峰身份未核实。 [独立几何与去重](finland_eb0c_partial_reference_diagnosis/RESULT_ZH.md)

黄海与法国真实等距对照按已测三处共同支持锁，只有回退，原风机和水面配对均不变。 [实测构型](native_rd_row_context/RESULT_ZH.md)

芬兰唯一漏船的实际覆盖与频距阈差诊断已冻结方案，并重现此前全部盲报警数，再开启独立 AIS 时钟与运动检查。 [事后诊断方案](finland_eb0c_partial_reference_diagnosis/PROTOCOL_ZH.md)

法国 CAB1 原生 IW3/VH 独立日期盲扫 630.875 km²，基线／同频／错频为 76／75／0 条。五个外部手标水面中的三个实测可用，三种半径均无关联。 [跨场盲扫](cab1_independent_water_blind/RESULT_ZH.md)

西非零附近与离零子带双保护五臂在七月均未选中规则，实际历史点不变。共测 481 条中，固定 0 dB 诊断真实离零臂比只用零频多保 18 条匹配船，也多保 26 条明确非船；等删报警数未提高船舶检出。 [双频带实测](west_dual_lane_range_prominence/RESULT_ZH.md)

同场候选的固定等距邻居及旋转对照另登记在法国 CAB1 的同一真实盲扫范围复算，保留两日期和相同三项规则。 [跨场对照登记](native_rd_row_context/CAB1_PROTOCOL_ZH.md)

法国近海 CAB1 IW3/VH 第 13 组的 630.875 km² 全物理水格、104 个公开对象及固定三臂已经在回波读取前锁定，之后关联外部手标水面。 [跨过径预登记](cab1_independent_water_blind/PROTOCOL_ZH.md) · [入场](cab1_independent_water_blind/prelock.json)

登记固定规则，用原生 RD 告警自身的对称邻居图核查成行固定设施，两个等支撑旋转对照，先封存报警筛查再读身份。 [预登记](native_rd_row_context/PROTOCOL_ZH.md)

三个早期开发母采集 183 个实测窗口的等预算训练已复算，300／500 轮每臂每种子 2,288／3,813 次更新。六臂均未选中七月阈值，原纯 RD 136／446 保持。 [训练结果](west_early_spectrum_transfer/RESULT_ZH.md)

论文结果稿新增固定非船盲扫、静止补偿失败、芬兰实测漏检与两档训练。 [工作稿](paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)

黄海 3244 盲扫两个组共 531.75 km²，基线 590、固定同频门 554、错频 12 条。15 个手标风机中实扫支持 7 个，基线和同频门均在 200／240 m 内关联 6 个，均在 120 m 内关联 1 个；错频均 0。 [黄海盲扫与固定物归因](deepowt_3244_blind_fixed_controls/RESULT_ZH.md)

芬兰 EB0C 截断组实测跨两个物理存储块恢复 64 个连续脉冲。全波形支持域 1,666.75 km² 内一艘同期移动民船在两个时钟和两档时间窗口下均适格，原探测器和固定同频门在 120／200／240 m 均漏检。 [芬兰实测](finland_eb0c_partial_native_blind/RESULT_ZH.md)

静止几何零残频筛查在七月保住 71 艘且少一次明确非船，冻结 6 dB 后晚日损失 7 艘，136／446 变为 129／438，保留原点。 [静止几何](west_stationary_center_coherence/RESULT_ZH.md)

3244 两组在不读取风机事件位置和实测回波前锁定 531.75 km² 支撑域、221 个对象／44,000,685 B，以及三臂盲探测。 [预登记](deepowt_3244_blind_fixed_controls/PROTOCOL_ZH.md) · [范围锁](deepowt_3244_blind_fixed_controls/prelock.json)

早期 300／500 轮训练已验证 183 个真实对象的曝光数，初轮遇到历史代码同名导入，单独进程校验并继续整域回放。 [执行入口](west_early_spectrum_transfer/study.py)

已登记三个普通早期历史日期的 300／500 等效轮等预算训练。真实短窗归一谱形、同频错移与公共功率对照在七月校准，未运行晚日评分。 [登记方案](west_early_spectrum_transfer/PROTOCOL_ZH.md)

芬兰有船的名义足迹复核为 3 艘不同船，两组逐项均为 2 个接触、1 个进入完整内退海格、0 个进入实际波束支撑。固定扫描分母保持零同期参照，定位漏斗没有重读回波。 [分母落点核验](finland_eb0c_fixed_positive_blind/REFERENCE_FUNNEL_ZH.md)

西部黄海同次 3244 原生 IW1/VH 实测建立 15 个手标风机的相干响应，全部在全窗和两半窗高于同支持邻距对照。两个突发 38 个公开对象、7,597,460 B；固定目标先按登记位置定位，未给出盲检测成绩。 [手标设施实测](deepowt_3244_fixed_native_response/RESULT_ZH.md)

芬兰 EB0C 两完整固定突发实际扫 278.625 km²，读取 40,944,346 B 原始公开对象。两臂共域固定门将 222 次报警降到 169 次，收发两个时钟在 15／30 秒均无正式可匹配船位，报警仍待归因。 [实测与同期关联](finland_eb0c_fixed_positive_blind/RESULT_ZH.md)

芬兰 EB0C 按既有参照分组准入两个完整 IW2/VV 组，独立于新波形和单船坐标锁定 278.625 km² 的支持并集及 187 个压缩对象，共 40,944,346 字节。盲扫处理中。 [预登记](finland_eb0c_fixed_positive_blind/PROTOCOL_ZH.md) · [实际入场锁](finland_eb0c_fixed_positive_blind/prelock.json)

真实入射角加权窄 K 门三臂均未过七月逐船规则，晚日冻结留在 136／447。固定 α=4 的回顾诊断同删 26 条时，真实角 136／421，等量统一门 135／422，错址角 134／424；受限于同支撑与历史回顾。 [角度对照](west_incidence_k_guard_transport/RESULT_ZH.md)

原生 RD 论文结果工作稿已补充整谱形状和同期双档 AIS 证据。 [工作稿](paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)

西非真实五列的跨半窗谱形在七月保住 71 艘并减少一次计费。后来固定回放由 136／447 小幅至 136／446，减量只有未关联，197 次明确非船不变。 [跨半窗谱形](west_split_spectrum_affinity/RESULT_ZH.md)

波罗的海 44A7 原盲扫重现 37→29，固定门在 200／240 m 均保留双公开 AIS 接收档共同的一条同期船位，实距 161.32 m，120 m 不匹配。整域工程仍未评分。 [双档关联](baltic_44a7_dual_ais_fixed_score/RESULT_ZH.md)

DeepOWT 的 3244 采集 15 个手标已建风机实际进入两个公开 IW1/VH burst 名义足迹，预列回波不足 13 MB；CAB1 五处水面有一组。入场核验实读原始回波 0 B，实际物理归因待查。 [原生分组入场](deepowt_older_iw_burst_admission/RESULT_ZH.md)

已登记对纯 RD 136／447 点读取真实五列，比较跨半窗整体多普勒谱形、正负移频与等支持缺测。模型未训练，晚日尚未评分。 [预案](west_split_spectrum_affinity/PROTOCOL_ZH.md)

DeepOWT 专家事件与 145 个公开原始 IW 足迹及同次聚焦目录核对，三景共 18 个已建风机和 5 个水面参照。丹麦同景 3 个风机在第 15、18、30、33 组实测支持网格均无命中，报警身份未更新。 [固定设施目录联结](deepowt_native_iw_admission/RESULT_ZH.md)

原生 RD 论文结果措辞已补充同训练预算、历史蒸馏窗负结果、新纯 RD 重访和丹麦同场覆盖，全部保留适用范围。 [工作稿](paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)

西非纯 RD 按日期只使用既有重访回波报警时，原位同支持回放将晚日 447 次额外减至 426，保持 136 艘同一身份。七月两个校准水域不重叠，冻结点仍为 136／447；当前原位共域即使完美筛除也至少保留 371 次。 [重访回放](west_locked_gate_revisit/RESULT_ZH.md)

SAR→原生 RD 学习对照继续以 ESA 距压蒸馏学生的 300 轮为主档，500 等效轮为延长核验，逐臂记录实际更新、初始化、训练时间和选点。另核对最新跨传感器 DDA-SSD 的公开脚本与 ACmixSAR-YOLO11 的分段训练上限。 [训练预算](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)

丹麦 0674B9 IW2 第 15、18 组已复验，原始 RD 同景净增 159.25 km²，七组共 415.75 km²。固定同频门在新两组将 27 条报警降到 13 条，同期 AIS 严格参照为 0，报警保持未决，独立工程验收未评分。 [原生扫描](denmark_0674b9_groups15_18_blind_rd/RESULT_ZH.md)

原生 RD 论文工作稿配套更新如实记录纯 RD 的多窗谱线限制、混合背景 133／207 及两种身份不完整的设施对照。正式独立 Sentinel‑1 仍未评分。[结果措辞](./paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)

西非谱线四日期独立重读逐字节一致。丹麦 0674B9 第 15、18 组在已登记的面积与数据限额内，固定先并集后核对同期参照。[西非](./west_held_multitaper_line/RESULT_ZH.md) · [丹麦](./denmark_0674b9_groups15_18_blind_rd/PROTOCOL_ZH.md)

多窗五列真实原生 VH 覆盖晚日 568／603 报警、184 条明确非船，真实谱线的两个 64 脉冲晚日组 AUROC 低于等支持正交对照。三组冻结原点 136／447。[结果](./west_held_multitaper_line/RESULT_ZH.md)

纯 RD 136／447 原点新增固定 64／32 脉冲谱线留出和控制。阶段只用普通实测候选，先按七月身份保护锁，尚未打晚日分。[方案](./west_held_multitaper_line/PROTOCOL_ZH.md)

近设施两种实测波形与护带重复读取后重现原冻结 133／224 的局部负结果，正式独立验收仍未评分。[报告](./west_facility_held_real_mirror/RESULT_ZH.md)

原位相干覆盖增量复跑重现 133／207，原冻结 133／224 同样逐字节通过。正式整景仍未评分。[实测与复验](./west_coherence_support_release/RESULT_ZH.md)

长滩早晚双窗的共同船位不依赖中央分组。逐窗最大距离及最大一对一的三项合成检查通过；新窗真实 AIS 仍未评分。[附加匹配](./long_beach_feb02_disjoint_support/JOINT_APERTURE_ZH.md)

已成功的始次原位 133／207 与近设施固定负结果仍保留。独立复跑公开目录暂态故障后，以有限次请求恢复。[近设施实测](./west_facility_held_real_mirror/RESULT_ZH.md)

原 133／224 冻结点近设施 18 条中 16 条取得共同实际波形，包括 10／11 明确非船、2／3 已匹配船。原位及镜像触发均为 0。正式整景仍未评分。[实测](./west_facility_held_real_mirror/RESULT_ZH.md)

西非原位地图入场扩展后确认回放 133／207，29 明确非船加 1 重复仍超 3 次面积预算。公开原生独立整景验收保持未评分。[工程表](./ordinary_progress_west_20261206_ZH.md)

长滩原中心及前后两窗通过实际回波复核，真实频率固定阈 3／2／2，跨窗重复零。NOAA 大日档首尾读通但无可用时序索引，窄成员未取得，新窗未评分。[结果](./long_beach_feb02_disjoint_support/RESULT_ZH.md)

西非相干放开原位覆盖的新混合冻结点保持 133／165 艘，计费 207，查准 39.12%、召回 80.61%。明确非船 29、未关联 177、重复 1。地图东移对照 133／212，东移在原实搜水域外，正式独立整景未评分。[新结果](./west_coherence_support_release/RESULT_ZH.md)

四个新 E1 窗重新公开实读得到相同预锁和结果，新增可归因的雷达非船仍为 0。[长窗实测](./adriatic_e1_long_aperture/RESULT_ZH.md)

E1 9 个实际公开回波块，256 脉冲。正号跟踪的绝对中央峰增加 0.292 dB，同时背景增加 0.901 dB。相对环峰仍低于最强偏移与反号，三个分段均未通过归因门。[实测](./adriatic_e1_long_aperture/RESULT_ZH.md)

长滩分离短窗按预定水域支撑入场，先锁告警再读独立公开货船／油轮位置，按新增、原域与跨窗重叠分别核对。[方案](./long_beach_feb02_disjoint_support/PROTOCOL_ZH.md)

设施近邻分支以两个互斥半窗验证跨窗复系数和实测绝对护带，比较实际设施与同距镜像。规则在读取历史晚日之前固定。[方案](./west_facility_held_real_mirror/PROTOCOL_ZH.md)

E1 使用同次 IW2 真实公开短窗向两侧扩展，在原锚点和四个固定水面对照比较有符号及反号。执行前锁定响应相对条件，未开始正式工程计分。[预案](./adriatic_e1_long_aperture/PROTOCOL_ZH.md)

西非长间隔相干冻结点保持原发布的 133／224，登记新增原位观测及等支持东移复核。是否启用先由七月原船身份和计费决定。[规则](./west_coherence_support_release/PROTOCOL_ZH.md)

春季相干 133／224 独立重读复核通过。档案是回顾性辅助，原干涉对逐像元日期未公开。正式独立整景未评分。[复核报告](./west_residual_coherence/RESULT_ZH.md)

春季相干同支持诊断覆盖 252／417 条原报警，固定原计费角色下范围外有 12 明确非船、101 未关联和 1 重复。即使理想清空范围内并为全部未关联补证，已有 13 次非船或重复仍超预算。[工程边界](./ordinary_progress_west_20261206_ZH.md)

工程表更新西非原生 RD 136／447、既有混合 133／264、新相干混合 133／224。新相干剩 30 个明确非船及 1 个重复，即使所有未关联免计仍有 31 次，超 3 次预算。[验收差距](./ordinary_progress_west_20261206_ZH.md)

春季长间隔相干经七月 71 艘身份保护锁定。晚日 133／165 艘、224 次计费，查准 37.25%、召回 80.61%、69.83 次计费每千平方公里；东移为 131／248。原点 133／264。正式独立整景未评分。[新冻结点](./west_residual_coherence/RESULT_ZH.md)

月度水体回放用重新读取的公开瓦片复现当月原位 133／261、前月 133／201，七月保护选回 133／264 的原分支。[复核](./west_monthly_water_control/verification.json)

跨景相位实验两地各第二次实读，先验协议、盲算候选和关联回执逐字节一致。真实校正无新增匹配，未改变预定工程工作点。[挪威复核](./norway_denmark_fractional_phase_gate/norway/verification.json) · [丹麦复核](./norway_denmark_fractional_phase_gate/denmark/verification.json)

西非月度联合判断七月仍少一艘未启用，冻结 133／165 艘、264 次计费。两次历史晚日当月原位／东移均为 133／261，前月为 133／201。九月 78 条当月中心缺观测，正式独立验收未评分。[实测](./west_monthly_water_control/RESULT_ZH.md)

挪威整数相位联合 479 告警，真实亚频格修正 539、反号 254，200 米匹配为 2／2／1。丹麦第 1 组同频 29，整数／真实／反号为 26／28／12，240 米匹配为 4／4／3。第 4 组参照仍 0／1。正式独立验收未评分。[跨景结果](./norway_denmark_fractional_phase_gate/RESULT_ZH.md)

亚得里亚海 E1 锚泊参照在原生静态频点中心比反号低 0.023 dB，中央 3×3 峰值低于四个固定偏移。同次原生和聚焦覆盖均具备，新增可归因雷达非船为 0，正式整景未评分。[实测](./adriatic_e1_buoy_native/RESULT_ZH.md)

挪威与丹麦原频点的亚频格相位修正开始实测。保持原同频背景和覆盖，冻结候选后复配 120／200／240 米参照。正式验收未评分。[方案](./norway_denmark_fractional_phase_gate/PROTOCOL_ZH.md)

固定相干筛预验对西非 34 个明确非船单列油气设施内 14／外 20，亚得里亚海 E1 锚泊监测浮标预验已固定真位置、方向对照及原生支持。正式独立验收未经评分。[相干预案](./west_residual_coherence/PROTOCOL_ZH.md) · [浮标预案](./adriatic_e1_buoy_native/PROTOCOL_ZH.md)

西非同一混合工作点增加 Landsat 月度水体的固定复核。七月需同时保留原船并减少计费才启用，随后保留八、九月诊断，登记时尚未评分。[预案](./west_monthly_water_control/PROTOCOL_ZH.md)

500 等效轮第二次独立执行结束，阈值锁和匿名评分逐字节一致。固定护带仍为这一历史窗同检点的最少明确非船误判，正式独立整景未评分。[独立复核](./native_rd_range_order_control_500/verification.json)

500 等效轮的原生 RD 同对象斜距顺序三臂初次实训完成。三臂同检 96 艘的明确非船误判由 300 档 23／25／28 变为 23／28／24，固定护带保持 12。有序组同采集同子波束 AUROC 对乱序的差缩至 +.008。工程正式独立验收未评分。[续档实测](./native_rd_range_order_control_500/RESULT_ZH.md) · [总预算](./TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)

原生 RD 主档沿用 ESA 同链距压学生的 300 等效轮，真实 Sentinel-1 早一阶段的原始回波研究提供 500 轮参照。12 月 CAPR-Net 与 FSARNet 的可查出版材料仍未给出训练轮数。[对照来源](./TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)

斜距顺序三臂的 500 等效轮方案保留五个拟合母采集、三种子和原教师 180 步，完整拟合每臂每种子 2,855 次更新、68,520 样本槽位。在历史留出前按原规则单独锁阈值。本文档登记时尚待实际评分。[延长档方案](./native_rd_range_order_control_500/STUDY_ZH.md)

西非设施邻域外在两次历史晚日实测发现 82 条未关联报警处于年度陆地类集中区，固定诊断口径保留同一 133 艘。共同可比支撑原位少 69 条、东移少 64 条。七月实测门丢一艘，按预定保护准则冻结 133／264，全部 34 条明确非船继续计费。正式独立验收未评分。[实测与七月锁](./west_outside_oil_worldcover/RESULT_ZH.md)

挪威固定组合从 2,686 个告警减至 479 个并保留 68.80 m 民船匹配。复跑候选锁完全一致，八个分支的匹配记录与摘要一致，AIS 原始响应长度由 8,253 B 变为 8,252 B。[实测](./norway_06685c_civil_fixed_filters/RESULT_ZH.md) · [独立复核](./norway_06685c_civil_fixed_filters/verification.json)

丹麦 44A7 原 206.875 km² 和 29 个固定告警复现。双向留出斜距门 18 个、保留旧 3／4 艘，一个在航船丢失。纯错频对照 27 个并保留四个，严格同相门 2 个并丢掉四个。正式独立验收未评分。 [两次实测复验](baltic_44a7_held_ship_gate/RESULT_ZH.md)

挪威联用 479 个告警，原 68.80 m 已确认民用参照保持；四条 AIS 在 120／200／240 m 匹配 2／2／3。单规则候选摘要逐项复现，第二次关联回放总数相同但整份匿名回执有差异，正在定位。丹麦第 4 组 412.625 km² 几何精确重现，第二套独立档案无新增。正式工程验收未评分。 [挪威](norway_06685c_civil_fixed_filters/RESULT_ZH.md) · [丹麦](baltic_44a7_group4_civil_registry/RESULT_ZH.md)

挪威开始用原实搜水域、波形及四个原判别规则，验证同频背景与同频相干联用能否保持独立船籍核验的一艘船。先复现原已发表的候选摘要再评分，整域正式验收未评分。 [方案](norway_06685c_civil_fixed_filters/PROTOCOL_ZH.md)

挪威 06685C 复算 512 个公开原块、904.875 km² 和 2,686 告警。全表摘要精确重现后重读独立 AIS 与船籍，一艘已知民船在 120／200／240 m 都配到同一报警，68.80 m，120 m 内唯一候选。整域指标未评分。 [民船匹配](norway_06685c_verified_civil_match/RESULT_ZH.md)

挪威用原 512 块普通公开来源开始重建原盲测告警，原范围、阈及摘要精确通过才重读船位。已有四条参照和同年船籍确认的一条候选不提供完整分母。 [原盲锁复配预案](norway_06685c_verified_civil_match/PROTOCOL_ZH.md)

挪威两个固定突发原四条 AIS 参照重现，2024 年官方船籍五条登记中，一条唯一参照匹配水产养殖支持船类型。没有新增轨迹或给既有报警重新赋身份，正式独立验收未评分。 [船籍及海域](norway_06685c_civil_ferrybox_join/RESULT_ZH.md)

西非三种细频或跨半窗残差保护均未经七月启用，所有晚日诊断 132／259，实际冻结 133／264，两次结果逐字节一致。挪威两类船载档案实读 3,509 个同日位置，无新增同期覆盖。正式独立验收未评分。 [实测负结果](west_facility_native_fine_residual/RESULT_ZH.md) · [挪威船载档案](norway_06685c_civil_ferrybox_join/RESULT_ZH.md)

西非 24 个设施近邻全部成对实读原生 VH 波形。两日历史同次真实门 132／259，错频 133／264，七月无计费改善，冻结仍为 133／264。细频和另半孔径设施消除开始回放。西非 ICOADS 341,243 条两日有效记录的对应时空窗没有可用船报。正式独立验收未评分。 [粗频实测](west_facility_current_native_rd/RESULT_ZH.md) · [细频预案](west_facility_native_fine_residual/PROTOCOL_ZH.md) · [完整公开记录](west_icoads_exact_days/RESULT_ZH.md)

婆罗洲 3AED 四个有独立海图的设施与八处海面对照实读 12 原块。两档 32 脉冲留出的相干差 +16.06、+7.47 dB，四个方向全部为正仅 2／4。尚无同次船类对照。西非设施近邻同次复相位实验已按七月和晚日分阶段启动。 [独立设施实测](borneo_fixed_held_phase/RESULT_ZH.md) · [西非预案](west_facility_current_native_rd/PROTOCOL_ZH.md)

500 等效轮独立复训完成，检查全部五折校准、完整拟合、三个对照输入范围与聚合指标。原锁只改折键顺序便精确复现复跑锁字节，原结果只改锁引用便精确复现复跑结果。原冻结科学记录保持完整，正式独立验收仍未评分。 [复训回执](native_rd_offset_robust_500/verification.json)

RD 论文对照工作稿记录同斜距蒸馏的真实候选窗负结果及邻设施船误删，按候选级、历史整域与正式验收区分。正式验收未评分。 [英文稿](paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md)

补齐历史设施观测后，九月同四条报警做同次峰位核查。100 m 盘中仅一艘已有匹配的船具两路完整支持。其 RD 派生峰比原候选中心至少向设施靠近 10 m，固定两路的峰没有分离到 20 m。未把该例与历史同位门删掉的船强行归同。 [峰位核验](west_facility_current_peak_alignment/RESULT_ZH.md)

巴尔的摩官方完整日档重复读，排除事故船后的实测共同域有 2 艘近时参考。原 5 个分支候选及固定阈计数一致，但排名归档的摘要不符，测试十档 ZIP 后仍不符，未进行 50／120 m 匹配。 [回放核验](baltimore_20240328_civil_ais/RESULT_ZH.md)

西非当前工程表逐项对齐 165 个历史船参考与 3,207.8956 km²。最强纯 RD 实际冻结 136／447；早期非船目录的混合冻结 133／264。独立参考局部新增，三个正式确认未评分。 [当前验收差距](ordinary_progress_west_20261206_ZH.md)

两期设施邻域补读恢复九月 4／4 条真实共同支撑，以及七月 1／2。九月同位门删一艘已匹配船和一条明确非船。两晚日历史真实／反射诊断 132／252、133／260，七月无增量，冻结保持 133／264。500 轮复训输出因锁的五折序未固定而逐字节对照失败，稳定排序及等值核验通过合成用例，第三次训练核验执行中。 [覆盖与船损](west_residual_facility_two_keys_recovery/RESULT_ZH.md) · [复训校验实现](native_rd_offset_robust_500/duration.py)

巴尔的摩从官方 NOAA 完整日期流重建 7,691,096 条报告，原双星共同实测 29,061 格的 16.739136 km² 内得到 3 条较紧近时民船参照。完整双星重合 3.54 秒内未记录直接报位，正式独立验收未评分。 [读取范围及源核验](baltimore_20240328_civil_ais/RESULT_ZH.md)

把现有设施邻域与两次早期同位 VH 亮峰结合，八月实测与错位各去掉 10、3 条明确非船。七月和九月共同输入均无，3 艘邻设施船没有通过同口径保护核验，实际冻结混合点保持 133／264。 [两期亮峰](west_residual_facility_two_keys/RESULT_ZH.md)

真实候选的 500 等效轮三臂完成，每臂每种子 2,855 更新。最近组同检 82 艘的明确非船为纯 RD 21、同址 24、乱序 23，护带 16。300 轮同址为 20。500 轮冻结同址 100／34，纯 RD 100／32。四次历史候选窗无整域分母，独立复训核验进行中。 [当前结果](native_rd_offset_robust_500/RESULT_ZH.md)

匿名核查有日期的公开油气目录。50 m 内命中强 RD 加历史目录剩余 34 次明确非船中的 14 次，也覆盖 3 艘已匹配船。七月锁定 20 m 排除晚日 133／264→131／262，低于 132 艘门槛。正式独立验收未评分。 [设施证据](west_residual_reference_subtypes/FACILITY_RESULT_ZH.md)

强 RD 叠加七月锁定的早期非船目录后，已发布的 52 条固定物与跨日非船旁证全部在已剔除集合，剩余 34 条实际明确非船中新增命中零。七月通告门无增量。混合点历史 133／165 艘、264 次计费，正式独立验收未评分。 [旁证覆盖](west_residual_reference_subtypes/RESULT_ZH.md)

威尔士 82C1 扩查 20 处灯标、59 处测绘沉船及海上工程公开目录。实际覆盖内没有可归因的 2020 年同期海面固定物，任何预定范围内的候选与目录距离均超过 500 m。原严格 22.9375 km² 的 6 个候选身份待确认，回波重读复现。 [实际归因核查](wales_82c1_catalog_attribution/RESULT_ZH.md)

偏心增强延至 500 等效轮，测试通过后启动三臂三种子本机训练。保持原 128×33 实测 VH、早期 137 对象及 300 轮的对象与偏移前缀，每臂每种子完整拟合 2,855 次更新。历史真实候选与正式独立验收的结论待各自核验。 [预案](native_rd_offset_robust_500/PROTOCOL_ZH.md)

复核 ESA 同链距压学生 300 轮和 11 月 MEGFNet／FIHL-Net 已发表预算，RD 主表 300 等效轮、500 延长。现有 167 对象排序头每臂每种子 2,088／3,480 次更新，历史冻结两档均为 136／165 艘及 538 次计费。西非双门短窗在 597／603 条真实五列窗上未通过七月保船选点，当前强点保持 136／165 艘及 447 次计费。威尔士严格覆盖 22.9375 km²，6 个候选，灯塔全在突发覆盖外，爱尔兰档案不覆盖同次突发。格丁尼亚两船在港报告缺过境时刻船位。正式独立验收未评分。 [训练预算](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md) · [短窗两级筛选](west_short_empirical_tail/RESULT_ZH.md) · [威尔士新实扫](wales_82c1_blind_water/README_ZH.md) · [档案补查](wales_marine_institute_underway/RESULT_ZH.md) · [格丁尼亚船舶参照](gdynia_2ae9_civil_berth_reference/RESULT_ZH.md)

西非原父级短窗缺测六条在不动地面候选和斜距格的前提下沿慢时间移动一脉冲，VV、VH 各自实测全部补齐，现历史冻结 603 条均有至少真实 8 脉冲支持。全部有支持且无船边的计费警报完美删除的事后结果为 136／165 艘及一次重复。实际 136／165 艘、447 次计费，正式独立验收未评分。 [最后六条真实波形](west_last_short_support/RESULT_ZH.md)

西非父级短窗五列同频斜距实测覆盖 597／603 条历史报警，真实同频门未通过七月保船条件，晚日冻结仍为 136／165 艘、447 次计费。唯一在七月通过的错频门到晚日少 8 次计费也少 1 艘。正式验收未评分。 [父级同频斜距](west_parent_range_compactness/RESULT_ZH.md)

格丁尼亚 2AE9 独立日期在双时钟与三指向的 4.75 km² 条件水域实际盲扫 9→8 告警，移除的一条距已登记固定灯标 250 m 内，真实散射类别与完整船位仍未知。西非跨日共享的无标签分位在三次历史后验预算最多匹配 126 艘，交换景分位参照同为 126 艘；真实局部密度划分被同支撑置换对照超过。正式独立验收未评分。 [格丁尼亚盲扫](gdynia_2ae9_blind_ocean/RESULT_ZH.md) · [西非跨日证书](west_shore_scene_transport/RESULT_ZH.md)

西非父级 SAFE 短窗支持在原地扩大至 597／603 条报警，8 个脉冲的理想剔除在事后同检 132 艘时仍有 5 次计费，实际冻结保持 136／165 艘、447 次。三头各三种子对 186 个真实对象执行每头每种子 2,325 更新和 300 等效轮，跨日风险、汇集与错频分支冻结均为原点。正式独立验收未评分。 [父级短窗](west_short_vh_parent_support/RESULT_ZH.md) · [跨日训练](west_cross_date_phase_guard/RESULT_ZH.md)

西非最长可测的 64／32／16 脉冲在 570／603 条报警上复算双段留出频率。0.10 门槛的真实支路晚日 96 艘、277 次计费；七月不保原身份，所有门关闭，实际冻结点仍为 136／165 艘、447 次计费。两次独立回放逐字节一致，正式验收未评分。 [短窗留出频率](west_adaptive_short_rd/RESULT_ZH.md)

西非短 VH 的 64／32／16 脉冲累计实测 481／534／570 个原报警，在固定高召点的理想剩余计费为 108／62／34 次，三次预算尚未满足，现行评分保持 136／165 艘及 447 次。显式计入重复和原分顺序后，西非历史分层接纳的事后几何与固定匹配证书仍可用 3 次计费达到 132 艘，跨日期共用边界需至少 9 次。GFW 公开 11,965 条标签与 145 个匿名原生母景未得到同时空配对。正式独立验收保持未评分。 [West 短窗覆盖](west_pulse_support_downshift/RESULT_ZH.md) · [历史计费证书](west_shore_operating_witness/RESULT_ZH.md) · [GFW 原始对照](industrial_ship_label_raw_join/RESULT_ZH.md)

丹麦十月 604.5625 km² 双组实扫在固定斜距门后，102 条分组告警跨组去重至 101，重叠域要求共现后为 100。240 m 保留同 4／6 条 AIS 参考和同告警，96 条未关联。西非 64 脉冲短 VH 压限已共测 481／603 条报警，七月各支均不启用，晚日冻结仍为 136／165 艘、447 次计费额外。正式独立验收未评分。 [丹麦跨组](baltic_44a7_cross_group_alarm_union/RESULT_ZH.md) · [西非短脉冲](west_native_pulse_influence/RESULT_ZH.md)

补核波罗的海独立船载站位、岸基事件时钟和港口档案。四个 CTD 航次实读 188 条有效记录，六个官方 L0 足迹内有记录，±180 秒为零。最近的 1C24 时差 270.617 秒，匿名未获得实测回波，新增正式参考零。 [回执](baltic_nonais_log_frontier/RESULT_ZH.md)

四月丹麦 0674B9 第 21、24 组实际盲扫 99.00 km²，相对旧四月实扫增加 98.125 km² 不重复水面，56→49 告警，两种方法在三个展开半径均匹配同数量 1／2 条严格官方 AIS。十月 44A7 双组实扫域并集核到 604.5625 km²，重复 14.9375 km²。波兰 5996 共同弱段在同一 10 dB 从 6→8 告警。西非 256 脉冲二次相位留出两晚共测 187／603，七月各门关闭，晚日维持 136／165 艘、447 次计费额外。没有新增正式验收面积或评分。 [四月实扫](denmark_0674b9_groups21_24_blind_rd/RESULT_ZH.md) · [面积核算](baltic_engineering_exposure_update/RESULT_ZH.md) · [波兰双段](baltic_5996_disjoint_aperture/RESULT_ZH.md) · [西非相位](west_crossfit_quadratic_motion/RESULT_ZH.md)

按近期同链公开提供的 300 轮维持原生 RD 学生主档，500 等效轮延长复查。西非丹麦固定 VV 斜距门在晚日由 136／165 艘、447 计费变为 134／165、435，七月丢三船，保护规则禁用。三点方位复制的共同实测只覆盖 31／603 个晚日阈上候选，未在七月启用。丹麦 44A7 同次第 4 组 412.625 km² 盲扫 105→73 告警，240 m 匹配 0／1。波兰 5996 两组 3,153.75 km² 条件盲扫共六条告警，两条近固定设施，真实性及完整船舶真值待核。正式独立验收未评分。 [训练配方](PEER_TRAINING_BUDGET_ZH.md) · [西非斜距迁移](west_baltic_range_gate_transfer/RESULT_ZH.md) · [同支持方位复制](west_azimuth_triplet/RESULT_ZH.md) · [丹麦第 4 组](baltic_44a7_group4_blind_transfer/RESULT_ZH.md) · [波兰两组盲扫](baltic_5996_two_group_blind/RESULT_ZH.md)

丹麦 44A7 完全相同的 206.875 km² 实搜域复读第二接收档。合格广播一条，与官方五条之一为同一键、同一窗、同位置，未新增。 [第二档复核](baltic_44a7_group1_second_ais/RESULT_ZH.md)

丹麦 44A7 盲扫独立复读取 39 个相同回波块并核验原告警摘要。37→29 后，在 120／200／240 m 关联相同 0／2／4 条参考和完全相同的对应告警。两种错频门均为零。参照分母五艘，正式验收仍未评分。 [逐船匿名配对](baltic_44a7_group1_paired_identity/RESULT_ZH.md)

波罗的海两次原生盲扫实际条件面积合计 576.625 km²。即使都可正式计入而且零误报，齐次泊松单侧 95% 上限仍为每千平方公里 5.20 次。西非静止参考正负 Doppler 同向在晚日的已知身份 AUROC 0.509／0.534，七月所有门均选择关闭。 [面积计量](native_scope_after_baltic_blind/RESULT_ZH.md) · [双侧短窗](west_static_sideband_handedness/RESULT_ZH.md)

西非早期非船目录叠加强点，七月选中单日后为 133／165 艘、264 次计费额外，明确非船 197→34，也少检 3 艘。丹麦 44A7 实搜 206.875 km²，固定门使 37→29 次报警，240 m 各匹配 4／5 官方 AIS。波兰 5996 连续实搜 369.75 km² 三报警，一条近固定设施。两景真值仍不足以验收。 [西非目录](west_fixed_history_at_strong_point/RESULT_ZH.md) · [44A7 盲扫](baltic_44a7_group1_blind_water/RESULT_ZH.md) · [5996 盲扫](baltic_5996_group31_blind_pilot/RESULT_ZH.md)

波罗的海固定设施 5996 已实读 20 个原生对象。严格预测距格在两时钟都强于四偏位的有 5／10，统一 ±16 距格峰值为 0／10，尚不能稳定确认单体散射归属。 [固定设施回波](baltic_5996_fixed_foundation_echo/RESULT_ZH.md)

丹麦 2024-10-26 的不同母产品 44A7 IW3 VV 实际读 15 个回波块，七条严格同期民船参照中两种固定局部读数均只通过 1／7。1,436.75 km² 是条件面积，正式整域未评分。西非强点即使把未关联全视为真船，当前已计分报警的查准上界为 66.04%。 [丹麦实测](baltic_44a7_iw3_groups1_4_reference/RESULT_ZH.md) · [西非差距](west_existing_gate_stack/RESULT_ZH.md)

波罗的海 5996 的格丁尼亚有效通告新增 10 个已立桩固定参照，均落于 IW3 第 31 组原 500 m 条件格。三指向共同名义 −6 dB 在正向地址为 10、聚焦时钟为 0。新目标回波尚未读。 [日期和实测范围核查](baltic_5996_dated_nongeneric_reference/RESULT_ZH.md)

墨西哥湾新公开资料 194 个 Sentinel-1 聚焦图分布 67 日期。五个分层同次 RAW 匿名请求均转登录，NOAA 五日文件实读头成功。唯一 RFInject 同 datatake 实差至少 321 秒，当前无新增正式评分。 [公开准入](gulf_ship_scene_admission/RESULT_ZH.md)

西非五门联合窄 K 在强局部 RD 工作点保持原 136／165 艘，将计费 538→447，减 10 条明确非船和 81 条未关联。64×17 VH 振幅平稳性门少报 12 条明确非船也少检 10 艘，未过召回线。两项已独立复算，正式独立未评分。 [强点联合](west_existing_gate_stack/RESULT_ZH.md) · [振幅稳定性](west_vh_local_envelope_stationarity/RESULT_ZH.md)

RD 论文主档沿用 ESA 同链距压学生公开配置的 300 等效轮，500 轮作延长档，补核 FIHL-Net 的 SSDD／HRSID 为 300／500。萨凡纳 3.068814 km² 在固定 z≥4 三臂无报警，200 m、双侧 120 秒、前 20 的真实／反号／错频为 2／3／1 艘，分母三艘。 [训练配方](west_distill_training_length/PROTOCOL_ZH.md) · [萨凡纳匹配](savannah_aug03_fixed_noaa_alignment/RESULT_ZH.md)

三臂 RD 监督用同一训练轨迹跑到 500 次全批更新。真配高召从 139／968 降到 139／836，132 次减少均为未关联。事后固定 132 艘，真配 374、原 RD 370。丹麦同次 IW2 新组实测两条严格民船参照均未通过旧固定读数。正式独立验收未评分。 [500 轮对照](west_distill_training_length/RESULT_ZH.md) · [丹麦两组](denmark_0674b9_groups21_24_new_looks/RESULT_ZH.md)

五个既有原生 RD 门用七月锁定任一拒绝即剔除，西非晚日保留相同 136／165 艘，计费 631→539，其中减少 5 条明确非船和 87 条未关联。两处新增海图设施在搜域外，旧 55 条恒定。萨凡纳全天公开 AIS 在 3.068814 km² 内把双侧 120 秒民船参考从 1 增至 3，本次未作匹配。 [五门互补](west_rd_registered_gate_complement/RESULT_ZH.md) · [海图核查](west_additional_nav_notice_fixed/RESULT_ZH.md) · [萨凡纳参考](savannah_aug03_official_ais_scope/RESULT_ZH.md)

旧金山 12 月 5 日两个新非同中心实际窗让原 −3 dB 实测物理区从 1.538496 扩至 1.803456 km²，仍覆盖 4／5 艘民船，其中 1／2 有运动证据。预写的九个实测 PVP 窗联合主域也是 3,131 格，补查无新增同窗参照。完成独立验证后已清理本轮不再使用的 0.43 MB 临时 PyShp 环境。 [覆盖和参照](sf_dec05_nonconcentric_physical_looks/RESULT_ZH.md)

纽瓦克 9 月 21 日再按长滩原锁迁移，实际 8.684400 km² 上固定 z≥4 三臂零报警，前 20 的 200 m 匹配真实／反号／错频 1／1／2，分母为四艘双侧 120 秒民船。连同长滩两场真实 3／13、错频 5／13。X 波段参照与报警身份均不满足 Sentinel-1 联合验收要求。 [纽瓦克实际评分](newark_sep21_static_rd_blind_replay/RESULT_ZH.md)

纽瓦克 9 月 21 日首次真实回波 64×692，完整 254,379,109 B NOAA 日档确认建模共同 8.6844 km² 有 2 艘双侧 60 秒和 4 艘 120 秒参照。西非双极化同边纹理覆盖 709／788，高分明确非船在严格近分配对未稳定区别，原严格点的五艘船及三条明确非船都超过读数门。 [纽瓦克入场](newark_sep21_native_civil_reference/RESULT_ZH.md) · [双极化纹理](west_dualpol_edge_texture/RESULT_ZH.md)

四段原生多普勒真实线性读数的冻结高召在晚日保留 136／165 艘，把计费从 631 降到 596。相对同样四段固定频位少 15 次，均未关联。共同支持同检 99 艘的后验诊断是线性 229、固定频位 217、错序 227。独立复算一致，工程联合验收未评分。 [四段轨迹](west_rd_quarter_spectral_trajectory/RESULT_ZH.md)

长滩 2 月 2 日实际 11.446088 km²、19,881 共同海格的盲锁独立重放完成。在前 20 和 200 m 内，真实 RD 对双侧 60 秒／120 秒的同期民船匹配 1／3、2／9，等支持错频 1／3、3／9。固定 z≥4 三臂发 3／2／1 条、均无同窗参照匹配。作为跨平台局部证据，正式 Sentinel-1 联合验收未评分。 [独立匹配](long_beach_feb02_static_rd_blind_replay/RESULT_ZH.md)

纽约湾 Capella 在 NOAA 独立参考之前锁定两处新增窗口，实测有效面 5.47058→15.79477 km²，名义同次参考 10 艘、扩展可测海面 0 艘。长滩 2 月 2 日的 11.446 km² 三分支盲锁已落盘，冻结 z≥4 筛出 3／2／1 条，独立全日船位匹配仍进行中。 [新增有效面](ny_bight_oct01_geometry_blind_looks/RESULT_ZH.md) · [长滩固定候选](long_beach_feb02_static_rd_blind_replay/lock.json)

长滩 2025-02-02 完整 NOAA 日档 208,756,063 B 已按数据版本和 MD5 实读核验。既有 11.446 km² 共同建模水面的民用双侧 120 秒参考从 1 增至 9 艘，60 秒从 0 增至 3，30 秒最近报位从 1 增至 7。新增实际匹配能力需要另做候选盲锁。 [全日船位与波形范围](long_beach_feb02_official_ais_all_types/RESULT_ZH.md)

真实背景投影的共享三次计费额度，在原 630 个可测高分候选最多匹配 69 艘，与同频带无投影、频移一致。免费纳入全部缺测匹配后最大为 94／165 艘。RD 与聚焦 VH 的双图近距暗带覆盖 192 个明确非船，共同暗差达 1 dB 仅 6 个。两条机制在现有证据下未缩小冻结低误报差距。 [共享容量](west_rd_crossfit_spectral_capacity/RESULT_ZH.md) · [双图暗带](west_signed_range_dark_pair/RESULT_ZH.md)

固定 128×97 同窗支撑的跨半窗复谱首模态投影独立复算一致。晚日冻结 134／165 艘、590 次计费，无投影 136／605，等秩频移 136／568。共同支撑事后同检 99 艘，真实／无投影／频移分别 240／215／201 次。正式独立验收未评分。 [背景投影](west_rd_crossfit_spectral_subspace/RESULT_ZH.md)

最近 RFInject 实时目录的 145 个母产品与旧清单完全相符。2024 年以来 56 组中，仅已做历史开发的 06685C 与挪威官方海区有正面积交集。最近新的候选在边界外 53.39 km。本次没有增加正式可评分独立采集。 [地理筛选](norway_rfinject_fresh_2024_coast/RESULT_ZH.md)

偏心增强的独立复训已结束。五个母采集的校准锁和历史匿名汇总逐字节相同。最近候选中增强同址在等召回时误判 20 个，物理护带 16 个，预锁阈值同址 99／32、纯 RD 99／29。正式联合验收未评分。 [独立复验](native_rd_offset_robust_distill/verification.json)

300 等效轮偏心增强已完成首次训练和真实候选回放。最近组同检 82 艘的明确非船，增强真配／纯 RD／乱序／护带分别 20／24／23／16，冻结点真配 99／32、纯 RD 99／29。历史对象窗，正式验收未评分。独立重训核验进行中。 [训练与回放](native_rd_offset_robust_distill/RESULT_ZH.md)

真实原生单轴跨半窗选位提高有支撑样本的局部判别，整域冻结只匹配 134 艘、594 次额外，事后同检 132 艘需 377 次，原分 370，固定中心 368。两景挪威历史公开位置查询为空而同域同钟 2024 对照为 28／68 个键。爱尔兰 D3C7 实读 NOC 的 6,148 个有效轨迹采样均在母足迹外。正式独立工程验收未评分。 [跨半窗](west_native_slant_crosslook_gate/RESULT_ZH.md) · [挪威船位路径](norway_d14f_2bcb_kystverket_archive/RESULT_ZH.md) · [爱尔兰 NOC 路径](ireland_d3c7_noc_surface_audit/RESULT_ZH.md)

原生 RD 的三个 300 等效轮学生在真实历史候选中心完成回放。最近候选组同检 82 艘时，纯 RD／同址蒸馏／同对象乱序／护带的明确非船分别 19／21／21／16，原中心 25／20／23／12。旧阈未调整，原中心和原护带结果逐项复现。当前候选诊断不包含整域未知身份，正式独立验收未评分。 [真实候选回放](native_rd_proposal_feature_replay/RESULT_ZH.md)

原生 RD 继续以 300 等效轮为主，500 为延长档。补做与机载实测 RD 先例同长度的 60 等效轮，418 更新／臂／种子。60–500 等效轮的西非排序头冻结高召均为 136／165 艘、538 计费额外。双半窗另用首级原分比较，同频／偏频／整频门保住 136 个匹配身份，计费额外分别 615／606／592，原为 631。已知后备报警的 64 个明确非船中 60 个在 100 m 内。丹麦组 27 重现 73 盲告警，8 个身份未决候选有稳定同频条带但缺共同局部峰。DD75 历史航线与足迹相交，同次身份仍无。正式联合验收未评分。 [主档与对照](west_rd_sixty_round_anchor/BUDGET_ZH.md) · [半窗](west_rd_half_local_ridge_gate/RESULT_ZH.md) · [定位](west_fallback_reference_axis/RESULT_ZH.md) · [丹麦](denmark_0674b9_group27_disjoint_pulse_morphology/RESULT_ZH.md) · [爱琴海](aegean_dd75_ferrybox_clock_audit/RESULT_ZH.md)

五月 14 日用两个真实阈下近邻做同分、同槽、等更新补训。晚日严格点 31／165 艘、9 次计费，同分七月复制为 32／9。同幅度 0.5 的同检 132 艘均 454 次，固定幅度 1 五月 492 对七月 490。四组高召锁统一保留原分 136／631。正式联合验收未评分。 [五月阈下补训](west_may14_threshold_negative_training/RESULT_ZH.md)

丹麦第 27 组精确复现同 147.875 km²、73 盲告警。官方 AIS 由每侧 30 s 到 120／180 s 后，240 m 内新增 2 个位置配对，移动参照无新增。前移和后移 120 s 的对照同样新增 2 个；更宽地理门的 +3／+6 同样被两种错时复现。未确认新身份，72 条原未关联仍待查。 [对时与位置敏感性](denmark_0674b9_group27_ais_sensitivity/RESULT_ZH.md)

614D 的两个公开 VV 原始短窗已给出真实 32×512 原生 RD，物理首包与同次 ASF 记录相差 128／177 微秒。NOAA exact-day 前 8 MiB 已解出 285,709 个完整 AIS 报文，所读部分在射影母景内零，输入存在倒序且覆盖未证明。该采集在密苏里河内陆，保留算子独立核验，不计海域评分。 [独立读数](missouri_614d_ais_readout/RESULT_ZH.md)

5 月 14 日新增三条通过几何隔离的未用参考，补读得到一个新明确非船局部峰，超过旧高召阈 1 logit。其余两条未提供合格新峰；两个已实测阈下 0.25 样本仍是当前已核查条件下的近阈供给。无正式评分。 [五月追加测格](west_may14_remaining_isolated/RESULT_ZH.md)

5 月 11 日新增 3 个近阈或全部 4 个真实非船群峰，相同预算三种子补训。历史严格冻结都为 41／165 艘、14 次额外（74.55% 查准、24.85% 召回），复制控制 31／9 或 34／10。共同幅度 1、事后同检 132 艘，真实组 505、各自复制组 492；原分 370。所有七月预锁高召仍为 136／631。正式联合验收未评分。 [非船峰补训](west_may11_group_peak_training/RESULT_ZH.md)

英吉利海峡 CAB1 实读 IW1/IW3 两套 32×512 原生 RD，同次 ASF 时差约 0.30／0.32 ms。公开历史 AIS 相关来源未取得流经该时窗的逐船参考。仅核实波形与突发时序，未增加正式评分。 [海峡回执](manche_cab1_timestamp_reference/RESULT_ZH.md)

丹麦 0674B9 IW2 第 27 组固定统计盲扫 147.875 km² 条件水域，实读 84 块回波，盲告警锁后接官方 AIS。163 个格级候选去重保留 73，0.494 条告警／km²；120／200／240 m 同窗关联均为 1／3 全参照、1／2 移动参照，72 条身份未决。此为同次采集新增完整条件范围实扫，正式联合验收未评分。 [丹麦盲扫](denmark_0674b9_group27_blind_rd/RESULT_ZH.md)

5 月 14 日预锁三组密集非船及三个孤立非船目标，五个局部峰具真双极化地面背景与旧原分。两个低于旧高召且在 0.25 logit 以内，分别来自群级与唯一参考。三峰高于阈值超过 1 logit。另一个 7 月 6 日完整旧候选身份账无新增非船。新样本未参与实测性能及正式评分。 [五月 14 日实测](west_may14_hard_background_admission/RESULT_ZH.md)

丹麦 0674B9 同次采集的新增 IW2 第 27 组，通过预先几何锁扩到 147.875 km² 条件范围，3 个同期公开 AIS 参考实际落格，2 个满足移动入场。两个原生 64 脉冲窗实读中，同一个参照在两种 9 格读数都超过 8 dB 加局部对照。没有盲扫全部条件面积，仍无法建立整景联合分母。 [丹麦新原生窗口](denmark_0674b9_iw2_group27_moving_windows/RESULT_ZH.md)

五月相同六个锁定非船群扩大至 ±6 格，真双极化原分与物理支持下获得 4 个可用于群级训练的独立局部峰。严格对称 ±0.25 内 1 个，在阈下。±1 内 3 个（阈上 1、阈下 2）。峰与旧报警距离超过 240 m，200 m 范围明确参考均属该非船群。这是局部实测入场，无补训或正式评分。 [五月拓窗与复验](west_may11_nonship_group_wide/RESULT_ZH.md)

西非近阈明确船与非船只得到同日可控六对（3 艘船、4 个非船，仅一对同地块）。训练配对的跨阈有变化。历史严格锁的真实跨阈为 5／165 艘、3 次计费，事后同检 132 艘为 382 次（原分 370），共同幅度 1 为 1,080 次。高召各臂仍 136／631，正式确认未评分。 [配对训练](west_margin_pair_crossing_training/RESULT_ZH.md)

五月明确非船密集群的六个锁定中心均有真实背景面；两个过旧高召阈、四个在阈下，其中三个距阈不超过 1 logit。局部 ±2 格没有一个符合 9×9 峰，因此不增加等价报警监督。瓦伦西亚 EC7F 开放 VH 原波形实读有 164,065 个有限复数值，独立 UPC AIS 两日成员通过 CRC，原采集时窗 129 条、前后 180 秒 1,395 条，名义母景内均零。现有同行波形与此独立来源无正例配对，未评分。 [五月群读数](west_may11_nonship_group_admission/RESULT_ZH.md) · [瓦伦西亚同次](valencia_ec7f_upc_ais/RESULT_ZH.md)

挪威 2BCB 加密独立地形网格，在不变雷达几何中完成 8 个岸水配对，联合门槛陆 1／8、水 0／8。地形水面未核验无船。Long Beach 公开 X 波段聚焦前 CPHD 完成 64×699 实读变换，独立 AIS 当日成员通过 CRC，实际孔径内没有直接报位，附近记录与逐船回波无法对应。均未增加 Sentinel‑1 IW 正式验证分母。 [近岸配对](norway_2bcb_offaxis_geometry_pairs/RESULT_ZH.md) · [Long Beach 公共相位历史](long_beach_feb02_native_reference/RESULT_ZH.md)

加入两个真实五月近阈非船、对齐原 2,375 次更新和负槽。七月严格锁在晚日由复制对照 31／9 变为 38／12，三次增加均明确非船。共同幅度 1 事后同检 132 艘，五月 493 次、复制 489 次；预锁高召仍 136／631。挪威 2BCB 原波形仅一个等几何独立岸／水配对入场，两端均未通过锁定门槛。正式联合确认未评分。 [五月补训](west_may11_near_identity_training/RESULT_ZH.md) · [等几何岸与水](norway_2bcb_terrain_matched_RD/RESULT_ZH.md)

五月 11 日 79 个未代表非船中，只有 1 个通过 260 m 全参考隔离和实际覆盖。该点 33×33 背景特征可测，原分低于高召阈超过 1 logit，未出现合格局部峰。两个已存控制的同模型 logit 最大误差 2.38×10⁻⁷。此处没有增加训练集近阈阈下身份，未覆盖其余密集参考。 [五月阈下测格](west_may11_below_high_admission/RESULT_ZH.md)

五月两个原高召阈上 0.25 logit 内的明确非船均实读出当前模型的 33×33 双极化背景窗口，2/2 具备同版八项有效特征。挪威 2BCB 养殖场址在两组原生 64 脉冲窗的名义定位未超过局部最强对照。同源聚焦 VH 的实际场址附近有亮峰，具体散射体身份未建立。正式联合确认未评分。 [五月实测准入](west_may11_surface_admission/RESULT_ZH.md) · [挪威原生与聚焦定位](norway_2bcb_survey_geometry/RESULT_ZH.md)

西非固定原高召阈两侧的 300 等效轮实验加入 45 个已知非船的共享实测副格。相同幅度和事后同检 132 艘时，远读数、单换近物理读数、单换近原分、两者均近分别计 521／504／516／491 次。原分 370 次。所有预锁高召点仍为 136／165 艘、631 次，正式联合确认未评分。 [同侧析因](west_margin_factorial_control/RESULT_ZH.md)

五月保留的 51 个明确非船中有 2 个出现在原高召阈上 0.25 logit 以内，均为 5 月 11 日实测。留存档案在高召阈处截尾，阈下覆盖待重测。挪威 06685C 29 处已登记固定航标的 31 个原生波形定向检查 0/31 通过既定 8 dB 和偏移控制，24 个告警近邻组合的原生两轴失配并非两种包头发射时钟之间的小差异所致。正式独立联合确认未评分。 [早期候选分段](west_prejuly_operating_margin/RESULT_ZH.md) · [固定航标实测](norway_06685c_native_mark_axis_diagnostic/RESULT_ZH.md)

七月 51 个已有明确非船的实测副格进入 300 等效轮配对实验。近阈组严格锁 34／165 艘、9 次计费（78.07% 查准、20.61% 召回），同身份距离对照 23／2，原图心 18／2。统一幅度 1 诊断为近阈 27／3，同一幅度事后同检 132 艘分别需要 490、515、551 次，原分 370。三臂冻结高召均 136／631。正式独立确认未评分。 [假设与结果](west_margin_observation_training/RESULT_ZH.md)

七月明确非船周边 50 m 内重新实测 1,222 个格，原高召阈 ±0.25 新得 68 个阈下、100 个阈上有效副格，只有一个此前未用的独立参考。现有固定设施目录在原候选补入零明确非船。挪威 06685C 的 29 个过境前航标与 24 个地面邻近组合原生斜距、多普勒共同匹配为零。挪威 2BCB 匿名实际回波在同日养殖调查地名义覆盖内给出两份真实 RD，地面散射归属与正式联合验收仍未评分。 [七月网格](west_closegrid_nonship_supervision/RESULT_ZH.md) · [设施准入](west_july_facility_label_admission/RESULT_ZH.md) · [过境前航标](norway_06685c_historical_marks_native/RESULT_ZH.md) · [同日养殖观测](norway_2bcb_aquaculture_raw_admission/RESULT_ZH.md)

西非真实双极化 300 等效轮的单向升分约束在历史严格冻结点检出 18／165 艘、计费 2 次（90.00% 查准、10.91% 召回、0.623 次／千平方公里）。共同高召冻结点仍为 136／631。七月原高召阈 ±0.25 logit 内 10 艘船、零明确非船。挪威更新几何维持 2,678／2,686 条原告警；是同格历史告警稳定性复算。墨西哥湾 194 个裁片母景中确认两个精确 RAW 目录产品，普通匿名路径未取得回波，新增可评分面积零。正式联合确认未评分。 [等预算训练](west_ground_one_sided_guard/RESULT_ZH.md) · [标签曝光](west_train_margin_exposure/RESULT_ZH.md) · [挪威复算](norway_06685c_blind_hydrographic_retention/RESULT_ZH.md) · [墨西哥湾](gulf_shaya_194_raw_admission/RESULT_ZH.md)

挪威水文更新在原 14,478 格及固定 160 个实际窗中保留 ASF 照明假设下同一 904.875 km²，严格同窗原生 RD 位置交集保留原机会的 99.974%。包头地址照明假设及两者共识面积在此范围仍为零。未重读告警、回波或 AIS；正式评分不变。 [水文共测](norway_06685c_hydrographic_matched_water/RESULT_ZH.md)

西非重建的两极化地图与短 VH 并集覆盖 30,535／30,606 个晚日候选。双向 ±1 且用晚日最有利共阈的三次预算内，可调整的真实地图位置允许 140／165 艘，短窗仅 116；原高召阈固定仍至少 243 次。五种冻结排序若逐七月日要求 80%，仅一个空间折有校准解；全七月得出的阈至晚日检出 152–153 艘，伴随 25,691–29,177 次计费。桑托斯群组若满足 9 个档案组与官方同产品内不同 IW2 突发的顺序对应，第七组仅可为 112916–112919，无法确认与设施相交的 112914/15，绝对时钟待证。正式联合确认未评分。 [可测覆盖](west_rd_observed_support_frontier/RESULT_ZH.md) · [地理阈值](west_block_date_calibration/RESULT_ZH.md) · [独立轨道时钟](santos_1684_orbit_burst_clock/RESULT_ZH.md)

西非双极化地面背景外推覆盖晚日 30,415／30,606 个原候选，三臂 300 等效轮的七月高召锁仍保留原分。真实坡度晚日严格锁为 6 艘／6 次，原分 5／4。历史地理同额剔警保留 136 艘且 631→567 次，合格复现都来自同一对历史日期，不能分辨时间跨度。挪威 EGM96、水文高度与潮位的固定 3×3 均 3／5 通过，真正椭球零高 0／5。Santos 65 个公开回波行的 6,110 个量化块匹配作者第七组，但与官方突发的绝对时刻未绑定。正式确认未评分。 [西非训练](west_ground_background_surface/RESULT_ZH.md) · [历史条件](west_history_temporal_balance/RESULT_ZH.md) · [挪威独立过境](norway_06685c_hydrographic_echo_transfer/RESULT_ZH.md) · [桑托斯回波](santos_1684_brc_echo_alignment/RESULT_ZH.md)

巴西 Santos 公开作者复数样本的 2 MiB 真范围可解析 48 个完整慢时采样行，并独立生成 48×512 RD。ANTAQ 来源年表的两时区交集有 29 条完整系泊记录，四个设施坐标与 RAW 1684 的名义地面足迹相交。样本 (x7) 无独立逐脉冲时钟或可核产品内绑定，设施位置也不能定位某艘船。新增可评分原生 RD 域仍为零。 [实读复算](santos_1684_waveform_berth_context/RESULT_ZH.md)

Houston 高密度的 056F 在 Copernicus 目录只有两条同一 SAFE 的 Extracted 位置，两站 ZIP 地址要求登录，RFInject 精确 VV/VH 都返回 404；公开同次聚焦与 AIS 不足以恢复原生回波。保持独立整景未评分。 [实际交付核验](houston_056f_packed_delivery_recheck/RESULT_ZH.md)

西非原候选只准实际 64×17 VH 可读处双向 ±1 logit，允许一个有利共阈并完整计费，晚日三次预算内上界 116／165，目标 132；全位置可调同幅为 140，短窗最小可行约 ±1.9414。前次明确非船参考的保护 100 m 门保留 136 艘且 631→584 次额外，位移对照 630 次；独立地理子域无真实名录支持。丹麦以外部 BSCD2000 与 DMI 预设 −10.08 格，同一九格盲位置条件复验从原点 0／2 提升为 2／2，旧 −7 格为 1／2。正式整景仍未评分。 [改分限制](west_residual_edit_budget/RESULT_ZH.md) · [历史非船](west_nonship_geographic_veto/RESULT_ZH.md) · [丹麦水文实测](denmark_0674b9_hydrographic_echo_replay/RESULT_ZH.md)

PANGAEA 三条民用科研船的 26 个完整定位表实读 51,678 条报位。以 145 个匿名原生母景中 29 个北欧足迹为范围，29 个实际有位置证据的航次母景对，只有两个在其他时刻抵达，没有一条同日同址或精确同期记录。14 个配对无公开定位链接，2 个匿名 401，均不计作负真值。正式新增可评分原生 RD 域仍为零。 [独立航迹核查](pangaea_northern_civil_navigation_join/RESULT_ZH.md) · [工程证据更新](ENGINEERING_READINESS_20261203_ZH.md)

西非内外环八扇区方向三臂各 300 轮，晚日支持 30,513／30,606；三臂在七月高召和严格均选零改分。固定幅度同检 132 艘，方向真配 2,479、旋转 2,489、容量相同无方向 2,045、原排序 370 次计费。分角色重新验算，即使免计阈上所有 420 个未关联，固定原高召仍有 211 次明确非船及重复。丹麦两条同期 AIS 加海洋高程基准及 DMI 潮位后，理论斜距移动约 −10.08 格；原 −7 格回波与其尚差约 3.08 格，照射资格不变。正式独立验收未评分。 [等预算实训](west_multiscale_background_excess/RESULT_ZH.md) · [报警复核价值](west_annotation_priority/RESULT_ZH.md) · [丹麦潮位与时钟](denmark_0674b9_oeresund_tide_clock/RESULT_ZH.md)

NORSE2019 母景目录相交进一步核到同一 IW3 15753 突发。完整独立 GPS 在两目录的突发观测窗内均为零，最近前点早 19.936 秒。实读同源 GRD 441 个有效像元，原始和复数输入匿名 GET 要求登录。西非晚日原高召仅 4／788 条有第二份原生 VH，训练空间仅一条船有重叠、无非船，未触发训练。七月近船环阈上 3 条明确非船、69 条稳定未关联严格同条件零配对。丹麦两固定 −7 格峰在可测外窗均弱于零偏移。正式验收未评分。 [突发核验](norse2019_iw3_burst_followup/RESULT_ZH.md) · [重复裁片](west_duplicate_crop_reproducibility/RESULT_ZH.md) · [近船背景](west_july_local_background_censoring/RESULT_ZH.md) · [丹麦有符号斜距](denmark_0674b9_signed_range_replay/RESULT_ZH.md)

西非全池延长对照的三臂从同初始化各跑 3,417 步，约 500 等效轮。冻结工作点完全延续原排序，晚日诊断同检 132 艘时同频从 1,413 增至 7,586 次计费，主要为未关联报警。300 与 500 两档都已独立重训复现。NORSE2019 找到一个由公开实测 GPS 支持、落在 Sentinel-1 IW RAW C3A7 名义时间和足迹的独立观测艇位置。三条匿名通路无原始字节，方位突发时刻、RD 回波与整景指标仍待核验。 [训练长度](TRAINING_COMPARISON_POLICY_ZH.md) · [延长档](west_original_halfwindow_rerank_500/RESULT_ZH.md) · [独立艇位](norse2019_sailbuoy_c3a7_reference/RESULT_ZH.md)

西非原候选全池依相同 300 等效轮训练，三臂每种子 2,050 步。真实同频、错频与全窗对照的七月高召、严格均选择零改分。固定幅度 1 时晚日同检 132 艘，真实同频需 1,413 次计费、错频 1,228、原排序 370。独立重训回执逐字节相同。七月匹配半径从 200 到 280 m 保持同一批 71 艘，计费 316→314，仍有 19 个明确非船。丹麦同期 AIS 条件窗只扩斜距为 1／2，只扩多普勒和对半复核均 0／2。ICES 调查船 1,799 条可核作业记录与 145 个匿名原生母景未获同期同址，正式整景确认未评分。 [全池排序](west_original_halfwindow_rerank/RESULT_ZH.md) · [匹配半径](west_july_association_radius/RESULT_ZH.md) · [丹麦轴向](denmark_0674b9_fixed_axis_frequency/RESULT_ZH.md) · [独立参照](ices_datras_haul_native_reference/RESULT_ZH.md)

西非 7 月 24 日近侧真实前段 27 个位置有同时原生 VV/VH 短窗，长窗有 23 个。实测同址两轴共峰 2 个，等量异频或实测斜距偏移对照为 0。两个同址共峰都是未关联，无新增船舶匹配。7 月 19 日普通原生 VV 复数缺测。独立复跑锁与匿名结果相同。 [双极化共峰](west_july_dual_native_peak/RESULT_ZH.md)

西非七月原严格 2 艘保持既有身份，理想追加全部可测真实近侧及已检外侧仅上限 17／88；重新考虑原候选方能超过，原候选全集上限 80，合并实测备选 85。丹麦把挪威的预锁 8 dB 加四对照原样转移，两条可测 AIS 参照在单格与 3×3 都 0／2，最高 5.98 dB。Lund 完整 93,151 个公开 GPS 点与 145 个匿名可读原母景无时空同期样本。正式独立验收仍未评分。 [追加容量](west_july_append_reach_bound/RESULT_ZH.md) · [丹麦局部迁移](denmark_0674b9_sparse_motion_local_transfer/RESULT_ZH.md) · [同期参照](lund_experimental_sail_trajectory_join/RESULT_ZH.md)

西非七月 31,069 个短窗的两段脉冲留出验证，同频分支首次在固定追加名单命中原池完全不可达的那一艘参考船。两日各追加 64 时 ±1 格同频新增 2 艘／126 次计费，固定整窗全频也是 2／126，后一分支无原不可达身份。各追加 12 或跨日只加 1 时均无新增。所有实发工作点未满足联合目标。 [半窗确认实测](west_july_half_window_confirmation/RESULT_ZH.md)

西非七月同一批可实测备选的双路位置确认试验完成。60／120 米最小或最大邻近名次、等量错位对照、固定功率融合均未新增匹配；真实单极化完整短窗支持的 14,661 个位置中 1,868／5,811 有对应双路邻近。固定全频功率在大名单补 2 艘但有 126 个未关联。两次结果逐字节相同。正式确认未评分。 [两极化空间复核](west_july_polar_vote/RESULT_ZH.md)

西非尾部真实单极化并集的 5 个已知船邻点对照中，中心相同的 3×3 读数采用同频分母比等量移频分母平均方向更弱，逐对中位差 −6.84 dB；错配并集 3 对为 +2.60 dB，参照对照身份均未知。挪威相同五个窗的 97 个预选偏移水域对照两种评分均零通过，原参照 3×3 仍 3／5 观察通过。特隆赫姆全 9 段参考轨迹中 35,542 个位置记录无同地 IW 原始时间重合。 [西非波形](west_july_tail_matched_native_power/RESULT_ZH.md) · [挪威偏移对照](norway_06685c_offset_water_local_controls/RESULT_ZH.md) · [特隆赫姆名义资料](trondheim_ntnu_native_reference/RESULT_ZH.md)

西非七月原 11,012 候选旁的备选池实读 31,069 个有效 64×17 窗，真实补集几何上限仍为 85／88 艘。五种局部排序固定追加两日各 12 个均零新增；各 64 个时，真实并集的全频背景 3×3 补 2 艘、126 次计费额外，同频 3×3 无新增、128 次计费。跨日只额外查询 1 个，所有固定物理组均未关联。独立回放逐字节相同。 [短窗实测](west_july_shortlist_local_rd/RESULT_ZH.md)

同对象斜距顺序的三个 300 等效轮学生完成训练。已定位窗同检 96 艘的明确非船误判为有序 23、乱序 25、均值 28，固定功率护带为 12；有序冻结点 118／37，乱序为 118／36。七月尾部真实短 VH 保留备选几何容量 85 艘，强制 128×33 只保留 84。挪威运动预测局部 3×3 的稀疏条件响应达 3／4 条 AIS 参照，精确格 0／4。NOAA 无人艇与 145 个公开母景的目录交集为零，三处 EuroGOOS 实际近时记录只有海流变量。正式独立确认仍未评分。 [顺序训练](native_rd_range_order_control/RESULT_ZH.md) · [尾部真实支撑](west_july_polar_tail_support/RESULT_ZH.md) · [挪威运动投影](norway_06685c_dual_aperture_motion_support/RESULT_ZH.md) · [独立参照](noaa_usv_euro_hfr_reference/RESULT_ZH.md)

七月已测单极化备选近侧并集把候选容量从 80／88 提至 85／88 艘，错配并集为 83／88。原池唯一没有 200 m 邻候选的船已被全部近侧并集触及。两组盲选、实测短窗同量各日追加 12 位置时均新增零艘及 24 个未关联位置。两次实际复算逐字节相同。 [候选补集](west_july_polar_proposal_complement/RESULT_ZH.md)

原生 RD 同斜距蒸馏新增同对象内的教师斜距格乱序和四格均值对照。共享原 300 等效轮训练、采样及冻结教师，另比较固定幅度残差是否补足功率护带。合成检查已通过，实训进行中。 [运行前协议](native_rd_range_order_control/PROTOCOL_ZH.md)

七月岸线跨日包络完成独立复跑，锁与晚日聚合逐字节一致。另验证两套 NASA 民用机载数据，墨西哥湾 24 个雷达物理采集的 1,152 对空间重合无同日光学，最近相隔 9.70 天。S-MODE 有两处名义交会和 131 条相机帧记录，四个科学文件都需要 Earthdata 登录。尚无为独立 Sentinel-1 增补的同期整水域判读。 [七月复验](west_early_shore_envelope/verification.json) · [NASA 实查](nasa_airborne_gulf_smode_reference/RESULT_ZH.md)

实读丹麦 0674B9 同日 Sentinel-2 的 20 米场景分类栅格，精确 10.50 km² 水域的 26,241 个像元中心均是高概率云，且图幅晚于雷达约 5 小时 10 分。挪威 06685C 查询同日最近资料早约 5 小时 25 分。两个地点在四个已查公共目录的 ±180 秒内均无光学相交。独立同期船舶参考仍缺。西非日期反事实聚合已独立字节复验。 [光学覆盖及实读](rfinject_mar2024_commercial_optical_admission/RESULT_ZH.md) · [日期对照复验](west_geographic_date_control/verification.json)

七月岸线多轴的实际研究完成。固定一次共享计费，允许按日分别用标签构造边界的上界由 47／88 增至 49／88 艘。三个评分族、三种岸分层、两种跨日设置均证实 32 次预算也不足以到 71 艘。留一天包络在七月严格档两艘零计费，冻结晚日为零艘零次。高召晚日仍逾 16,600 条计费额外。 [七月上界与实际冻结验证](west_early_shore_envelope/RESULT_ZH.md)

西非晚日岸线历史容量的强对照已实算。保留真实 GSHHG 三类、取消日期后，三次共享计费容量 132→124 艘，达到 132 艘的最少计费 3→9。保持日期与其它可用性分组，固定置换岸线类别后为 130 艘、最少计费 5。三项最小值皆有最优整数证书，正式冻结模型不使用晚日标签。 [日期与岸类反事实](west_geographic_date_control/RESULT_ZH.md)

西非已登记七月岸线分层的多轴共享计费上界与跨日实发规则。保留 300 等效轮读数，先核查同一原候选的七月容量，再运行留一天负例包络校准，缺岸类时回退到同可测性分组。测试包络回退已通过，真实历史复算进行中。 [协议](west_early_shore_envelope/PROTOCOL_ZH.md)

七月实锁的西非岸线有限规则已完成晚日复算。配对头三类岸线在高召档维持 136 艘，计费额外 631→572，全是未关联量减少。回看同检 132 艘为 302→331。真实模态同一三类高召档由 144／2576 变为 143／1779，严格档为 17／19。所有实际冻结的工作点都未达到联合条件；历史多轴上界仍为独立结果。 [真实冻结转移](west_shore_frozen_transfer/RESULT_ZH.md)

岸线分层的实际转移研究已进入复算。七月锁定单一告警阈值和有限的类别偏移，晚日输入仅在锁定后进入相同 200 米匹配及面积预算。该方案是先验固定的有限规则，完整多轴后验容量与待完成的早晚日复算分别记录。 [实际转移协议](west_shore_frozen_transfer/PROTOCOL_ZH.md)

同斜距特征蒸馏的 300 等效轮实验完成四工作进程的独立重训，折外阈值和留出聚合逐字节相同。西非按 GSHHG 外海／近岸／地图判陆分层，同一历史候选与计费口径的乐观上界为 132／165 艘、最低 3 次额外，原容量为 126 艘及最低 9 次。历史整数证书用到了晚日身份，只说明已有排序的可能容量。可移植的早期冻结阈值、完整真值和正式确认仍未评分。 [训练复核](native_rd_range_feature_distillation/verification.json) · [岸线历史上界](west_geographic_multiaxis_budget/RESULT_ZH.md)

丹麦 0674B9 两个原生 IW2 脉冲组的 10.50 km² 盲扫已用官方日档完成稀疏同期配对：两条符合夹持条件的民用 AIS 参考，原 7 条告警、同频 5 条、异频 7 条，在 120／200／240 米均匹配 0／2。既有普通日档原处复读，完整 CSV CRC 核验通过。没有获得未配对告警身份或完整真值，整域虚警和正式独立验收仍未评分。 [丹麦补查](denmark_0674b9_ais_stream_followup/RESULT_ZH.md)

同斜距特征蒸馏完成 300 等效轮首训。四个历史留出已定位对象集同检 96 艘时，明确非船误判为同址 23、三种学习对照均 27、固定功率护带 12。冻结阈值下同址为 118／37，学习对照均为 119／37。正式联合验收保持未评分，独立重训正在核对回执。 [训练结果](native_rd_range_feature_distillation/RESULT_ZH.md)

荷兰高分辨率航片曝光索引补核：鹿特丹两景实测原生 CPHD 的名义面内分别有 87、95 个相机中心，2 km 邻域内的曝光均较雷达晚约 46 至 85 天起，无同期独立船舶参考。只匿名限读 704,512 字节索引。 [高分辨率核查](rotterdam_highres_bmo_range/RESULT_ZH.md)

公开训练长度定为 300 等效轮主档与 500 轮延长档，本项目按实际样本数和批量换算每臂步数。ESA 同链距压蒸馏学生配方为 300 轮。复现外部方法保留各作者原配方。基于共享 33 个斜距采样位置的特征蒸馏已固定协议并进入训练。鹿特丹逐张航片时空索引和 Oceanside 952 个民用泊位几何均未为已有公开原生回波新增同期船舶参照，正式联合验收保持未评分。 [训练对照口径](TRAINING_COMPARISON_POLICY_ZH.md) · [特征蒸馏协议](native_rd_range_feature_distillation/PROTOCOL_ZH.md) · [独立参照覆盖](rotterdam_bmo_oceanside_civil_reference/RESULT_ZH.md)

丹麦独立过境的两个原生 IW2 脉冲组完成 168 个预锁水域格、10.50 km² 盲扫。同多普勒背景保留 5 条告警，原规则与偏移频对照均为 7 条。完整 AIS 参考内容未取得，保留告警身份、实际误报及正式确认未评分。西非共测 2,891 个晚日短窗，按前半选择背景较强侧、以留出半窗评估的规则，七月锁定不改分。事后同检 132 艘时，固定真实同频扣分增加计费额外 370→448 次。 [丹麦盲扫](denmark_0674b9_signal_background_transfer/RESULT_ZH.md) · [西非固定同频对照](west_rd_directional_frequency_guard/RESULT_ZH.md)

西非将七月冻结的真实斜距、相位对照和无短窗物理读数稳健排序逐个增轴，清理前后共享三次上界仍为 126／128 艘，同检 132 最少计费仍为 9／7。每种新轴解除一些支配关系，却无新的船候选进入三次单候选预算。主结果独立字节复现，西非历史三场正式确认仍未评分。 [冻结分数融合容量](west_rd_score_fusion_capacity/RESULT_ZH.md)

挪威原盲峰先按同多普勒背景筛再做固定 500 m 抑制，保留 308 个告警，错频对照 749；逆序分别 270 与 725。四条组合均保留 200/240 m 内的三条已知 AIS 共址，原生覆盖和判警总量已核验，身份不全及回顾性组合选择仍限制工程结论。 [挪威组合回放](norway_06685c_signal_spatial_followup/RESULT_ZH.md)

哥德堡同次 SICD 轨迹支持约 UTC 06:11:40 的内部时钟，11 条 CPHD 脉冲与 SICD 轨迹差 0.019–0.079 m。双预定港域的 962 个原生聚焦采样点和 605 项距离支持校验均有效，未得到同期独立船体标注。西非实测 VV/VH 同脉冲相位残余在两个晚日的近分身份对中相较错时对照方向翻转；真实分支七月零扣分，原高召仍 136 艘/631 次计费。 [哥德堡时钟和支持](gothenburg_c18_native_clock_support/RESULT_ZH.md) · [西非相位对照](west_rd_polar_phase_innovation/RESULT_ZH.md)

挪威同一 2,686 个盲峰，同多普勒的 96 个斜距背景点在固定乘数下保留 591 个；同斜距错多普勒对照保留 2,304 个。240 m 内两组均和四条已知 AIS 中的三条共址，仍只能统计告警负担。另登记将此前稳定缩放冻结分数逐一加入西非原轴系的共享计费复核。 [挪威频带对照](norway_06685c_blind_signal_controls/RESULT_ZH.md) · [西非新增分数预登记](west_rd_score_fusion_capacity/PROTOCOL_ZH.md)

西非理想剔除 55 条明确非船并使用真实跨半窗读数后，历史匹配 132 艘的最少总计费仍为 7。所有该最优解至少含 4 条明确非船。固定三次预算、仅允许未关联免计时，至少需要 6 条；若只准九月免计则需 12 条。即使八月全部未关联免计，最多匹配 129 艘。条件后验容量不作为正式冻结得分。 [角色与日期预算证书](west_shared_budget_role_frontier/RESULT_ZH.md)

哥德堡 Capella C18 商业开放 CPHD 实读 128 个非零复样点。官方港靠实际进出记录合并出 8 个跨时段区间，其中 1 个民用渡轮泊位资料与公开轮廓相符。两种雷达时钟起点相差约 59.73 s，港靠区间同时覆盖两种时钟及缓冲。参考仅到泊位级，缺少船体像素和完整整景清单。USACE 有真实过闸日志，234 个闸室中心与已核的 145 个 Sentinel-1 公开父景无地理交集。 [独立港靠与船闸核验](usace_gothenburg_closed_reference/RESULT_ZH.md)

挪威预锁盲扫 2,686 条告警追加同组原生重叠规则后为 2,317，240 m AIS 共址从 3/4 降为 2/4；宽 500 m 地面抑制为 808，仍 3/4 共址、805 未与已知 AIS 配对。整景身份和虚警仍未评分。西非单 VH 四角相位四臂各 300 等效轮；真实相位、共同 Hann 与同分错配同检 132 艘均需 330 次计费，固定高召与严格档未变，连续近分对照方向跨日相反。已预写七月锁后历史预算的分角色分日期整数复核。 [挪威重复负担](norway_06685c_blind_duplicate_burden/RESULT_ZH.md) · [西非四角相位](west_rd_mixed_phase_rectangle/RESULT_ZH.md) · [预算分解协议](west_shared_budget_role_frontier/PROTOCOL_ZH.md)

挪威 06685C 的 2,686 个盲候选重放得到同一候选数组校验摘要后读取官方航标层。七处有早期测量记录的固定航标在 120/200/240 m 内分别有 1/2/4 处与同组报警一对一共址，位置接近尚无法判定实际散射身份。整景船只分母和实测误报率仍空。 [固定航标与盲候选交叉核验](norway_06685c_blind_chart_match/RESULT_ZH.md)

西非等预算稳健缩放对照的晚日同检 132 艘，真实跨半窗 341 次、相位对照 342 次、无短窗物理读数 328 次。共用继承高召阈时真实、相位及无物理读数组均为 135/503，Hann 和错配均为 135/502。继承分为 136/538，减少项是未关联报警。未找到真实斜距模态独有的可部署低误报点。正式确认场未评分。 [同预算对照](west_rd_robust_scale_controls/RESULT_ZH.md)

挪威 06685C 在预锁 904.875 km² 的 14,478 格原生盲扫，OS-CFAR 去重报警 2,686 条。报警清单承诺落盘后独立读取 AIS，200/240 m 各匹配 3/4 条已知参照，120 m 2/4；其余身份未知，不能算成整景误报。海岸管理局记录距该次过境日前已经测量的七处固定航标均落入条件域，各自过境状态和峰值归属仍待核验。 [盲扫与匹配](norway_06685c_blind_OS_CFAR/RESULTS_ZH.md) · [固定海图对象](norway_06685c_chart_controls/RESULT_ZH.md)

西非实际 1,158 个晚日双半窗中仅一条已在原高召内的未关联报警通过真实斜距位移门。真实位移对同频零位移的配对连续优势在八、九月方向不同。原高召、严格和事后同检 132 艘仍分别为 136/631、5/4 和 132/370。稳健缩放的等容量对照及共用阈补充正在复算并保留独立协议。正式场未评分。 [斜距位移实测](west_rd_cross_band_group_delay/RESULT_ZH.md) · [缩放对照协议](west_rd_robust_scale_controls/PROTOCOL_ZH.md)

挪威 06685C 原分辨率 GRD 按四条历史同期参照、五次固定组内接触预锁读数。第 33 组的四条均有 VV/VH 10 m 样本，第 30 组重复接触在预定产品映射下没有可用像元。四条可读参照中一条在两种极化的中心区域均比邻近水面环高至少 6 dB。运动偏移及同链幅度检查使局部对比的归属仍需单独核验。整景身份和误报未评分。 [原分辨率聚焦复核](norway_06685c_full_grd_ais_anchors/RESULT_ZH.md)

挪威 06685C 四条同期 AIS、五次固定原生窗口，移动预测最近格有一条达到预设 8 dB 并超过全部 48 个同预算移位对照，同中心 85 格搜索有两条；局部回波归属及整景分母仍未知。两份同次聚焦 VV 源实际覆盖 19,303/19,508 个名义海面中心，公开 Sentinel-2/Landsat 未见同期交集。西非约 300 等效轮的真实同景分位同检 132 艘为 352 次计费，来源分位 363，同景 Hann/相位对照 345/344。各冻结点及正式联合目标仍未达标。 [挪威固定回波](norway_06685c_fixed_AIS_echo_response/RESULTS_ZH.md) · [聚焦复核范围](norway_06685c_focused_review_admission/RESULT_ZH.md) · [西非分位回放](west_rd_scene_percentile_transfer/RESULT_ZH.md)

西非 2,899 个实测晚日短窗有 16 个出现半采样率镜像功率，真实分半复预测与正负四分之一错频对照均零触发。扣除错频读数后，已知船与明确非船的同分配对差异未跨日复现。原冻结高召仍 136 艘/631 次计费。已预写并运行同景无标签分位小头，本批只发布其协议。正式确认场未评分。 [奇偶脉冲实测](west_rd_pulse_parity_alias/RESULT_ZH.md) · [同景分位预案](west_rd_scene_percentile_transfer/PROTOCOL_ZH.md)

挪威 06685C 的四条已知同期 AIS 以匿名官方历史档重新读入。固定条件域的 250 m 网格保留 4/4，500 m 保留 3/4。通过者在已锁原生 64 脉冲窗接收首、中、末时刻进入相同合格格。海面总体船数、回波身份及正式工程得分仍待核验。 [同期 AIS 与条件真实域](norway_06685c_ais_grid_membership/RESULTS_ZH.md)

西非两天七月先锁再回放，真实跨半窗边界无严格阈；一次计费的后验上界 47/88，至少 33 次才可能到 71。七月高召锁在晚日得到 148/165 艘、19,842 次计费额外，不能作为工程工作点。挪威 06685C 固定实测短窗按 ASF 时钟在 −6 dB 和 ±0.05° 下得到 500 m 的 386.75 km²、250 m 的 904.875 km²；同窗两种时钟的共同面积为零，四条已知 AIS 在新格的归属待核。正式独立评分仍空。 [西非锁点](west_range_mode_locked_envelope/RESULT_ZH.md) · [挪威条件覆盖](norway_06685c_focused_clock_water/RESULTS_ZH.md)

西非远斜距实测 1,791 个晚日双翼候选，415 条达原未叠加高召阈。出现三条九月未关联功率读数，指定相位和两个对照均零触发。两天早期锁点选择零扣分，原分晚日回放仍为 136 艘/631 次计费额外。丹麦 44A7 船载月档有两条母景级近时正例，但七个已有实测段没有同期直接定位或合格插值；爱尔兰 D3C7 公开月档没有同地近时定位。未新增正式评分。 [远翼实测](west_rd_far_range_carrier_probe/RESULT_ZH.md) · [双海区船载档](atlantic_baltic_ferrybox_raw_cohort/RESULT_ZH.md)

西非完整候选库中，已有读数加真实跨半窗斜距模态能减少同检 132 艘的后验最小计费。理想移除 55 条明确非船后，在三次共享计费下的后验最大一对一检出为 128/165，既有读数为 125，三个等预算对照均为 126。检出 132 的最小计费由 9 降为 7，对照为 8。严格工程工作点与正式独立确认仍未通过验证。 [全候选整数容量](west_range_mode_shared_capacity/RESULT_ZH.md)

波罗的海 5996 读取 Copernicus Marine 七月全部 34 个 FerryBox 文件 290,715 条有效时空记录，第 25/31 组目录范围内的 15/10 条当天合格定位均距过境超过四小时，实际脉冲窗前后各 180 秒各有 0 条。这个结果只约束该船载观测档的同期命中。两组整域船舶数量与正式评分仍缺。 [船载观测](baltic_5996_cmems_ferrybox/RESULT_ZH.md)

波罗的海 5996 实测回波的 48 个固定海面频带中，ASF 聚焦中点时钟在 36 个更接近观测，绝对频差中位数 55.21 Hz，包头地址零点为 75.88 Hz。第 31 组早窗方向相反。两套标称 −6 dB 区均为 3,153.75 km²，在 ±0.05° 轴偏下，回波总体更支持的 ASF 模型为零格，独立电气指向和同期整域真值仍待确认。西非载波残差四臂各三种子以约 300 等效轮复算。真实轴在原严格阈相对等容量旧输入为 32 艘/31 次与 29 艘/30 次，同检 132 艘需 324 与 322 次计费额外，未实证改善工程工作点。 [波罗的海时钟](baltic_5996_beam_clock_readout/RESULTS_ZH.md) · [西非配对对照](west_rd_carrier_residual_axes/RESULT_ZH.md)

西非新整数证明显示，在旧身份、完整关联和随读数非减规则下，132 艘目标在保守口径的最少共享计费数为 11。按真实旧参考理想清理 54 条复现非船后，真实配对及同支撑错配均降至 9。再清理 3 条独立海图核验报警，因两条重叠合计移除 55 条，结果仍为 9。3 次实际历史额度下，真实容量保持 125 艘、错配为 126 艘。正式独立验收未评分。 [最少共享额外报警证明](west_pair_verified_nonship_capacity/RESULT_ZH.md)

波罗的海 5996 同次两个突发在 500 m 海图、实际全距离回波及静态相位条件下共有 3,153.75 km²，无重叠。正向包地址模型在 −6 dB 和 ±0.05° 共同轴偏保留同面积。改用 ASF 聚焦中点时钟时标称面积相同，共同轴偏面积为零，绝对波束标定仍待核。新的挪威 Ofotfjord 与美国 CorpsCam 时空核查均无同期域内标注。前者归档开始晚于采集，后者的商业原始相位历史时窗和岸基档案未形成同期配对。正式独立验收未评分。 [波罗的海全距离出入场](baltic_5996_whole_water_steering/RESULTS_ZH.md) · [岸基独立证据](ofotfjord_corpscam_clock_admission/RESULT_ZH.md)

西非单 VH 的跨半窗斜距模态采用每臂三个种子的 300 等效轮。真实模态与 Hann、相位错移和同分档置换在固定 0.5 事后同检 132 艘分别有 323、330、331、330 次计费额外，真实相比 Hann 少 3 个明确非船和 4 个未关联，收益集中在九月。七月全部选零改分，晚日冻结高召同为 136／538、严格 28／46。正式独立验收未评分。 [跨半窗实测与训练](west_rd_single_vh_range_mode_transfer/RESULT_ZH.md)

西非回顾性共享 3 次计费额度的容量，在明确非船和未关联均记账时，旧读数 105／165、真实配对读数 125／165、同支持错配 124／165。只计明确非船时实际配对 140、错配 143。配对臂分配每候选使用额度的宽松诊断是 135，共同额度下为 125。旧配对训练与条件闭包复现一致，当前读数仍未覆盖 132 艘的保守容量要求。该容量使用旧晚日身份，正式独立验收未评分。 [共享额度的容量](west_pair_evidence_shared_budget/RESULT_ZH.md)

芬兰环境研究所公开人工光学船艇标注的五个版本文件完整实读，18 景瓦片、8,866 个框。与 145 个公开可读 L0 母景配对同地同时为零。扩查官方目录还得到前后 180 秒内 47 对近时产品，足迹全部无交集。该数据未带来新增独立整景真值，正式验收未评分。 [标注与全目录配对](finnish_manual_optical_native_admission/RESULT_ZH.md)

格丁尼亚独立 2AE9 的六个回波块产生 64×5,557 原生 RD。250 m 网格内，实读斜距、海图和静态相位交集 256 km²，按正向命令的 −6 dB 条件为 21.50 km²，±0.05° 共同条件为 4.75 km²。344 个固定格中 236 个的预测多普勒强于反号，两个错频条件的差异较小。绝对电气指向、现场潮高及整景同期标签待核。西非三处公开航海固定物在 50 m 内关联 4 条已有明确非船。固定高召去除 3 条有完整支持的邻近报警，仍 136 艘，明确非船 210→207，未关联 420 不变。正式独立验收未评分。 [格丁尼亚波束与实测](gdynia_2ae9_water_steering/RESULTS_ZH.md) · [西非非船核验](west_chart_nonship_linkage/RESULT_ZH.md)

西非配对改分按同一 100% 旧候选量，在晚日为 135 艘／540 次计费额外，继承分 136／538，反号 137／537。七月原 22／49 逐日条件下八个预写额度均无可行分支，实际继承逐日 21／50 的敏感性要求只有继承分全额可行。NOAA 36 景的 72 次航线时空查询均为零，两套独立船载导航无同期域内船位，最近时标相差 2 秒。新增可评分面积为零，正式独立验收未评分。 [额度迁移](west_rd_pair_quota_transfer/RESULT_ZH.md) · [科学航测参照](marine_geophysics_navigation_admission/RESULT_ZH.md)

Swansea 读取 IW2 第 8 组全部 1,548 个包头并核验同次姿态与地球定向。1,925 个水面格中心的几何多普勒较生产几何为 +0.2590 至 +0.2608 Hz，假定地址 511.5 为电气零点的时刻距 ASF 聚焦中点 5.221 ms。姿态和正向命令下 −3／−6 dB 的两尺度水域仍为零，实际电气标定与同期标签待核。西非实测峰间连通可与错移对照区分，沿原高召阈 136／631→136／628，仅少三条未关联。七月改阈后的连通臂 136／651，正式独立验收未评分。 [Swansea 姿态](swansea_iw2_absolute_steering/RESULTS_ZH.md) · [峰间连通](west_rd_interpeak_bridge/RESULT_ZH.md)

西非可调整的成对排序和全部配对均完成每种子 2,363 步，约 300 等效轮。四分之一改分在事后同检 132 艘时为 302 次计费额外，全部配对 312，继承分 348；明确非船由 197 降至 181。七月冻结晚日高召点，新臂 136／631、继承 136／538。Swansea 的可测斜距与制图水面及静态模型相位条件交集在 250／500 m 下为 120.3125／112.0 km²，标称波束两档门限在两尺度均无合格格点。实际绝对指向及同期整景标签待核验，正式验收未评分。 [配对训练](west_rd_reversible_pair_ranking/RESULT_ZH.md) · [条件水域](swansea_iw2_water_support/RESULTS_ZH.md)

西非同次聚焦确认在固定候选上沿方位布置等格数椭圆，事后同检 132 艘的计费额外为 356，圆形为 359、旋转椭圆为 363、地面原分为 370；明确非船和重复数一致。七月锁定后沿方位为 142／1,401，未改善冻结工作点。EMODnet 7,357 条海洋赛帆船监督记录比对 145 件公开 L0 母景，新增同次域内船位零、独立覆盖零。正式验收未评分。 [方位确认](west_rd_azimuth_focus_confirmation/RESULT_ZH.md) · [移动帆船资料](emodnet_oceanrace_native_sailboat_admission/RESULT_ZH.md)

Swansea 第 8 组五块公开 VV 回波恢复 64×4,141 距压后原生 RD。两个历史泊位在 EGM96 零正高下对距离背景为 +1.56／+0.65 dB，均强于两侧异频，缺同期船体确认。西非真实双侧背景在原地面分高召点为 136 艘／630 次计费额外，基准 136／631，事后同检 132 艘均为 370。法国 Cerema 航摄与 145 个公开原始母景增加零同期水面。西雅图 2025 B783 的公开渡轮运营记录与雷达记录时段相容，特殊无 FDBAQ 归档匿名 403，缺回波与同秒船位。正式独立验收未评分。 [Swansea 距压](swansea_iw2_calibrated_rd/RESULT_ZH.md) · [西非双侧背景](west_rd_symmetric_band_guard/RESULT_ZH.md) · [法国航摄](cerema_ortho_native_water_overlap/RESULT_ZH.md) · [西雅图独立来源](s1cd_uncompressed_seattle_admission/RESULT_ZH.md)

西非 SAFE 两次历史场的高度字段通过播发斜距闭合检核。九月 426 个离岸点在字段作椭球高时斜距 RMS 为 0.130–0.149 mm。九月固定候选的 12 艘船、12 个明确非船共 72 个同支持原生 RD 窗实读，按 EGM2008 改位的两组中位对比分别下降 1.90、3.68 dB，反号对照上升。两侧对照约束进一步坐标假设，正式独立整域未评分。 [元数据与短窗](west_rd_vertical_reference/RESULT_ZH.md)

Swansea 两处由港方、民用船籍和博物馆支持的历史泊位点均落入 82C1 同次公开 IW2 VV 突发及第 8 组的实读时距支撑。64×1,505 的快时间 × 方位多普勒结果有效；距离压缩数值核验未通过，新增过境同期外部真值为零。暂无正式检测评分。 [历史泊位及原始回波入口](swansea_static_vessel_native/RESULT_ZH.md)

丹麦同次 30／33 原生 RD 短窗固定 8 dB 与 240 m 去重，在 4,200 个 50 m 格点以 EGM96 零物理高实测。双 DPSS 距同期 AIS 的最近距离 108.87→25.73 m、88.05→23.32 m，报警 7→6，200 m 均为 2／2。正号 Hann 仍为 1／2，反号为 2／2。未关联报警身份未知，正式验收未评分。 [高程和反号对照](denmark_iw2_geoid_grid/RESULT_ZH.md)

波兰第二次独立采集 2AE9 按前次正常高零点，在两处泊位均实读 64 脉冲。两处中心相对距离背景为 +0.92／+1.48 dB，均未同时超过左右异频对照。前后两次共四个泊位与日期组合仅一处中心同时超过两侧，历史泊位同期身份缺核验。该结果限制固定原生 RD 几何中心的适用范围。正式整域验收未评分。 [独立日期实读](gdansk_gdynia_2ae9_transfer/RESULT_ZH.md)

补核近期聚焦 SAR 对照实际采用 300、400 与 500 轮的不同配方。原生 RD 主表仍按同链 ESA 距压学生的 300 轮尺度，并保留 500 等效轮延长档。现有整域学生两档实做 2,088／3,480 步，冻结高召均为 136／165 艘和 538 次计费额外。正式独立验收未评分。 [训练对齐口径](PEER_TRAINING_BUDGET_ZH.md)

波兰官方垂直基准修正后，44A7 两个预定斜距中心移动约 10.57、10.70 格。预锁后重读同七个真实回波块，17 组中心高于 −8／+8 多普勒对照分别 3.65、15.84 dB，相对两侧距离背景仅 +0.73 dB。14 组中心仍低于 +8 格对照 4.53 dB。结果约束真实同链 RD 的绝对坐标和垂直基准；泊位水位、船体散射高度及同期独立真值仍待核实。 [高程来源及位移](gdansk_gdynia_geoid_sensitivity/RESULT_ZH.md) · [预锁实测复读](gdansk_gdynia_geoid_locked_rescore/RESULT_ZH.md)

波兰 44A7 的两处公开固定民用泊位已用 103D 生产辅助数据与精轨核对定位，锁后实际读取各 64 脉冲、共七个存储块。精确预定中心相对 +8 多普勒格对照分别为 −17.59 和 −3.49 dB，邻域峰可测但身份待核实。该结果建立了同一成像链的局部可复算几何和真实 RD，尚无过境时刻独立船体真值和整海评分。 [波兰原生几何](gdansk_gdynia_native_geometry/RESULT_ZH.md)

西非同 RMS 残差测试中，双侧排序头的小种子分差加权七月冻结高召为 136 艘与 571 次计费额外，继承分为 136／538。事后同检 132 艘，大分差权 298、一致权 328、统一缩幅 319 次额外。三种子一致性未带来稳定的冻结收益。五月 11／14 和七月 6 日已存候选中复核 54 个明确非船，只有 1 个旧 CNN 原分数值低于当前继承阈，普通副本缺少完整旧池及重建当前分的同口径输入。ShipWakes 和 VENµS 新档案均无可准入的同期船舶参考。正式确认未评分。 [等幅实测](west_rd_residual_seed_spread/RESULT_ZH.md) · [较早资料准入](west_rd_pre_july_input_admission/RESULT_ZH.md) · [新光学目录](venus_shipwakes_native_clock_screen/RESULT_ZH.md)

西非同角色歧义参考按候选共享的 200 m 参考集合去重。50 个训练区明确非船参考对应 16 条可用角色候选、13 个不共用参考的组，均未触及已用的 68 个身份。50 m 且有实测特征的 8 组全部高于继承高召阈，预写的弱分训练准入未达。100 m 只新增一个阈下代表，距最近参照 75.76 m。本核查不产生新的正式评分。 [同角色组实测](west_rd_nonship_group_supervision/RESULT_ZH.md)

西非七月训练区 97 个未能唯一关联的明确非船，83 个附近只有关联歧义，14 个无原候选。原候选的同类歧义参考有 50 个，尚需按空间组评估样本。重取 5×5 去重前实际峰，200 m 唯一关联新增 4 个带实测 VH 窗的参考。另沿标注位置回查并读取近距特征，在 50 m 和双特征支持下补进 2 个真实训练对象。每臂每种子 2,388 次更新，晚日事后同检 132 艘时新增样本臂 8,074 次计费额外，对应原样本 7,566、等频对照 7,308。法国 CLS 60 景时标全部核对，两近时交会均在内陆。波兰两处长期系泊的民用泊位在三景有同次突发，2024 年 10 月两个分组原始回波实读，尚无同期独立标注，正式验收未评分。 [候选关联](west_rd_train_proposal_admission/RESULT_ZH.md) · [近距训练](west_rd_missed_nonship_training/RESULT_ZH.md) · [CLS 时标](cls_label_archive_complete_screen/RESULT_ZH.md) · [波兰固定泊位](gdansk_gdynia_static_civil_pair/RESULT_ZH.md)

西非双侧排序头的按整景幅度缩小，在七月锁定的高召点三个种子均保持晚日 136 艘，计费额外 538→502，全部差值为未关联。只在七月选固定系数时，两头的高召点均选原分，联合点分别得到晚日 25／43 与 29／46。增加明确负例的入口核查得到 165 个训练区非船参考，其中 68 个可唯一配到有测量支持的候选且都已经使用，阈下仅 2 个。用无身份候选加约束后同检 132 艘需 551 或 603 次额外，仍高于原排序 348。OpenAerialMap 和爱尔兰港区核查未补充独立同期真值，正式工程指标未评分。 [整景幅度](west_rd_residual_centering/RESULT_ZH.md) · [固定系数](west_rd_residual_centering/FIXED_RESULT_ZH.md) · [训练监督核查](west_rd_unknown_score_anchor/RESULT_ZH.md) · [公开光学](openaerialmap_rf_coastal_intake/RESULT_ZH.md) · [爱尔兰港区](ireland_d3c7_harbour_archive/RESULT_ZH.md)

西非扩大双向改分支持的实际训练每臂每种子 2,363 次更新，约 300 等效轮。并集物理读数在原严格点由 28 艘／46 额外变为 53／70，七月冻结联合点晚日为 13／7。三种同预算排序损失在七月都未能锁定非空联合点。事后同检 132 艘，最佳排序损失需 4,762 次计费额外，点损失需 8,254 次，原排序需 348 次。NOAA／IHO 的 36 个公开母产品同期测深航线查询均未命中，Limhamn 无过境当天公开相机记录。正式工程确认仍未评分。 [双向实测](west_rd_signed_union/RESULT_ZH.md) · [同预算排序](west_rd_tail_objective/RESULT_ZH.md) · [船载测深](noaa_csb_native_coastal_reference/RESULT_ZH.md) · [港区相机](oresund_limhamn_camera_archive/RESULT_ZH.md)

西非同池扩大可改分覆盖。当前 17,884 个候选在任意有利双向改分和事后共享阈下，3 次计费预算内最多关联 116 艘。允许全短 VH 25,437 个候选双向改分 ±2 logit，乐观上界到 135 艘。短 VH 与旧物理支持并集 25,537 个候选双向 ±1 时到 134 艘，足以检验达到 132 艘的可能。原七月阈上并集仍至少保留 14 个明确非船。均为使用晚日参考身份的机会边界，正式工程指标未评分。 [支持扩展复算](west_rd_support_expansion_envelope/RESULT_ZH.md)

西非原冻结点的 29 艘漏检分解为无候选 6、仅阈下 17、阈上争用 6。全候选跨过境最大匹配 153 艘。在现有 17,884 个可改候选和 ±2 logit 的最乐观补分／扣分下，事后统一阈且计费额外不超过 3 时最多关联 17 艘。挪威不同脉冲双窗取算术均值，z≥4 报警 12→7，200 m 仍只匹配一条，240 m 由两条到一条。亚得里亚海岸基公开入口仅有近期影像，厄瓜多尔港口记录只有日／月级时钟，可评分船舶真值尚未扩大。 [西非可恢复性](west_rd_missed_ship_opportunity/RESULT_ZH.md) · [挪威不重叠双窗](norway_rd_disjoint_pair/RESULT_ZH.md) · [亚得里亚海岸站](adriatic_e642_camera_archive/RESULT_ZH.md) · [厄瓜多尔港口覆盖](ecuador_adc5_independent_port_scope/RESULT_ZH.md)

西非用约 300 等效轮、每臂三个配对种子比较点分类、实际配对与错配。15 艘早期阈下船只有 2 艘满足配对要求。提高弱船权重后，晚日冻结高召仍为 136／165 艘与 538 次计费额外，严格 28／46。挪威固定 16 窗去掉最高四窗后，第三条已知航迹的事后排名由 2,088 提前到 1,729，预写工作点在 200 m 仍匹配 1／4。核心海面每子点最多含两个不共享脉冲的完整窗。Labrador 2022 独立船载定位在过境内全部位于母景外，厄瓜多尔 ADC5 确认可读原始块与港口几何交集，缺同期船位。均未新增可评分船舶真值。 [弱船训练](west_rd_weak_positive_pair_weight/RESULT_ZH.md) · [挪威稳健汇聚](norway_rd_window_robustness/RESULT_ZH.md) · [Labrador 导航](labrador_sep2022_independent_nav/RESULT_ZH.md) · [ADC5 港口](ecuador_adc5_port_admission/RESULT_ZH.md)

挪威复算把排序和定位损失分开。200 m 下去重前、各臂去重后并集及联合去重后的完整候选均覆盖四条同期航迹；联合去重后前 6／32 条仍只覆盖一条，第二至第四条最早排 202／2,296／4,191。120 m 时去重前至联合去重的可达上限为 3→1。波罗的海 5996 的 ICOS 船载当日 1,092 条 GPS 样本没有同期相交，区域近时唯一一条来自固定海洋站。正式验收仍未评分。 [排序诊断](norway_rd_rank_suppression/RESULT_ZH.md) · [独立船载观察](baltic_icos_ship_admission/RESULT_ZH.md)

挪威同一 641.6043 km² 局部标准分融合 Hann 和双 DPSS 后，固定 z≥4 平均／最大／最小三臂报警 9／15／8，200 m 均只匹配 1／4。新旧六臂前 6、前 32 和固定阈报警的几何并集按主半径上界均只匹配一条，同源去重前 7,052 个不同局部峰可覆盖四条。前 6 个位置即使均视为不同真船，仍有三条已知漏检，召回上界 66.7%。正式海面真值和虚警密度尚未评分。 [挪威全域复核](norway_rd_postscore_fusion/RESULT_ZH.md)

西非功率指数在完整 30,606 候选上保留了评分，17,884 处有共同波形和置换支撑。约 300 等效轮的三臂均在七月选择零修正，晚日高召 136／165 艘及 538 次计费额外、严格 28／46。芬兰 Syke 的船载 FerryBox 精查 14 次波罗的海过境，12 次近时窗共见 256 条可用记录，原始母片内为 0，另三次的突发范围复核也无匹配。没有新增可用于联合验收的同期全船真值。 [全候选对照](west_rd_exponent_agreement/RESULT_ZH.md) · [船载档案](baltic_syke_ferrybox_reference/RESULT_ZH.md)

大贝尔特复读三张岸基 JPEG，水印相对文件时刻相差约 1 小时 59 分，三个标注处均不能辨认船体。原严格配对属于发布文件时刻和 AIS，实际曝光同步未核实，旧报告已注明。伊比利亚及英爱五个公开 Sentinel-1 IW 母产品实读回波首块共 963,039 字节。两次瓦伦西亚约 809 个同期窗口船载导航时刻均在对应名义足迹外，两次 Cefas 查询没有目标时段的有效记录，另一西班牙过境档案覆盖仍未知。正式验收未新增可评分范围。 [原帧时钟](great_belt_camera_frame_validation/RESULT_ZH.md) · [船载导航](iberian_open_fleet_admission/RESULT_ZH.md)

固定等能量 Hann／双 DPSS 融合在丹麦同采集维持七条报警，200 m 匹配从原 Hann 的一条到两条。独立挪威原逐子点 16 窗方案固定经典阈输出 12→9 条、200 m 匹配保持 1／4、240 m 2→1，减少的报警身份未知。查尔斯顿 X 波段补充观测的外部岸基相机历史帧匿名未获，未增加海面或参照。正式验收仍待评分。 [丹麦融合](denmark_iw2_equal_power_mix/RESULT_ZH.md) · [挪威融合](norway_dpss_hann_equal_blend/RESULT_ZH.md) · [查尔斯顿影像](charleston_webcoos_reference/RESULT_ZH.md)

西非四臂三种子 300 等效轮的 Hann、同宽双 Hann差值、双 DPSS 差值和同日错配，在 200 m 七月冻结幅度下晚日高召均为 136／165 艘和 538 次计费额外，严格均为 28／46。丹麦真实谱线投影复算原门槛后合计报警 7→4，200 m 匹配仍为 1／2，120 m 从 1 降为 0，新增分支未挽回双 DPSS 所恢复的第 30 组。未知报警身份和正式评估仍未核验。 [西非等预算](west_rd_dpss_residual_transfer/RESULT_ZH.md) · [丹麦谱线](denmark_iw2_spectral_line/RESULT_ZH.md)

挪威在原 Hann 指引的逐子点 16 窗、同一 641.6043 km² 上复算原经典阈值后，Hann／单 DPSS／双 DPSS 报警数为 12／11／12。200 m 各匹配 1／4 条同期航迹，240 m 为 2／2／1。120 m 为 0／0／1。单窗少一条身份未知报警，双窗未重现丹麦的主口径召回收益。CNN 双窗少警的同时失去原同一冻结点的一条匹配。完整真值与正式验收仍待核验。 [16 窗复核](norway_dpss_guided_window/RESULT_ZH.md)

丹麦等半功率宽度双 Hann 未复现双 DPSS 新增关联，同次实际频谱与关联两次逐字节重现。挪威另一过境的 641.6043 km² 在按原 81 个 128 脉冲窗读出，固定局部阈值 Hann／单 DPSS／双 DPSS 分别报警 75／66／49 次，三支的四条同期航迹均无匹配。渔业官方电子作业日志完整覆盖目标日期，两个实际搜索组的名义上界内没有新增同期位置参照。正式工程验收仍未评分。 [等宽对照](denmark_iw2_bandwidth_control/RESULT_ZH.md) · [挪威复核](norway_dpss_cross_acquisition/RESULT_ZH.md) · [渔业独立记录](norway_ers_reference_intake/RESULT_ZH.md)

丹麦第 30 组的双 DPSS 功率均值在相同 2 条报警下恢复一条同期 AIS 匹配，275.73→108.87 m。第 33 组三臂均命中，双窗最近距离 88.05 m、原 Hann 23.32 m。同采集两组共七条报警，双窗两条关联，其余身份未知。西非多间隔相位闭合 300 等效轮的真与错置冻结高召均 136／538、严格 28／46。大贝尔特核实目录科学 ZIP 与 ISO XML 的各自编号，主片匿名仍需登录。正式整域验收未评分。 [丹麦多窗实测](denmark_iw2_multitaper/RESULT_ZH.md) · [西非训练](west_rd_lag_phase_closure/RESULT_ZH.md) · [原始交付](great_belt_raw_delivery_crosscheck/RESULT_ZH.md)

大贝尔特新过境的公开岸基图像有三个 AIS 关联船框落在区域 IW1 时间包络，严格逐突发时间和足迹后留一个同期参照。四个官方 RAW 匿名请求均 401，完整船舶真值和原生 RD 未入场。四月丹麦等报警数的三臂定位对照中，第 30 组最近距离为 275.73／246.29／261.70 m，三臂均未配对。第 33 组 23.32／86.41／86.41 m，三臂均匹配。正式独立采集验收待评分。 [新过境](great_belt_camera_raw_admission/RESULT_ZH.md) · [同场峰值定位](denmark_nms_centroid_ablation/RESULT_ZH.md)

十月另一次丹麦过境的 11 个 IW2/VV 组完成包头配对，仅第 3 组在丹麦水面有约 10.54 km² 名义交集，官方紧时序民用 AIS 参照为 0。Ai2 专家点检测标注的 2,913 个聚焦产品与 145 个匿名 RFInject 母产品没有合格的同次采集时钟配对。西非邻峰竞争 300 等效轮四臂高召冻结均为 136／165 艘及 538 次计费额外报警，真实邻峰与错配严格点均为 30／58。正式独立验收仍未评分。 [十月 IW2](denmark_october_iw2_refcheck/RESULT_ZH.md) · [Ai2 交叉](ai2_manual_reference_join/RESULT_ZH.md) · [300 轮排序对照](west_rd_neighbor_score_stability/RESULT_ZH.md)

丹麦同次采集核完其余十个 IW2 组的公开包头，第 30 组新增一条不同同期 AIS 参照。复用第 33 组固定规则覆盖第 30 组 6.00 km²，得到 2 条报警，最近距同期参照 275.73 m，在主口径 200 m 未配对。去重前有 7 个通过门槛的格点在主半径内。两组合计一匹配一漏配，缺完整真值和独立采集验收。原生 RD 的 300／500 等效轮继续按公开 ESA 同链配方和近期训练对照记录。 [第 30 组](denmark_iw2_group30_blind/RESULT_ZH.md) · [十组几何](denmark_other_iw2_admission/RESULT_ZH.md) · [作者配方](PEER_TRAINING_BUDGET_ZH.md)

丹麦第 33 组已在 4.5 km² 条件支持区执行只输入原生 RD 的预定盲搜索。1,800 格均可测，去重 5 条，其中 1 条距唯一同期 AIS 23.32 m。其余四条身份未核实，完整误报与正式验收尚未评分。已知位置的原生峰比三臂控制高 11.38–11.83 dB，短注记法复核两极化成像。西非强脉冲删样 300 轮保持冻结高召点 136／631，独立影像目录未补齐全船清单。 [丹麦盲搜索](denmark_april_iw2_focused_reference/BLIND_DIAGNOSTIC_ZH.md) · [双域读出](denmark_april_iw2_focused_reference/RD_VISIBILITY_ZH.md) · [西非对照](west_pulse_trim_leverage/RESULT_ZH.md) · [独立参照覆盖](denmark_iw2_independent_visibility/RESULT_ZH.md)

丹麦同期船位的静止、实际视线速度和反号可见性诊断已记录。当前公开波形重新获取中断，RD 原生读数未形成，已验证的同期船位和实测波束几何有效。 [原生核查状态](denmark_april_iw2_focused_reference/RD_VISIBILITY_ZH.md)

丹麦第 33 组在 64 脉冲中点得到 1 艘处于 500 m 网格共同 −6 dB 支持内的同期 AIS 船，名义足迹 12 艘，四个聚焦小窗内零。西非新共轭侧轨模型完成相同 300 轮配方，七月仍锁零修正，后期高召点仍 136／631。科考导航补核纠正 5 条日期误录，7 个对应日逐分钟定位无场内。未形成独立正式检测工作点。 [同期船位](denmark_april_iw2_focused_reference/RESULT_ZH.md) · [等预算模型](west_guard_conjugate_prediction/RESULT_ZH.md) · [船载参照](research_ship_missing_geography/RESULT_ZH.md)

丹麦 IW2 四个 410 m 窗中，6,724 个样点的同期 VV/VH 成像读数均有效，预定峰门无入场响应，覆盖仅 0.6724 km²。西非 2019/2020 年度火炬在 750 m 历史门控中把 631 次额外报警减至 612，少检 3 艘，原位没有稳定胜过平移对照。因果模型和正式评分未变动。 [同次成像](denmark_april_iw2_focused_reference/RESULT_ZH.md) · [年度火炬](west_year2020_thermal_replay/RESULT_ZH.md)

丹麦 4 月 3 日 IW2 第 33 组已完成 64 个全距离实测脉冲和独立地理复读。250 m 格稳健距离支持为 527.1875 km²，三种轴偏同时通过 −6 dB 为 11.25 km²、−3 dB 为零。同期身份和正式整域评分仍未建立。 [实测几何](denmark_april_iw2_geometry/RESULT_ZH.md)

西非三次过境的 NASA 双载荷年度表完整读入并重现，图幅内三小时无水上热异常。NOAA 历史科考航线中 68 个有时序候选的公开原始母景均无空间交集，另三个同日科考候选以实际船载分钟记录排除场内。休斯敦的 CDSE STAC 未公开提出的 Level‑0，跨星夏威夷教程可取原始文件头，实测回波仍受内层格式限制。 [热异常](west_same_date_thermal_reference/RESULT_ZH.md) · [科考船位](research_ship_track_admission/RESULT_ZH.md) · [原始样例与休斯敦准入](gmtsar_hawaii_raw_admission/RESULT_ZH.md)

下一批同链 RD 论文比较确认 300 等效轮主档、500 延长档。11 月 MEGFNet 的聚焦 SAR 统一 300 轮，NSFA–AQE CenterOBB 的 SSDD+ 原训练为 400 轮，HRSID 累计微调 100 轮。外部复现各用其公开配方。三项现有预算测试重新通过。 [训练预算与出处](PEER_TRAINING_BUDGET_ZH.md)

丹麦 4 月 3 日在此前未实测的 IW2 完整组中，按公开几何选定第 33 组并解码中心块的 145,985 个有限非零复数。名义新增海面 584.797 km²，实际搜索面积、同次逐船和得分尚待核验。 [IW2 覆盖核验](denmark_april_iw2_extension/RESULT_ZH.md)

威尔士 82C1 三个实测 64 脉冲窗由同次生产时标与精轨地理投影。250 m 网格的全脉冲距离并集为 742.50 km²，零轴偏 −3 dB 为 48.4375 km²，三种 ±0.05° 指向情形共同通过 −3 dB 的面积为零。Erebus、RNLI 与 Cefas GPS 仍无同时场内船位，正式实搜面积和检测指标未评分。 [地理实测](celtic_82c1_georeferenced_rd/RESULT_ZH.md) · [民用船位核查](wales_82c1_event_evidence/RESULT_ZH.md)

威尔士 82C1 的公开光学与夜光目录未获秒级同次图幅，最近相交 Sentinel‑2 约早 6 小时 29 分钟。M5 小时站点距准确母景多边形约 17 km，两处威尔士制图站点仍待同期定位。西非双极化方向特征在七月三次额外锁点晚日为 38 艘、112 次额外，整景低误报告警未过门槛。 [独立光学](wales_optical_support/RESULT_ZH.md) · [固定站点](wales_external_nonship_sites/RESULT_ZH.md) · [西非尾部](west_rd_antipodal_tail/RESULT_ZH.md)

休斯敦同一 NOAA 日档以两种传输方式完整读取，压缩对象 SHA-256 逐字节一致。27 个同次名义突发的全日比对为 300 艘紧时序民船，报告速度至少 1 节 105 艘。直接或通过速度一致性门槛的为 210 艘、88 艘至少 1 节。实际原始回波和工程搜索评分仍待核验。 [全日整幅](houston_full_scene_ais/RESULT_ZH.md)

休斯敦 NOAA 全日扫描发现原 4 MiB 前缀漏掉目标窗内全国 3,998 条报位，港湾五个 IW1 名义突发和海图水面内全日紧时序为 193 艘。西非 30,606 个 RD 候选全获分，锚定起伏比仍未过工程门槛。威尔士近海 82C1 实读原始回波，35 个突发时钟配对并集名义海面 29,053.59 km²，未获足够同期船位。 [休斯敦全日](houston_full_ais_time/RESULT_ZH.md) · [西非全候选](west_rd_ring_spread/RESULT_ZH.md) · [威尔士源准入](celtic_82c1_iw_admission/RESULT_ZH.md)

休斯敦 27 个同次名义突发的 AIS 范围复读复现 259 艘。更紧的直接报位或报告航速航向一致的双侧插值为 155 艘，其中 69 艘至少 1 节。三突发制图水域名义并集 4,032.87 km²，同时覆盖港湾、其他近岸与外海。真实回波仍待取得。 [AIS 时配准](houston_ais_clock_sensitivity/RESULT_ZH.md) · [读取规划](houston_iw_acquisition_plan/RESULT_ZH.md)

休斯敦在 27 个同次名义突发的制图水面内，从 NOAA 官方 4 MiB 前缀核得 259 艘紧时序民船，92 艘至少 1 节。全日时窗覆盖与实际回波仍待核验。ESA A50C 内陆公开样例独立复读解码 VV 与 VH 各 48 个同步 IW 脉冲，得到两份 48×512 原生 RD。正式海事评分未开始。 [休斯敦船位](houston_ais_scene_coverage/RESULT_ZH.md) · [双极化原始解码](a50c_native_dualpol_rd/RESULT_ZH.md)

休斯敦 27 个同次突发核得 NOAA 制图水面 8,688.97 km²，港湾小域 1,181.69 km²。西非真实第二距离模板未超过扰时对照，同支持短 VH 无法影响的 130 次计费额外已高于 3 次预算。正式 Sentinel‑1 IW 独立评分仍待实测回波和完整参照。 [休斯敦水域](houston_iw_burst_area/RESULT_ZH.md) · [西非短窗](west_range_psf_persistence/RESULT_ZH.md)

西非 500 轮原序 Mamba 复训一致，同检 132 艘的计费额外从 300 轮的 651 降至 496，原检测器为 370。各自冻结高召点为 137／1,162 和 136／1,237。纽约湾 10 艘地图水域参照均不落在 5.4706 km² 实测三窗并集。正式独立 Sentinel‑1 IW 未评分。 [500 轮复验](west_mamba_500_extension/RESULT_ZH.md) · [纽约湾支撑](ny_bight_oct01_wide_reference/RESULT_ZH.md)

挪威在同一 641.6043 km² 实测支持上加入径向速度和斜距修正，历史 z≥4、240 m 条件由静止 12 次报警、匹配 2／4 条变为 32 次、匹配 1／4 条。近期训练预算新增核对聚焦 GRD 的 OSSDD 25 轮和 StreamAZ 聚焦学生的 300 轮上限、57 轮选点。正式独立工程评分未完成。 [挪威实测](norway_rd_velocity_bank/RESULT_ZH.md) · [训练配方](PEER_TRAINING_BUDGET_ZH.md) 休斯敦已从官方聚焦清单确认对应原始采集，原始数据目录可查，波形仍待取得。[同次配对](houston_056f_exact_grd_pair/RESULT_ZH.md)

西非允许七月少匹配一艘时，同实测支持的原分剔警，在两晚日为 136／165 艘、554 次计费额外；允许两艘时为 134／165 艘、483 次，真实时序交互为 134／165 艘、628 次。婆罗洲两个新同轨独立日期采用同一登记及对照，五处中四处在两日两极化都强于各自海面对照最高值。新日期未获原生回波，正式独立 Sentinel-1 IW 评分未开始。 [工作点](west_guard_timing_loss_budget/RESULT_ZH.md) · [跨日期聚焦图](borneo_two_date_focused_persistence/RESULT_ZH.md)

婆罗洲真实回波用完全不重叠的脉冲复测同一四处设施与水面，相干功率的设施优势中位 +13.62→+11.73 dB，3／4 两次均为正。同次 42E3 聚焦图在五个登记点的 VV、VH 各有 4 处超过所有匹配海面对照，双极化峰距中位 14.27 m。西非四个规则各 330 个可触发阈均未通过七月保身份条件，其晚日在 136／165 艘、631 次计费额外的工作点零剔除。新奥尔良公有 CPHD 已实读，已读 NOAA 前缀核得 3 艘符合较紧时序的民船，实际 RD 海域及完整水域参照仍待核验。正式验收未评分。 [聚焦证据](borneo_3aed_grd_fixed_crosscheck/RESULT_ZH.md) · [脉冲复测](borneo_disjoint_facility_echo/RESULT_ZH.md) · [西非](west_guard_timing_interaction/RESULT_ZH.md) · [新奥尔良](new_orleans_feb09_official_reference/RESULT_ZH.md)

旧金山 12 月 4 日已完成 NOAA 官方逐点日期档对过境六分钟窗的真实时地、船类与速度筛选。较紧时间口径合并后，三方名义足迹有 3 艘合格民船，20 m 内缩水域只有 1 艘，低于本轮每景 4 艘的参考门槛。西非实测残余多普勒在 23 个可测候选上物理方向 11 胜、反号 12 胜。对历史工作点加剔警同时少 3 艘和 3 次计费额外。正式独立确认未评分。 [官方参照](sf_dec04_official_projection/RESULT_ZH.md) · [西非实测](west_carrier_envelope_transfer/RESULT_ZH.md)

婆罗洲已执行带预先冻结清单的实波形对照，两窗四处设施和八处邻近海面。相干中位差 +13.62 dB，非相干 −0.11 dB，设施当日状态和对照水域无船仍缺独立核验。波罗的海 −14.47 Hz 折叠偏差在第 25 组两项留出改善，迁到第 31 组两距离带均变差。正式验收未评分。 [实测固定设施](borneo_3aed_facility_echo/RESULT_ZH.md) · [扫频迁移](baltic_clutter_scan_transfer/RESULT_ZH.md)

婆罗洲固定设施偏零多普勒窗进一步用本次 IW2/VH 生产方向图复核。相对 −3 dB 角区间为 −0.087943° 到 +0.081043°。各假定轴偏分别有 5／4 处能选窗，同时跨三个假定轴偏的同一 64 脉冲窗均为 0 处。正式评分未开始。 [标定复算](borneo_3aed_fixed_calibrated_pattern/RESULT_ZH.md)

婆罗洲第 28、31 组实读首尾包，5／4 处名义固定设施均在各自完整斜距范围内，但零多普勒居中规则下均无合格 64 脉冲窗。相同假定 TOPS 扫描模型下两组各最多 3 个候选可共享偏零多普勒窗。设施回波未读，独立工程评分未开始。 [两组实测包与地面几何](borneo_3aed_fixed_range_controls/RESULT_ZH.md)

波罗的海生产方位增益 −3 dB 宽 0.171°，原 800 m 方位邻域下 64 脉冲代理面积为零。零轴偏且 400 m 邻域时为 3,100.75 km²，尚缺实际指向和可评分海面。婆罗洲现已读得 64×10,186 原生 RD，五处固定候选均无所选窗口的完整距离支撑。波士顿新增一份确信同期的运动民船观测，西非 1,231 个数据头未提供同窗一阶距离模糊母点。正式独立确认未评分。 [波罗的海](baltic_production_antenna_support/RESULT_ZH.md) · [婆罗洲](borneo_3aed_water_read/RESULT_ZH.md) · [波士顿](boston_march15_official_reference/RESULT_ZH.md) · [西非](west_range_ambiguity_admission/RESULT_ZH.md)

RD 论文比较 300 等效轮主档、500 轮延长档，复现外部方法另按作者已确认配方。西非两历史过境共用可用性和原分层内的单调规则，以三次额外报警最多匹配 125／165 艘；匹配 132 艘至少需 10 次，分日最有利值为 4。四日 VH 四块脉冲强同步事件为零；婆罗洲补入五个固定民用设施候选；韩国近岸同时双星实际脉冲记录重叠 2.760 秒。正式独立工程确认未评分。 [训练预算](PEER_TRAINING_BUDGET_ZH.md) · [共用规则](west_shared_guard_resolution/RESULT_ZH.md) · [脉冲检验](west_receiver_common_mode/RESULT_ZH.md) · [设施参照](borneo_3aed_fixed_reference/RESULT_ZH.md) · [双星 PVP](commercial_simultaneous_civil_looks/RESULT_ZH.md)

长滩 8 月 16 日官方 NOAA 全天档 933.7 万条按实测水域匹配，120 秒民船由 3 增至 5，静止 3、真实选速 1、旋转 3，固定阈各臂零命中。旧金山 12 月 6 日各岸线一艘可评，200 m 半窗第 4 名，原全窗第 9、6 名，120 m 结论随岸线变。直布罗陀同次名义 234 框海侧 218，岸线歧义保留。SARFish 150 个公开测试母景与 145 个可读 RFInject 无同次。正式独立 Sentinel‑1 未评分。 [长滩](long_beach_aug16_official_references/RESULT_ZH.md) · [旧金山](sf_dec06_rd_detection/RESULT_ZH.md) · [直布罗陀](ls_ssdd_gibraltar_coast_reference/RESULT_ZH.md) · [公开留出](sarfish_holdout_honduras_reference/RESULT_ZH.md)

直布罗陀 LS‑SSDD 第 15 景从 56 张作者 VV 裁片和官方 VV 建立像素映射。四个原生留出窗口的整数峰支持左右翻转和像素中心缩放。248 个作者框有 234 个的中心及四角在原始名义足迹内。原始波形仍未取得，正式独立工程计分未开始。Umbra 论文高雄 D 的旧对象匹配八个孔径网格，尚无完整民用船舶参照。 [配准与名义覆盖](ls_ssdd_gibraltar_registration/RESULT_ZH.md) · [公开入口](ls_ssdd_8d3a_and_kaohsiung_reference/RESULT_ZH.md) · [高雄对象](umbra_thesis_taiwan_match/RESULT_ZH.md)

LS‑SSDD 第 14 景的手册编号实际覆盖阿曼湾而论文标为加的斯湾。第 15 景与直布罗陀相符，公开 GRD 头部和 210 个定位点已实读，作者 JPEG 无同格变换。另核实三处 Umbra 公开候选可复现 KTH 孔径网格，独立光学目录的 79 个受限查询无同期候选，均未新增正式参照。 [GRD 源几何](ls_ssdd_test_grd_source_geometry/RESULT_ZH.md) · [Umbra 孔径指纹](umbra_thesis_scene_match/RESULT_ZH.md) · [非雷达目录](non_sar_catalogue_coastal_screen/RESULT_ZH.md)

LS‑SSDD 手册所列的 15 个 GRDH 编号均找到同次 Level‑0 产品，五幅作者测试景的 2,378 个船框已实读统计，原始回波匿名读取未通过。十月四窗经典前 56 个报警在 120 m 内与 12 艘表观位置关联，固定船与报警后只保留 1 条地面关联，切向误差中位 438.8→30.4 m。正式独立过境仍未评分。 [整景数据](ls_ssdd_whole_scene_l0_admission/RESULT_ZH.md) · [固定报警定位](october_fixed_alarm_motion/RESULT_ZH.md)

正式比较对齐 300 等效轮，500 轮检验延长影响，外部基线使用作者可核配置。十月 5,615.078 km² 的历史水面完成互斥半窗回放及距离半区修正，前 56／280 个报警以 200 m 匹配 2／2 艘，四窗功率均值为 2／3 艘，原 85 窗为 1／1 艘。NASA 六景近时核查和十月日图层均未补齐独立逐船真值。 [预算](PEER_TRAINING_BUDGET_ZH.md) · [波形复验](october_corrected_split_ranking/RESULT_ZH.md) · [NASA 光学](iss_optical_overlap_probe/RESULT_ZH.md) · [外部日图层](october_daily_external_raster/RESULT_ZH.md)

三套外部反射器坐标目录与 RFInject 的 145 个公开母景无交集。Wettzell 同站覆盖已核验，但单枚降轨反射器的相心 XYZ 与历元仍缺。 [独立反射器坐标核验](independent_reflector_crosscheck/RESULT_ZH.md)

旧金山同一频带在 64／256 脉冲上先锁后评。相同水域和 5 艘独立参照下，两半窗重复排序首次找回四艘所需报警从 30 降到 12，两个固定工作点均不发报警。静态 256 脉冲在 z≥4 报 3 次，匹配 1 艘。正式独立 Sentinel-1 IW 仍未评分。 [孔径诊断](sf_dec05_aperture_length/RESULT_ZH.md)

Wettzell 2024 年 7 月 3 日同次 IW2 记录与官方反射器标定站一致，已验两个各 32 脉冲的头部和生产参数，预定距离零点修正 94.7715 m。尚未取得用于盲定位评分的单枚反射器精确相心。本轮未读该场复波形。 [Wettzell 入场](wettzell_calibration_admission/RESULT_ZH.md)

旧金山 Umbra 短窗已按固定阈评分。保留 5 艘参照的 3.071808 km² 几何水域，静态 RD 在 z≥4 无报警，前 20 匹配 2 艘，首次匹配 4 艘需 34 个报警。爱尔兰西岸 IW 已核验 60,190 个复数样点，声称的同期公开参照未在景内。Sentinel-1 IW 正式独立评分仍未完成。 [冻结回放](sf_dec05_rd_detection/RESULT_ZH.md) · [波束模型](sf_dec05_beam_mask/RESULT_ZH.md) · [爱尔兰原生入场](ireland_d3c7_reference/RESULT_ZH.md)

挪威西海岸 D14F 匹配了 37 个同次 SLC 时段，并实读首组 64×3,000 原始复数样点。七类 ICES 科考观测在过境近时无合格点，光学晚于或早于门槛，港口记录无实测坐标。该景独立船位缺失，工程评分未开始。 [挪威数据入场](west_norway_d14f_reference/RESULT_ZH.md)

瓦伦西亚同次生产斜距零点需调 97.405 m，两处旧窗逐地物相干改善中位 +5.82 和 +4.24 dB。独立目录核验同次九段原生首包最大差 11 μs。旧金山两景取得岸线实读和独立船位的海面交集，12 月 5 日五个民用船参照通过已读 FX 窗的名义距离和多普勒支持筛查。正式独立过境仍未评分。 [物理时标实测](valencia_physical_timing/RESULT_ZH.md) · [生产时标](valencia_slc_burst_time_reference/RESULT_ZH.md) · [旧金山海面参照](sf_authoritative_water_pair/RESULT_ZH.md) [旧金山短窗支持](sf_dec05_supported_refs/RESULT_ZH.md)

实测短脉冲原序 Mamba 同检 132 艘的额外报警随 100、160、300 轮从 1,043 降到 728 和 651，原检测为 370。300 轮在七月锁定高召点检出 137 艘、计费 1,162 次。正式独立采集仍未评分。 [训练长度实测](west_mamba_length_profile/RESULT_ZH.md)

后续 RD 学生采用 300 等效轮主档、500 轮延长档，同时报告实际更新数和独立对象数。瓦伦西亚同次生产 AUX 实读与回波包头支持两窗相对方位变化，查表俯仰增益相差约 0.006 dB，绝对方位仍待校准。 [训练预算依据](PEER_TRAINING_BUDGET_ZH.md) · [同次波束核验](valencia_electronic_beam/RESULT_ZH.md)

十月 75 个原生 RD 报警都有完整实测包络，按同次官方两程天线图直接移动后历史地面匹配从 4／14 降到 0；一致性门槛未放行任何移动。给定历史所需方向时，12 个表观匹配中只有 4 个的相关高于零位移。正式独立过境仍未评分。 [沿轨包络校正核验](october_envelope_position/RESULT_ZH.md)

瓦伦西亚用实测地球定向和同次精轨核验 25 条下传姿态，候选机械轴均符合右视，投影回两处原生窗的方位角改变量均约 +0.00035°。南冰岛原生双极化共同支持 81 个海格，留出峰位间距约 190–240 m，均未达 120 m。 [瓦伦西亚机械轴](valencia_attitude_frames/RESULT_ZH.md) · [冰岛双极化留出](iceland_polar_holdout/RESULT_ZH.md)

智利巴塔哥尼亚新日期实读公开 VH 原始回波和同日四份 VMS 报告，近时没有合格匹配船位。 [智利实读](patagonia_iw_vms_admission/RESULT_ZH.md)

瓦伦西亚同次 GRD 官方标注实读 25 条下传来源姿态四元数，两处 RD 窗的真实时间均被记录夹住。坐标轴和绝对波束方向待核定。佛罗里达 RFI 公开候选已完成目标目录、同日船位和有限回波输运筛查，目标回波和合格同期船位均未入场。 [瓦伦西亚姿态与时标](valencia_downlink_attitude/RESULT_ZH.md) · [佛罗里达准入](opensar_rfi_florida_reference/RESULT_ZH.md)

十月 5,615.08 km² 实测 VV 海面，在相同 56 个报警和 240 m 关联下，官方扫频速率约束的 16 窗选择把冻结 CNN 的历史匹配由 1／14 提至 4／14；表观与地面定位仍有差距。瓦伦西亚第二处原样迁移偏移未复现增益。西非 32 脉冲覆盖恢复搜索圆，固定对照仍少于原门槛。正式独立评分仍待完成。 [十月跨景选窗](october_tops_window_transfer/RESULT_ZH.md) · [瓦伦西亚第二处](valencia_grd_second_locality/RESULT_ZH.md) · [西非短窗核验](west_chart_native_rd_short/RESULT_ZH.md)

波罗的海第二套公开船位在既有 5,615.08 km² 实搜区只找到一条可用航迹，与官方 14 个键中的一个重叠，两套资料的段中点位置相差 105.43 m。西非固定海图点的原生覆盖在两期最多为 60 和 10 脉冲，均缺原方案的完整 64 脉冲。 [波罗的海双源复核](baltic_2024_aisstream_points/RESULT_ZH.md) · [西非原生窗覆盖](west_chart_native_rd_tiepoint/RESULT_ZH.md)

挪威两段实测 641.60 km² 上，TOPS 选窗在固定 240 m 历史匹配下从 0／4 到 2／4，原局部阈值报警从 75 到 12；120 m 仍为零。瓦伦西亚同次建筑空间留出 6／8 点超过预定邻窗。西非固定海图点出现五期 GRD 与独立 Landsat 实测复现。萨凡纳新增同期 NOAA 实点，独立 Sentinel-1 原始测量仍需登录，主验收未评分。 [挪威选窗](norway_beam_window_gate/RESULT_ZH.md) · [瓦伦西亚定位留出](valencia_grd_static_alignment/RESULT_ZH.md) · [西非固定点](west_chart_grd_tiepoint/RESULT_ZH.md) · [美国逐点准入](us_2024_iw_point_admission/RESULT_ZH.md)

内河辅助核验实读密苏里河一景公开 IW 第 0 组的复回波数组元数据。USGS 局部核查确认 13.87 km² 地图水面，NOAA 4 MiB 日档前缀时间不单调，未形成同期逐船参照。 [密苏里河资料准入](inland_missouri_july08_iw/RESULT_ZH.md)

原生 RD 的后续主档为 300 等效轮。按近期距压公开配方估算的 7,800 与 42,800 次名义更新数，已在相同 167 个历史对象上实际执行两档小头训练。最长档的固定阈值损失使七月冻结点在晚日回放从 136／538 变为 136／534，只减少未关联报警。正式独立过境仍未评分。 [训练长度证据](west_rd_update_count_anchor/RESULT_ZH.md)

瓦伦西亚匿名实读同次 VH GRD 的 210 个官方定位格点，港区附近三点在公开精轨复算中的最大斜距差约 1.94 cm。实测 RD 码头的相位对照多数同向，三个距离假设的功率中位数均低于邻窗，绝对配准与搜索面积待核定。西非另核实一处两期资料均记载的固定设施，尚无与现有报警的关联。 [同次地理读数](valencia_port_ground_readout/RESULT_ZH.md) · [西非独立旁证](west_2020_chart_independent_reference/RESULT_ZH.md)

异地筛查实读英吉利海峡、瓜亚基尔湾、洪都拉斯湾三景的公开原始产品和复回波数组元数据。同期查得的公开气象与海上应急档案没有形成可定位的独立船舶分母。 [三个沿海候选](alternative_civilian_iw_archives/RESULT_ZH.md)

瓦伦西亚按港区斜距重新实读第 8 组晚段，取得 32×4,921 原生 RD 和 1.04 MB 实际复数回波传输。名义地面海格已核对，实际照射、可搜索面积和逐船参照尚待核定。 [改正取样及实测回波](valencia_port_target_window/RESULT_ZH.md)

拉布拉多 2025 年 3 月 15 日原始产品的约 54,202 km² 名义多边形仅与地图海面相交约 56.63 km²。已核验匿名 VH 元数据，尚无同期独立船位或实测可搜水面。 [拉布拉多准入核验](labrador_iw_march15_admission/RESULT_ZH.md)

拒绝未复核或缺测报警后，695 次复核的七月冻结高召点历史回放为 133 艘和 481 次额外。减半时理想匹配上界仅 108 艘。瓦伦西亚先前短窗离港区斜距超过 11 km。 主验收仍未评分。

[真实复核负载与锁点](west_review_budget/RESULT_ZH.md) · [原短窗的地理斜距核验](valencia_rd_footprint/RESULT_ZH.md) · [瓦伦西亚同期参照缺口](valencia_may_static_reference/RESULT_ZH.md)

新核验瓦伦西亚 Sentinel‑1C IW3 的两组公开 VH 原始回波及同期 26 艘港务实报。两组已生成 32×512 原生 RD，实际搜索面及可定位的独立船舶参考尚待核验。

[瓦伦西亚原生 RD 和港务核验](s1_iw_valencia_may2025/RESULT_ZH.md) · [公开逐点档案范围](valencia_may_point_sources/RESULT_ZH.md)

父级 SAFE 逐格核验补回 23 个明确非船位置，七月高召冻结点仍为 136 艘和 538 次额外。波罗的海 52 格位置相关的公开回波盲算及官方 IW3 仪器参数已核验。 当前名义波束下的盲算未取得一致相位判别，独立整景评分仍待核验。

[父级有效区训练对照](west_vh_parent_mask/RESULT_ZH.md) · [缺读原因与范围](west_vh_time_boundary_recovery/RESULT_ZH.md) · [波罗的海数值盲算](baltic_ground_search/RESULT_ZH.md)

旧金山湾 12 月 5 日和 6 日两景已实测原生窄带 RD，USGS 海面交集为 3.7015 和 4.3861 km²。水域向内缩 20 m 后，同期民船参照为 5 和 1。可优先验证 12 月 5 日的港区算法；适用于独立 Umbra 数据诊断，Sentinel‑1 IW 工程评分仍未执行。

[实际窄带 RD](independent_sf_fx64_probe/RESULT_ZH.md) · [USGS 水面与同期参照](sf_federal_water_mask/RESULT_ZH.md)

新核验的旧金山湾两景在三方共同足迹内分别有 8 艘、5 艘同期民船，均实读同产品原始相位历史样本。各景约 24–25 km²，共同可搜水域和正式评分尚待验证。

[旧金山湾和波士顿独立采集核验](independent_open_pair_novel/RESULT_ZH.md)

早期三次过境新增 133 艘船与 50 个明确非船的同定义 VH 读数。等步数扩充后，七月锁定高召点仍为 136／165 艘和 538 次额外。当前读数在原阈下无法降分的明确非船有 47 个。波罗的海两组完整回波在所有 64 脉冲起点均通过距压和 RD 有效性检查，3,100.75 km² 仍基于名义天线模型。

[新增标签对照](west_early_guard_expansion/RESULT_ZH.md) · [完整匿名回波](baltic_full64_signal_validation/RESULT_ZH.md)

当前 RD 第二级训练的四档复跑已完成。各档三组均使用 167 个训练候选、相同候选和七月校准。冻结高召点皆为 136／165 艘与 538 次额外报警。300 等效轮用作主预算，500 轮为延长对照。正式独立验收未评分。

[训练长度、完整复算和公开来源](west_rd_training_length_profile/RESULT_ZH.md)

三个等容量小学生完成 300 等效轮训练。固定 0.5 幅度下，二分类臂保住 136 艘并把历史多报由 538 降至 467，明确非船由 207 降至 201。七月固定阈校准和重新选统一阈的高召回均仍选零幅度，工程验收不变。

[匹配 300 轮训练](west_rd_cutoff_training_300/RESULT_ZH.md) · [共同阈值独立校准](west_rd_cutoff_training_recal/RESULT_ZH.md)

查尔斯顿 8 月 26 日 16:41 的全船型官方点档已核验。共同足迹严格参照为 3 个，仍低于 4 个入场线；四景只有这一景严格参照非零。波罗的海名义波束下 64 脉冲保留两种读取方案的几何面积，96 和 128 的完整邻域共同受照为零。两个局部 128 脉冲原生 RD 已实测。

[16:41 参照核验](charleston_aug26_first_complete/RESULT_ZH.md) · [波罗的海方位时间支撑](baltic_azimuth_support/RESULT_ZH.md) · [区域 AIS 和挪威候选](baltic_july_regional_access/RESULT_ZH.md)

查尔斯顿 8 月 11 日 04:08 景的全船型入场核验完成。十个行组的完整时间筛选后，分阶段实读 62,796,493 B；共同足迹内的直接、近时和插值参照均为零。

[04:08 全船型完整入场核验](charleston_aug11_morning_complete/RESULT_ZH.md)

确认非船的邻域复核完成。在固定试验幅度下少报 10 个明确非船并少检 1 艘；按七月逐日保船或两日合计 80% 重新校准后，直接邻近非船的分支均选择零幅度，冻结点明确非船仍为 207 次。

[固定阈值非船邻域](west_rd_verified_nonship_neighbors/RESULT_ZH.md) · [合计召回重校准](west_rd_nonship_recalibration/RESULT_ZH.md)

波罗的海的两组低传输方案经公开对象目录和精轨核验，约 81.56 MB 对应 3,100.75 km² 名义几何海面，两组均实读局部 VV 窗。丹麦 AIS 前缀完整解压至 05:09:03 UTC，已读过境时窗内没有进入母产品名义足迹的报位。实际搜索面积和正式独立评分仍待完成。

[分块预算和地理读数](baltic_sea_chunk_support/RESULT_ZH.md) · [同期 AIS 实读](baltic_ais_resilient_stream/RESULT_ZH.md)

查尔斯顿 8 月 26 日 18:20 景完成全部官方跨行组核验。两侧 60 秒与 120 秒均有真实跨组配对，但插值、直接及最近报位在共同足迹内均为零，严格公共水域参照上限为零。

[完整跨行组入场复核](charleston_aug26_complete_brackets/RESULT_ZH.md)

波罗的海新过境的 36 个 VV 回波组均已用实测首包与同次聚焦突发逐组配对。34 组名义覆盖内的波兰海面为 13,993.38 km²；精轨斜距模型内缩后约 13,298.48 km²。IW3 和 IW2 均新增原生 RD 实读短窗，实际搜索面积、同期 AIS 和正式评分仍待完成。

[波罗的海逐组时钟、精轨和实测短窗](baltic_rf_free_coverage/RESULT_ZH.md)

在原有局部 RD 七月锁点追加只降分复核，两个晚日保持 136/165 艘，额外报警由 559 降至 538。21 次减量均为未关联，207 次明确非船不变。冻结工作点未达到联合工程验收。

[固定阈值只降分实测](west_rd_confirm_only_demote/RESULT_ZH.md)

查尔斯顿 8 月 26 日 18:20 的四个全船型行组已复核直接和近时报位，共同足迹内为零，跨组插值仍未确认。波罗的海同日丹麦官方 AIS 连续解压至 00:53:21 UTC，未达到 05:00 过境窗口。

[查尔斯顿投影与定向续查](charleston_all_ais_aug26_projected/TARGETED_RESULT_ZH.md) · [波罗的海实读前缀](baltic_july_ais_actual_prefix/RESULT_ZH.md)

波罗的海 2025 年 7 月 24 日已匿名实读 32 个连续 Sentinel‑1A VV 脉冲，生成 32×512 原生 RD，并独立复读一致。同轨聚焦突发时钟已经核对。实际搜索面积和 05:00 UTC 同期船位尚未验得；丹麦日档实读起始前缀只到 00:01:07。

[真实回波、原生 RD 与复读](independent_anonymous_raw_routes/RESULT_ZH.md) · [波罗的海同期 AIS 准入](baltic_july_ais_alternatives/RESULT_ZH.md)

同一七月学习与晚日回放中，固定同检 132 艘时三轴真实对应为 340 次额外，三基础轴为 349，错位重训为 352、357、390。相对基础轴的 9 次减量均为未关联；冻结高召回点各臂都保留原分。

[七月学习的真实对应与错位对照](west_guard_learned_alignment/RESULT_ZH.md)

查尔斯顿 8 月 11 日 23:19 的官方全船型点档已完整读取两个相关行组和五列，共 35,601,526 B。全国 ±180 秒窗内有 40,242 条报位，该景扩展足迹内为零。按同一报位档和固定规则，严格公共水域参照上限为零，未进入独立评分。

[按列实读、时间窗和核验](charleston_all_ais_projected_read/RESULT_ZH.md)

300 轮蒸馏锁和匿名结果已独立逐字节复现。查尔斯顿全船型 ZIP 本轮传输未完成，另已核实官方逐点 GeoParquet 与时间裁剪读取成本。休斯敦和普吉特湾的独立大面积候选来源已核查，实际搜索面积和正式评分仍待获得。

[训练复验](native_rd_distillation_schedule/verification.json) · [全船型与按列取件](charleston_all_ais_aug11/RESULT_ZH.md) · [大面积候选](independent_large_area_options/RESULT_ZH.md)

300 等效轮蒸馏完成匹配学习率对照。同检 96 艘时，固定率同址教师误判 26 个明确非船，余弦同址 27 个，固定功率护带 12 个。查尔斯顿 8 月 26 日两景的货船与油轮严格参照上限为 1 和 0，低于每景 4 个的既定入场值。

[300 轮蒸馏比较](native_rd_distillation_schedule/RESULT_ZH.md) · [查尔斯顿 8 月 26 日核验](independent_civil_next_admission/RESULT_ZH.md)

联合三轴事后排序的容量对照完成。保留候选位置、日期、原分分档和读数可用性，三个随机三轴置换中两组优于真配对上界。一组事后在零额外报警内匹配 133 艘。已有整数界不能用于估计部署差距。

[匹配容量的置换对照](west_joint_guard_capacity_placebo/RESULT_ZH.md)

训练主预算按直接原生 RD 检测 60 轮和 ESA 距压蒸馏 300 轮分别登记。补充的 300 等效轮调度对照匹配 1,413 次更新。固定与余弦严格回放为 55 艘／40 次和 57 艘／42 次额外报警，高召回共同为 136 艘／631 次；正式独立确认仍未评分。

[等步数调度实测与预算](west_short_cnn_cosine_300/RESULT_ZH.md)

七月训练的六轴模型在事后同检 132 艘时将额外报警由 370 降至 340，七月冻结的高召回规则仍选用原分。另一个原生候选多样性对照未提高历史漏检发现率。查尔斯顿两个八月裁片在货船和油轮档案的时空窗口内无保留报位，全国全船型档案已核实入口，独立评估仍待完成。

[六轴模型](west_guard_monotone_prototypes/RESULT_ZH.md) · [原生候选等额对照](west_native_union_diversity/RESULT_ZH.md) · [查尔斯顿覆盖](charleston_capella_august_admission/RESULT_ZH.md) · [全船型入口](noaa_full_ais_access/RESULT_ZH.md)

精确联合排序上界在整域 3 次共享计费时为 131 艘；匹配 132 艘最少计费 4 次，一个可行最优组为 2 个明确非船和 2 个未关联。疑似剩余报警身份未独立核实，面积验收仍未达到。另在相同真实谱峰位置对照，外侧同 24 次查询的原谱、真实减同位扰相和错位作差均为 2 艘／22 次额外，七月严格规则仍无新增。 [联合预算](west_joint_guard_target_budget/RESULT_ZH.md) · [同位扰相](west_paired_phase_peak_gate/RESULT_ZH.md)

萨凡纳 2024-08-11 的新独立实测用相同 1 MiB 信号比较均值／标准差和中位数／MAD。物理静态 Top-20 在 120 m 均未命中 3 艘，后者新增 9 个 Z≥4 报警且均未关联。查尔斯顿 NOAA 海图字典路线与 USGS 48 个水域面的备选均已核验，尚未完成四景与船参照的共同范围评分。[独立实测](savannah_aug11_robust_guard/RESULT_ZH.md) · [六景入场](capella_august_cross_port_intake/RESULT_ZH.md) · [USGS 备选](charleston_usgs_water_access/RESULT_ZH.md)

新原生谱峰的二级身份筛选与预测性消杂已完成。外侧同 24 次查询，谱原分 2 艘／22 次额外，短窗护带、100／300 轮 CNN，以及实测跨半窗守卫各为 1／23。前者联合严格门和后者身份入场均未启用。另加同步侧轨读数的三误报回看上界为 133／110（只计明确非船／再计未关联）；错位控制为 138／116。 [二级筛选](west_spectral_proposal_cascade/RESULT_ZH.md) · [跨半窗守卫](west_native_peak_guard_prediction/RESULT_ZH.md) · [共享预算上界](west_sync_guard_budget_closure/RESULT_ZH.md)

同量重排序将晚日共同严格阈的 9 次报警从 5 船／4 次额外改为 6／3，查准率 66.7%、召回率 3.64%；七月高召规则仍选择原分。原生真实多普勒谱新增 2 艘且新增额外 41 次，其中 1 艘旧池 200 m 不可达。短窗同步侧轨在同 132 艘时 371 次额外，原分 370。萨凡纳三处 AIS 参照邻域均有实际有效格，但真实静态最高 Z 不超过 1.607，低于前 20 的 2.646。[同量重排序](west_preserved_score_distribution/RESULT_ZH.md) · [原生新提议](west_native_spectral_proposals/RESULT_ZH.md) · [同步侧轨](west_short_vh_guard_iq_prediction/RESULT_ZH.md) · [独立邻域复核](savannah_oct08_reference_neighborhood/RESULT_ZH.md)

Savannah 2024-10-08 独立 Capella 盲测完整读取 1 MiB，锁定 17,717 个共同有效海面格。独立评分中，物理静态符号、反号和移频在 120 m Top-20 对 3 艘 ±30 秒参照均为 0，全部候选为 1／3／2；200 m 的宽窗组只见真实分支一次探索命中。当前独立样本不足以估计工程总体指标。[Savannah 实测盲测](savannah_oct08_capella_pilot/RESULT_ZH.md)

四景真正新增 Capella 完成原生时钟、相位历史布局、建模共同水域与独立 AIS 日档核验。较紧参照为 0、1、0、3，Savannah 2024-10-08 是最充足的一景，有 10.1969 km² 建模水域。两次已有长滩过境只作重新筛选。挪威公开目录和 AIS 检查另留访问凭证。[新增独立资料准入](adjacent_maritime_admission/RESULT_ZH.md)

ESA 历史 Envisat ASAR 和 ERS SAR 原始目录已核验三个美国港区。Newark 有两景 2010-07-26 Envisat HH 原始对象，其交付均重定向 ESA 登录。NOAA 同月区 18 的 ZIP 目录已精确读取，存档约 509 MB，未解压位置资料。[旧卫星公开入场](legacy_asar_public_intake/RESULT_ZH.md)

在同一晚日候选池和共计 3 次额外报警预算下，旧计分族的事后匹配上限为 115／94（只计明确非船／再计未关联）。加入同分档反差有效性后为 122／98；加入两个实测条件分数后为 129／105，仍小于 132。双半窗拥挤次峰在七月 64 对无合格项；定向原次峰晚日补 1 艘且额外 +7。沿轨条带共测仅 106/788 高分点，固定同权同 132 艘额外 387（90° 对照 380、原分 370）。[共享预算上界](west_score_conditional_budget_closure/RESULT_ZH.md) · [拥挤次峰](west_crowded_second_peak/RESULT_ZH.md) · [沿轨条带](west_rd_fringe_continuity/RESULT_ZH.md)

新试验按原 RD 候选分数分档校正同日实测反差。七月高召锁仍为原分 136／631；七月严格锁在后期为 24／45，超过 3 次预算。事后同检 132 艘时 353 次额外，对照原分 370；隔离域固定同强度未见下降。[背景同分档校正](west_score_conditional_normalization/RESULT_ZH.md)

Newark Feb15 的同一 1 MiB 官方波形范围经修正后完整获取。14,928 个真实共同水面中心、3 艘较紧 AIS 参照，120 m Top-20 物理静态符号／静态反号／移 16 格分别匹配 0／1／0，局部 Z≥4 均未命中。唯一速度一致的点满足的正反运动频差小于 1 个原生格，运动方向未评分。[独立公开盲搜](newark_feb15_band_pilot/RESULT_ZH.md)

并行独立筛选 12 景公开港口相位历史。5 景完成官方时钟、共同水面与公开 AIS 核验，其中最多 3 个较紧参照，另外 7 景在元数据阶段停止。Newark Feb15 进入 1 MiB 实测盲搜，独立 AIS 评分在复核。[新独立采集筛选](independent_harbor_cphd_intake/RESULT_ZH.md)

在四个历史留出母采集的 119 艘船和 37 个明确非船上完成同预算的原生 RD 蒸馏。300 轮纯 RD／同址／错配事后同检 96 艘误判 30／26／29，500 轮为 29／27／27，固定护带为 12。三个训练臂所有预算冻结点同为 119／36。原阈值、逐种子聚合与新增结果均已独立复核。[300／500 轮配对蒸馏](native_rd_distillation_length/RESULT_ZH.md)

原生 RD 短窗整域分支已从 300 延长到 500 等效曝光（2,355 步），与公开 FIHL-Net HRSID 报告的训练长度对齐。相同 113 个拟合窗，后两日严格点由 55 船／40 次额外变为 54／41，高召点仍为 136／631。新增配对蒸馏长程对照正在执行。[500 轮整域复验](west_short_cnn_500_extension/RESULT_ZH.md)

公开训练长度按原始论文核对，FIHL-Net 对 SSDD／HRSID 为 300／500 轮，OpenSAR Insight 距压蒸馏发布学生为 300 轮。对原生 RD 同址蒸馏、错配与纯 RD 固定同批等效 300／500 轮，训练结果待出。[公开来源及锁定协议](native_rd_distillation_length/PROTOCOL_ZH.md)

七月 135 个已知身份训练矩形窗与 Hann 差谱的跨半窗点侧瓣检验。后期已知候选 AUROC 在八月支持真实差谱，在九月方向不一致；固定同权同检 132 艘时真差谱 421 次额外、错频 388、原分 370。七月冻结高召效果仍为 136／631。[矩形窗与 Hann 差谱](west_cross_taper_point_profile/RESULT_ZH.md)

ESA A50C 的真实 Sentinel‑1 Level‑0 VV 配套文件通过公开范围传输与 CRC 复核。离线工具重算 51,943 包及全部 53 个索引锚点，将 0.1 秒测试窗定位为 168 包、2.673 MB，并识别真实样例采用一基包序号。Barcelona 尚需经官方访问取得本景的注记与索引，仍未计算其实际区间或评分。[实测包范围核验](s1_l0_packet_span/RESULT_ZH.md)

在 870 个阈上未匹配候选上，加入按日期扣除假设正样本的弱风险。10% 污染假设的七月高召锁下，在后期 136 艘时额外由 631→598，33 次均为未关联，明确非船仍是 210。事后同找 132 时 2.5%／10% 为 363／364，原分 370、零污染 373，原标签仍未独立复核。[污染敏感性](west_weak_mixture_risk/RESULT_ZH.md)

另行实测两种改变候选排序的读数。真实 5×5 功率连通路径在固定同权后同检 132 时为 384 次额外，真实边界 376、同半径置换 373、原分 370。水面测量探针与固定散射体的双干扰似然，同检 132 为 379、合并干扰 386；已知非船少 2 次，未关联多 11 次。[路径机制](west_rd_path_prominence/RESULT_ZH.md) · [干扰似然](west_physical_nuisance_likelihood/RESULT_ZH.md)

Barcelona 的 CREODIAS 位置指回同一个 Copernicus 对象；CDSE 及 CloudFerro 匿名分文件交付 403。精确目录验证了 1.37 MB 的 VV 注记、包索引与清单组合，尚无此景已取得的正式原始数据对象。[多档案交付](barcelona_raw_access_audit/RESULT_ZH.md)

新增 Barcelona 2024-12-31 市港独立候选。同次 Sentinel‑1A L0 与 IW1 VV 子孔径的目录港区，06:01:50–53 UTC 有 7 艘民船直接报告，较紧时间并集 41 艘，其中 3 艘有运动证据。已核验完整公开 AIS 日成员和真实产品节点。CDSE 匿名目录可查，原始产品交付返回 HTTP 401，未读取回波，实际可搜索海面和独立工程评分仍待确认。[Barcelona 准入](expanded_independent_barcelona/RESULT_ZH.md)

将已知复现非船的理想删除接入两级共享预算。27 对删除后，最宽松联合规则的三误报上界从 115／94 变为 118／97（分别只计明确非船、再计未关联）；35 对的上界为 119／98。几何可达到 153，但 132 目标仍不在该分数族范围内。[删除与共同预算](west_recurrent_budget_closure/RESULT_ZH.md)

只读过去的 RD 候选，50 m 双向唯一规则在七月冻结高召点保留 136/165 个船匹配，将 631 次额外降为 624 次；事后同检 132 时为 336，对照原分 370、200 m 历史峰 326。即使利用两日期已知身份完美去除 27 对复现非船，原顺序同检 132 仍为 317 次。两个月都用于开发，因果回放和后验移除均不属于正式确认。[时间顺序过滤](west_causal_unique_revisit/RESULT_ZH.md) · [理想移除](west_recurring_nonship_removal/RESULT_ZH.md)

实测双向跨极化坐标检验在八月共有 24 对复现非船与船，真实偏移相对镜像的非船胜数为 12/24；半个距离格扰动使中位差方向反转。七月无符合共同支撑的明确非船，无法冻结身份阈值。既有晚日高分 210 次明确非船中有 88 次满足此法支持。[跨极化机制对照](west_crosspol_static_coordinate/RESULT_ZH.md)

把已有原分、短窗护带、100／300 轮 CNN 与原高分上的经典 CFAR 放进共用误报预算。允许事后按日期、读数支撑及高低分各选单调规则，整域 3 次预算下只计明确非船最多 115/165，同时计未关联只有 94/165。该界证实单调组合当前读数不足以达到 132，三次正式确认仍留出。[共用预算上界](west_budget_score_closure/RESULT_ZH.md)

八、九月共有 328.9196 km² 实测海面。七月冻结高召点的明确非船有 35 对在 50 m 内互为唯一近邻，其中 27 对也满足各自当日非船参考唯一关联与独立参考互近。600 m 错位的配对为 0–2，原位为 24–30。地点复现未确认同一设施身份。[重复报警](west_common_water_nonship_recurrence/RESULT_ZH.md)

Long Beach 2025-02-02 的公开 AIS 已按日成员精确取回并核验 CRC。实测计划的共同水域里只有 1 艘较紧同期参考，再加 1 艘双侧各 120 秒插值；两艘速度均低于 1 kn。波形未读取。本地复数裁片的带宽相位未取得标定，双点子带辨别仅通过合成可辨识性与真实窗口支持核验。[AIS 取回](independent_ais_day_recovery/RESULT_ZH.md) · [双点读数准入](west_static_range_band_rigidity/RESULT_ZH.md)

三处独立公开候选完成波形传输前预检。Long Beach 2025-02-02 的 1 MiB 短窗预计共同水域 11.446 km²，距离向主瓣 13.17 m。公开港区 AIS 日成员和 NOAA 的同日内存流均在完成前超时，候选共同水域中的同期参照船数未确认，本轮没有读取该场波形或评分。[独立采集准入](unscored_short_cphd_reference/RESULT_ZH.md)

相同训练预算下检验 RD 位置。对短窗独有的 21 船、15 明确非船，中心隔离分支在 100／300 轮的 AUROC 为 .530／.565，等宽侧向偏移为 .352／.365，原分数为 .632。中心相对偏移的排序收益未超过原分数，七月高召回仍选择原分数。诊断同检 132 艘时，原分数 370 多报，两个中心分支分别 381 和 379。[斜距中心对照](west_short_cnn_range_isolation/RESULT_ZH.md)

从已有 RD 功率重找全部 30,606 个旧提案 220 m 以外的热峰。真实短窗限定下，每种方法各追加 48 次查询，背景对比多找回 2 艘、增加 46 个计入额外项；功率多找回 1 艘、增加 47 个；旧池低分对照多找回 0 艘、增加 46 个。七月锁定规则在八、九月均未放行新提案。几何覆盖与固定阈值的多报需分别处理。[新位置与等预算对照](west_rd_outside_pool_proposals/RESULT_ZH.md)

把公开研究的训练长度用到实际候选域后，7 月 24 日训练区 113 个实测 VH 短窗用 471／1,413 次更新匹配 100／300 轮等效曝光。低学习率下，300 轮让拟合损失约降一个数量级，后期同候选 AUROC 从 .738 变为 .730。按七月高召回规则，各分支均回到原分数，后期 136 命中／631 多报；七月严格点跨期查准约 58%，远离整域验收。3 次多报和 90% 查准约束下，事后最高仅找回 6/165。[整域训练预算对照](west_short_cnn_scene/RESULT_ZH.md)

按近期公开工作的 100／300 等效曝光轮数跑完原生 RD CNN 的配方对照。0.002 从 180 步到 1,713 步，AUROC 0.563→0.603；100 轮的 0.0005 达 0.661，同检 96 艘回看误判 23，固定 3×3 为 12。冻结阈值仍有 36 非船误判。对非线性 CFAR 排序头的延训使训练目标收敛，实际同支持 AP 仍未改善。另完成真实短窗侧轨与两支撑分开锁阈的负结果。 [训练预算](native_rd_cnn_training_budget/RESULT_ZH.md) · [非线性尾部收敛](west_cfar_tail_training_budget/RESULT_ZH.md) · [短窗逐频](west_ragged_short_cfar/RESULT_ZH.md) · [支撑分阈](west_union_regime_thresholds/RESULT_ZH.md)

新增春季同址历史相干监督的纯单次 RD 试验。真实和错配教师的冻结高召均不启用。在严格分数回看同 132 艘时，真实与错配两者均 457 次额外，原分 370；仅短 VH 支撑的 21 船／15 明确非船中，原分／真实教师／错配的 AUROC 0.632／0.584／0.597。相干教师在七月训练组 AUROC 0.825，目前未能稳定迁移到所需支撑层。 [相干蒸馏](west_coherence_teacher_rd/RESULT_ZH.md)

新增原 97 格 CFAR 缺测、短 VH 可测的身份需求分层。即使已知前者可测层和原高分两路都缺测层的所有身份，完整域、隔离域最多匹配 130、25 艘，短窗独有层仍需提供身份判别。二次非线性尾部排序的七月锁定严格点为 7 艘、3 次额外，查准 70%，召回 4.2%。Newark 单次限量读取已终止，无完整波形与评分。 [分层上界](west_union_stratified_limits/RESULT_ZH.md) · [非线性尾部](west_cfar_nonlinear_confirmed_tail/RESULT_ZH.md) · [独立执行终止](newark_march19_bounded_rd/EXECUTION_ZH.md)

异构实测支持并集宽于单路。旧 CFAR 加 64 脉冲时，若保留缺测原高分候选，至少仍发出 21 次明确非船；原阈值拒绝两路均缺测后，晚日由 136/631 变为 132/567，其中明确非船 210→189。仅支持并集排序的严格分数在面积预算内事后最多 10 艘，冻结严格均超预算。独立 Newark 仅确认元数据及约 8.867 km² 地图水面入场，在此次记录时等待一次限量回波返回。 [并集排序](west_joint_measured_rd_rerank/RESULT_ZH.md) · [缺测身份](west_short_vh_support/FALLBACK_ROLES_ZH.md) · [独立执行](newark_march19_bounded_rd/EXECUTION_ZH.md)

新增真实短窗整域复核。全部提案的最优覆盖随 128×33、96×25、64×17 为 116、129、140 艘，而 64 短窗在原高分提案上只有 124。冻结高召同列两半融合保留 136 艘、额外 631→597，明确非船仅减 2；回看同 132 艘原分仍少 20 次额外。旧双极化 97 格 CFAR 回退层单独有 36 次明确非船。给回退先知身份后，当前高候选六分数任意单调组合下至多 96/165 艘。 [真实短窗覆盖](west_short_vh_support/RESULT_ZH.md) · [锁阈实测](west_guard_aperture_adaptation/RESULT_ZH.md) · [明确非船上界](west_confirmed_nonship_score_dominance/RESULT_ZH.md)

斜距剖面蒸馏已完成。四个母采集 119 艘船，人工错位 −8 至 +8 列时，纯 RD／真实教师／同母采集错配两列内为 35.8%／38.0%／39.3%。实测提案斜距回放特定子集内真实教师超过同形学习对照，但沿用候选中心的平均定位误差在两个子集都更小。后测焦后教师自身最强列的两列内比例 60.3%。这支持存在教师空间线索，当前蒸馏收益尚不稳定。 [空间蒸馏](rd_range_profile_distillation/RESULT_ZH.md)

完成已知中心保护带分数移植。西非 428 个共同候选同检 68 艘，原分／OS／Joshi K／静态 3×3 额外分别 135／107／82／203。宽松单 VH 20,647 个可实读提案至多覆盖 116/165 艘；七月未选择整域过滤和补入。相同已知对象的实际候选中心对照显示斜距错位主导性能下降。另核验两独立混合域高分名单即使取并集也至多 4/7 个 AIS 参照。 [真实候选移植](west_rd_guard_transfer/RESULT_ZH.md) · [单 VH 覆盖](west_vh_guard_coverage/RESULT_ZH.md) · [中心对照](native_rd_guard_center_sensitivity/RESULT_ZH.md) · [独立候选上界](capella_shortlist_transfer_bound/RESULT_ZH.md)

公开实测的 128×33 真实 RD 给定窗口检验已完成。四个留出母采集 119 船／37 明确非船，同母采集同子波束 AUC 中 SAR 教师把 RD 的 0.504 提至 0.575，冻结点均为 119／36。回看同 96 艘，纯 RD／真实教师／3×3 局部能量为 31／27／12 次非船误判。整景低误报审计另见西非冻结的 K 加相位保留 210 个明确非船，每千平方公里 65.46 次，工程条件仍未达标。 [迁移检验](native_rd_parent_teacher/RESULT_ZH.md) · [工程界限](west_cfar_engineering_bound/RESULT_ZH.md)

英文论文初稿已成形。西非 615 个共同可测候选，七月锁点相位加 K 与强经典融合均匹配 98 艘，额外报警分别 153、202；事后同检 100 艘相位加 K 为 157、单 K 为 186。低段经典融合领先，OS-CFAR 的 AP 最高，给经典融合直接加相位时校准选零权重。Savannah 混合地表的 3 个宽窗低速 AIS 参照和 11 个固定航标在既定阈值下均未命中。4 个母采集隔离的公开裁片已实读 119 船／37 非船。正式确认仍保持留出。 [英文初稿](paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md) · [强基线直接比较](west_cfar_phase_confirmation/RESULT_ZH.md) · [Savannah 独立复验](savannah_native_rd_trial/RESULT_ZH.md) · [裁片准入](native_rd_parent_split_admission/RESULT_ZH.md)

论文主线按用户更新为同协议比较和相对提升，工程绝对指标单列。首组西非同支持比较 517 个候选、98 艘可匹配参考；共同七月锁点的晚日原局部学习头 74／136、Joshi 式 K-CFAR 89／143，事后同 86 艘分别额外 154、129。OS 的条件 AP 为 0.697，局部学习为 0.409。独立 Charleston 水域 13.488768 km²，真实 64／128／256 在 200 m 前 20 对 4 艘低速船分别为 2／1／1，真实分支无船位 z≥4。另有 6 处固定航标参照，无穷尽负样本。 [论文比较规则](paper_native_rd_comparison_20261203/BENCHMARK_PROTOCOL_ZH.md) · [同支持直接比较](west_joshi_rd_cfar_baseline/MATCHED_LOCAL_ZH.md) · [独立盲评](charleston_native_rd_trial/RESULT_ZH.md)

Charleston 近时独立报位和宽时双侧插值得到 4 艘不同民船，均有低于 1 kn 的独立速度证据；同一名义共域另核实 6 个固定民用助航设施，USCG 2024／2025 年度位置一致并与 NOAA 海图逐一吻合。Savannah 2024-10-04 真实时钟共同足迹在 ±60秒双侧组有 1 艘。西非 NOAA 13 张实读降水场支持全部 30,606 个候选，晚日原阈 788 条仅 2 条非零，历史名录后只余 1 条未关联。这两天无达到 1 mm/h 的候选，真实降水规则不改变已锁晚日结果。 [Charleston 船位](charleston_civil_ais_reference/RESULT_ZH.md) · [固定设施](charleston_civil_fixed_aids/RESULT_ZH.md) · [降水覆盖](west_cmorph_rain_gate/RESULT_ZH.md)

Charleston 2024-09-06 下午按实际发射时钟和 CPHD/GEC 共同覆盖完成独立 AIS 准入。仍为 1 艘中心 ±30 s 直接报位、3 艘两侧各 ±120 s 可插值；实际发射区间直接报位和两侧各 ±60 s 插值均为零。可用作有限的独立正例，未形成实际检测分母或误报验收。 [实测关联回执](capella_civil_ais_intake/RESULT_ZH.md)

公开真实 CPHD 与独立民船 AIS 新入口。Charleston 2024-09-06 下午名义 CPHD 足迹实读 1 艘中心 ±30 s 直接报位、3 艘两侧各 ±120 s 可插值，采集区间直接及 ±60 s 两侧组均为零。Charleston 两景及 Savannah 一景已实读 CPHD 小样、核对同采集 GEC 足迹与轨道时钟；按共同实际评分域的船位准入与检测仍待做，档案超时保留未测。 [独立参照核查](capella_civil_ais_intake/RESULT_ZH.md)

苏伊士 256 脉冲真／反号首位复核为同一个有效格。正确与反号的周期折叠频率只相隔 0.19597 个原生频格，约 7.91 Hz，最近频格一致。全共同域只有 489/42,436 格的正反分离不到一格，报告点 200 m 内为 32/213。方向对照在该首位局部缺少足够分辨，不可据其近邻排名确认回波身份。 [元数据诊断](suez_directional_alias/RESULT_ZH.md)

苏伊士 64／128／256 实测在同一物理区域复现宽半径的孔径排名收益。真实分支 200 m 内第 8／5／1，反号为第 8／4／1；256 双方均过标准分 4，120 m 真实无候选。西非 122 船／68 确认非船的小训练检验真实双极化空间 FFT 相位，七月保护两日召回时选零扣分；固定 0.5 同检 132 艘原分 370 次、真实与错配各 381。另一批 87,132 张掩膜位置的 VH 优先支撑与联合支撑逐格一致，边界形态未优于对照。 [苏伊士孔径](suez_nested_civil_rd/RESULT_ZH.md) · [空间相位](west_rd_crosspol_spatial_phase/RESULT_ZH.md) · [支撑边界](west_support_boundary_topology/RESULT_ZH.md)

北海中央嵌套 64／128／256 脉冲在 89.320896 km² 共同支撑的实测完成。120 m 内真实多普勒最佳排名 2166／1754／288，256 反号 322、移 16 格 1202。九路均无船位 200 m 内前 20 或标准分至少 4 命中。延长孔径改善该单例原始排名，仍未通过固定报警口径。 [实测与代码](north_sea_nested_rd/RESULT_ZH.md)

独立苏伊士搁浅大船参照新增实测。Capella C02 同采集相位数据中央 64 脉冲，共评分 24.443136 km² 混合地表。船旗国报告位置距有效格 13.23 m。120 m 内所有对照未入前 20。250 m 内真实相位方向和反号均排第 7，固定移频排第 333，三个分支均无过 z≥4 的候选。支持存在宽半径近邻亮峰，未证实方向或对象身份。 [独立试验和源码](suez_grounded_civil_phase/RESULT_ZH.md)

西非严格尾部实读两类历史信号的共同观测。七月锁选择零扣分，晚日仍 23 艘／11 次额外。固定扣分诊断保留 23 艘、额外 11→5。相干单独消掉完全相同的 6 次确定非船，亮峰重复未带来额外排除。3 次正式留出采集沿原协议保留。 [联合滤波报告](west_repeat_coherence_joint/RESULT_ZH.md)

连续多普勒读出与逐脉冲距离／相位匹配使用北海相同 64 脉冲和共同 89.390016 km²，船位 120 m 内原 RD 排 2164、连续读出 2160、逐脉冲匹配无峰，九臂 200 m 内均未达报警点。西非同采集聚焦方向展宽在八月遇到部分已知非船的物理响应，亮度配对的两晚日弱尾差由 +0.1163 转为 −0.0083。50 篇逐条核读的代码来源已复核分级，另补读 MatX CPHD 和 F15 的作者分析源码。 [北海对照](north_sea_fractional_rd/RESULT_ZH.md) · [西非亮斑展宽](west_focused_response_prediction/RESULT_ZH.md) · [源码核读](rd_filter_literature_50/CODE_AUDIT_ZH.md)

## 2026-12-03 西非七月严格点复访峰实测

按已选择的八九月回顾性规则反查七月早期开发资料。固定名录严阈两日期各有 6 条原候选，真实读 42,653,803 B 的两期 VH 数据，原名录筛查前分别有 5／6 与 6／6 两期共测，筛后合计 10/11。原严格点保有 9/88 艘与 1 次额外，真实、旋转与设施合取均保持同样计数。规则早期可测但这批样本无额外减报；正式确认无评分。 [早期回放](west_july_strict_repeat/RESULT_ZH.md)

## 2026-12-03 北海三窗的共同观测盲筛

北海公共同次 CPHD 三窗 25%／50%／75% 和统一评分保留 116,762 个海格、67.254912 km²。独立一处锚泊参考仍在有效域，最近格距 13.44 m。120 m 内真实与两种控制的最早候选名次 1293、1112、1131。含中央单窗在内六臂的前 20 均无匹配。这个场景只能支撑一处独立静态对象的漏检诊断。 [同域三窗盲筛](north_sea_anchored_multiwindow/RESULT_ZH.md)

## 2026-12-03 北海独立静态参考与西非固定设施旁证

北海 Capella 真实单窗在 89.4292 km² 的实测共同支持内，离独立公告点最近 RD 峰 38.7 m，120 m 内最佳排名 2166/2485，三个对照同为前 20 无命中。此例只有一处原地锚泊船参考，不能估算全域误报。西非历史开发的名录严格点 11 次额外有 8 次明确非船，6 次同时满足两期近位亮峰与高置信设施邻接。事后联合 23 艘／5 次，单复访峰 20 艘／2 次，尚无七月同口径预锁验证。 [外部盲筛](north_sea_anchored_case/RESULT_ZH.md) · [固定设施旁证](west_strict_facility_attribution/RESULT_ZH.md)

## 2026-12-03 四窗复现与逐频经验尾部

真实扫描校正的四窗二维复现保留 136/165 艘、579 次额外，斜距错位为 580 次。事后同检 132 艘，两者均为 373 次，原排序为 370 次。另一个原生 VV 逐频尾秩在七月锁好的严格点由原分 5 艘／4 次变为 10 艘／5 次，其中 4 次明确非船超预算；事后同面积预算最多 3 艘。两个试验均保持三个正式确认留出。 [四窗回放](rd_native_joint_recurrence/RESULT_ZH.md) · [逐频经验筛查](rd_native_empirical_doppler_cfar/RESULT_ZH.md)

## 2026-12-03 原生扫描校正的船舶检测回放

在共同真实 VV／VH 支持、相同候选的七月预锁点，官方扫描相位分支完整域保留 136/165 艘、578 次额外，原几何相位为 136 艘、574 次。晚日事后同检 132 艘，官方分支 373、原 RD 分 370。事后提出的 VV 单路同支持复算四相位分支均为 374 次。物理频漂改善尚未转化为目标工作点排序改善。三个正式确认继续留出。 [严格及原切点评价](rd_native_steering_filter/RESULT_ZH.md)

## 2026-12-03 TOPS 扫描补偿与背景筛选

同一原生 VV 候选的真实 256 脉冲窗，按官方天线扫描率补偿后，七月 24 日、八月 24 日、九月 10 日两半频差中位数从 681→58、625→56、581→164 Hz，反号对照未复现。当前度量为局部漂移，逐候选 OCN 对照仍待实际读取。纯 RD 背景亮轨筛选在原切点保持 136 艘、额外 631→582；六轨中位数 584，同找 132 艘的事后计数原分 370、实际亮轨 378。安特卫普、巴塞罗那与 11 港档核查未发现新增同期同地的密集参考。 [物理相位](west_ocn_native_compare/RESULT_ZH.md) · [亮轨筛查](rd_native_reference_censoring/RESULT_ZH.md) · [独立参考](dense_port_phase_overlap/RESULT_ZH.md)

## 2026-12-03 五十篇滤波研究与真实原生 RD 回放

50 篇原始工作分海杂波 CFAR、实测多普勒、AI 表征和去斑保护核读，逐项记录论文方法、实验以及代码可得程度。两个历史开发日，在纯 RD 预锁工作点，同址频谱滤波保留 136/165 艘、631→596 次额外；宽带、错频、错距分别为 594、594、593。事后同检 132 艘原分 370、同址滤波 375。原分在 3 次预算最多 3 艘，同址分支为零。正式确认继续留出。 [50 篇全文与代码](rd_filter_literature_50/README_ZH.md) · [滤波回放](rd_native_spectral_filter/RESULT_ZH.md)

## 2026-12-03 稀疏非船筛查

同址间隔模型在两个七月校准区各自保持 22、49 艘，整体额外 213→212。晚日保持 135/165 艘，额外 349→346，减量只有未关联，明确非船仍为 68。隔离域保持 27/49。两种硬门对照在晚日分别丢 3、4 艘。三个正式确认继续留出。 [稀疏筛查与对照](west_sparse_clutter_gate/RESULT_ZH.md)

## 2026-12-03 同次海面多普勒背景

西非开发日的同次 IW 海洋产品已逐轨和获取编号核对。8 月 24 日公开实读 6,297,765 字节，整域 175/207 个候选中心有有效海面多普勒资料，98/207 个同时有四个偏移对照，径向速度绝对差中位数为 0.106–0.242 m/s。该实测仅支持背景读数可配对，暂未用船舶身份评分。其余开发日按实际读取程度单列。 [背景实测](west_ocn_radial_background/RESULT_ZH.md)

## 2026-12-03 原生入射角与跨期误报

真实入射角的七月锁点保持两个校准区各自 22 和 49 艘。叠加旧非船名录后，晚日总体由 135 艘与 479 次额外变为 134 艘与 456 次，八月多 25 次、九月少 48 次。严格面积预算下，真实入射角分支事后最多 11 艘，原分为 17 艘。局部减报没有稳定跨日期，正式确认继续留出。 [实测与错址对照](west_incidence_strata/RESULT_ZH.md)

## 2026-12-03 东京湾与加拿大独立参考

东京湾作者声明的 AIS 接收期内有 8 次公开 Sentinel-1A 聚焦采集，10 月 27 日 RAW／SLC／GRD 已同轨同次核对。匿名 RAW 需登录，公开登记的 AIS 下载返回 403，实际同期船位与有效参考海面未确认。加拿大核实温哥华 9 次与鲁珀特王子港 1 次公开 CPHD 的实际采集时钟；可读的独立档案与这些日期不重叠，新地点未形成检测得分或分母。 [核验](japan_canada_reference_intake/RESULT_ZH.md)

## 2026-12-03 工程差距复核

两个历史开发日的同口径目标为至少 132/165 艘且最多 3 次额外。纯 RD 双极化预锁分支为 136 艘、559 次额外。引入历史名录、风场及多间隔相干后为 135 艘、349 次额外，其中 68 次明确非船、280 次未关联和 1 次重复。仅补齐已有未关联身份无法让这批报警满足查准和面积预算。当前适合候选筛查原型，整景自主报警和端到端时延仍需实测验收。三个正式确认仍未评分。 [工程差距](ENGINEERING_READINESS_20261203_ZH.md) · [计数](west_coherence_decay/results.json)

只提高现有分数阈值时，明确非船可能满足 3 次预算后，最多保住 88/165 艘已知船。即使将该区间可能未关联、未决及重复报警一律视为不同真船，且没有漏掉其他未知船，召回上界约 66.1%。该边界保留现有的候选、评分与筛选条件。 [阈值边界](west_current_reference_gap/RESULT_ZH.md)

## 2026-12-03 多间隔相干度与独立塞得港实测

同址 24、36、48 天中位数至少 0.45 且不低于 12 天相干度的 90% 时予筛除。七月空间区 71/88 艘、228→213，晚日 135/165 艘、365→349。隔离区 27／49，超过零预算。连续读出三臂七月均选零校正。邻近复算的 36 对中心都低于 0.60，不能解释高门移除对象的身份。塞得港公共 CPHD 时钟以同次轨道重标，短窗 RD 及反号等对照有 2.9189 km² 共同水面，无同期逐船真值。正式确认继续留出。 [固定阈复算](west_coherence_decay/RESULT_ZH.md) · [近邻验证](west_coherence_local_shape/RESULT_ZH.md) · [塞得港时钟](port_said_clock_second_look/RESULT_ZH.md) · [真实信号](port_said_static_phase_pilot/RESULT_ZH.md)

## 2026-12-03 跨访相干度的实际作用及组合范围

同址春季 COH12 固定 0.60 和原七月 RD 阈，旧名录保住同一批 135/165 艘，额外 479→412，其中 2 次明确非船和 65 次未关联。七月保持 71/88 艘、301→248。连续降分选择零幅度。真实风场七月独立选幅后的名录回放为 135／432，与同址相干门事后组成固定诊断为 135／365，隔离域 27／52。工程预算仍未满足。传感器轴外剪切同去除数条件下比错轴保留更多船，但只找回 126 艘。塞得港新的 CPHD 名义同景超过 200 km²，暂无同期可独立定位的公开船参考。 [跨访相干](west_repeat_pass_coherence/RESULT_ZH.md) · [实际组合](west_repeat_pass_coherence/FUSION_ZH.md) · [形态检验](west_native_shear_identity/RESULT_ZH.md) · [独立资料](dense_harbor_reference_audit/RESULT_ZH.md)

## 2026-12-03 长滩八月的同链 RD 独立盲测

2025-08-16 三个 64 脉冲真实 CPHD 窗及固定中央频带得到共同水面 10.11845 km²。完整发射窗直接报位和主 60 秒双侧组未进入共同实搜域。宽松 120 秒双侧 3 艘，前 20、120 m 的中央静止 RD、三窗静止、两窗选速及同速确认、旋转速度、错频分别为 1、2、0、3、0 艘。三窗静止在 50 m 为 2 艘，其余分支为零。属于低速小样本，未知报警没有完整的身份验证。三个正式确认仍未评分。 [盲测结果](long_beach_aug16_blind_rd/RESULT_ZH.md)

## 2026-12-03 真实反向轨道和独立长滩预锁

西非原高召点 788 个位置里，781 个取得当期与两期升轨共同有效支撑。加入原名录后，反向固定扣分 134 艘／446 次额外，原名录 135／479，同向 133／405，反向旋转 135／467。并联固定幅度保留同一命中数 133，额外为 396，旋转为 404，隔离域 26／51。三次面积预算及隔离零预算仍未达到，三个正式确认留出。长滩 2025-08-16 核实全发射窗 1 艘直接报位、三条预定短窗各零。 [真实升轨与降轨](west_opposite_track_measured/RESULT_ZH.md) · [独立同次时钟](long_beach_aug16_pvp_intake/RESULT_ZH.md)

## 2026-12-03 工程可用性与联合验收缺口

纯 RD 七月锁点 136/165 艘、559 次额外；同次聚焦与历史名录的可比七月锁点 134/165 艘、367 次额外。联合验收至少 132 艘、最多 3 次，辅助分支需消除 364 次额外，已知船最多净损失 2 艘。实测共享方向纹理无法稳定区分在原分附近的明确船／非船，修正可测范围仍至少余 359 次额外。较窄的独立港区实读支持候选定位，不能核验完整业务性能。三个正式确认未评分。 [工程评估](ENGINEERING_READINESS_20261203_ZH.md) · [纹理实测](west_water_periodicity/RESULT_ZH.md) 同时核到了反向历史升轨母景名义覆盖和七个北美独立候选的有限同期船位。两项均未评分。 [异轨目录](west_opposite_track_history/RESULT_ZH.md) · [独立港区参考](us_port_cphd_reference_screen/RESULT_ZH.md)

## 2026-12-03 公开子孔径视频、采集日期与静态对照

Rotterdam 于 2024-09-04、Durban 于 2024-03-05 采集，现场窗口分别为 21.223 秒和 23.041 秒。两份 MP4 均播放 25 秒，已按 四个 TIFF 目录、逐产品 JSON 和 MP4 容器核实仍缺可确认的逐帧采集时刻。两景在已查公开光学目录的 ±3 小时范围内均无相交样本，未核到同期逐船报位。Rotterdam 完整水域轨迹 2 条，Durban 10 条，均未通过各自预置线性时间一致性门槛。Durban 的 85 条空间留出陆面轨迹中有 2 条通过一致性与其位移尾部门槛。它们是陆面控制片段，未逐一证实静止。水域结果只限于可追踪子集，没有新增正式评分或更改工程工作点。 [逐帧时间](iceye_video_timing/RESULT_ZH.md) · [独立参考核查](iceye_motion_reference/RESULT_ZH.md) · [Rotterdam](iceye_rotterdam_displacement/RESULT_ZH.md) · [Durban](iceye_durban_displacement/RESULT_ZH.md)

西非平衡配对训练的原七月高召锁点为 136 艘及 566 次额外，原分 136／631。同检 132 艘时 358 至 360 对原 370，但 3 次预算下新头最多检出 1 艘，原分 3 艘；按非船样本重新给日期定权未恢复相同工作点收益。巴尔的摩双星 RD 在共同水域 16.739 km² 上预锁，公开 NOAA 两位读者的固定船体相差 38.67 m。单 UMBRA‑08 前 20 的峰距共识 17 m，双路最小分最近 117 m；同钟水平视线只差 0.554°。三个正式确认仍未评分。[西非配对](west_balanced_pair_rank/RESULT_ZH.md) · [巴尔的摩](baltimore_two_look_static/RESULT_ZH.md) · [同钟与独立源](independent_look_availability/RESULT_ZH.md)

十月第 10 段公开原始回波的五个 64 脉冲窗已独立距压。17 个地图陆地锚点有 15 个实际可测，只有两个空间块。相干幅度前后反差与沿轨方向的同向配对为 43/62 和 0/3。第 25 段独立新增五个实测窗，2,373 个陆地锚点空间留出时，真实幅度的沿轨误差中位 3,450 m，距离与平均幅度控制为 3,387 m，仅 50 个在 120 m 内。盲查 14 个原同段报警，仅 3 个满足中段与旋转共同支持，没有方向特异的聚焦线迹。相同斜距的几何反例表明单路距离和相位不保证真实沿轨位置可辨。三个正式确认组继续留出，工程验收未达。[多窗幅度](denmark_october_illumination/RESULT_ZH.md) · [原生回波复算](denmark_october_public_signal/RESULT_ZH.md) · [聚焦线迹](denmark_october_wake_probe/RESULT_ZH.md) · [可辨识性](denmark_motion_identifiability/RESULT_ZH.md)

十月丹麦官方 AIS 配准到实际接收段时钟与实测格，合格参考为 14 艘／16 次段接触，复现原参考总数。仅 7 艘也满足名义母足迹，455,333 个实测格中心中 301,612 个在母足迹内。四月逐段匹配得到 32 艘、36 次段接触，28 艘也满足名义足迹。两日按面积折成 9、5 条的经典候选前缀分别只匹配 3、0 艘。原 56 报警中 CNN 与等额融合各命中 1 艘，完整候选并集的事后上限为 10 艘，均不足八成。四月三座名义范围内投运风场实际均无测格或低预算报警，无法支持误警标签。三个正式确认组仍未评分。[实测格与报位](denmark_measured_center_ais/RESULT_ZH.md) · [逐段包头](denmark_public_burst_geometry/timing_20241026.json) · [十月官方时窗](denmark_official_october_window/RESULT_ZH.md) · [参考完备性](denmark_reference_completeness/RESULT_ZH.md)

扩到所有局部可测候选后，纯 RD 七月锁点在西非两晚日保持 136 艘，额外报警由 631 降至 559，查准率约 19.6%。同支持的原分和覆盖率对照为 135 艘及 568 次。真实长短孔径交互在同找 132 艘时需 408 次，错频 404、错对象 403、纯局部 354。实测 RD 与聚焦三环亮格对身份排序无增益。一处西非通告设施有三期早于训练的独立光学证据，八、九月实际支持内各有一次预锁报警位于 50 m 内，报警身份仍未确认。丹麦官方 AIS 在一次公开 Level‑0 名义产品足迹与采集时段内核实 123 艘分类民船报位，实际搜域仍待配准。工程验收未达，三个正式确认留出。[RD 联合与局部对照](west_rd_aperture_scale_coupling/RESULT_ZH.md) · [同景尾值](west_cross_stream_energy_probe/RESULT_ZH.md) · [历史设施](west_public_clutter_corroboration/RESULT_ZH.md) · [官方 AIS 接入](west_independent_reference_followup/RESULT_ZH.md)

西非同期两路候选在七月锁点下实测联合回放。第二级去重为 240 m 时，公开名录联合为 135 艘及 447 次额外，RD 单路名录为 135 艘及 479 次。统一检出 132 艘后，联合为 256 次额外，单路为 230 次。第二级去重 120 m 的后续开发回放锁点为 137 艘及 465 次额外，严格唯一匹配 130 艘。同样检出 132 艘时仍有 225 次额外，超过 3 次预算。墨尔本 2025-10-11 原始雷达主窗中心与光学首行相差 15.623 秒，约 5.23 km² 晴水共同支持，盲判无达到共识的船体参考。正式确认组留出，工程验收未达。[联合回放](west_rd_focused_fusion/RESULT_ZH.md) · [双阈值门控](west_joint_proposal_gate/RESULT_ZH.md) · [轴向可辨性](west_focused_rd_core_axis/RESULT_ZH.md) · [光学试配](melbourne_optical_radar_pilot/RESULT_ZH.md)

双极化软权质心精修的 40 m 可测位移在晚日保守 120 m 下实际仍 126 艘，最有利选格上界 128。同期聚焦锁点的备选可使几何上界恰为 132，在 3 次额度下至少需核实 6 个新候选并逐对象处理 6 个旧组。长滩 2025-05-02 的三窗独立回放实测 12.040 km²，主 60 秒组仅 1 艘，中央 RD 第 188、静止三窗第 36、同次聚焦事后对照第 14 才匹配。整海工程验收未达到，三个正式确认留出。[中心精修](west_rd_center_refine/RESULT_ZH.md) · [备选提议边界](west_alternate_proposal_headroom/RESULT_ZH.md) · [长滩五月回放](long_beach_may02_motion/RESULT_ZH.md) · [相位与振幅控制](west_july_amplitude_concordance/RESULT_ZH.md) · [独立源读取边界](ais_read_budget_and_flight_archive/RESULT_ZH.md)

对实测候选加入相近邻居的双极化特征差。整海名录预锁为 135 艘／504 次额外，单名录 135／479。统一幅度 1 同检 132 艘为真实 258、远置 253；隔离域 3 个混合组均缺该输入。收紧到唯一 120 m 船参照，全域名录固定报警的最大匹配为 126 艘，即使移除全部额外仍差 6；逐对象复核还需看原本不含额外的组。七月相邻脉冲漂移不增身份判别。长滩 2025-12-19 实际独立搜域 8.962 km²，主双侧 60 秒仅 1 艘，各路前 20 为 0/1；完整孔径直接报位 2 艘，静止、同速及反速 120 m 均 1/2。工程验收未达，三个正式确认留出。[邻域实测](west_rd_peer_contrast/RESULT_ZH.md) · [关联公差](west_alarm_match_tolerance/RESULT_ZH.md) · [短窗相位](west_july_lag_phase_transfer/RESULT_ZH.md) · [长滩新回放](long_beach_dec19_motion/RESULT_ZH.md)

西非既存名录锁点的 135 艘／479 次额外，在 400 m 同日整组操作可做到的上界为 128 艘，至少 4 个混合组必须逐对象辨识，现成资料未核实未关联身份。实测海杂波指数尾在隔离半环更接近名义概率，整海同找 132 艘反增额外，七月锁点选择零扣分。七月 135 条已知候选的跨极化首模式未改善实测分类。悉尼公开雷达可按范围读取且已对齐时钟，州图水域交集 10.303 km²，同期 AIS 在孔径与前后 60 秒均无匹配网格记录。验收未达，三个正式确认留出。[误警空间边界](west_alarm_group_resolution/RESULT_ZH.md) · [尾部复测](west_rd_pareto_tail/RESULT_ZH.md) · [跨极化复测](west_crosspol_first_mode_july/RESULT_ZH.md) · [悉尼公开资料](sydney_public_phase_reference/RESULT_ZH.md) · [悉尼水面](sydney_water_footprint/RESULT_ZH.md)

固定原 RD 阈值的八槽有界校正直接训练明确非船计数。七月 1.75 分上限必留至少 7 个训练非船。扩大到 3.5 分后，真实物理头在 0.05 分边距和至多 3 个训练明确非船下可行 39 艘、上界 83，离 96 仍远；移除边距后的训练放松上界为 99。晚日与既存名录合用，七月锁点 135 艘／452 次额外，名录 135／479；同 132 艘时 235 对 230，隔离域 27／59。工程验收未达且三个正式确认留出。[直接工作点训练](west_rd_budget_integer/RESULT_ZH.md) · [跨半窗模式](west_crosspol_second_mode/RESULT_ZH.md) · [协方差白化](west_rd_covariance_whitening/RESULT_ZH.md) · [新公开参考接入](new_public_reference_intake/RESULT_ZH.md)

四期严格早于七月的同轨 VH 在晚日原高分 781/788 处共测。固定幅度 0.5 与同一七月基线阈，四期同址保留原 134 艘，额外 365→334，旋转 354、两期 332。各自七月高召锁点四期 136／430，单期 134／367；四期可触达位置即使不限幅理想压分，同 132 艘仍至少 92 次额外。另有 2017/18 年历史热红外旁证，750 m 硬门晚日 133／610，原 RD 为 136／631。工程目标未达，三个正式确认留出。[历史多观察](west_prejuly_persistent_sites/RESULT_ZH.md) · [热红外独立观测](west_thermal_flare_history/RESULT_ZH.md)

三窗速度确认新增休斯敦和福尔雄港实测。休斯敦严格共同支持 0.460 km²、无合格参考，事后支持回退至 1.274 km²、1 艘孔径内直接报位，各路前 20 为 0/1。福尔雄 CPHD 相对官方聚焦轨道修正 −27.636983 秒，独立冻结 14.131 km²，NOAA 限量全国档前缀提供 1 艘附加民船，各路前 20 为 0/1。纽瓦克长时段几何有一维速度信息，实测运动模板留出 4/8 胜静止，静态控制 5/8。正式确认未评分，工程目标仍未达到。[三窗盲测](public_motion_rd_transfer/RESULT_ZH.md) · [纽瓦克留出](motion_heldout_pilot/RESULT_ZH.md) · [几何与可辨识性](motion_reference_uncertainty_extension/RESULT_ZH.md) · [福尔雄时标](physical_motion_data_access/RESULT_ZH.md) · [参考入口](port_fourchon_ais_intake/RESULT_ZH.md)

同次聚焦暗条带在晚日原高分 779/788 处与两种平移控制共同可测。加入真实位置暗带并沿用七月预锁规则为 135 艘／407 次额外，原特征为 135／405。锁幅回看同 132 艘为 205 对 210，固定幅度 1 则为 203 对 189。地理隔离域同 26 艘各 35 次额外，工程目标仍未达到。另用 8 条同次 VV/VH 候选实测母点预测，独立半窗未稳定降低中心残差。NISAR 五个科学对象匿名 GET 均为 HTTP 401。RD 响应局部连通结构的七月高召点选择零改分，晚日仍 136 艘／631 次额外，固定幅度 0.5 同 132 艘从原分 370 到 389。三个正式确认未评分。[RD 连通结构](west_rd_basin_topology/RESULT_ZH.md) · [暗条带](west_grd_wake_context/RESULT_ZH.md) · [母点预测](west_parent_echo_residual/RESULT_ZH.md) · [NISAR 入口](nisar_public_transfer/RANGE_ACCESS_ZH.md)

对更早的 2020 年 5 月 11／14 日两景做同次 VV/VH 取样，178 个明确对象均得到双极化支持。加入真实五月样本、名录合用的晚日预锁高召回为 137 艘／439 次额外，七月单训 135／405。按各自锁定幅度回看同 132 艘，195 相比 210；统一幅度 0.5 或 1 时七月单训额外更少。隔离域预锁仍超零额外预算，正式确认留出。[时间扩充对照](west_grd_polar_expanded/RESULT_ZH.md)

同次聚焦 VV/VH 的 11,226 个双极可测候选覆盖原高分 782/788 条，热噪声校正中心可用 749/788 条。真实与镜像在各自七月锁点分别为 135 艘／405 和 135 艘／409，与名录合用后晚日同 132 艘均为 210 次额外。统一幅度 1 同 132 艘为真实 189、镜像 196。定标中心与原 DN 同支持比较未稳定改善。预先列出的原阈与幅度 1 诊断真实为 132 艘／194，预算仍为 3。三个正式确认未评分。[双极对齐与热噪声实测](west_grd_polar_contrast/RESULT_ZH.md)

重读真实块边沿，单期聚焦的原高分实测覆盖由 721/788 到 782/788。名录合用、七月阈和幅度不变，保留同一批 134/165 艘，额外 384→367，回看同 132 为 215。支持扩展已使知道真值后的同 132 额外下界从 21 到 0。原 RD 与聚焦峰即使任意逐输入单调融合，固定名录后预算 3 仍最多 72 艘，同 132 至少 147 次额外。实际未达标，三个正式确认留出。[边沿实测与分数界限](west_grd_tile_recovery/RESULT_ZH.md) · [新的公开 Level‑0 入口核验](nisar_public_transfer/SENTINEL1_L0_ACCESS_ZH.md)

单次实测 Sentinel‑1 聚焦 VH 把原高召回点的可评报警由 678/788 扩至 721/788。名录与单期弱峰在七月高召阈为晚日 134/165 艘、384 次额外，事后同找 132 艘为 216，前次为 219。统一幅度时相应为 220，对同召回的提升未保留。中心形状未超过等维移位对照。按支持范围任意理想降分，整片同 132 艘的下限由 33 降到 21，预算 3。隔离区理论可在零额外找 27/32 艘，实际同 26 仍至少 34 次。正式确认留出。[单期支持与按支撑上界](west_current_grd_support/RESULT_ZH.md) · [外部数据核查](nisar_public_transfer/ALTERNATIVES_ZH.md)

两期历史与同次聚焦亮点的实际变化在七月高召锁点选择零幅度。统一幅度同找 132 艘时真实变化 456 次额外，镜像 443，原分 370。已阅单支结果后，将本次聚焦弱峰与历史非船名录合用，晚日为 134/165 艘、385 次额外，事后同找 132 艘由名录 230 降到 219。最宽松的已测及名录可调整范围同召回仍至少 33 次额外，预算 3。独立确认未评分。另已核实 NISAR 回波、聚焦图与官方 AIS 日期的公开目录配对，仍待读取实际信号。[三期对照和探索组合](west_grd_novelty/RESULT_ZH.md) · [NISAR 数据入口](nisar_public_transfer/INTAKE_ZH.md)

实测双极化斜距—多普勒有向结构在同一段回波两个不重叠半窗上有局部信号。两次后续过境的同波束近分船／明确非船对中，同极化真实统计分别胜 23/37、21/35，换后半窗胜 12/37、17/35。加入小头后，七月高召锁点保留原 136 艘，额外由 631 到 591，错频对照却为 580。回看同 132 艘为原分 370、真实 387。3 次预算与 90% 查准同时满足的回看点仅找到 2/165。未达到工程验收，三个正式确认未评分。[信号、日期分工与整域对照](west_range_tilt_repeat/RESULT_ZH.md)

独立 Landsat 年度与 GSHHG 同判干的固定幅度诊断保留原 136 艘，631→573 次。七月没有联合支持干地，锁定的光学幅度为零。岸向模板同支持不足且未改善锁点。原 144 未关联中 20 个中心为光学干与细图陆。即使设施、历史及细图陆和 1 km 沿岸都可理想降分，要找 132 艘仍至少 72 次额外。三景正式确认未评分。[残余近岸证据](west_residual_coast/RESULT_ZH.md)

设施 50 m 硬去除的七月锁点在晚日为 132/165 艘、489 次额外；设施降分与两日历史合用为 132 艘、432 次，原分 136 艘、631 次。事后同 132 艘时合用 267 次，单用历史 230 次。两类地点可事后理想降分也至少留下 169 次。近设施真实方向头未优于旋转，三个正式确认未评分。[设施条件排序与上界](west_facility_conditional/RESULT_ZH.md)

方位模糊预测方向和同距正交方向在 9,275/30,606 个晚日候选具备共同测量。原高召回共测的明确非船中，母点更亮 67/130 对旋转 69/130；真实方向学习的整域七月锁点为 139 艘／8,651 次额外。现有裁片同子波束双窗覆盖为 0。日期覆盖设施 50 m 内有关联的 127 次明确非船、15 次未关联和 4 艘已知船。三景正式确认未评分。[方位对照](west_azimuth_ambiguity/RESULT_ZH.md) · [多突发边界](west_burst_dual_look/RESULT_ZH.md) · [设施邻域](west_dated_fixed_catalog/RESULT_ZH.md)

从两次早期独立五月过境恢复 178 个真实双极化训练对象，127 船、51 明确非船。与七月单训的 122 艘／6,742 次相比，扩充合并头为 123 艘／2,543 次，仍落后原 RD 的 136 艘／631 次。放开改分上限、按过境重加权也未改善三次预算结果。五月航过留出的方向相反，三个正式确认未评分。[补样与低误报排序](west_early_extreme_rank/RESULT_ZH.md)

在两日七月训练块以 21,330 个同位聚焦残差监督 RD 学生。晚日真实配对、错配和标签三头均检出 139/165 艘，额外分别 968、809、882 次，原 RD 为 136 艘、631 次。允许每个候选自由下调 0.5 分的精确面积与查准上界为 54/165，隔离域 16/32。联合工程目标未达到，三个正式确认未评分。[配对监督和打分上界](west_paired_identity_distill/RESULT_ZH.md)

从普通公开归档恢复四次采集原生短窗。两晚日 128 覆盖原阈的 788/788，补齐 52 条缺 256 的报警。原阈只补缺窗少 11 次额外；各自七月高召锁下仍为同一 136/165 艘，旧四窗 590 次额外、补窗 641、统一真实 128 为 680，均超 3 次预算。仅改缺窗的乐观联合上界为 4/165 艘，三个正式确认未评分。[实测短窗与整域退化](west_native_window_transfer/RESULT_ZH.md)

西非四窗候选的物体存在／条件身份分解已与同容量三类头对比。原七月高召回阈使四臂只允许零扣分；固定0.5补校后，实测分解保住同一批136艘，额外631→590，三类头597，只读原分582。真分在八、九月的近分船判别为20/34、65/90，移频为22/34、61/90。三次正式确认未评分。[二任务分解](west_object_identity_factorization/RESULT_ZH.md)

纽瓦克与萨凡纳三次历史回放共 774 个现日 RD 候选，649 个可查历史，479 个满足等支持错位。固定联合历史 RD/GEC 把纽瓦克 1 月 28 日主组前 20 从 1/4 提到 2/4，直接组从 1/2 降为 0/2。三景 z≥4 仍报 1／0／1。辅助 ENC 当前快照中，两日四个≤120 m重复 RD 对均未靠近同一早日期固定条目。三个正式确认未评分。[历史同址回放](port_historical_rd_clutter/RESULT_ZH.md)

长滩 2025-01-25 新过境用真实 64 脉冲和同次聚焦图锁定六路。官方整日 AIS 核验 7,182,735 行，精确实测共水域 12.47053 km²。前 20 报警真 RD／GEC 对主 60 秒各为 1/1，对宽 120 秒为 2/7、1/7，对全发射期直接组为 1/2、2/2。休斯敦航道、巴尔的摩另核实匿名同链数据，但手头子档的严格参考只有 0、1 艘。三个正式确认未评分。[长滩测量](long_beach_jan25_replay/RESULT_ZH.md)

七月补齐双极化 RD 的逐种子盲推理，基线三个原工作点复现。619 七月严格口径为 7 艘、0 次额外，晚日为 20/165 艘、28 次额外。逐格双种子较小值为 0／1。按七月尺度归一的均值保住原 136 艘，额外 631→616，隔离域 59→57。局部坐标 25 种扰动下各严格和高召回阈值相同，逐参考准入仍留证据边界。工程目标未达到，三个正式确认未评分。[逐种子锁点](west_seed_consensus/RESULT_ZH.md)

西非固定早日高召回双门保住同一批 136/165 艘，基准额外 631→613，非邻接块对照为 628。3 次预算的事后邻块排序保住原 3 艘并新增 4 艘。并入两个 RD 学生和两种子的独立提议，几何上限从 153/165 扩到 162/165，3 次预算事后仅 8 艘，单种子 619 可复现，271 为零。工程目标仍未达到，三个正式确认未评分。[逐船去留及提议](west_budget_recovery/RESULT_ZH.md)

固定 RD 报警近分配对中，八月与九月的全有效 17×17 聚焦／RD 窗均无法形成已知船—明确非船对。放宽到已有真实聚焦峰，并额外匹配双极化实测功率对比和中心频份额，聚焦峰分别给船更高分 7/11、17/24，原 RD 分为 8/11、9/24。局部增量只在九月出现。七月逐对象校准复算仍未确认，不增训、不改工作点，三个正式确认未评分。[难例对照](focused_teacher_hard_pairs/RESULT_ZH.md)

外围同址聚焦图在三次历史过境的高异质区域均比错位对照更常降低留出背景误差。真校正在纽瓦克主时间组从 1/6、1/4 变为 2/6、0/4；只校正尺度在纽瓦克宽组可排序出 3/10，到萨凡纳从原 3/5 降成 2/5。西非五个保留裁片和原分层占用数的随机分组，都能用事后带阈达到 132/165 艘、0 基准额外和隔离域 26/32 艘、0 基准额外。早日冻结的工程目标未达到，三个正式确认未评分。[聚焦条件背景](newark_focus_background/RESULT_ZH.md) · [随机斜距分组](range_band_randomized_control/RESULT_ZH.md)

萨凡纳、纽瓦克、长滩三个历史航过完成固定锚候选的跨窗峰位排序。48 m 真配对在前 20 宽时间组仍为 1/5、1/10、2/8，且同数报警需求无改善。主权重 0.25 的乐观改排上界也只分别为 1、1、2。加权至 1.0，真实分支在萨凡纳为 2/5，同格为 3/5，长滩真实从 2/8 降至 0/8。西非另在两个历史开发日试算同候选物理错位残差，真实残差和按旧分错配的 AUROC 接近。三次正式确认未评分。[跨窗真配对](port_peak_correspondence/RESULT_ZH.md) · [西非错位残差](west_range_doppler_joint/RESIDUAL_READOUT_ZH.md)

长滩 1 月 28 日完成三窗共域盲检及 7,471,001 行官方 AIS 复核。18:43:31 同一货船参考下，厂商窗真 RD 前 20 最近 105.63 m，该整数秒窗 776.20 m。18:43:30 固定货船在可搜区外 0.83 m，事后仅为参照加 1 m 入场后三窗均无 120 m 命中。同秒另一合格民船在第一、第二报位窗分别为 116.59 和 68.62 m。三窗 60 秒组均无可评对象，三个正式确认未评分。[时钟对照结果](long_beach_clock_check/RESULT_ZH.md)

长滩 1 月 9 日官方 NOAA 整档已核验 6,315,520 行。原报警下主 60 秒组从 0 增至 1 艘，真 RD 前 20 零命中；宽 120 秒组从 4 增至 10 艘，真 RD 1/10、反频和短相干各 2/10、聚焦 1/10。1 月 28 日另一采集用实际发射参数确认 18:43:30/31 两窗分别偏 −7/−6 μs，反映选窗误差，整秒报位精度不变。延续同次盲检，三个正式确认未评分。[长滩全档复核](long_beach_first_blind/RESULT_ZH.md) · [有实际发射参数的时钟复核](long_beach_clock_check/CLOCK_ZH.md)

长滩 2025 年 1 月 9 日用 64 个公开真实 CPHD 脉冲封存六路，官方水面和共同覆盖内实搜 12.56991 km²。货船／油轮档的 120 秒双侧组有 4 艘可评分，前 20、120 m 真 RD 1/4、反频 1/4、短相干 2/4、聚焦 0/4；主 60 秒组无参照。全日 NOAA 路线仍待完成，另核到 1 月 25、28 日同链产品与同期货船直接报位。三个正式确认未评分。[长滩独立盲检](long_beach_first_blind/RESULT_ZH.md) · [待评分来源](long_beach_first_blind/SOURCES_ZH.md)

把原 256 脉冲拆成两个 128 半孔径，在 482/573 条紧路由报警的真实双极化中环比较相位。七月锁点真实中环为 137/169 艘、398 次基准额外，错置中环为 137/396，只用中心相位 137/393。同找 136 艘时分别为 377、372、376 次，旧排序为 349。休斯敦另核实同轨 RAW 与 SLC 在线目录及公开 AIS 4 MiB 前缀，100 艘在 RAW 产品时间内直接报位。匿名 RAW 下载仍需官方登录，具体子波束未核实。三个正式确认未评分。[分半回波对照](west_half_background_phase/RESULT_ZH.md) · [休斯敦公开核验](houston_public_reference/RESULT_ZH.md)

原生 256 脉冲中环以 240、420 m 两组等角水点估计同裁片双极化背景。紧路由 573 个相位门输出有 482 个满足中环共用支持。真实背景为 137 艘、404 次基准额外，仅覆盖与错置背景均为 137/401，原分 137/415。事后同找 136 艘时分别为 377、366、375 和 349 次。按子波束增加 7.603 dB 中环分档可把事后所需额外从 317 降至 300，未关联全免仍至少 190。三个正式确认未评分。[中环实测和分档界限](west_background_ranking/RESULT_ZH.md)

原相位门后用同期聚焦距离和峰分做软排序，七月锁定保护原命中身份。晚日紧路由为 136/169 艘、405 次额外，原基准 137/415。事后同找 136 艘时原 RD 为 349 次，聚焦校正 398 次，联合校正 414 次。七月紧、宽相位门仅有 65/88 和 69/88，日期同源且训练与锁门共享参考。事后分日期与距离分组门槛，即使全部未关联免计，要找 136 艘仍至少 196 次硬计额外。正式确认未评分。[软排序实测与上界](west_soft_focus_ranking/RESULT_ZH.md)

西非单相位的 211 次未关联中，161 次到原同日参考超过 800 m，允许 800 m 且保留原匹配时最多再配 9 艘旧船。203 次在同次聚焦域可测，120 次在 200 m 内有冻结峰。近峰也出现在 186/200 个可测明确非船上。加聚焦峰筛查固定结果 130 艘、318 次额外，低于 80% 召回。±30 分钟 Sentinel‑2 与 Landsat 足迹均无水域交集，所查 AIS、GFW、VIIRS 未取得本次独立逐船记录。三个正式确认未评分。[原地与移位复核](west_unassociated_reference/RESULT_ZH.md)

辅助过境明确非船只有粗类标签。54 个中，按参考来源、置信度、名义孔径和距岸分组，两次五月过境最多有 3 对共同负例。回顾性油气目录的邻近条件在 5 月 11 日同时命中 3 个明确非船和 3 个船参考。用来源、距岸和两项联合给辅助非船加权，固定紧路由分别为 133/413、133/412、133/411。原日期等权 133/411。旧单相位若完美移除 203 个明确非船，仍有 212 个未关联或重复报警，未关联身份仍待核。三个正式确认未评分。[来源、目录和实测加权](early_nonship_subtypes/RESULT_ZH.md)

对五日期监督逐次剔除时，只有移除 5 月 14 日使正相位两特征头的两个系数由负变正。固定全量中位数和 IQR 时同样得到 133 艘、414 次额外。按类内日期等权用齐五日为 133/411，实测同日等名义支持配对为 133/414，旧单相位为 137/415。5 月 14 日的反向排序在同子波束和匹配入射角后仍可见，训练内日内项主导总负向。联合匹配标签来源时无非船共同支持。新增方法的 3 次基准额外预算上界仍为 5 艘，三个正式确认未评分。[日期权重和诊断](early_native_date_weighting/RESULT_ZH.md)

四次早期完整公开过境已完成双极化盲扫和真实长窗监督读取。669 份恢复的 VV 与原 VH 逐项核对几何，52,345 个盲候选按原宽门和严格准入实际提供 160 船、54 明确非船。旧 48/15 拟合在八、九月紧路由上为 134 艘、419 次基准额外，五日期叠加为 127/461，四早日等量为 133/413。按原分和名义孔径复配并对齐单参考准入后，变差结果仍可见。5 月 14 日单相位 AUC 0.243，其他可比早日为 0.580、0.756，七月24 为 0.721。各新增头在 3 次面积预算内的事后最优至多 5 艘。当前基准 137/169 艘、415 次，三个正式确认仍未评分。[候选与跨过境结果](early_native_candidate_pool/RESULT_ZH.md) · [逐次留一](early_native_candidate_pool/cross_date.json)

新一轮读出验证了去径向后的双极化共位结构。两晚日紧凑范围的真实共位在固定规则下保留 131/169 艘、438 次基准额外，亮度对照 129/436，径向置换 132/442，既有相干为 137/415。三次预算下真实共位至多 4 艘。两极化的名义和实测支撑完全一致，在指定插值下共同斜距半格扰动使功率比变化的中位数为 4.19–4.73 dB。七月候选门下探只补得 1 艘、0 明确非船。两次开发回放及三个正式确认的未评分状态分别登记。[双极化共位](west_coherent_polar_overlap/RESULT_ZH.md) · [几何与扰动](coherent_polar_alignment/RESULT_ZH.md) · [候选下探](west_early_coherent_pool/REPORT_ZH.md)

归档扩充已找到可执行的数据来源。四次早期公开过境与当前三次西非开发搜索无覆盖交叠。按参考坐标及同裁片 13 点双极化 256 脉冲几何可支持 319 艘船和 274 个明确非船，其中名义孔径要求下为 121 和 137 个。数字描述几何可测的参考点，盲候选、实际轨迹回波和样本难度尚待复核。[早期真实归档盘点](early_raw_training_inventory/RESULT_ZH.md)

西非只读回波的双半窗真实位置复核，在事后同找 136 艘时需 343 次额外，原 13 点全窗相干为 349，保留两物理轴的对侧位置是 339。盲移 133 条报警后命中仍 137，额外 415 变 414，其中一条改变为未决关联。纽瓦克固定锚点前 20 未增加，两半协议重定位在一个日期多找一艘，另一个日期非相干对照也增加一艘。独立 OOGP 目录回顾性移除 17 次明确非船，纯相干结果由 137/415 变成 136/398，目录叠加旧历史规则后只有 135 艘。三次正式确认未评分。[西非双半窗实测](west_half_position/RESULT_ZH.md) · [点响应与轴向对照](half_position_geometry/RESULT_ZH.md) · [纽瓦克局部复验](newark_half_position/RESULT_ZH.md) · [独立设施目录回放](west_oogp_alarm/RESULT_ZH.md)

历史名单的可核验公开链晚于 2020 年两次评估，实际当时的数据可得性仍待证明。独立 OOGP 回顾性目录在两晚日仅回波面内有 24 和 34 个设施中心，未接入报警。历史加相干剩余的 200 次未关联中 156 次距同日已有参考超过 800 m。低水面支撑筛查固定同得 136 艘，仅将额外由 275 降至 269。无旧记录处增添同样本真实相干份额的冻结结果是 126 艘、299 次额外，低于旧历史方法的 136 艘、275 次。无历史分支的真实份额也是 126 艘，未改善原纯回波相干确认的 137 艘、415 次。三次正式确认未评分。[名单公开时间与独立资料覆盖](west_catalogue_asof/RESULT_ZH.md) · [筛查后剩余报警](west_after_history_error/RESULT_ZH.md) · [同窗相干份额](west_coherence_fraction/RESULT_ZH.md) · [独立港区回波](external_coherence_fraction/RESULT_ZH.md)

在西非仅回波首级与真 256 脉冲确认之后，沿用只由七月前参考形成的两次非船记录近邻规则，冻结工作点由 137 艘、415 次额外变为 136/169 艘、275 次。事后同找 136 艘时额外由 349 降至 211，明确非船 201 降至 72。隔离域无早期记录，未改善。给予历史覆盖内完美修正、其余仍仅用原分的事后上界，在 3 次预算下晚日共用规则至多 44 艘。新增实测二维真相位形态在同找 136 时需 425 次，未超过 13 点真实确认。理想单点在 256 脉冲下方位响应约 31–33 m，20 m 网格下可能像细长目标。三个正式确认仍未评分。[历史非船与误报上界](native_confirm_error_strata/RESULT_ZH.md) · [二维形态相同召回对照](echo_spatial_shape/RESULT_ZH.md) · [理想点响应](native_psf_shape/RESULT_ZH.md) · [独立港口实际量测](newark_shape_probe/RESULT_ZH.md)

西非仅回波 624 窗接入实测相干确认，七月锁定的 256 脉冲硬门找回 137/169 艘、415 次额外，原分 138/461。事后同找 136 艘，原分 376、真 256 为 349、等窗非相干 405。对原分少 13 次明确非船和 14 次未关联，对非相干的差额只来自未关联。固定原坐标上限 138，允许每窗一个输出在合法水格移动的上限 145。13 点完整长窗覆盖 547/624，名义孔径内 374。纽瓦克实测窗内重定位在 120 m 口径仍为 1/6 与 1/4，独立确认没有支持全域验收。[回波确认与短拟合](echo_native_confirmation/RESULT_ZH.md) · [长窗支持](native_confirmation_support/RESULT_ZH.md) · [位置及多峰上界](native_route_matching/RESULT_ZH.md) · [纽瓦克局部相干重定位](echo_local_grid_probe/RESULT_ZH.md)

西非只用双极化回波重建首级，测区由 3,207.90 扩为 3,418.95 km²、165 增至 169 艘参考船。固定逐日 2.5% 小窗仅留 134/169。仅按七月参考锁定共同开窗分数，晚日实际用 97.24 km²（2.84%）保住 146/169，窗内聚焦回放 133 艘、341 次额外。原七月 RD 报警阈直接复算为 139 艘、697 次额外。实际只读回波的局部确认在原配对分母中，真 64 找回 132/165 艘、574 次额外。真 256 与等窗非相干同为 130 艘，分别 522 和 560 次额外。未达到工程目标，三个正式确认未评分。[首级仅回波全域复验](west_echo_only_route/RESULT_ZH.md) · [独立掩膜复算](echo_support_independent/RESULT_ZH.md) · [七月锁点](july_echo_calibration/RESULT_ZH.md) · [实际局部回波确认](echo_focus_guard/RESULT_ZH.md)

西非两晚日用 RD 小方窗圈定 2.5% 有效海面，保留 132/165 艘参考中心，窗内同期聚焦峰按七月阈实际得 121 艘、314 次额外。相比原 RD 同找 132 艘的 370 次，以原高召回阈开窗后再用聚焦分事后达到相同召回，仍需 384 次。两次纽瓦克在 20% 面积下最多覆盖 4/6 和 3/4。相同 600 m 混合路由在丹麦达到八成的事后覆盖需要 76.02% 和 13.20%。另测得西非约 1% 输出地面对应 4.99%/6.64% 的归档距压样本，整行读取为 22.76%/27.53%。实际聚焦处理时间及三次正式确认仍待验证。[西非路由和冻结聚焦回放](west_selective_focus_route/RESULT_ZH.md) · [局部相干处理与真实输入量](local_focus_kernel_feasibility/RESULT_ZH.md) · [纽瓦克裁边路由](newark_route_footprint/RESULT_ZH.md) · [丹麦双采集](denmark_route_footprint/RESULT_ZH.md)

这轮定向查新确认真实机载 RD 船检、真实星载回波船检、距压域专用网络和同链 SLC 标注投影均有先例。当前优先稿件为公开实测下的聚焦 SAR→真实 RD 可迁移性和整海评价。西非连续 CNN 背景的双环尾率未改善相同召回的排序。原锁点，近岸 240 次未关联中 225 次附近无早期记录，外海 199 次明确非船中 133 次有至少两个旧日非船记录。纽瓦克定向背景窗改善一个日期的事后排序，早日零额外锁点跨日仍无命中。三个正式确认未评分。[查新与可成稿条件](PUBLICATION_CASE_ZH.md) · [连续背景上尾](west_dense_clutter_context/RESULT_ZH.md) · [岸区和历史误报](west_negative_source_strata/RESULT_ZH.md) · [双侧候选峰](west_candidate_psf_groups/RESULT_ZH.md) · [纽瓦克独立复验](newark_cross_context/RESULT_ZH.md)

在西非，把斜距与正确多普勒频带的能量交集扣除两轴各自的聚集后，在同样找回 132/165 艘时须报 541 次额外，原 RD 分数为 370。对固定候选的原 RD 分数与同期聚焦 SAR VH 分数，任意随两路分数递增的组合在 3 次额外预算下的乐观上界为 28/165 艘，允许逐日重调也至多 36/165。即使先只计明确非船，上界仍为 46/165。纽瓦克两日的分半频率复核与反号对照表现相同，西非跨极化包络同步在两个日期方向相反。三个正式确认仍未评分。[斜距与频带交集](west_range_frequency_interaction/RESULT_ZH.md) · [两路分数的联合上界](west_joint_threshold_ceiling/RESULT_ZH.md) · [纽瓦克分半频率复核](newark_split_doppler/RESULT_ZH.md) · [跨极化包络同步](west_spectral_synchrony/RESULT_ZH.md)

西非双极化局部联合尾测量覆盖 30,604/30,606。原中心门槛下，原阈真联合 136/621，原分136/631，只读原分头136/615。降低候选对背景的比较门槛后，原阈上 788 个候选的近环零超越由295变为89。真联合在35/100个近原分已知配对中排序正确22/82，乱配21/74；同找132艘的整域额外仍为517，对乱配507和原分370。扇区方向实际同分收益分日反转，严格完整扇区会损失23艘原阈命中。纽瓦克两地同候选验证经验局部尾部比例不能直接当成面积告警概率。三次正式确认仍未评分。[真实联合](west_local_joint_tail/RESULT_ZH.md) · [放宽门槛](west_relaxed_joint_tail/RESULT_ZH.md) · [背景方向约束](west_annulus_sector_audit/RESULT_ZH.md) · [纽瓦克独立复验](newark_local_empirical_tail/RESULT_ZH.md)

西非直接训练召回分位及明确非船上尾后，短训连明确非船的三次代理也未达到。只降低分数并用七月校准确认至少 71/88 艘后，原阈仍匹配 136 艘，额外 631→588，其中明确非船少2、未关联少41。事后同找132艘需375次，原分370，预算内仍最多3艘。将训练阈上弱背景从110个扩到870个，等容量只降分在原阈仍同为601次，同132的额外从更广的等数量组402变为408，未超越原分。独立纽瓦克零次整数预算跨日复验无正匹配。三个正式确认仍未评分。[召回及上尾实测](west_budget_tail_training/RESULT_ZH.md) · [扩大弱背景](west_matched_weak_tail/RESULT_ZH.md) · [弱样本代表性](west_tail_support_audit/RESULT_ZH.md) · [纽瓦克跨日锁点](newark_cross_day_tail/RESULT_ZH.md)

西非同日同子波束、相差至多 0.15 原分的明确身份一对一配对，两日各 35 对。真实双极化相位正确 18 和 15，单路错相为 16 和 19，日间反转。真相位在原阈找到 136/165 艘、额外 602，只读原分的小头已降为 136/593。同找 132 艘，真相位 481 仍高过原分 370。双极化局部连通性相对同分布置换也出现分日反转。独立复算原分同132的165次未关联中127次离任何已知参考超过800 m；即使按800 m最有利补配也至多多找6艘。纽瓦克二阶相位在局部近分有差异，整景固定前20未超过四窗能量。三次正式确认未评分。[实测与近分对照](west_copolar_phase_contrast/RESULT_ZH.md) · [双极化空间邻接](matched_excursion_connectivity/RESULT_ZH.md) · [误报来源及边界](reachable_margin/RESULT_ZH.md) · [纽瓦克单极化二阶相位](newark_phase_curvature/RESULT_ZH.md)

西非全域覆盖现已验证。真实单轨 64 脉冲覆盖 30,605/30,606，包括原阈上的全部 788 个候选；唯一剩余用双极化测量图面。原七月锁点三级真频匹配 134/165、额外 495，对原分 136/631，明确非船少 16；仅给九轨改分为 134/511。新方案在同检 132 艘时仍有 420 次额外，原分 370，改用同路由只读原分头 418。3 次面积预算内事后至多命中 9 艘，同时要求 90% 查准只 3 艘。纽瓦克外部两日完整侧轨规则压低匹配上限至 4/6、0/4，中心回退恢复至 6/6、3/4。邻峰密度在小批已知对象上有条件关联，方向分支缺稳定收益。三次正式确认仍未评分。[西非评分覆盖与外部复验](west_complete_rd_fallback/RESULT_ZH.md) · [纽瓦克同候选覆盖复验](newark_support_aware_routing/RESULT_ZH.md) · [邻峰杂波分析](fallback_angular_context/RESULT_ZH.md)

西非长窗时序实测完成。冻结原七月阈，重复64脉冲和真实256脉冲分别匹配 134/165 与 130/165 艘，额外报警 511 与 516。事后同定 132 艘时，原分、短窗、重复短窗、真实长窗、乱长窗额外为 370／729／431／787／826。用于比较的真实长窗覆盖 20,672/30,606 个候选。冻结不支持回退单独贡献至少 189 次额外，预算为 3。纽瓦克外部两日，保留窗间相位前 20 分别找回 2 与 0，四窗仅能量各找回 2，第二日重复短窗也找回 2。新增观测尚未带来稳定排序或联合验收收益，三次正式确认未评分。[西非长窗与等长度对照](west_long_pulse_mamba/RESULT_ZH.md) · [纽瓦克真实相位对照](newark_pulse_phase_link/RESULT_ZH.md)


西非原工作点的候选覆盖形成硬约束。长 256 脉冲九轨分支只覆盖 20,672/30,606 个候选，冻结无窗候选在原阈时至少带来 189 次额外，其中明确非船 64 次。即使把有窗分数和共同阈值任意调到事后最优，只有 3 次额外预算时也最多匹配 117/165 艘。原生单轨 256 脉冲的相同冻结点下限为 47 次。独立于新分支性能，覆盖及回退方式需要改善。长窗中央短端 7,342,272 项与旧输入逐值相同。[冻结回退的工程边界](west_fixed_fallback_audit/RESULT_ZH.md) · [长窗预案及复算](west_long_pulse_mamba/PROTOCOL_ZH.md)

真实连续 64 脉冲产生 32 项，Mamba v1 与小一维卷积在同候选、相同短预算上比较。相同 132/165 艘时，真序 Mamba／乱序／小卷积／原分的额外分别为 728／803／1,083／370。共享原七月阈，三新支路命中 127／124／121 艘，均低于目标 132。真序在隔离域同检 26 艘时额外 76，乱序为 57、原分 35。三次正式确认仍未评分。[Mamba 等预算与顺序对照](west_pulse_mamba/RESULT_ZH.md)

原生局部斜距亮度单路在原阈同找 136 艘，额外从 631 降至 605，其中明确非船只少 1 次；同容量只读原分已降至 611。同找 132 艘时，原分／亮度／谱／联合额外 370／444／625／857。联合用原七月阈只找回 123 艘。纽瓦克两个独立时相的真实方向重排固定前 20 命中 1 和 2，旋转对照都命中 2。直接蒸馏 SAR 名义距离带时，亮度相近的已知船／非船对照为真配 35/59、错配 36/59，未带来稳定船舶增益。[西非整景联合](west_range_doppler_joint/RESULT_ZH.md) · [纽瓦克真实方向对照](newark_local_range_rerank/RESULT_ZH.md) · [SAR 条带监督](rd_shared_axis_supervision/RESULT_ZH.md)


同一 SAR 采集链中，按名义斜距对齐的宽带亮度统计是这轮最稳定的共同信号。三个晚日相应带的亮度 R² 为 .529／.653／.346，均优于同类错图或反带。更细的带内列轮廓仅在八月的试验给出正 R²。在 154 个已知对象的二选一中，DINOv2 真／错为 93／89，Perception Encoder Tiny 为 105／82，亮度真配为 112；PE 的原生距带真遮挡与等面积对照同为 97/152。可保留共享的距离带和 RD 自带的多普勒分支候选，当前未建立深度模型的船体对应和整景联合精度，三个正式确认未评分。[物理距离带与干预](rd_modern_mapping/MATCHED_AXIS_ZH.md) · [两个冻结教师与全对照](rd_modern_mapping/RESULT_ZH.md)


纽瓦克两次公开过境的同址检索给出背景负对照。同一 56 个窗口各给 8 个候选，只用中央 64 脉冲，完整图块找回 12 与 10 个，保留与中心零共用原始像元的 32 个外围点后仍找回 14 与 15 个，机会为 7 个。按主时间规则，两日只有 1 个与 0 个窗口距合格船位不超过 108 m。结果支持跨表示的海面位置线索，船舶语义需在标注对象上另做遮挡与错配。[纽瓦克位置对照与独立复算](newark_local_mapping_control/RESULT_ZH.md) · [可取得的预训练模型证据](rd_modern_teacher_evidence/REVIEW_ZH.md)
西非从同一实测 256 脉冲读取四个不重叠 64 窗，在固定候选池做同容量短训。共用原阈，四窗第二高检出 136/165、额外 600 次。相同 132 艘时，中央／全窗／四窗第二高／错频第二高分别为 507／479／396／650 次；原模型仍只需 370 次。隔离域同检 26 艘时，四窗中位额外从原 35 降至 26，预算为零，整体未过联合验收。条件配对的两个晚日原频第二高差值均为正；扣除中央窗口后的附加收益仅在八月方向为正。[固定候选与小模型回放](west_disjoint_consensus_rank/RESULT_ZH.md) · [同位置四窗条件验证](west_disjoint_consensus_probe/RESULT_ZH.md)

纽瓦克两次原生 256 的四段实际观测均未读新雷达字节。固定前 20 和 120 m，1 月 23 日中央 64／完整 256／四窗中位／四窗第二高为 1／2／2／2，主参考 6 艘，中位错频对照命中 3；1 月 28 日为 1／1／0／0，主参考 4 艘。两天与聚焦图的海面局部相关均升高，未转化为稳定船舶命中增益。所有短段是同一过境的不同脉冲，整景精度及三个正式确认均未评分。[23 日实测](newark_disjoint_consensus23/RESULT_ZH.md) · [28 日实测](newark_subaperture28/RESULT_ZH.md)

西非复验 867 对实测 VV/VH 距压复数，晚日固定 30,606 个候选中，真实连续 128 和 256 支持分别为 30,605 与 29,080；加两路名义照射限制时，256 只支持 14,710。配对已知对象的 256 谱集中度增量在八月不正、九月其余域为正且错频也为正。新做 113 参数的等容量小训练，沿用早期原阈，真 128 保持 136/165 艘、额外由 631 降至 578，其中确非船少 5、未关联少 48；只读原分的对照已降至 598。事后同检 132 艘时，128 / 256 / 256 错频 / 原分的额外分别为 473 / 510 / 462 / 370。预算内真长窗最多匹配 2 艘，基准查准与真实误报联合要求均未达成，三次正式确认仍未评分。[条件与覆盖对照](west_nested_rd_observability/RESULT_ZH.md) · [晚日固定位置训练与全域回放](west_nested_rd_rerank/RESULT_ZH.md)

纽瓦克两个公开时相保持同海域、同报警规则，真实嵌套 64／128／256 脉冲使观测时长分别从约 9 ms 扩到 35–37 ms。在主时间参考、前 20、120 m 匹配下，1 月 23 日命中 1／1／2（6 艘），256 错频对照也命中 2。1 月 28 日为 1／2／1（4 艘），50 m 内均为 1。只把原 64 脉冲的频格加到 256，两个日期为 1/6 和 2/4，无新增观测也出现一次宽容差增益。真实长窗的固定标准分报警增加，未验证稳定跨日收益或整景误报。[固定脉冲与频格控制](doppler_grid_interpolation/RESULT_ZH.md) · [23 日真实长窗](newark_longer_cpi23/RESULT_ZH.md) · [28 日真实长窗](newark_longer_cpi28/RESULT_ZH.md)

直接围绕原高召回阈值训练保护船的扣分规则。在西非两次开发过境完整域，保护权重 8 沿用七月原阈，命中由 136 变为 132/165，额外由 631 降至 575，基准查准 18.67%、召回 80.0%。同检 132 艘的事后排序额外为 572 次，原分仅 370 次。隔离子域只有 25/32 艘、额外 56 次；合并域最多 3 次额外时事后仅命中 6 艘。局部固定阈值比较达预定条件，联合工程目标仍未达到，三次正式确认仍未评分。[新训练、共用工作点和独立核验](rd_locked_cutoff_suppression/RESULT_ZH.md)

原分找回第 132 艘船前已产生 204 条明确非船报警，对应 204 个不同当期事件。125/132 个入选船峰与某个同日已报非船峰相差至多 0.02 logit。即使全部去掉明确非船，现有前缀仍有 165 条未关联和 1 条重复。三组限定降分的新头中，近分配对改善已知物体的条件排序，在八、九月的窄分组正确排序从 122/254 与 186/356 到 160/254 和 246/356；同日换对也达到 155/254 和 248/356。原冻结阈下近分组少报 152 次、也少找 23 艘。同检 132 艘时，原分 370 次额外，近分 6,314、换对 5,832 次。[非船冲突审计](rd_false_collision_audit/RESULT_ZH.md) · [同分配对短训](rd_score_matched_suppression/RESULT_ZH.md)

纽瓦克两次封存盲搜的实测 RD 在 48 m 相隔等斜距方向上的海面对比秩相关为 .726 和 .813，沿斜距方向为 .006 和 .016。使用等面积椭圆匹配时，主时间的 RD 前 20 在 120 m 圆门／等斜距长轴／距离长轴的命中数，1 月 23 日为 1／2／1，1 月 28 日为 1／1／2。物理方向性两次实测均存在，匹配改善没有跨日保持同一方向。保留验收圆门和封存报警。[固定输出的等面积轴向敏感性](newark_axis_tolerance/RESULT_ZH.md)

纽瓦克两日实搜域均有同一批 3 个固定灯标、20 个系泊浮标的历史登记点；RD 前 20 在 120 m 内，分别与 2 和 1 个浮标位置相符，固定塔均无关联。在真位与两个平移都有观测的集合，真位每次均与一个错移对照持平。若从 1 月 23 日前 20 报警里删除靠近任一航标的 2 个 RD 报警，宽时间参考的命中从 2/12 降至 1/12。航标核对提供有来源的明确登记非船地点，不能据地理邻近给具体报警赋类。[USCG 双版核验、移位及排除](newark_charted_aids/RESULT_ZH.md)

纽瓦克 2025 年 1 月 28 日是单独公共 VV 采集。用 64 个实测脉冲生成原生 RD，盲锁的 16,339 格精确裁边面积为 9.40270 km²。NOAA 整日 7,471,001 条记录提供 4 艘主时间合格实搜参考，前 20 个报警在 120 m 内 RD／聚焦命中为 1／0；宽松各侧 120 秒的 10 艘为 2／0。全发射孔径内 2 艘有直接报位，真 RD 和反号对照各命中 1 艘，64 脉冲短窗内无直接报位。固定标准分至少 4 时，真 RD 零报警，聚焦 27 个报警均无匹配。两期公共制图水面约重叠 9.45 km²，为同港不同采集时相。佐证已限于同期合格公开广播与局部足迹，真实全域虚警仍未知。[参考整档与源](newark_jan28_reference/RESULT_ZH.md) · [实测和 270 项独立关联核查](newark_jan28_search/RESULT_ZH.md)

同地合用历史在九月有 1,094.2660 km² 可查，7 月 24 日和 8 月 24 日同时可查的只有 89.6456 km²、835 个候选。固定七月高召点，两个西非开发域原分为 136 艘/631 次额外，最近可用历史为 133 艘/599 次，单用八月历史为 136 艘/622 次。最近历史在事后 3 次面积预算内最多找回 14/165，原分 3/165；若再要求至少 90% 基准查准，最多只有 11/165。相同 132 艘时，原分、最近历史、单用八月和仅双日重复分别为 370、454、342、349 次额外。整景验收仍未完成，三次正式确认仍未评分。[合库覆盖、锁点和错移对照](revisit_history_fusion/RESULT_ZH.md)

纽瓦克 2025 年 1 月 23 日已补齐 NOAA 官方整日档，含 7,165,009 条完整报文。沿用 64 脉冲、16,113 格、精确裁边 9.27203 km² 的封存搜索。短窗前后各 60 秒双侧可评参考由 5 增至 6，前 20 个报警在 120 m 内的 RD／聚焦命中由 0／2 变为 1／2。放宽至各 120 秒时，实搜分母 10 增至 12，真 RD 与聚焦仍分别命中 2、4 艘。固定标准分至少 4 的 RD 报警无参考匹配。整档通过独立解析及 270 项关联复算，未广播船和真实虚警仍无完整测量。[旧前缀短窗](newark_january_search/RESULT_ZH.md) · [完整档复核](newark_january_complete/RESULT_ZH.md)

西非因果复访只以八月实测作九月历史参照，沿用原七月阈值。九月固定高召回点同检 100/123 艘，额外报警原分、八月同地、东移、西移分别为 474、465、472、472。事后同检 99 艘时，同地从 339 减到 320，其中明确非船少 14 次，未关联少 5 次。两侧错位仅少 4、3 次。三处共同支持 173.9588 km²，仅 1,622 个九月候选，地理隔离子域没有可调分的候选。九月 2 次面积预算内同地最多命中 3 艘，加上 90% 查准率要求后没有非零命中。仅这对开发过境得到同地复访收益，三次正式确认仍未评分。[因果复访、锁点与独立核验](causal_august_replay/RESULT_ZH.md)

**低误报排序取得局部收益，整景冻结点仍未达到目标。** 西非同一晚日候选池中，即使允许理想调分，在最多 3 个基准额外报警的条件下，要达到 132/165 艘，候选相对原 logit 的修正值跨度也必须严格超过 1.2507。训练 3 个同容量读出后，每步重点比较高分非船的模型，在隔离子域事后零额外时从原 1/32 提到 6/32，完整域 3 次预算内仍只命中 1/165。将这个模型的残差固定乘 0.75，在完整域同检 132 艘时额外从 370 减至 355，冻结高召点却从 136 艘/631 次变为 140 艘/1,014 次。两个比例均未通过联合验收，三个正式确认采集仍未评分。[初次训练、必要改分幅度和独立复算](rd_low_false_rank/RESULT_ZH.md) · [固定比例回放](rd_low_false_rank/blend/RESULT_ZH.md)

考虑身份未知的最有利情形，西非七条近期新旧排序把没有关联明确非船的每条报警全部算作不同真船。把 3 次明确非船预算与 90% 查准一起约束，统一阈值下最大乐观召回为 38.17%，事后放宽成分日阈值仍只有 48.54%。统一阈值上界所依赖的 95 条报警中，已确定的船最多 16，另有 76 条在假设中被当作真船。当前未达标不能仅靠回填身份解决。[新排序全阈值上界](rd_low_false_rank/uncertainty/RESULT_ZH.md)

丹麦四月和十月分别用 30 艘、14 艘及其附近海面做同位置实测。两个不交叠的 128 脉冲窗里，残余多普勒近零频带占比取较小值时，船相对海的差异分别为 +0.366 与 −0.344 个百分点。改用航迹估计表观位置，差异变为 −0.311 和 +0.244 个百分点。正向频带未达到预设跨日条件，64 脉冲灵敏度也不稳定。[双窗多普勒集中度](pulse_spectral_fraction/RESULT_ZH.md)

补齐萨凡纳 2025 年 1 月 12 日 NOAA 官方历史逐报的整日档，校验 203,201,355 个压缩字节、7,280,885 条完整记录。四窗同期较宽当地框从 64 条变为 72 条，仍来自原 26 个匿名广播标识。96 项时钟、区域和资格规则复算均无增减合格船，实搜域各窗前后各 60 秒仍各 1 艘。报警封存和位置均保留，补下载没有增加可评分船分母。[萨凡纳完整官方档核查](savannah_reference_complete/RESULT_ZH.md)

**目标仍未达到，三次正式确认仍未评分。** 西非完整晚日开发域 3,207.8956 km²，165 艘登记船，整数额外报警预算为 3。原模型的七月冻结高召回点检出 136 艘，额外 631 次。保持相同搜索与匹配，允许所有不完整但中心可测的窗口后，三种小模型均可评分全部 30,606 个候选；事后同检 132 艘，中心值、全部可见格、训练逐级减格为 388、7,792、6,247 次额外，原模型为 370。中心值同召回的明确非船从 204 降至 194，未关联从 165 升至 193。全部可见格与训练减格的冻结点同样未达标。[不完整实测窗训练与排序](rd_masked_patch_rank/RESULT_ZH.md)

完整 100 m 的双极化窗口仅支持 12,711/30,606 个候选。四个同预算头中，真实逐格对应同检 132 艘产生 2,323 次额外，高于强度分布对照的 2,280 次，低于 VV 旋转的 3,066 次。保持缺窗原分，任意重排受支持候选的乐观上限分别为完整 100 m 的 102 艘、中心 3×3 合格且 100 m 至少 20 格的 131 艘、完整 60 m 的 131 艘。只要求实测中心即可调分时为 153 艘。覆盖和排序须分别达到要求。[完整窗对照与覆盖上限](rd_texture_residual/RESULT_ZH.md)

萨凡纳 2025 年 1 月同次历史复相位，四个实测短窗用相同 6,147 个水格。原早窗的 RD 前 20 个报警未与货船的广播位置在 120 m 内关联。含广播整秒的短窗在前 5 个报警中达到 95.86 m，错频对照同样命中且更近，其他两个窗的真实 RD 前 20 也命中。四个真 RD 窗采用固定标准分 4 均未命中。这是同一次过境的一艘船，未验证整海精度，也无法将前次结果归因于窗时间。[萨凡纳实测短孔径对齐](savannah_time_alignment/RESULT_ZH.md)

亚得里亚海 IW2 第一距离带的 9 个窗拟合扫频率，第二距离带的 7 个不重叠窗验证。官方模型、完整线性校正、仅校正斜率的误差中位数分别为 29.08、35.91、25.38 Hz；仅校正斜率的平均误差几乎不变，7 个窗只有 3 个改善。官方辅助表核实整天线的相对宽度，绝对波束中心仍待独立锚定。[距离带外验证与官方标定](adriatic_range_drift/RESULT_ZH.md)

亚得里亚海补核实测天线扫描。两段以固定距离带采实际多普勒相对变化。16 个取样窗中，IW2 的展开相对斜率为官方值的 99.13%，IW1 为 12.17%，且 IW1 的相邻脉冲相干很弱。两段的模 PRF 正向误差均较反号小，绝对主瓣仍缺独立锚点。没有用设施亮度选择逐个目标时窗，也没有刷新原 17 个设施判定。[波束方向的实测核查](adriatic_beam_check/RESULT_ZH.md)

新萨凡纳历史商港过境实际盲搜。短窗 64 个实测脉冲，6,147 个可搜水格，网格面积 3.54070 km²，精确边界交集 3.52960 km²。短窗前后各 60 秒合格的 1 艘民船，给同样前 20 个报警，实测 RD 在 20/50/120 m 都是 0/1，官方聚焦均为 1/1。前后 120 秒放宽带来的 5 艘参考在 120 m 下真 RD/聚焦/短窗相干为 1/5、4/5、2/5。直接货船广播只在全孔径内，不在已测短窗。正确静止几何、反频与移频在水面局部对比相对聚焦的秩相关约为 .146、.021、.057。前缀漏报和非关联身份保留未知，新增结果规模不足以证实工程误警率。[新萨凡纳盲搜及时间对照](savannah_repeat_search/RESULT_ZH.md)

新增两个公开美国商港 CPHD/SICD 同次资产，直接读了头和复相位样点。萨凡纳 2025-01-12 03:08 UTC 在共同图幅的 3.93468 km² 制图水域中，NOAA 原始逐报里一艘货船直接于完整发射期间广播，另有一艘拖带类民船在完整孔径中点两侧各 60 秒内获得广播（间隔 70 秒）。读了 32 MiB 限定前缀和 1,194,720 个完整报告，来源记录时间交错，结果只是下限。独立读取复算货船的直接报位在完整孔径中点之后 1.859 秒，实测搜索结果见上方四窗记录。长滩只通过雷达源核验，尚无合格同期逐船参考。[独立美国商港源核验](independent_us_port_reference/RESULT_ZH.md)

亚得里亚海 17 个已配准固定设施窗用两套冻结聚焦源 CNN 直接复验。约 120 m 的九格中心采样，含弱海面的模型在聚焦与实测预报频率 RD 分别判船 10/17、6/17，另一套仅居中训练分别为 0/17、9/17。四点平均后两个模型在实测 RD 判船 3/17、5/17，说明尺度和源配方均影响判断。六个源权重和全部匿名计数独立复核。本项是登记中心条件判决，没有完整海面查准、召回和虚警密度。[已知固定设施的冻结分类](adriatic_conditional_cnn/RESULT_ZH.md)

在相同西非 165 艘参考和 3,207.90 km² 评估 12 条已生成排序的全部阈值。把未关联、未决和其他非明确非船全部给足真船信用，并用最大一对一匹配。只要求明确非船报警不超过 3 次，统一阈值的最高乐观召回上界为 6.67%，允许事后分日阈值时为 8.43%。再要求查准率至少 90%，上界分别为 1.82%、6.63%。所有完整候选池对已知船的几何上限至少 153/165。当前瓶颈出现在排序和工作点，补未知身份本身不够，三次正式确认仍未评分。[极有利标签下的全阈值核查](rd_label_uncertainty_frontier/RESULT_ZH.md)

核查亚得里亚海同日民船参考。NOAA 两种官方逐次报告当日分别有 182,842、212,562 条全球记录，完整母景范围内两份均为 0 条。已查其他公开归档没有同时民船正例。独立海洋观测档确认一处系泊浮标在一个合格突发内，当日 19 个去重时间点三项测量均有效，与已有平台全部相距逾 1 km。时区未声明，UTC 与当地时间两种解释均有观测前后夹持，但未测浮标的独立雷达响应，由此不增加已定位的设施雷达窗分母。[船舶资料与浮标参考](adriatic_vessel_reference/RESULT_ZH.md)

亚得里亚海两组已实读官方聚焦 VH 和同次实测复回波，17 处由跨期官方名录入场的固定水面设施具有同位有效海窗。精轨在 294 个官方几何结点的最大斜距差为 0.010872 m，原文件字面星历时标与精轨存在偏离，本轮使用同日官方精轨。固定短孔径内聚焦设施中心高于同海环的有 17/17 个，正几何 RD 为 10/17，反号为 12/17。中位对比为 +7.29、+1.93、+1.71 dB，正号逐窗胜反号仅 6/17。这个短窗支持同位物理对照，没有检验整海模型或逐船召回。[同位实测与独立复算](adriatic_static_geometry/RESULT_ZH.md)

用真实早期 RD 热峰作没有身份的历史查询。7 月 19 日与 7 月 24 日校准及后两次开发域无历史共同覆盖，原单日规则逐项回退。锁前补登记以保持原阈值、优先读最近可用日期，实际 7 月 24 日在后日共同支持 11,489/30,606 个候选。原高召回点由 136 艘与 631 次额外变为 133 艘与 604 次，明确非船少 11；同 132 艘额外反从 370 增至 459。事后在 3 次面积预算内的最大命中数为 11/165，错移位和原模型均为 3/165。隔离海域无历史支持。三次正式确认未评分。[早期 RD 的复访证据](older_rd_candidate_replay/RESULT_ZH.md)

新增亚得里亚海 2022-10-06 的公开 Sentinel-1A VH 同链候选。37 组实测回波逐一匹配同波束、同极化聚焦目录。其名义海面约 12,099.73 km²，跨两期官方名录核对 50 处固定水面设施，其中 22 处明示生产支持、输送或压缩用途。三个实际回波块已形成 64×512 原生 RD，并实读对应三份聚焦图文件头。设施还未和实测回波像元配准，没有完整民船参考与可评分整海面积，先作为独立非船来源。[官方来源、实读及范围](adriatic_reference_intake/RESULT_ZH.md)

用同次有效海面面积校准邻近地块的候选尾部。八、九月发出最多 3 次基准额外报警时，事后匹配上限从原模型 3/165 增至真实邻域 7/165，远方对照为 2/165。真实邻域的基准查准为 70%，事先锁定的高召回点为 142 艘、1,968 次额外。原点为 136 艘、631 次额外。仅靠这种尾部校准不能迁移高召回工作点。[邻块尾部校准与预锁结果](rd_area_tail_calibration/RESULT_ZH.md)

两个种子分数之间调权的新头做了等容量亮度、真实双极化空间对应和单路旋转对照。后日 30,606 个候选仅 6,217 个有完整双极化窗。统一使用原高召回阈值时，各组均 136 艘，额外报警为 631、622、608、600。各自七月锁点的结果仍不合格。固定位置与统一阈值下，即使所有候选可以事后任取两种子区间内的分数、只约束 3 个明确非船，其理论命中上限也只有 48/165；保持无窗回退时为 12/165，目标需要 132 艘。[门控实测](polar_envelope_gate/RESULT_ZH.md) · [分数包络的必要条件](rd_envelope_ceiling/RESULT_ZH.md)

四月、十月相邻历史接收段具有不重叠脉冲，实搜重复地块约占 17%–18%，只有 4 艘和 2 艘合格参考具备双段支持。在这 6 艘中，用两段较低对比分数替代单段，并未稳定提高已知船相对邻海的排名，双段 z≥4 仅关联 1/4 和 0/2。两段重叠海格有轻微同位相关，双高分在错位对照中消失。该证据来自小样本局部观测。[重复脉冲实验](interburst_persistence/RESULT_ZH.md)

无需训练的四相位均分在第二次丹麦过境复现了源阈值回放的报警减量。四月原分在旧聚焦源阈值报 533 次，均分报 248 次、第二高分报 346 次，200 m 均保留原相同 4/34 艘已关联船。十月 117 次降到 82 次，保留原相同 2/14 艘。固定两档总量均没有增加已知船命中。减少的报警实际身份未知，工程查准率、召回率和面积预算仍未联合验证。[四月独立回放](april_simple_consensus/RESULT_ZH.md) · [十月原对照](october_phase_consensus/RESULT_ZH.md)

仅用早期聚焦 SAR 拟合两个同容量读出，再应用到两个丹麦真实 RD 历史海域。固定报警量下，单分数和四相位读出的已知船完全相同。各自源阈值下，十月单分数报 58 命中 2、四相位报 41 命中 1；四月报 58 命中 2、四相位报 24 命中 0。源留出日虽少判 5 个明确非船，也少找 1 艘船。相邻接收段可提供不同脉冲的重复观测，但各覆盖约 17%–18% 的实搜面积，适合局部证据核查。[纯聚焦源训练](focused_source_consensus/RESULT_ZH.md) · [十月读出](october_source_readout/RESULT_ZH.md) · [四月读出](april_source_readout/RESULT_ZH.md) · [重复接收段覆盖](interburst_coverage_audit/RESULT_ZH.md)

用真实同次聚焦图在已知船的近邻中指导 RD 方向排序，正向、旋转和原中心各训练两个种子。七月 25 艘空间隔离校准船的方向顺序与聚焦图一致率为 58.22%、57.50%、57.50%。八、九月相同找回 132/165 艘时，原组、正确方向、旋转对照额外报警分别为 370、369、372 次。锁定高召回点的命中／额外分别为 136／631、136／640、137／628。局部同次排序对应尚未转化为整海工作点收益，三次正式确认仍未评分。[局部方向训练](focused_local_rank_training/RESULT_ZH.md)

同次聚焦 SAR 最亮格在约 600 m 邻域的 RD 功率平均排名，四月与十月分别高过其余 24 格中的 73.5%、82.7%，同段邻海为 53.8%、58.7%。两图最亮格精确重合的船窗只有 10/30 和 3/14。错配邻海峰值与 416 个匿名海窗独立复算支持局部排序对应。证据来自已知位置附近，未直接验证盲搜。 [两次实测的局部配对](scandinavia_peak_correspondence/RESULT_ZH.md)

四相位扫描在另一次丹麦过境按原规则复验。四月同报 96、483 个位置，200 m 内由 1→2、3→4，120 m 各少 1 艘，240 m 均持平；全部候选的 200 m 覆盖由 26/34 增至 31/34。与十月只有 200 m 两档固定量同向。十月固定 49,696 个候选位置，平均四路邻近得分，在原聚焦源阈值处报警由 117 降至 82，保留同两艘 200 m 内已关联船；第二高分报 95 次。前 56 和前 280 两档三种分数均找回同两艘。精确率所需的全海身份与正式确认仍未评分。[四月独立复验](april_staggered_cnn/RESULT_ZH.md) · [十月一致性重排](october_phase_consensus/RESULT_ZH.md)

把同一冻结聚焦源 CNN 应用于四种平移的约 120 m 四点平均格。零偏移的 455,333 个功率、坐标和逐格分数精确复现旧模型。四路统一去重后，在 200/240 m 下前 56 和前 280 都由 1/14 升至 2/14，同一艘旧命中保留。发尽候选的 200/240 m 覆盖上限由 8/9 艘升至 10/13 艘，仍只在本次已用历史过境获证。独立重算还确认，单子点经典 3×3 排序要发出 47,671 个报警才在 200 m 内找回 12 艘。[四相位 CNN](october_staggered_cnn/RESULT_ZH.md) · [独立子点核验](october_subcell_sampling/verification.json)

十月丹麦在原 5,615.08 km²、14 艘参考船上，将旧 120 m 物理四子点拆成约 60 m 交错格。平均后精确复现旧输入和 34,095 个经典候选。按 200 m，细格用 3×3 选峰时发尽候选从 5/14 到 12/14，滑动四点平均为 9/14。前 56、280 个报警仍分别为 0/14、1/14。另一项在旧格取消局部极大要求，发尽候选可覆盖 13/14，而 200 m 内前 280 仍为 1/14。仅缩小峰值去重在丹麦四月、十月均未改善匹配。在固定旧 CNN 候选上换背景尺度，前 280 改了 86 个位置，仍只找到同一艘实际船。候选空间可补，现有排序仍未达到工程要求。[真实子点重投影](october_subcell_sampling/RESULT_ZH.md) · [粗格提议顺序](october_external_proposal_order/RESULT_ZH.md) · [四月与十月去重](candidate_suppression_scale/EXTERNAL_ZH.md) · [固定 CNN 峰的背景尺度](october_peak_scale_context/RESULT_ZH.md)

完成两种方向与同长度的训练中心对照。整域同找回 132/165 艘时，原点、沿轨、横轨分别多报 370、414、403 次。横轨在七月高召回锁点多命中 3 艘、少报 21 次，仍离 3 次预算很远。保持候选不变再读取不同距离的双极化海面背景，同 132 艘的额外报警为 355 次，单独使用覆盖比例为 359 次，七月冻结的组合模型为 136 艘、674 次。事后交换早已锁好的阈值，使用原阈值的组合分得到 136 艘、630 次，提示主要差距在阈值跨航过迁移。三次正式确认未评分。[方向性短训](track_axis_center_training/RESULT_ZH.md) · [双极化多尺度回放](rd_local_scale_rank/RESULT_ZH.md)

同一峰值热图将硬去重距离从 240 m 缩至 120 m，西非候选的几何上限从 153/165 增至 158/165。相同 132 艘时，额外报警 370 → 377；对原来被抑制的峰降权后为 370。四次航过的独立分阶段复核显示，200 m 半径下，西非八、九月原候选上限均超过八成，丹麦四月经典与 CNN 并集可覆盖 29/34，十月只有 9/14，需要至少 12 艘。管线可改之处随观测和排序阶段而变。[去重与一对一上限](candidate_suppression_scale/RESULT_ZH.md) · [四次航过的流程分解](candidate_stage_audit/RESULT_ZH.md)

在同一批 30,606 个实测 RD 候选上用 24 维冻结特征训练三个排序头。针对最容易报出的非船，分组上尾损失把同召回 132/165 艘的明确非船由原模型 204 次减到 187 次，未关联由 165 次增到 293 次，合计额外报警 481 次，原模型为 370 次，预算为 3 次。七月锁定高召回点为 143 艘、2,128 次额外报警，仍未达标。补做的三张同过境细格实测中，最暗模板均没有恢复作者的九选一尾迹位置。三次正式工程确认仍未评分。[固定候选排序对照](tail_candidate_ranking/RESULT_ZH.md) · [尾迹的方向和位置对照](finer_measured_wake/RESULT_ZH.md)

另一处独立商港纽瓦克用公开 HH 相位历史验证了正确多普勒方向与局部聚焦对比的一致性。13,835 个有效水格，测地面积 7.969 km²。六个合格历史船位中，真实 RD 前 20 个报警命中 0 个，同期聚焦前 20 命中 1 个。两侧各 120 秒放宽时，RD 在 11 个参考上仍无命中。原17N和自然18N的去重都复算，结论一致；稀疏参照继续限制真误报评估。[同次跨港物理与盲搜](newark_phase_history/RESULT_ZH.md) · [原始格式与独立来源](public_phase_catalogue_followup/RESULT_ZH.md)

四月历史海面复现了沿轨方向但收益幅度较小。在同一 96 个固定报警、33 艘双侧速度可用船的 240 m 条件下，经典从 7 到 10，CNN 从 2 到 6，反向对照均为零。十月核对广播速度两种估计的表观位移差中位仅 6.17 m。再从十月真实复数重建 5,611.46 km² 的同支撑相干海图，五窗 128 脉冲相干仅把经典前 56 的原地面命中保持在同中心 64 点功率的 1/14，CNN 从 3/14 降为 1/14。已知航迹提供相位模板时，真速度扣掉中心距离率后只有 2/14 严格优于全部错误模板，在 64 脉冲和全段均是如此。主工程目标未达到。[四月方向复核](april_motion_diagnostic/RESULT_ZH.md) · [广播时间不确定性](ais_motion_uncertainty/RESULT_ZH.md) · [十月盲搜](october_coherent_rd/RESULT_ZH.md) · [真实复相位](observed_motion_phase/RESULT_ZH.md)

在十月相同轨道、原始脉冲时刻上，移动船与同一瞬时距离、距离率的静止点可以相隔中位 406 m，中央 64 脉冲内模型的频差第 95 百分位的中位数仅 0.018 Hz。全段相位差增加，是否能用实际相位辨别运动仍待实测。工程上的 RD 自主定位与真实船位的差距由原诊断保留。[单次短窗的可辨识性](single_pass_motion_identifiability/RESULT_ZH.md)

十月同一批 56 个 CNN 报警，按真实历史地面船位 240 m 匹配 1/14；借用广播速度和精轨计算 SAR 表观位置后为 11/14，反号为 0/14。以原最近报警逐船追溯，沿轨残差中位由 486 m 降至 59 m，横轨保持在约 67 m。外部速度用于解释历史错位，三次正式工程确认继续保留原位置定义。萨凡纳 5 个实测 X 波段局部窗的水面局部对比相关由 0.148 提至 0.218，在 60 秒双侧夹持的两个船参考上，固定前 20 个 RD 报警仍为 0/2。[丹麦同一报警的运动对照](october_motion_diagnostic/RESULT_ZH.md) · [萨凡纳多窗及时间敏感性](phase_history_rd/RESULT_ZH.md)

短时差分 RD 的物理对应已在 X 波段开放数据上实测。同一次萨凡纳民用港区的公开 CPHD 和 GEC，在 6,388 个有水体支持的位置上，几何正确的差分 RD、反号和频率错位与聚焦图强度的相关依次为 0.460、0.255、0.130。仅看局部海面对比时为 0.136、0.026、−0.002。C 波段候选源的合并上限也独立核验。十月丹麦在固定共同区域有 14 个合格历史位置，经典和 CNN 的全部候选合并后至多匹配 10 个，仍少于八成需要的 12 个。[X 波段实测入口](phase_history_rd/RESULT_ZH.md) · [两个过境的候选覆盖](scandinavia_candidate_union/RESULT_ZH.md)

芬兰 13 个完整段和含一个部分段的两域分别搜索 5,726.36 与 7,115.52 km²。完整段有 6 个已核固定设施、无可用民船位置；含部分段有 1 个可核货船。在共同低总量预算下经典实测 RD 找到它，CNN 源阈值报 175 次仍漏掉它。主动限定于原位置的四个雷达局部抽样均出现正确方向响应，三个位置未达到整海内区要求。挪威短窗漂移补偿把静地残余频率变化压至约 20 Hz，排名与两项冻结打分仍未得到船位收益。三次正式工程确认未计分，主目标仍未达到。[芬兰整域及明确非船](finnish_full_water/RESULT_ZH.md) · [双输出训练](coarse_three_class/RESULT_ZH.md) · [挪威频率补偿](norway_doppler_drift/RESULT_ZH.md)

2024-03-11 挪威海域，实测原始复回波投影后可搜索 641.60 km²。以实际搜索范围重新查询，取得四条符合前后各 30 秒要求的不同航迹。在 RD 上直接用聚焦卷积模型选前 6 或前 32 个报警，均命中 0/4。聚焦强度的简单局部对比取前 6 个则命中 2/4。加入弱海面训练后，源阈值下 RD 报警由 2,037 降为 16，命中由 2/4 降为 0/4。换成同预算重复明确非船训练，报 1,834 个且命中 1/4。此次一个过境、两个选定波束段，未关联位置的真实身份仍然未知。[挪威实搜与航迹对照](norway_focused_cnn/RESULT_ZH.md) · [源域训练和三种子对照](coarse_sea_training/RESULT_ZH.md)

将同一映射固定后，在三个与船舶母采集完全不同的公开观测上实读 35 对复数距压和聚焦图。33 对有合格的同产品、同波束错图对照，全部是陆地。正确带的低预测误差支持跨观测的距离向统计对应；简单亮暗也能解释其中部分信号。另查两日的研究船导航、海面气象报告、监管机构事故调查，均没有新增可独立判定身份的海面报警。整海验收保持未达标。[外部 35 对](external_range_pair/RESULT_ZH.md) · [共同亮度与卷积对照](range_profile_control/RESULT_ZH.md) · [外部身份资料实际覆盖](public_identity_evidence/RESULT_ZH.md)

五日 471 对聚焦 SAR 与实测 RD 训练后，同图同带特征在 154 幅保留窗上较错图、反带更接近真实聚焦特征，三个日期和三个种子均可复核。相同海域同检 132/165 艘，地面基准、原分类头读取候选条带、重新拟合的跨域局部头、同图成对训练分别多报 370、373、413、534 次；预算 3 次。即使事后用参考船位选逐图最佳阈值，也至少多报 23 次；细到逐带自由选阈则可达零，属于理论可行解。目前的船／非船判别没有实现这个上限，工程目标仍未达到。[读图与分类](SAR_TO_RD_MODEL_ZH.md) · [候选带复核](native_rd_candidate_band/RESULT_ZH.md) · [跨域映射](native_rd_band_alignment/RESULT_ZH.md) · [同图偏好训练](native_rd_within_band_training/RESULT_ZH.md) · [可实现上限](range_band_order_limit/RESULT_ZH.md)

将历史非船地点过滤限定在候选周围，八、九月原来整图否决的 10 张船与非船共存的图中，9 张重新报出候选，其中 7 张在已知船 200 m 内留下峰；同一批 243 图同时增加 19 张纯明确非船图的阳性。只用 160 m 中央或只留周边特征的三种子等预算训练，在 132 艘处均未减少额外报警。[局部历史与覆盖](local_history_presence/RESULT_ZH.md) · [中央与周边训练](central_rd_transfer/RESULT_ZH.md)

新增早期聚焦海面弱监督的直接迁移，对 174 张全海未登记 RD 裁片的报警由 170 降到 9，190 张已知有船图的命中由 160 降到 126。只使用有效观测覆盖至少九成的早期背景后，174 张海面中仍有 8 张报船。在相同 132/165 艘处，实际整海面的旧级联、弱背景级联、原地面检测分别多报 996、389、370 次。真实配对在隔离水域与乱配及原分数均持平，联合工程目标未达到。[通俗说明与实测图](SAR_TO_RD_MODEL_ZH.md) · [早期无登记海窗训练](native_rd_empty_training/RESULT_ZH.md) · [训练图幅覆盖控制](native_rd_empty_support/RESULT_ZH.md) · [两级搜索与对照](weak_background_chart_rerank/RESULT_ZH.md)

将达到单例 90.0% 查准、88.2% 召回的聚焦源模型移到此前未计分的 133 张多对象图，同一门槛只找到 57/88 张有船图，其中有船与非船共存的 30 张只检出 7 张。另取 174 张两套岸线均认定全海的未登记窗，170 张被报为有船。原生整图分类分数加入双极化地面候选后，后两日在同样找回 132/165 艘时的额外报警由 370 增为 996。将早期两域的强度分布对齐仍报出 170/174 张未登记窗。[单例、多例和未登记海面的分母](historical_site_replay/CHIP_MIX_ZH.md) · [整图分数接入海面搜索](native_rd_chart_rerank/RESULT_ZH.md) · [共同亮度量表](native_rd_marginal_transfer/RESULT_ZH.md)

在 154 张已知单对象的历史开发裁片上，三种子聚焦 SAR 模型直接读取原生 RD，在七月聚焦图冻结的阈值下给出 90 真船、41 个错报；加入地理图幅内的早期非船记录变为 90 真船、10 个错报，查准率 90.0%，召回率 88.2%。图幅单独使用已有 89.5% 查准；8 月单日带图像的查准率仅 77.3%。四段慢时间实测另做 18 次等预算训练，有序相对乱序未产生稳定收益。整海域复核约 97.60% 有效面积属于几内亚湾，北海名录无覆盖；调整岸距未改善七月锁定的高召回工作点。[裁片计分、单文件入口与逐日复核](historical_site_replay/CROP_RESULT_ZH.md) · [时间顺序试验](native_rd_time_views/RESULT_ZH.md) · [岸距分区试验](coastal_working_point/RESULT_ZH.md) · [实际海域和设施来源](historical_chart_validity/RESULT_ZH.md)

在 8 月与 9 月共 3,207.90 km² 的实测有效海面，排查五次早期航过中至少两日标为非船的位置，把锁点额外报警从 631 次减到 479 次，少检 1 艘，剩 135/165 艘。即使允许完美修改所有早期记录周围 200 m 的报告，区域外保留原候选和分数时，要达到 80% 召回仍至少产生 92 次额外报警，预算为 3 次。两期早期聚焦影像的同位亮峰也会筛掉 14 艘真船。用按地点调权的 36 次小规模模型训练进一步检查了地理重复，在 471 张扩展训练图上未稳定改善组内排序。三次最终确认采集继续保留。[整海面实测、组合与上限](historical_site_replay/RESULT_ZH.md) · [两期影像复测](historical_image_repeat/RESULT_ZH.md) · [地理重复与新训练](geo_balanced_native/RESULT_ZH.md)

将同一批新增多物体窗只用于聚焦 SAR 训练，扩展源模型通过聚焦门槛在原生 RD 后日 154 例中检出 30/102 艘、错判 4/52 个非船，原单例为 60/102、错判 18/52 个。对应推理入口已用全部 154 个后日窗重算，三种子平均分逐项相等，两种输入形式由 15 份实测复数裁片复核。原生 RD 的逐物体斜距标注也经背景剖面和坐标独立检查，实际入场精度不足以评分。[只用聚焦 SAR 扩充训练](native_rd_bag_sar_transfer/RESULT_ZH.md) · [可运行的单文件研究模型](native_rd_predict/README_ZH.md) · [原生定位核查](native_rd_range_localization/RESULT_ZH.md)

用公开大规模 Sentinel-1 MoCo 冻结骨干和已有两种真实极化的 531 个对象，比较聚焦标签直接迁移、原生 RD 标签与同结构随机骨干。153/154 个后续裁片在聚焦门槛被双极化直接迁移模型判为船；用七月 RD 校准后仅命中 19 艘、错判 2 个非船。扩大原生 RD 训练池，加入 173 个各参考身份均明确的多物体裁片，同一后日持出池从 57 船／13 错变为 59 船／12 错，同日同子波束 AUC 从 0.451 升为 0.558；同曝光重复单例为 0.494。整组与各层成绩仍有差异。[通俗解读](NATIVE_RD_GUIDE_ZH.md) · [真实双极化与源预训练](native_rd_dual_polar_probe/RESULT_ZH.md) · [扩大训练池](native_rd_bag_expansion/RESULT_ZH.md) · [同组训练](native_rd_stratified_training/RESULT_ZH.md) · [相对相位信息](native_rd_phase_readout/RESULT_ZH.md)

已在 531 对单一明确参考的真实聚焦 SAR／原生二维 RD 裁片上开展实验。五日 298 个对象用于训练，七月两日 79 个对象校准，后续三日 154 个对象评价。只用聚焦图训练、门槛直接迁移，检出 60/102 艘船，多判 18/52 个明确非船。直接用 RD 标签训练的普通卷积模型为 57/102、多判 13。多普勒频带加权为 84/102、多判 30，保持至少九成查准时最多检出 46/102。数据构成影响合并排序，另报同日、同子波束内的 672 个可比对。实测 30 幅回波也核实整孔径矩形功率对循环脉冲移位不变；固定窗函数和带时刻的局部谱具有不同的移位性质。[原生 RD 分类](native_rd_crop_classification/RESULT_ZH.md) · [SAR 类别迁移](native_rd_focus_transfer/RESULT_ZH.md) · [沿两轴读取的对照](native_rd_range_pool/RESULT_ZH.md) · [全部门槛](native_rd_operating_points/RESULT_ZH.md) · [移位核验与标签分母](native_rd_shift_audit/RESULT_ZH.md)

无需训练的逐像元对照在 8 月同类检索为 77.0%，9 月仅 9.2%；共享卷积表示为 61.3% 和 49.3%。同时避开七月训练海域和五个配对训练日的中心 2.1 km 后，仍有 403.44 km² 和 31 个船参考，真配对冻结点检出 26 个、额外报警 56 次，原模型为 26 个、59 次。不同外围训练或完整覆盖 317 个真实身份标签，都没有稳定消除明确非船。核验了现有外部冠军模型的采集重合，也实读另一个独立冰山混淆源。[像素基准](raw_pair_retrieval/RESULT_ZH.md) · [同时隔离各训练来源](paired_embedding_geography/RESULT_ZH.md) · [控制两视图外围](foreground_pair_training/RESULT_ZH.md) · [全部身份标签监督](covered_identity_detector/RESULT_ZH.md) · [外部模型与数据资格](semantic_source_intake/README_ZH.md)

在五个早期日期的实测聚焦 SAR 与 RD 方窗上训练共享表示。真配对、聚焦标签和两种换配都在相同架构和更新预算下训练三个种子。真配对将后来两日的同类首选检索从随机约 1%–2% 提到 47%–63%，但多数对应信息在遮去中央后仍保留。冻结门槛下命中与原模型相同的 136/165 个船参考，额外报警从 631 降至 608 次；事后同检 132 个参考时为 377 对 370 次。两日预算为 3 次。逐个对齐物体的补充测量中，两路共同报警的 23 对真船与明确非船里，三个波段的亮核细长度均未呈稳定类别方向。这 23 对均在非隔离区域。[共同空间、门槛与缺窗变化](paired_semantic_space/RESULT_ZH.md) · [同尺度、同强度的亮核形状比较](reference_appearance_pairs/RESULT_ZH.md)

还比较了同次 RD 里 240–600 m 和 600–1,200 m 范围的邻近报警。用同一组七月参考训练，同样检出 132/165 艘，原检测器、只加有效覆盖、真实邻域和两次分层打乱分别产生 370、423、771、458、737 次额外报警。真实邻域的明确非船从 204 减至 201 次，无匹配从 165 增至 569 次，另有 1 次重复；其冻结七月高召回点为 142/165 艘、1,339 次额外报警。预先登记的对照条件未达成。[当次海面邻域的受控实验](within_scene_context/RESULT_ZH.md)

让分类器读取真实 VH 多普勒谱在预期频率附近九个有序频格的功率份额与集中度。此读出只在 7 月 24 日可测的 53 艘船、39 个明确非船训练，全部 30,606 个后日候选均保留，其中 20,635 个有完整谱形。后两日同样检出 132/165 艘时，原排序额外报警 370 次、带内功率 610 次、真实谱形 889 次、相同容量重新训练的扰相谱 662 次。真实谱形使明确非船从 204 降至 188 次，无匹配报警从 165 增至 700 次。另在原 RD 锁定高召回点，将除明确非船外的所有报警都假设为正确，查准率上界仍为 73.4%。[谱形的整片搜索对照](azimuth_shape_transfer/RESULT_ZH.md) · [按固定工作点复算上界](paired_dense_teacher/RESULT_ZH.md)

由 14 份作者发布的复数距压裁片回放核实，现有网络在每个地面像元输入 VH 和 VV 两个实数值。它们来自带时刻的局部多普勒谱按几何取样后的功率。保留脉冲幅度并随机翻转相位，最终投影的相对均方根变化为 23%–54%；改在频谱形成后翻转系数符号，14 份投影全部逐值不变。原配对聚焦图参与界定可评区域。[一格检测像元的图解](READ_ONE_RD_PIXEL_ZH.md) · [三种表示的独立测量](rd_input_provenance/RESULT_ZH.md)

在相同后续海域，原 RD 学生与同次聚焦教师按各自七月高召回阈值共同检出 128 个船事件，仅 RD 检出 8 个，仅聚焦检出 3 个，两路均漏 26 个。RD 和聚焦还分别把 210、194 个不同的明确非船参考报成船，两路共同错报 183–192 个，取最邻近归属为 191 个。额外用聚焦报警筛 RD 时，明确非船从 210 次降到 192 次，已知船召回从 82.4% 降至 78.2%。[同物体重叠、歧义界与诊断](focused_rd_agreement/RESULT_ZH.md)

把同次聚焦图的船中心检测分数作为训练监督，用两个种子的双极化 RD 小网络在完整海面检验。七月 1,064 对训练窗、四日搜索域和标签预算逐项核对。后两日同样找到 132/165 艘时，原学生、正确配对和窗内打乱教师分别多报 370、372、368 次，只有聚焦图的教师为 457 次。教师在全阈值上的 AP 为 0.405，三个 RD 学生约 0.267–0.270。正确配对和打乱教师在七月冻结高召回门槛下均找到 137 艘，分别多报 640、648 次。工程联合工作点仍未达到。[完整成对训练与回放](paired_dense_teacher/RESULT_ZH.md)

八、九月 226 个明确非船参考中，225 个的上游发现来源含人工；6 个列在 OpenSAR 后续质量筛选入选文件的 XML 中。作者筛的是裁片中目标可见性与框的对齐质量，公开资料缺少逐物独立身份表决。另用 867 幅真实复数裁片测量多普勒能量在邻近九个频格的集中程度，控制带内功率和参考框尺度后，船比明确非船更集中的有七月 11/30 对、较晚两日非隔离区 24/39 对。该量能反映回波相位结构，尚未显示稳定的船舶身份差异。[人工参考覆盖](manual_review_coverage/RESULT_ZH.md) · [归一化谱形对照](azimuth_spectrum_observability/RESULT_ZH.md)

两组训练共用 192 个单景船和 96 个单景阴性，再分别加六个月合成公开图的 48 个油气、48 个风电设施或 96 个同档案噪声样本。在同一批 30,606 个 RD 候选上，14,201 个能取到完整的双通道 640 m 实测窗；其余沿用基准分数。两组都找到 132 艘时，设施与噪声两路基准多报为 492、370 次，其中明确非船为 202、204 次，未匹配为 289、165 次，重复各一次。冻结七月八成召回点后，两路为 139/165 艘、1,137 次多报及 137/165 艘、604 次多报。160 m 实测短窗亦未见设施优于同档案噪声。[设施监督与输入实测支持](gfw_facility_control/RESULT_ZH.md)

两个七月校准区在五种融合强度中为外部聚焦身份分选了 0.125，同景乱标分选了 0。将阈值和强度冻结，真实身份轻融合在后两日找到与原模型完全相同的 136/165 艘，基准多报从 631 降至 618 次，13 次净差都在 9 月。强度选择也改变了缺窗处的阈值，贡献不能全归于已知物体的身份区分。事后两路同样检出 132 艘时为 378 对 370 次多报。工作点由两次七月过境的独立校准区确定，跨日互换得分波动较大。[冻结选择与端点复核](focused_calibrated_fusion/RESULT_ZH.md)

逐格核对后续实测海面，按原岸线距岸 2 km 以内共 289.25 km²、32 艘，外海 2,918.65 km²、133 艘。原双极化模型在七月锁定高召回点，近岸 251 次多报中有 240 次未匹配，外海 380 次中有 199 次关联明确非船。另一套高分辨率岸线与原图在 130.66 km² 上的分区不同。港区边界和独立判读完整度尚缺，港区成绩和真实虚警率保留为空。[岸距、面积与误报构成](coastal_scope_density/RESULT_ZH.md)

用七月真实报警附近的 122 个已知船和 68 个明确非船训练卷积特征分类器，再在同日同地块等量加入远离全部参考的 190 个弱背景。两日同样检出 132/165 艘时，只用已知物体、加入高分弱背景、加入随机弱背景三路的未匹配报警为 560、382、311 次，明确非船报警为 162、181、181 次，各有 1 次重复。三路总额外报警仍高于原检测器的 370 次。弱背景可能含未登记物体。[按地块控制样本、比较额外报警](candidate_background_control/RESULT_ZH.md)

九日外部聚焦 SAR 的小卷积模型直接读取同链 RD：两次后续过境共有 30,606 个原候选，其中 15,830 个取得完整 640 m 单 VH 方窗。对 82 个匹配船和 120 个明确非船，真/同景乱源标签的 AUROC 为 0.662/0.521。原分数、真标签融合、乱标签融合三路在同样找回 132/165 艘时分别多报 370、471、514 次。直接用七月冻结高召回阈值，真融合命中 141/165、多报 1,624 次。三次正式确认过境仍未评分。[分类与搜索对照图](identity_transfer_figure/README_ZH.md) · [聚焦源监督完整回放](focused_identity_full_sea/RESULT_ZH.md)

将身份分类器的训练位置从作者中心移到检测器实际报出的位置，保持两组共用七月 190 个已知物体及相同的整海候选。24 维卷积特征对后两日已知物体的身份 AUROC 从 0.579 升至 0.681，整海检测 AP 从 0.257 升至 0.296。在两组同样找回 132/165 时，明确非船报警从 201 减至 162 次，无匹配报警从 326 增至 1,116 次，均有 1 次重复。双功率峰模型在七月冻结工作点检出 133/165，基准多报 570 次（207 明确非船、362 无匹配、1 重复）。工程目标尚未达到。[按读取位置训练的受控试验](peak_aligned_identity/RESULT_ZH.md)

新增核查了三份有类别的公开聚焦 SAR 资料。GFW 官方训练划分有 30,305 条油气或风电设施合成图记录；中山大学 12 张实读浮冰裁片有 627 个人绘实例；DLR 一个测量分片中有 1,482 条强度剖面与人工事件能唯一匹配，来自 4 个登记单元。三类资料分别对应多时相二维、单次二维和单次一维，不能为现有 RD 海域补算同期完整真值。[资料来源及实读结果](external_nonship_sources/RESULT_ZH.md)

在同一冻结检测器上，让轻量分类器见到全部 153 个船与 164 个明确非船后，七月锁定的高召回点在后两日为 138/165 命中、989 次基准多报，其中 209 次明确非船。仅使用原调度见过的 215 个不同物体时为 137/165 命中、723 次多报。等召回 132/165 时，全量、子集与原模型分别多报 369、361、370 次。另对同一批 124 个船、195 个明确非船核对读取位置，两路功率分类器在标注中心的 AUROC 为 0.679，实际报警峰为 0.582；卷积特征读数的逐日变化方向不同。[全参考训练与乱标对照](all_reference_identity/RESULT_ZH.md) · [同物体双位置对照图](identity_center_peak/RESULT_ZH.md)

将双极化网络分成物体中心和船舶身份两项监督，在 3,207.90 km² 实测海域中，正确身份和打乱身份两路各检出 132/165 时多报 383、384 次，分别有 204、203 次关联明确非船。保持原模型提出的位置完全相同、只乘身份分，两路均多报 369 次且都有 204 次明确非船报警。训练区有 164 个可用非船中心，按原采样两个种子合计实际只见过 87 个，七月第二次过境仅见过 17/70 个。[整海面身份分支](dense_identity_heads/RESULT_ZH.md) · [固定候选的独立检验](fixed_candidates_identity/RESULT_ZH.md) · [实际训练曝光](identity_exposure_audit/RESULT_ZH.md)

在三次过境 867 幅公开复数双极化裁片上，先按观测几何建立局部复相干图，再读身份参考。双通道功率与表观尺度接近的情况下，七月船相干较高者为 11/19 对，八月隔离区 4/4 对（扰乱相位亦为 3/4 对），九月隔离区无合格配对，其余后续海域 11/23 对。可测的相干幅值没有给出稳定类别差异。[复相干的独立测量与控制](matched_complex_observations/RESULT_ZH.md)

距两个七月海域超过 2.1 km 的后续海面有 410.92 km²、32 艘参考船，面积预算折合 0 次基准额外报警。在子域内部重做峰值抑制后，正确聚焦双极化、随机初始化双极化、单 VH 三路使用冻结七月高召回阈值，分别找到 27、27、28 艘，多报 59、65、135 次。这个与训练海面隔离的子域仍未达到目标。[地理隔离子域单独搜索](paired_rd_external_water/RESULT_ZH.md)

在相同 RD 海面上检验了大规模聚焦 SAR 自监督预训练的 ResNet-50 早层。与冻结随机早层对照，在 132/165 同召回处，多报由 752 降至 476，合计 AP 则由 0.3839 降至 0.3011。直接用七月固定高召回阈值，预训练早层检出 150/165（90.91%）、基准多报 8,887 次、查准率 1.66%。该模型在七月没有可用的非空严格阈值。与小模型分别配套的控制支持工作点相关的有限迁移，两组实验均未达工程目标。[大规模 SAR 预训练实测](dense_ssl_probe/RESULT_ZH.md) · [双通道逐船对照](paired_polar_hits/RESULT_ZH.md)

保持同位置 VH+VV、两日适配与所有训练样本相同，另做聚焦源正确船中心、同图平移船中心、随机三个初始化的逐日对照。正确中心与随机两路在后两日合计第一次检出 132/165 艘时分别多报 370 与 380 次；分别计算八月、九月时，正确中心为 113、339 次，随机为 111、336 次。错中心的合计排序 AP 较高，但在 80% 召回处多报 806 次。现有两日结果无法说明源域船中心监督在每个工作点都改善了跨域检出。[源监督对照与工作点](dual_source_control/RESULT_ZH.md)

在 OSSDD 聚焦源初始化、两次七月 RD 适配、相同容量与训练曝光量下，比较单通道 VH 和同位置 VH+VV。冻结七月高召回阈值，后两日分别找到 139/165 与 136/165 艘，基准多报为 1,224 与 631 次，面积预算为 3 次。按相同召回事后比较，八月双通道少报 19 次，九月多报 61 次。实测双通道具备可观测的相关结构，是否能据此分辨船与非船仍需逐项验证。[双通道实测](dense_polar_channels/RESULT_ZH.md) · [工作点图](paired_rd_figure/README_ZH.md) · [复数通道与相位核验](complex_pol_support/RESULT_ZH.md)

八、九月两次过境的 165 个参考船事件中，96 个有记录船长，69 个缺失。按同一召回水平核对，聚焦源和随机初值两路各命中 132 艘，共同命中 129 艘。按 VH 亮度逐对比较的独立地理子域里，只配出 5 对船与明确非船，船的 VV 更高的有 2 对。此前冻结的工作点仍未通过联合验收，正式确认集保留未评分。[按船长核对漏检](length_recall_audit/RESULT_ZH.md) · [双极化的有标签对照](polar_matched_reference/RESULT_ZH.md)

在相同更新数、初值和逐批船中心数量下，加入第二次实测训练过境后，八、九月合计找回 132/165 艘的事后额外报告，聚焦预训练为 471→427，随机初值为 383→361；其中明确非船都仅少一次。直接应用早日锁定的 80% 召回阈值时，双日聚焦初值模型得到 144 命中／2,451 多报，双日随机初值模型得到 140／1,151，多报预算为 3 次。真正远离两个早日海面的子域有 32 艘参考船，亦未达标。另从两份产品清单核实 2020-03-21 的实际 L0 父产品为 F35D，本轮匿名读到的是清单，尚无那次采集的原始回波数据。[同曝光与地理子域](multidate_dense_control/RESULT_ZH.md) · [三月原始数据入场核验](march_raw_intake/README.md)

七月锁定的三种密集模型已在八月、九月全部 488 张注册开发裁片上回放，实际搜索海面累计 3,207.90 km²，有 165 个参考船观测。聚焦预训练加早日 RD 在固定最佳 F1 点找到 91 艘、多报 223 次。三条主路线即使事后各选跨两日的一个阈值，合计找到 132 艘时，基准额外报告最低仍为 383 次，其中 208 次明确非船；累计面积预算是 3 次。给早日明确非船五倍惩罚后，聚焦初值与随机初值两路在该召回率的明确非船分别由 208 变为 207、由 208 保持 208。早日适配改变了召回与无匹配数量，明确非船仍是稳定限制。[两次后续日期的完整回放](dense_later_replay/RESULT_ZH.md)

7 月 24 日，七条密集模型路线各自首次找到 123/153 艘时，至少 **82 处作者高置信非船**被七路全部报成了船。完全免除无匹配与船旁重复，合并同一非船位置，再允许最有利的一对一配船，最多 3 处已知非船预算下各路也只能找到 0 至 2 艘。用正确源权重将早日非船邻域训练惩罚加重五倍，同召回的基准多报为 188 次，普通训练为 197 次，等形随机海面为 195 次；两个种子的改善方向不同。两景原参考的非船 HIGH 数分别是 8/152、127/128，发布方参考不等于已知每一处设施的身份。[误报按物体复核](dense_error_floor/RESULT_ZH.md) · [同预算训练](dense_hard_background/RESULT_ZH.md) · [原始参考的来源](reference_provenance_audit/README.md)

对统一投影后找到的三幅四月尾迹裁片进一步回查真实采样，49,152 个检查位置在所属突发的 85 个分窗中均有完整距离与多普勒支持。三幅裁片的尾迹面积合计约 1.71 km²。排除插值参考点附近 240 m 后，三幅尾迹相对同片邻近水面的 RD 平均功率差分别为 −0.02、−0.62、−0.69 dB；三幅的典型像元未呈一致暗化。此结果提供同一采集的成对实例，船体轮廓和全海域误报仍缺完整真值。[实测支持](ueikap_signal_coverage/README.md) · [尾迹对照](ueikap_wake_visibility/RESULT_ZH.md)

将同位置匹配模型与七月标准化参数冻结，在另外两次丹麦实测原生约 120 m 格上复测，16 选 1 的首位命中为四月 12/128（9.38%）、十月 12/80（15.00%），两日各有 4 个合格地理块。四月平移标注网络同为 12/128。外部检索与七月同位置样本有六倍的格距差异；这项对照只检验海面局部特征。[外部实测复核](paired_feature_external/RESULT_ZH.md) · [通俗图解与数据入口](PLAIN_GUIDE_ZH.md)

将 7 月 19 日分成相隔的训练海区和校准海区，实测 RD 适配与同预算聚焦图适配共训练 12 个网络。正确源初始化使用早日 RD 后，7 月 24 日固定工作点由 65 命中／67 多报变为 98 命中／145 多报。完整分数曲线显示，达到 80% 召回所需额外报告最少为 173 次（随机初值加实测 RD），远超 3 次预算；跨域空间对应的证据强于工程达标证据。在丹麦四月同一过境的 20 组外部材料中，3 幅尾迹裁片、3 个插值参考与既有实测海域有交集，裁片相交面积约 43.48 km²。此前混用了两种投影，零交集记录已更正。新增可作案例的同景标注，完整评分所需的独立过境数未增加。[整海域适配与全部对照](ossdd_dense_adaptation/RESULT_ZH.md) · [公开标签与实测回波的重叠核验](channel_independent_sources/README.md)

在不提供船位、只比较相邻海域的 16 块聚焦图时，真实船中心训练的特征在 7 月 24 日的 1,360 个 RD 小窗上首选正确 323 次（23.75%），纯亮度统计为 214 次（15.74%），盲猜期望为 6.25%。两图共享可分辨的结构。另将已有候选分类头用于整片 3,256.20 km² 的 12,720 个候选，原框的 AP 为 0.635，使用已适配的 OSSDD 头独立排序为 0.178。能匹配同一海面和能区分船与非船需要分别核验。[同位置特征检索](paired_feature_space/RESULT_ZH.md) · [候选分类的整域回放](full_scene_adapted_rerank/RESULT_ZH.md)

新增整幅定位实验使用 118 张公开聚焦 SAR 图、547 个船中心训练。7 月 24 日，在同一 3,225.21 km² 海面、同一源阈值，用 RD 和聚焦图都找到 153 艘中的 88 艘，其中 75 艘共同命中。两路分别有 93 和 37 个基准多报，含 64 和 20 次明确非船。该 RD 工作点查准率 48.6%、召回率 57.5%，正式确认集仍未评分。另一项按实体位置合并的核查表明，在既有宽松阈值下，990 次明确非船报警分布于 122 处；严格阈值的 2 次报警来自不同的位置。历史筛查在不同水域的覆盖差异大。[整幅跨域训练](ossdd_dense_detector/RESULT_ZH.md) · [非船报警去重核验](nonship_event_audit/RESULT_ZH.md)

尚无同时达到查准率 90%、召回率 80%、每千平方公里最多一次真实误报的工作点。在两个丹麦独立过境的相同总报警密度下，即使对未关联报警作最有利假设，三种 RD 方法两天合计的召回上限分别为 76.77%、77.16%、78.76%。来自公开源的同一预训练模型再用 174 个已知候选适配，在两次开发日期的 203 个 RD 候选上，使用早期聚焦图适配和使用早期 RD 适配的 AUROC 分别为 0.447 和 0.627。后者以固定 0.5 为阈值报对 60 艘、报错 44 个明确非船；源初始化相对随机初始化的增益未稳定复现。[两个独立过境的上限推导](two_pass_feasibility/RESULT_ZH.md) · [小规模训练的对照](ossdd_adaptation/RESULT_ZH.md)

十月的漏检可以在同一张图上分解。给出已知船位时，聚焦 VV 中 14 艘的局部峰值均排进各自海面对照的前 5%。全区自动按局部标准分选峰，只有 6 艘附近有候选，保留前 56 个只找到 3 艘。RD 按同样规则为 5 艘和 0 艘。另用七月两次开发海面检验改为先找原始功率峰：7 月 24 日、60 m 格、固定标准分 4，仍为 69/90 艘、137 个基准误报；改用先前日期校准的各自严格点，结果从 25 艘、6 个基准误报变为 19 艘、3 个。降低误报的同时也漏掉更多船。[同网格对照](october_focus_scale/RESULT_ZH.md) · [在两次有标注开发海面检查选点顺序](proposal_order/RESULT_ZH.md)

**从另一套早年 SAR 源训练直接到实测 RD。** 在作者 OSSDD 中实读 153 个双极化裁片，取 360 个 VH 船／弱海面窗训练，112 个异日窗留出。在源留出中，CNN 和单纯的中心亮度都能分开全部船窗和海面窗。拿同一 CNN 及源阈值识别 203 个实测 RD 候选，104 个船中找回 84 个，99 个明确非船中有 83 个被报为船，候选查准 50.3%、召回 80.8%。换回这些候选的同次聚焦 VH，AUROC 从 0.426 回到 0.553。另在同一份复数回波上只改变跨段相位的合并方式，两个开发日合并的候选 AUROC 从 0.591 到 0.647，分日期收益方向不同。[公开源数据实物](ossdd_source/RESULT_ZH.md) · [真实标签和乱标等预算对照](ossdd_source_transfer/RESULT_ZH.md) · [相干和四段功率对照](subaperture_comparison/RESULT_ZH.md)

**第二次独立过境已评分，工程目标仍未达到。** 2024 年 10 月 26 日，7 段真实 VV 回波覆盖 5,615.08 km² 可搜海面，内有 14 艘合格广播民船。在全区各报 56 次的同一预算下，输入 RD 时，仅用聚焦对象训练的小卷积模型、加入普通海面负例的模型、局部强度对照分别找到 **1、1、0 艘**；局部强度对照看同次聚焦图找到 **3 艘**。4 月 VH 过境在相同总报警密度下，三种 RD 方法分别找到 1、2、7 艘，当时有 34 艘参考。十月回溯全部 RD 正分局部极大值，34,095 个去重候选在 240 m 内最多匹配 5/14 艘。这次只放宽阈值不能补回另外 9 艘。未知报警的身份与三次原定最终确认过境的评分仍保留未决。[两日对比图](oct_two_pass_figure/README_ZH.md) · [第二次过境的冻结模型与分母](october_reference_scoring/RESULT_ZH.md) · [逐步定位漏检](october_candidate_coverage/RESULT_ZH.md)

加入早年 13 景的 832 个实际海面弱背景窗后，等预算源模型在丹麦 96 次报警下由 1/34 艘变为 2/34 艘，483 次报警由 1/34 艘变为 4/34 艘；对应局部强度规则为 7/34 和 10/34。在源端区分船和普通海面的能力提高，区分船和明确非船的 AUROC 则由 0.715 降至 0.494。另在相同 1,909.79 km² 的 7 月 24 日内区，固定标准分 4、RD 格由 120 m 减至 60 m，命中由 60/90 艘增至 69/90，基准误报从 100 增至 137。用 7 月 19 日 RD 的 120 m 严格阈值直接扫丹麦外域，4 次报警仅匹配 1/34，当前规则下的整海面召回上限为 10.81%。[源端普通海面与明确非船训练](source_sea_background/RESULT_ZH.md) · [同海面尺度与跨日期阈值](physical_scale_workpoint/RESULT_ZH.md)

丹麦独立回波上的聚焦源模型也已实测。以约 120 m 真实间距重取早年聚焦 SAR 的 3×3 粗格，源端 502 个对象训练、203 个跨日留出。真标签与同景乱标签模型区分源端船／明确非船的 AUROC 是 0.715 与 0.466。按相同报警预算搜丹麦的 RD 内区，真标、乱标和局部强度各关联 1、3、7 艘同期广播民船（共 34 艘）。在总报警 96 次的工作点，即便未关联报警全部对应不同真船，真标模型和局部强度的召回上限分别为 74.42% 和 78.05%。此上限以当前参考资格和 240 m 一对一规则成立为前提。[同尺度源训练和外域盲搜](denmark_source_transfer/RESULT_ZH.md) · [为何漏掉的已知船足以约束召回上限](denmark_recall_bound/RESULT_ZH.md)

**工程目标尚未达到。** 三次开发过境按同一工作点要求至少 260/324 艘、至多 6 个基准误报。以 RD 为当前输入的 VH 检测器在严格点找到 39 艘、基准误报 8 次；另用早期两天以上的明确非船记录筛查，相同 39 艘的误报降至 4 次。宽松的配对教师学生找到 305 艘、基准误报 5,704 次。每个工作点单独计分。三次原定最终确认过境仍未评分。[严格点与历史筛查](historical_revisit/RESULT_ZH.md) · [宽松点与无本域标注阈值换算](unlabelled_cutoff/RESULT_ZH.md) · [复现入口](REPRODUCIBILITY_ZH.md)

2024 年一次独立的丹麦过境中，先用卫星回波制作十段海图，再核对民船历史广播。36 个可评已知位置中，RD 中心达到局部前 5% 的有 13 个，同次聚焦图有 26 个；遍历海格时 RD 达线率为 4.75%。在 9,662.00 km² 实际内区先搜图再接广播，预定同量 96 次总报警，RD 在 240 m 内找回 7/34 个可核对参考，聚焦图为 23/34，打乱 RD 为 0/34。RD 的 89 个未关联报警身份仍未知。96 是这次比较的总报警上限，工程验收另计虚假报警。[原始回波与已知位置](denmark_iw3_repeat/RESULT_ZH.md) · [海格背景](denmark_iw3_null/RESULT_ZH.md) · [独立海面盲搜](denmark_rd_blind_search/RESULT_ZH.md)

另一个传感器的 KuRALS 民船实测谱上，冻结的聚焦 SAR 模型在 39 个可评帧中没有一次把已标窗排在所有对照前。用一段的 12 个本域已标窗训练、到另一段评分，聚焦初始化和随机初始化的配对胜率分别为 90.0%／100.0% 和 95.6%／98.2%（两个方向）。两个序列来自同一天；简单中心谱峰在 39 帧均排第一，谱峰本身参与过标签校正。[外观迁移](marine_public_rd/appearance_probe/RESULTS_ZH.md) · [三种初始化的实际训练](marine_public_rd/window_adaptation/RESULTS_ZH.md)

独立海面 RD 路线上，已从作者公开的 KuRALS-PD 归档核实两段 SeaBoat 同日序列，92 和 111 帧均同时具备 RD、稀疏及密集标注。六帧实读为 64 多普勒 × 800 距离，密集船区均为 15 格。标签由 GPS 与回波修正及模板生成。符合“有实测谱、有对应船回波标记”的需求，缺少同过境 SAR 配对和完整海域独立船舶普查。[公开阵列与标注实测](marine_public_rd/RESULT_ZH.md)

额外 13 景公开聚焦 SAR 提供了同任务的船／明确非船监督。模型仅在其中九个日期的 503 个对象上拟合，源端三个留出日期 AUROC 为 0.871。应用于较晚三次过境熟悉的 434 个真实 RD 候选，AUROC 为 0.630，源端按采集打乱标签为 0.521；另一个 7 月 19 日有 52 船、4 非船，真实标签组为 0.476。外部训练中同一设施跨日期复用和岸线差异已独立复查。[来源模型与转移结果](external_focused_objects/RESULT_ZH.md)

两次首次使用历史亮度辅助的开发航过合计 170 艘，冻结工作点从原框的 20 艘、6 个基准误报变为 18 艘、2 个，召回率 10.6%。两景合并、要求 80% 召回时基准误报从 339 个增至 783 个。另一传感器路线已经在 WaterScenes 的公开稀疏点云上完成跨日分类，后四天查准率 52.9%、召回率 15.2%。这些点由内河移动传感器取得。固定岸站整谱与同期逐船标注的完整公开配对仍待核准。[卫星历史重排](archive_background_soft/RESULT_ZH.md) · [公开配对数据核验](shore_ship_reference/RESULT_ZH.md) · [点级分类](water_sparse_classification/RESULT_ZH.md)

同样 377 个早期候选、同网络和预算，后三景 434 个已知候选的 RD 排序 AUROC 为聚焦监督 0.698、同位软标签 0.742、按采集错配软标签 0.443、真实 RD 监督 0.763。7 月 19 日只有 4 个合格非船，四种配方依次为 0.361、0.394、0.750、0.332。这一批候选分类器没有达到预设的逐日整景推广条件。[等预算训练与阈值复核](paired_candidate_training/RESULT_ZH.md)

重复覆盖同片海的公开聚焦影像提供了额外的历史特征。7 月 24 日直接剔除连续两次都亮的位置，原严格点从检出 19 艘、2 个基准误报变为 17 艘、零个基准误报。同时，全候选最多能找到的船从 145/154 降到 116/154。使用历史聚焦影像的工作点属于有辅助观测的结果。[历史覆盖与硬筛实测](archive_background/RESULT_ZH.md)

在同一套 7 月 19 日校准、7 月 24 日验证的低误报工作点上，早期聚焦训练的单极化框模型找到 19/154 艘、报错 2 次；加入另一套聚焦训练的双极化 RD 模型并按报警名次融合后，找到 4 艘、报错 1 次。两路在严格点各有独有命中，融合后的跨日排序与召回仍低于原框模型。[固定规则与误报交集](combined_rd_models/RESULT_ZH.md)

岸基路线读出了五份历史距离–多普勒海面谱，每份有 63 个距离门和 1,024 个多普勒频点。四份绝对幅度谱的正负主峰均接近海浪的一阶 Bragg 频率，其中一份的质量标志使所有距离门都达不到严格覆盖条件。配套流速表可校验坐标和单位；五份样例缺少逐船参考。[岸基实测](shore_rd_intake/RESULT_ZH.md)

冻结 45 景聚焦 SAR 训练的同一模型及原作者阈值，在 7 月 24 日开发航过按相同覆盖扫描，真实聚焦图、直接对数幅度 RD、较早日期对齐亮度分布的 RD 分别得到 79/14、62/26、38/12（命中/基准误报）。三种输入共用 154 艘参考及 3,256.20 km² 分母。输入不含当前日期的聚焦像元时，仍有跨域检出；亮度对齐同时减少命中与误报。[直接 RD 对照](teacher_direct_rd/RESULT_ZH.md)

2017–2019 年外部 SAR 预训练的同一特征加入早期 1/2/5 次 RD 候选监督，后三景候选 AUROC 为 0.713/0.720/0.738，同容量随机特征为 0.715/0.706/0.743。两次预算的三个种子均显示小幅预训练收益；其他预算没有一致增益。该指标针对已出现且有明确身份的候选。[少量目标域标签的实测曲线](gfw_few_shot/RESULT_ZH.md)

在 7 月 19 日用公开聚焦教师的响应训练 RD 学生，7 月 24 日测试全部 379 图。学生只看 RD 时，同位和错配教师的地理事件 AP 分别为 0.277、0.187。两者找回相同的 124/154 艘时分别出现 529、473 个基准误报；既有框检测器为 122 个。另用 2017–2019 年 2,048 个外部 SAR 候选训练分类器，外部独立轨道 AUROC 为 0.978，在后续三景已知船与明确非船的 RD 候选上为 0.412。外部的负例标签为噪声，本研究目标端的阴性是明确非船物体。[跨采集密集蒸馏](teacher_rd_transfer/RESULT_ZH.md) · [外部 SAR 候选训练](gfw_candidate_transfer/RESULT_ZH.md)

原定三次确认航过仍未计分。按公开训练名单核查，三景均被新加入的聚焦 xView3 教师用于拟合。采用该教师的模型须在其他采集证明独立精度。另查到三个作者内部留出的原始产品目录，实际匿名下载返回 401/403。已有 2024 年丹麦回波与广播可供独立补充测量。[训练名单与原始产品实查](teacher_split_audit/RESULT_ZH.md)

一个用 45 景聚焦 SAR 训练的公开 ResNet34 U-Net，在作者内部留出的两个七月航过中检出 111/300 艘，产生 16 个基准误报。在同样命中数下，此前的 RD 框检测器两景分别需要 11、34 个基准误报，聚焦教师分别为 2、14 个。教师漏掉的 189 艘中，有 183 艘在 200 m 内未出现超过其中心检测阈值的像元。另在竞赛发布两年后采集的丹麦场景中，作者阈值检出有同步广播的 9/65 艘民船，其中具有完整双通道物理观测的子集为 9/53。[两景同海域对照](teacher_cohort_overlap/RESULT_ZH.md) · [教师弱响应](teacher_peak_audit/RESULT_ZH.md) · [丹麦独立聚焦影像](denmark_sar_teacher/RESULT_ZH.md)

把身份未明及已知重复报警都豁免，并逐日期事后挑选模型和阈值，检出 260 艘时仍至少产生 70 条关联当期明确非船的报警；面积预算为 6 条。同一非船可能触发多条报警。这里改动的是误差记账，参考船与一对一命中保持相同。[九种模型的乐观误差下界](label_uncertainty_ceiling/RESULT_ZH.md)

在相同的 260/324 艘检出数下，配对学生的报警经过历史筛查后，从 962 个基准误报降到 702 个，其中 246 个为重复报警。即使事后允许每个日期从九种输出中择优，再选分数阈值，检出至少 260 艘也需要至少 236 个基准误报。这超过 6 个的面积预算。[相同召回下的误报构成](student_revisit/RESULT_ZH.md)

丹麦两段公开回波各自生成 85 张带时刻的 RD 功率图。以静止陆地核对，120 m 地表网格的相关系数分别为 0.290、0.390；把每段压成一张整孔径功率图，同一检验降至 0.018、0.046。该对照测量地面结构对应程度。两段内另有四个同期民船广播位置，样本数和抽样方式只支持局部对照。[时间索引对照](rd_time_index/RESULT_ZH.md) · [四个海面位置](marine_observability/RESULT_ZH.md)

只用配对聚焦图软标签训练 RD 学生、以同海面源域报警数换算阈值，后三景为 305/324 艘、5,704 个基准误报（查准 5.08%，召回 94.14%）。独立丹麦数据的两个脉冲段在仅保留带时刻 RD 功率后，仍可在静止陆地上与聚焦 SAR 建立二维对应。两者给出不同层级的证据，工程验收继续进行。[无 RD 人工标签的阈值实验](unlabelled_cutoff/RESULT_ZH.md) · [纯功率空间核验](rd_power_land/RESULT_ZH.md)

[通俗说明、真实数据入口与达标条件](PLAIN_GUIDE_ZH.md)。2020 年三个后续航过的同位置对照，在恰好找回 260/324 艘时，聚焦 SAR 和 RD 分别至少产生 368、446 个基准误报。新训练的中心热图在早期 RD 校准的宽松点找到 290 艘并产生 1,632 个基准误报。当前面积预算为 6 个。[同船对照图](later_paired_focus/RESULT_ZH.md) · [中心热图](heatmap_transfer/RESULT_ZH.md)

2024 年丹麦海峡同次观测提供公开实测回波、聚焦幅度图和独立广播参考。一个完整脉冲组已生成 85 张真实局部 RD 图；聚焦切片上固定宽松／严格阈值分别命中 48/65 和 3/65 艘有同期广播的民船。该外部采集的 RD 船检指标尚未核定。[原始资料](new_public_intake/README_ZH.md) · [外部聚焦对照](denmark_focused_control/RESULT_ZH.md)

新增三次后续航过，867 张公开裁片、6,706.78 km²、324 艘参考船。原聚焦 SAR 训练模型的严格点为 39 艘/8 个基准误报，固定历史筛查后为 39 艘/4 个；两分支宽松点为 301 艘/15,276 个。联合目标仍未达到。[新增三景结果及上界](LATER_RESULTS_ZH.md)

按采集时间固定阈值的新结果见[七月工作点、图与诊断](JULY_RESULTS_ZH.md)。五个早期航过训练、七月两景回顾性验证；三个最终航过未评分，真实业务误报密度仍未验证。

2026-12-01。工程目标保持进行中。首批 18 个开发条件和随后 3 个外部 SAR 训练或极化对照，在同一海域和同一套地理匹配规则下均未同时达标。三个最终确认航过没有运行模型评分。[21 组验证工作点](workpoints_all_val.json)

双极化纯功率输入及辅助历史信息的后续结果见[续作总览](CONTINUATION_RESULTS_ZH.md)。在主域找回 70/87 艘时，两种配置分别产生 200 与 121 个基准误报。历史辅助下，满足查准与面积预算时只能找回 12/87 艘。下方 18 / 21 组数量及表格保留当时阶段口径。

随后在另四次采集检验固定阈值。四景的卫星足迹与早期模型的 4 月训练航过及原两个验证航过均不相交。94 图模型的单 VH 功率结果为 238/351 艘、975 个基准误报，严格阈值为 17/351 艘、5 个。纯功率跨域迁移继续得到实测支持，工程目标仍未达到。[四次采集的结果及分母](development_transfer/RESULT_ZH.md)

用两次早期航过的 37 张图训练双极化评分，同四景的两档固定阈值分别为 243/351 艘、1,053 个基准误报，以及 24/351 艘、5 个基准误报。后一工作点的查准率 82.76%，召回率 6.84%。[双极化后续航过实测](early_dual_transfer/RESULT_ZH.md)

## 要解决的问题

续作已验证从分窗复数 RD 文件重新运行的盲检入口，也单独验证了仅保留功率时的路线。沿每个位置的预期频率累积功率，311 张真实配对的结构相关中位数为 0.626，同航过同波束打乱后为 0.004。仅用 VH 功率找到 70/87 艘船时有 267 个基准误报。另用 84 艘船和 139 个明确非船的相同位置作了局部核查；两种类别的对比度都能跨域保留，但用亮度判别船的方向在两次航过上反转。[复数输入](local_rd_input/README_ZH.md) · [纯功率实测](power_rd_projection/RESULT_ZH.md) · [对象局部对照](object_contrast/RESULT_ZH.md)

输入是卫星成像链中的斜距 × 方位多普勒数据。输出是一组可在海面上核对的船位。希望借大量已有 SAR 图学习船舶特征，到新航过时只靠复数 RD 和采集元数据报告船位。海上业务既关心漏掉多少艘船，也关心值班人员每搜索一片海面要处理多少错误告警。

同一固定阈值应达到查准率 ≥90%、召回率 ≥80%、每 1,000 km² 有效搜索海面最多 1 个虚假告警。90/80 由本项目设定；面积预算采用公开 SAR 船舶监测设计的一个先例。最终验收要求新的独立海上观测。工程来源、单次航过搜索面积、统计上界和不同传感器的使用范围均有记录。[工程指标依据](ENGINEERING_ZH.md) · [预先锁定的验收规则](GOAL_ZH.md)

## 两域能否共用空间

同一艘船的回波分散在一段观测时间和多个多普勒频率里。保留复数相位，并用传感器参数补偿回波在观测期间发生的相位变化和距离移动，就可以把它们累加到图像中对应的位置。此结果可以直接送入一个训练过的 SAR 图像检测器。

在十个训练航过上确定投影参数后，独立的 311 张验证投影与各自真实 SAR 图局部对数能量相关中位数为 **0.604**，同航过同波束打乱配对为 **0.006**。在 297 张裁片上真配对更高。整幅图的结构对应已得到验证。要识别船舶，还要区别船、常驻海上结构、岸边散射与重复响应。[相位模型与训练定标](PHASE_PROTOCOL_ZH.md) · [独立裁片配对核验](phase_pair_holdout_val.json)

## 实测离目标有多远

两个验证航过共同搜索海面 **2,636.19 km²**，范围中有 **87 艘**上游中高置信参考船。因此在此处，至少要找回 **70 艘**，基准误报最多 **2 个**。下表比较相同召回时的告警量。

| 模型输入与训练条件 | 找回 / 参考船 | 基准误报 | 查准率 | 每 1,000 km² 基准误报 |
|---|---:|---:|---:|---:|
| RD 相干投影 + 聚焦 SAR 域适配的 Faster R-CNN | 70 / 87 | 292 | 19.34% | 110.77 |
| 同一检测器 + 两极化物理特征重排 | 70 / 87 | 265 | 20.90% | 100.52 |
| 同一检测器 + 早期航过的非船记录 | 70 / 87 | 201 | 25.83% | 76.25 |
| 两极化物理特征与早期非船记录同时使用 | **70 / 87** | **174** | **28.69%** | **66.00** |

最后一行的 174 个基准误报中，63 个匹配到明确非船对象，32 个是重复报船，79 个缺少参考匹配。另有 18 个涉及上游不确定标注的输出已单列。未匹配输出的实际身份仍待同期独立审定。即使只计已匹配的明确非船，当前工作点也超出预算。历史过滤的收益来自有重复覆盖的第二次采集。较细 GSHHG 岸线下，组合方法在 76/95 的召回处仍有 146 次基准误报。[极化特征与逐采集对照](polarimetric_rerank/ACTUAL_ZH.md) · [历史记录覆盖](historical_context/ACTUAL_ZH.md)

若先满足查准率和面积预算，18 个条件中检出最多的是冻结的大样本 SAR 预训练特征、以实测 VH 输入的条件：**6/87 艘、0 个基准误报、召回率 6.90%**。其中两个航过分别检出 2 和 4 艘。该模型降阈值至 70/87 时需要 566 个基准误报。真正的 VV/VH 双极化大样本特征对照在 70/87 时需要 528 个基准误报。同骨干、同头的双极化随机权重对照需要 446 个。现有结果仅支持大样本 SAR 特征在本次单极化严格预算条件的局部收益。[冻结预训练模型的严格预算结果](foundation_rerank/ground_moco_vh_ne.json) · [SSL4EO-S12 数据与模型](https://github.com/DLR-MF-DAS/SSL4EO-S12)

![同一海域固定误报预算下的召回](validation_froc.svg)

横轴为允许的基准误报数除以两个航过合计的有效海面；纵轴为两个航过合计检出的不同参考船占 87 艘的比例。每个点取该误报预算内最高的验证召回，点间连线辅助阅读。十字标记 80% 召回与每千平方公里 1 个误报的交点，查准率另行检查。零观察误报只是当前两次采集的点估计；在齐次泊松假设下，其单侧 95% 上界为 1.14 次/1,000 km²。

## 外部背景样本与计分复核

从 LS-SSDD 作者原包读取 10 个训练场景的 320 张聚焦 SAR 裁片，船和背景各半。日期与本项目全部 OpenSAR 采集至少相隔 9 天。保持 384 步、每批 2 张的总预算，实际用 192 张不同的外部有船、无船图替代 192 个原训练图曝光。在共同主海域的同一召回水平下，VH 的基准误报由 292 增至 327，VV 的基准误报由 331 减至 325。两者均未能满足工程目标。[外部数据入场](external_sar_development/README_ZH.md) · [相同训练预算的 VH 验证](external_sar_transfer/mixed_vh_ne.json) · [VV 验证](external_sar_transfer/mixed_vv_ne.json)

用 200 m 半径内的最大一对一匹配独立重算两个代表性工作点。双极化特征加历史规则仍为 70/87，单 VH 大样本 SAR 预训练的严格点仍为 6/87。基准误报缺口无法由调整最近邻配对顺序消除。[计分审计](scoring_audit/ACTUAL_ZH.md)

## 结论与未评分项

跨域投影已能恢复可识别的空间结构，公开 CV 检测器可以在真实 RD 输入上找到大多数参考船。严格工况的瓶颈是把误报从百次压低到个位数，同时保留那 70 艘船。不同阈值下的查准率与召回率不得拼成一个成绩。当前两个验证航过只用于开发；真值有人工、AIS 和混合来源，如需确认运营误报率，还需对可搜索海域和可疑告警进行独立复核。此任务的结果独立于 NORA 成像域论文成绩。

补充开发资料中有 34 个 SLC 产品与既有采集的日期和轨道分离，分属 32 个卫星轨道组。其中 2020-02-21 的 Sentinel-1B 轨道 020363 已在两个官方目录查到覆盖全部名义 SLC 时间的 3 段 RAW，公开整景参考含 118 个中高置信船和 49 个明确非船。匿名访问能取得元数据，实测文件端点要求授权登录。另一个可匿名取得文件头的公开解码样例缺少配对船舶参考。已保存具体产品、官方位置及对象范围，待取得可读的实测产品后可继续几何入场和独立复核。[补充开发航过与独立核验来源](acquisition_extension/README_ZH.md)









