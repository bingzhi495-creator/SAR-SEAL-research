# 两条 SAR–RD 路线的复现入口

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

97AF 真实接收时钟与同次相邻 IW1 暂定斜距常数下，固定中间窗在三个民用地理锚点均无稳健 −3 dB 脉冲，各点全扫频单独约有 57 个连续脉冲。之后以实际距压字段复核。 [收窗与主瓣边界](warnemunde_97af_311771_focused_geometry/NATIVE_GATE_ZH.md)

97AF 原生 IW1 实读 58 个包头，核出 1,409 个连续物理脉冲，接收时长 0.819977 秒。固定 32 PRI 两路的原始注解时钟已锁，完整载荷读取仍在复核。 [包头时间和范围](warnemunde_97af_native_echo/PREFLIGHT_ZH.md)

Warnemünde 97AF 与实际读取的 5A1C 聚焦 SAFE 注解严格同源，确认 IW1 双极化秒钟。官方 ATKIS 港池和海水面共同名义覆盖 19.286798 km²，正式评分待同期完整可见性。 [同源与公用水面地理](warnemunde_97af_311771_focused_geometry/RESULT_ZH.md)

美国 USGS Oregon 海岸白昼航空调查实核 3,930 个相机点、三份真实 JPEG GPS 时间和邻近 Sentinel-1D 目录。最乐观亦差 8 小时 16 分 42 秒。没有新完整船舶真值或正式面积。 [白昼航空档核查](oregon_usgs_aerial_clock_native_join/RESULT_ZH.md)

Warnemünde 两岸机有可匿名解码的近时原片，三份匹配原始档案均实读有效前缀。按当地冬令时解释，97AF 的 3.09 秒突发夹在两张实际照片之间，末侧差 4.954 秒。夜雾、照明、UTC 校准和水面足迹仍不支持整景独立评分。 [近时原片和雷达时钟](warnemunde_dual_shore_camera_native/RESULT_ZH.md)

A8BD 第二次在线复算重现固定海图面积、几何时钟、候选次序摘要与全部关联，只有 ASF HTTP 包装的两个摘要变化。 [复验回执](horten_a8bd_092712_dualpol_blind/verification.json)

Saltstraumen 实读三份近期 NBS RAW 的合法 ZIP 前缀及该地双极化目录秒钟。官方新岸机有直播但缺已核验的回看帧 UTC 与连续视域。2016 年 NRK 同地实况六节可识别，窄水道当天 RAW 目录为零。正式可评分 0 km²。 [现场和卫星时钟](saltstraumen_live_native_prospective/RESULT_ZH.md)

第三次过境 A8BD 在 750 格真实盲扫中，主窗固定 8 dB 的 VV 在两原点均找到 2／2 艘，VH 与同频合取为 1／2。共同域各取前 10 条时三者均为 1／2；稳健主瓣按 VH 固定候选量时 VV 保全两船。正式独立评分仍为 0 km²。 [A8BD 双极化盲扫](horten_a8bd_092712_dualpol_blind/RESULT_ZH.md)

A8BD 第三过境固定 200 m 盲网共 750 个完整距频对照格，水面交叠 28.789142 km²，稳健主瓣子层 100 格、3.820136 km²。真实注解、两极化覆盖及海图已复验。 [固定水域与复算](horten_a8bd_092712_blind_water_geometry/RESULT_ZH.md)

194F 第二过境重现全量双极化盲扫，再回读同期已知渡轮。主窗固定 8 dB 的 VV 两原点均找到此前 VH 漏掉的一船，各出 26 或 22 条候选，VH 各 10 条。同频固定门仍漏检。候选量各限 10 条时，VV、VH 与同频三者均关联一船；正式独立评分仍为 0 km²。 [第二过境正参照实测](horten_194f_vv_vh_positive_check/RESULT_ZH.md)

194F 独立正参照复演会先核对全部既有盲扫汇总并冻结候选次序。修复公开档案读取在单个子段失败时重读已成功段而提前耗尽限额的问题。 [复演源码](horten_194f_vv_vh_positive_check/study.py) · [同脉冲范围读取](horten_194f_vv_vh_synchronous/pair.py)

194F 的 PDU 主窗同频合取 10 个候选与漏掉已知船的 VH 固定门完全重合，据冻结汇总确认同频合取也漏掉该船。另一斜距原点和单 VV 等分支待逐候选复演。 [固定门已知范围](horten_194f_vv_vh_positive_check/PENDING_ZH.md)

A8BD 第三过境实读并解码 64 对同脉冲 VV／VH，新增 VV 1,029,244 B。意大利作者协调海试的 11 个 Sentinel-1 窗有 10 个存在 RAW 目录候选，两处双极化当地时钟已实读。波士顿 MIT 与克罗地亚实地资料均无可核同刻船舶普查，新增正式评分 0 km²。 [A8BD](horten_a8bd_092712_vv_vh_pair/RESULT_ZH.md) · [意大利](ueikap_controlled_campaign_rd_admission/RESULT_ZH.md) · [MIT](boston_philos_reference_admission/RESULT_ZH.md) · [克罗地亚](cres_losinj_soundscape_native_join/RESULT_ZH.md)

194F 第二次过境复核 64 对同脉冲 VV／VH，并固定盲扫共同支撑 739 格。主窗固定 8 dB 下，VH 10 条，VV 26 或 22 条，同时通过为 10 或 8 条，两个折叠错频更少。未使用该轮的船舶标签，新增正式面积 0 km²。 [第二过境实测](horten_194f_vv_vh_synchronous/RESULT_ZH.md)

311802 的 2,153 个盲格和 239 对实读 VV／VH 在固定 8 dB 门下，主瓣 VV 由 VH 的 0／3 提至 3／3，候选由 14 或 15 增至 34 或 38。同频合取宽门降至 106 或 105 条且保留三船，但固定门仍为零；高 3 格错频控制亦可保船并更少报。身份未知单列，正式可评分 0 km²。 [双极化盲扫](horten_311802_native_dualpol_blind/RESULT_ZH.md)

0C85 实测 239 对同脉冲 VV／VH，双通道接收注解零偏差，实包注解最大差 1 µs，两个通道均实际有效距压。丹麦 Helgenæs 从公开作者文件精确取读 11 个人工观测窗，与 3 次候选 Sentinel-1 采集零重合。 [双通道实包](horten_311802_native_dualpol_access/RESULT_ZH.md) · [丹麦独立参考时钟](helgenaes_theodolite_native_join/RESULT_ZH.md)

以两期同轨对比原位和东西错移，先复现已发布 100 m 盲扫再固定所有三路排序。 [实际读数与复现](horten_311802_history_rerank/RESULT_ZH.md)

311802 两期同轨 GRD 四个匿名 COG 精确实读并校验原注记，用同一水掩膜比较三个固定位置。 [历史图像读取](horten_311802_historical_grd_access/RESULT_ZH.md)

以完整历史未标候选分布校正两日分数，两个独立运行逐字节一致，且训练态和旧阈均复现。 [刻度复现](west_conditional_shape_quantile_lock/RESULT_ZH.md)

西非功率条件形状 3 种子、300 次 update 的两次独立拟合与正负中心回放逐字节一致。 [复算参数](west_conditional_shape_tail_rank/RESULT_ZH.md)

311802 以真实密网波形重现 541 个旧格的全部已发表固定门计数及公开几何支撑，保持坐标与选窗不变。 [复现入口](horten_311802_dense_blind_grid/RESULT_ZH.md)

311802 连续和交错半窗从同一波形精确公开重读，候选排序与正参照各半径关联重复一致。 [确证与对照](horten_311802_split_pulse_blind/RESULT_ZH.md)

311802 格偏斜距和多普勒复核重复逐字节一致，第三过境分两个精确原始窗口复查波束支撑。 [几何范围](horten_311802_subcell_geometry/RESULT_ZH.md) · [真实第三过境](horten_dec07_194f_140336_fixed_recheck/RESULT_ZH.md)

311802 盲后回放保留全部盲科学和计数复现，并只对已核 CMR 动态全文摘要例外；一对一关联分别报 120、200、240 m。 [实测后证据](horten_311802_blind_water_rd/ASSOCIATION_RESULT_ZH.md)

311802 预锁固定湿网后有界实读一个公开原始 ZIP Range，238 个包。同尾窗指纹、距压保护带和固定去重可复算。 [盲扫实现](horten_311802_blind_water_rd/RESULT_ZH.md)

092712 主瓣和尾窗各精确读 32 个原生 VH 包，两次公共端点实测结果逐字节一致；对照窗不与另一已知参照的 33 列邻域相交。 [逐窗复现](horten_a8bd_092712_native_fixed_recheck/RESULT_ZH.md)

Horten–Moss 秒级来源实读复核包含相机四份完整 EXIF、VTS 公共路由、两款产品 64 B 的 ZIP 头及独立对应目录。 [入口和结果](horten_moss_official_clock_sources/RESULT_ZH.md)

A8BD 的公开同母 SLC 4283、生产辅助、原生首末及相邻包头和两条独立参照已实际核查。 [第二过境复算](horten_a8bd_092712_geometry/RESULT_ZH.md)

311802 先锁定三条参照的共同主瓣中心 32 包，再从 NBS 原生档案按并集有限读取；复算同时核对真实逐包时标、尾窗指纹、FDBAQ 双路径、两种斜距原点和预锁功率对照。 [实际实验与复算](horten_moss_311802_native_main_beam_recheck/RESULT_ZH.md)

311802 首末回波包与相邻信号码、生产 AUX_INS 计数和 AUX_CAL 401 点实测增益互证。公开轨道与注记曲线共时差 0.0194 m，轴角模型的绝对零点仍是推定。 [核验脚本与读数](horten_311802_beam_support_audit/RESULT_ZH.md)

公共 Horten/CID 岸基六份 MP4 仅访问必要字节段，完成 30 张近时帧与 4 张午夜控制实读，发布无媒体汇总。 [复放方法与范围](horten_moss_cid_camera_archive/RESULT_ZH.md)

311802 原生复参考对照在两次公开实网输入重读中汇总逐字节一致。保留同频异距和同距异频等尺寸对照、PDU/生产两原点、合成复相位符号校验及低强度参照。 [原生复回波对照](horten_moss_311802_native_reference_contrast/RESULT_ZH.md)

311802 两份真实公开轨道、原包头、AIS 内存参照、SLC XML 和生产三项辅助数据实读。三次独立运行的 3／3 全斜距支撑及 0／3 中央窗覆盖一致。 [原生范围验证](horten_moss_311802_projected_support/RESULT_ZH.md)

311802 两极化足迹、N50 海面、航道及 1 m 渲染各有实读原入口，保存公开汇总。 [复算](horten_moss_311802_water_scope/RESULT_ZH.md)

MET Norway 的三份对应母产品辅助索引、包头及重复切片回波由严格字节范围复算。另核 Earth Search 聚焦格和合法数据时钟。 [源读取](horten_moss_exact_native_focus_access/RESULT_ZH.md)

NBS 精确 0C85 两段独立重读、逐包和批量 FDBAQ 对比、距离内积和独立 DFT 均通过。 [原生 RD](horten_moss_311802_native_transform/RESULT_ZH.md)

OpenSAR 保船门及西非方向背景两次复算均逐字节一致，原模型、数据支持与身份配对照原实例核验。 [保船阈](opensar_iw3_identity_preserving_veto/RESULT_ZH.md) · [分区对照](west_sector_background_repeat/RESULT_ZH.md)

西非三种坡度背景实际带内复核的锁点及晚日结果逐字节复现。舟山使用两公开原始档案各两日按整日和真实钟检索。 [实训后的二级复核](west_band_two_gate_replay/RESULT_ZH.md) · [独立源](marscenes3d_native_clock_admission/RESULT_ZH.md)

IW3 明确非船保留阈值验证、拟合足迹排除和两次等预算完整训练一致。Horten–Moss 固定正例航次的时钟、足迹与相邻突发去重实算。 [低误报校准](opensar_iw3_explicit_calibration/RESULT_ZH.md) · [运营旁证](horten_moss_entur_burst_backtest/RESULT_ZH.md)

公开 Planet 和 Copernicus EMS 档案实读，由独立回算核对 3,625 次光学与原始母景时钟比较。 [回执](rfinject_planet_ems_optical_clock_join/receipt.json)

西非二级阈带按实际支撑、逐同分断点和一对一计费完整复算两次。挪威新 DAT、实际渡轮和 ESA 计划均实读。 [二级诊断](west_bounded_second_pass_workload/RESULT_ZH.md) · [渡口匹配](oksfjord_entur_prospective_iw/RESULT_ZH.md)

复现三种子 CNN 和完整 4681 有界来源后，分别核对三景的同频、全频和同频高分位归一及角色增删。 [实测及读数](opensar_repeat_peak_gain_transport/RESULT_ZH.md)

JRC 两幅整景以公开出版资料逐项核身份范围，复算母景名称、时钟和几何，三个匹配原始产品分别实测三个匿名访问路径。 [数据来源](jrc_sumo_full_scene_exact_parent_admission/RESULT_ZH.md)

作者 TEST 4681 从完整既有匿名前缀严格复现样本和三种子旧参数，不重新锁阈。独立西非轨道目录带整日同覆盖阳性对照。 [原生读取](opensar_4681_crossfit_range_replay/RESULT_ZH.md) · [非雷达目录](west_independent_swath_clock/RESULT_ZH.md)

跨半窗斜距竞争两次从三种子原 CNN 拟合至固定点和标签辅助对照均逐字节一致。 [结果与复算](opensar_crossfit_range_competition/RESULT_ZH.md)

官方 H2API 站点与光学历史权限、WCMC 两种 CDN 响应和秒级文件名均以普通网络响应核验。 [实读复查](kystverket_camera_iw_archive/RESULT_ZH.md)

西非两路短窗的分角色边际重新闭合，42 个可行分配和 405 个穷举校验复现。只使用已发布历史汇总。 [复算](west_mixed_final_nuisance_bounds/RESULT_ZH.md)

跨半窗联合、等边际及错频支路两次在真实输入上复算，阈值和聚合逐字节一致。武汉岸机公开示例按同秒同框核对，三个岸机站点对 145 母景做空间复核。 [原生信号实验](opensar_crosshalf_joint_support/RESULT_ZH.md) · [岸机来源](wuhan_qingdao_shore_sensor_pair_admission/RESULT_ZH.md)

原生 RD 的三种子 CNN 初始化、训练参数和批量计划指纹均复现。两次冻结工作点与留区回执逐字节一致。128 个含同分合成例独立核查双分数单调零误报上限。 [源码](opensar_iw3_score_pair_frontier/study.py) · [实测口径](opensar_iw3_score_pair_frontier/RESULT_ZH.md)

同频护带实训的三等容量小头复跑逐字节一致。HearMyShip 实查公开 UTC 事件与真实母景。 [四臂复验](opensar_simultaneous_flank/verification.json) · [岸机读数](adriatic_hearmyship_optical_clock_admission/RESULT_ZH.md)

两侧协方差诊断两次复算逐字节一致。拉韦纳精确 IW1 与两重叠 RAW 切片、官方回波地址已实读。 [诊断](opensar_flank_background_disagreement/RESULT_ZH.md) · [访问核验](ravenna_d584_2bba_native_access/RESULT_ZH.md)

双侧局部性使用 128×33 原生真实窗，当前为固定协议，训练待复核。 [基线和控制](opensar_simultaneous_flank/PROTOCOL_ZH.md)

无训练边际分数的历史波形回放通过原标签摘要、真实源归档和 12 项分层总量核验。 [复算](opensar_marginal_concentration_replay/RESULT_ZH.md)

拉韦纳近期前瞻日期由两份官方 KML 的实际多边形和同条带 RAW 精确目录筛选。 [聚合记录](ravenna_december_iw_prospective_join/RESULT_ZH.md)

意大利海岸警卫队公开到离港接口已核验官方 OpenAPI、实际事件与可用日期窗口。 [匿名复现](italy_mnsw_public_actual_port_call/RESULT_ZH.md)

共同 16×33 FFT 功率的等边际控制、两次同条件试验和 56 个分组核验。 [复算回执](opensar_joint_rd_shape/verification.json)

挪威原片目录核对 4 母景公开范围，逐项读取项目级日期并保留端点覆盖边界。 [复算](norway_airborne_frame_archive_admission/RESULT_ZH.md)

OpenSAR 两轴边际浓度从原窗到 16×33 保留真实组，阈值和聚合两次全量复算。 [固定读出](opensar_range_doppler_dependence_readout/RESULT_ZH.md)

真实二维结构与完全独立、局部等边际控制使用同一批原生 128×33 窗。 [协议](opensar_joint_rd_shape/PROTOCOL_ZH.md)

两处 OpenSAR 五偏移窗实读检查 139 个旧窗字节和 112 个配对分数汇总。正式范围及冻结阈值保留。 [核验](opensar_measured_center_sensitivity/verification.json)

直布罗陀 8D3A 有界匿名复查现行 OData、STAC 和原文件入口，保留字节、状态、范围及正式参照限制。 [实际核验](ls_ssdd_8d3a_modern_repositories/RESULT_ZH.md)

NASA JSC 公开配准照片目录由母产品实际精确足迹确定瓦片，执行两次有界核查。 [复算](adc5_5996_nasa_civil_clock/RESULT_ZH.md)

OpenSAR 中心敏感性保持同一普通裁片、实际偏移和固定工作点。 [方案](opensar_measured_center_sensitivity/PROTOCOL_ZH.md)

Valencia CNIG 13 次官方有界目录响应，含相同时地条件的阳性控制和实际覆盖准入。 [复现](valencia_1f23_cnig_airframe_admission/RESULT_ZH.md)

IW3 召回边界五臂两轮真实训练、验证锁、内部回放逐字节相同，核查 64 个分组×模型汇总。 [核验](opensar_recall_margin_loss/verification.json)

IW3 零误报阈值上界由已发布 pAUC 离线逆算，以十进制容差检查同分排序及真实固定点。 [实现与验证](opensar_iw3_pauc_ceiling/RESULT_ZH.md)

沿用 7727／ABAE 地理隔离及相同批序与训练预算，五臂排序待实跑。 [损失与验证](opensar_recall_margin_loss/PROTOCOL_ZH.md)

周期多普勒真实回放匹配公开 220 裁片原指纹，并复现 12 个原工作点。用 `opensar_cyclic_doppler/verify.py receipt.json calibration.json aggregate.json` 复验报告。 [匿名聚合](opensar_cyclic_doppler/aggregate.json)

IW3 对象及母景加权四臂完成预锁开发阈值和 56 个测试汇总核查。 [预算和结果核对](opensar_iw3_exposure_weighting/verification.json)

IW3 新非船的母景等权、平方根加权和对象等权对照已预先登记。 [验证与训练条件](opensar_iw3_exposure_weighting/PROTOCOL_ZH.md)

福建光学对齐官方 Sentinel-1 RAW 三批查询共 51 对真实近时足迹，保留匿名计数、时钟差和可复算接口。 [实际核验](fujian_manual_global_raw_clock/RESULT_ZH.md)

芬兰旧版 GeoPackage 已实际读取并逐文件核验摘要，按卫星、曝光、轨道、瓦片审查版本重合。 [复现入口](finnish_recreational_optical_version_check/RESULT_ZH.md)

归档传输失败时报告已读压缩字节、合格裁片和校验结论。确认完全相同裁片与指纹后才计分。 [回放程序](opensar_cyclic_doppler/study.py)

新增 IW3 负例的八母景拟合与两地点留区已从输入复跑两次，匿名聚合逐字节相同。 [分区、锁和回放](opensar_iw3_geo_holdout/RESULT_ZH.md)

使用 `opensar_train_iw3_nonship_intake/verify.py PROJECT DATA` 核验旧样本、原参数指纹及两地点留出的几何。 [原输入复核](opensar_train_iw3_nonship_intake/verification.json)

新增 IW3 对象的实际信号从既有普通公开 VH 副本核验，循环多普勒的共享边界不变性单元测试通过。 [输入账本](opensar_train_iw3_nonship_intake/receipt.json) · [四臂程序](opensar_cyclic_doppler/study.py)

OpenSAR 四臂预先固定 FFT、训练槽和阈值规则。 [时期、窗口及预算](opensar_cyclic_doppler/PROTOCOL_ZH.md)

OpenSAR 实读 220 裁片，复现 12 个固定历史工作点。`opensar_swath_false_budget/verify_aggregate.py` 核对锁、指纹、分层及排序限值。 [实测回执](opensar_swath_false_budget/receipt.json)

RNLI 独立参照用 `probe.py receipt.json --verify` 核验 UTC 对照，输出匿名计数。 [爱尔兰查询与局限](ireland_d3c7_rnli_incident_clock/RESULT_ZH.md)

OpenSAR 子波束校准对照先运行 `study.py PROJECT DATA calibration.json --calibrate-only`，留区实读用 `study.py PROJECT DATA receipt.json --lock calibration.json`。 [预登记](opensar_swath_false_budget/PROTOCOL_ZH.md)

Iffezheim 已从两件同母生产清单和有效仪器值复算生产距离修正；`study.py` 检查同一波形哈希、原始读数和相同目标换位，两次新回执字节一致。 [生产校验](iffezheim_exact_production/RESULT_ZH.md) · [重算](iffezheim_production_range_recheck/RESULT_ZH.md)

Iffezheim 公共见证核查实读 MP4 头及洪水掩膜压缩成员，`check.py` 可复核 CRC、缺测和公开日期。 [固定证据](iffezheim_independent_witness/RESULT_ZH.md)

Iffezheim 定距窗实际读取1,764,338 B含元数据，两个独立进程回执字节一致，`verify.py`核固定窗、块与等面积频距对照。 [真实样本度量](iffezheim_targeted_native_windows/RESULT_ZH.md)

Iffezheim 闸室范围用 `geometry.py` 从两份官方精轨、公开门点、原包头和已验证距离块复算。 [截图之外的坐标依据](iffezheim_lock_geolocation/RANGE_CHECK_ZH.md)

E642 补测复用精轨、既定块窗和固定范围限额；实读14块新波形及一个聚焦块，`verify.py` 闭合回执与历史17处。 [复算入口](adriatic_e642_fixed_support_extension/RESULT_ZH.md)

OpenSAR 教师难对使用 `intake.py` 实际核双域，`study.py` 做母景留一及固定错配。两次完整复跑字节一致，`verify.py` 核对计数和预锁门。 [实现与结果](opensar_teacher_hard_pair_audit/RESULT_ZH.md)

Iffezheim 双窗口通过 `python -B verify.py` 验算摘要，`repro.py` 从公开 Zarr 元数据与实际短窗重新生成聚合。 [复现入口](iffezheim_rhine_closed_reach_native/RESULT_ZH.md)

Iffezheim 双短窗回执保留各公开 Zarr 头、测量块及 FFT 数值检查，原波形未发布。 [来源及聚合](iffezheim_rhine_closed_reach_native/ECHO_INTAKE_ZH.md)

斜距邻列读出两阶段先校准后读取；220张及旧前缀逐项复现，`verify.py` 审核扩展秩与回放匹配。 [协议、代码和回执](opensar_range_adjacency/RESULT_ZH.md)

DFO 和 MEDOBS 海上观察来源用 `screen.py` 实读表和目录，离线复算范围、列解码和时间缺额，保留匿名聚合。 [复算](civil_aerial_boat_census_admission/RESULT_ZH.md)

新斜距谱相邻对照沿用普通十训练母景及二验证母景。控制秩和乱序端点先修正再锁，透传真实波形及冻结旧阈，详见方案及校准。 [协议](opensar_range_adjacency/PROTOCOL_ZH.md)

Kattegat 追加了公开检索与嵌入档场景集合关系的聚合及远端版本记录，按补充报告的字段和采集键可重复验证。 [核验范围](kattegat_public_reference_raw_join/ARCHIVE_SCOPE_FOLLOWUP_ZH.md)

OpenSAR 六个新分支先锁两个验证母景，才顺序回放220张合格裁片。已核 SHA 与旧分数48组复跑，`verify.py` 逐景检查预算、回放、原阈值和分母。 [确证回执与代码](opensar_spectral_tail_holdout/RESULT_ZH.md)

44A7 EODMS／EMSA 的官方目录响应用全球阳性对照，年度事件统计用 `python -B probe.py receipt.json --verify` 离线复核。 [实际字段、口径及代码](baltic_44a7_eodms_emsa_reference/RESULT_ZH.md)

OpenSAR 难负例方案按10训练母景拟合、2作者验证母景锁阈，第103、300次更新均保留，`study.py` 先校准第二次加载同锁才读目标归档。Marconi 附公开对象访问边界。 [协议](opensar_spectral_tail_holdout/PROTOCOL_ZH.md) · [岸机回执说明](marconi_coastcam_s1_native_join/RECORDING_FOLLOWUP_ZH.md)

44A7 夜间商用及公档目录查询和正式分母的面积算术保留实际公开查询回执和 `probe.py`。复核工具不读取影像科学像元。 [公开查询与账本](baltic_44a7_night_reference_frontier/RESULT_ZH.md)

OpenSAR 三谱测试使用 `frozen_study.py`，复算十母景训练的三个 SHA 和折外阈后流式实读 2,069,889,024 B，解码全部 220 张合格裁片。256 KiB 与 1 GiB 既有指纹匹配，`verify.py` 独立核对聚合配对及锁值。 [物理输入与回执](opensar_2228_targeted_intake/FROZEN_RESULT_ZH.md)

OpenSAR 1D44 同一固定 64×33 功率读出用 `study.py` 实读 1,050,148,864 B，`geojoin.py` 逐片复核原源、原框和地理隔离。三谱固定读出已登记为下一次复算。 [实测回执及依赖](opensar_2228_targeted_intake/RESULT_ZH.md)

设施方向对照从固定 Zenodo ZIP 分片及公开人工标签取聚合统计。Marconi 从 USGS 完整时间索引、两幅控制 JPEG 和 ASF 目录复算，`python -B verify.py` 验证固定回执。两处均无源图落盘。 [设施复算](deepowt_look_side_negative/RESULT_ZH.md) · [岸机复算](marconi_coastcam_s1_native_join/RESULT_ZH.md)

OpenSAR 流式实读使用 `python -B study.py NEW_RECEIPT_JSON --mib 1024` 将压缩段限在 1 GiB，并验证旧 256 KiB SHA。1D44 解码 8 张且每张做傅里叶前后逐距能量核验，程序只写聚合回执。 [输入与计数](opensar_streaming_evaluation_intake/RESULT_ZH.md)

OpenSAR 留区复算实际读取作者公开几何及标注元数据，回执仅保留聚合，调用 `python -B study.py PATH_TO_PUBLIC_SLCVALIDATION_CSV --verify`。Oulu 同轨对照程序从普通父回执与公开档案复算时标和聚焦统计，不保存回波或个体记录。 [留区复算](opensar_region_heldout_nonship_intake/RESULT_ZH.md) · [邻片与重访复算](oulu_6c9d_adjacent_revisit/RESULT_ZH.md)

Oulu 原 VV 窗复读、AIS 天线及两种船轴错位参数固定，两次科学字段实测可复算。 [匿名结果](oulu_or102_hull_axis_rd_comparison/RESULT_ZH.md)

Oulu 聚焦产品的实际同轨邻片双极化对照已补正式报告及离线核验。 [两片绑定与局部控制](oulu_focused_grd_boundary/RESULT_ZH.md)

Oulu 4E82/6093 生产清单、双极化控制点覆盖和岸侧对照的实际 GeoTIFF 读取可复算。 [源码](oulu_focused_grd_boundary/study.py) · [真实读数](oulu_focused_grd_boundary/receipt.json)

Oulu OR 的 AIS 静态尺寸及天线偏置，精细岸线几何和同日上午两个 SCL 实测瓦片可复算。 [数据与程序](oulu_eb0c_or102_hull_geometry/RESULT_ZH.md)

OR/102 实读三个原对象并逐项核对 SHA-256、真实双时钟地理与相同波形的同频、错频控制。 [窗口和复验](oulu_eb0c_ais_native_support/RESULT_ZH.md)

Oulu 2015 港图与 2020 市政正射的六个岸角配准与留一误差已复算，保留历史岸段、方向和科学读窗先验。 [位置核验](oulu_eb0c_berth_georeference/RESULT_ZH.md)

Oulu 两组 64×1116 的真实频距、两档初始/精细岸线和两种报位时钟均已复算。普通目录字段封装差异与科学值分开核对。 [实读](oulu_eb0c_berth_native_windows/RESULT_ZH.md) · [大学 AIS 匿名聚合](oulu_eb0c_ais_berth_reference/RESULT_ZH.md)

用固定 Natural Earth 水域与既有分组足迹复算 Oulu 两处代表点对旧 250 m / 岸退 350 m 海面口径。 [复算](oulu_eb0c_legacy_water_scope/RESULT_ZH.md)

原生二维频距谱四邻连通对两种保边际对照有合成回归；真实父名单与两次冻结结果逐字节复算。 [原谱和对照](west_native_rd_peak_connectivity/RESULT_ZH.md)

Oulu 官方 Portnet 两个日期区间查询、官方 VV/VH 突发多边形和 32 个连续原生 VV 样本已查证。 [读数及复现](oulu_eb0c_portnet_presence/RESULT_ZH.md)

MSSWD 两个发布包 903,602 B 有界目录读取、关联 145 个普通公开母景和同日 STAC 足迹复算。 [读取与筛选回执](msswd_native_clock_geo/RESULT_ZH.md)

四邻距复列、错时和错列对照在西非四次历史采集按同一父洪重新计算匹配。两次复跑的锁和结果逐字节一致。 [程序和回执](west_rd_flank_complex_prediction/RESULT_ZH.md)

Fira 两种包头时间、两个近时聚焦产品的 RAW 来源、64 脉冲局部回波及距离与频率控制可复算并离线验证。 [先验范围与结果](aegean_dd75_fira_native/RESULT_ZH.md)

Fira 母景公开气象逐平台、实际航运日表、岸机档案、光学范围与逐船目录均有可复算读取边界。 [匿名回执](aegean_dd75_independent_census_frontier/RESULT_ZH.md)

三幅 128×128 同次 RD／聚焦栅格的偏轴线搜索、旋转及横移对照、两种定位和作者多边形核验可逐字节复算。 [独立回执及代码](wake_axis_crosscheck/RESULT_ZH.md)

两组固定报警的 3×3 原生谱、独立对数二次邻点拟合、旧地面子点与同量反号对照均可复算，两个合成测试及两次波形完整回放已通过。 [实测与验证](baltic_44a7_fixed_alarm_subbin/RESULT_ZH.md)

圣托里尼原始包首时钟、公档多边形、科学块和 40 张相册头均有公开读取回执。 [同采集核查](aegean_dd75_santorini_civil_clock/RESULT_ZH.md)

复算 Klaipėda 同次 6 个 GeoTIFF 存储块、四条官方泊位线和双极化岸线连通对照。 [回执及核验](klaipeda_5996_focused_berth_reference/RESULT_ZH.md)

Klaipėda 四个原生 64 脉冲局部窗共实读 20 个科学对象。匿名回执、两种时钟、对象重用、直接距离相关及慢时 DFT 已核验。 [复算入口](klaipeda_5996_iw1_berth_echo/RESULT_ZH.md)

十月真实 60 m 子点按同距估计分支重投影，含等长度居中及 ±1 PRF 对照和合成回归。重复真实投影、封存、关联后，锁与匿名结果逐字节相等。 [实读与运行入口](october_subcell_window_gate/RESULT_ZH.md)

Klaipėda 公开港务查询、两种时区解释的同泊位到离夹逼、NASA CMR 双极化足迹及格但斯克天气均可复算。 [方法及回执](baltic_klaipeda_actual_port_clock/RESULT_ZH.md)

宽域预算用七份普通匿名结果逐项重算。塞图巴尔港实读原生回波及官方地方港口记录，并复核同轨旁片覆盖。 [预算复算](baltic_44a7_wide_candidate_budgets/RESULT_ZH.md) · [原生回波与港务时钟](setubal_f2a8_port_clock_boundary/RESULT_ZH.md)

从既有真实宽域账本复核 200 m 候选上限和固定报警预算，厘清原联合候选池与约 60 m 子格的适用范围，并核对西非纯 RD 和混合诊断的误报差距。 [成效核验](RD_EFFECTIVENESS_20261207_ZH.md)

从官方 ASF 实读 11 个 SLC 名义足迹，复算 OpenSAR 采集与地点隔离，并从匿名原有账本核 44A7 几何覆盖和统计口径。 [数据范围审计](west_rd_held_acquisition_and_location_audit/RESULT_ZH.md)

格但斯克公开相册的十个 JPEG 前缀、同日时钟及精确同次局部突发目录配对均实际读出。 [岸照时钟核证](gdansk_115f_shore_photo_clock/RESULT_ZH.md)

CAB1 两个读出都可复现，跨块后实际 64×47，另有当日 NOAA 报告、三个 SECMAR 记录字段和公开事故文档的独立位置核验。 [合并索引](manche_cab1_secmar_cross_chunk_support/RESULT_ZH.md) · [外部核查](manche_cab1_independent_exposure/RESULT_ZH.md)

CAB1 公开方向图、精轨、全组包头及第 22 组小范围 Zarr 复现波束核验，独立重读 JSON 一致。 [复现入口](manche_cab1_secmar_beam_support/RESULT_ZH.md)

CAB1 使用预定三处距离格的 五 个独立公共回波对象及直接计算，实际重跑逐字节相同。 [协议及实测](manche_cab1_secmar_event_columns/RESULT_ZH.md)

CAB1 两组包头、真实精轨和生产标定复算三个静态事件点，与已读窗的距离覆盖关系可独立验算。 [地理计算与回执](manche_cab1_secmar_point_geometry/RESULT_ZH.md)

法国公开 SECMAR 的事件位置时间与官方聚焦突发目录取得联合回执，并在两个真实距压窗对照直接相关和 DFT。 [回波与复算](manche_cab1_secmar_operational_raw_join/RESULT_ZH.md)

事前归档的 NOSDRA 要素按发行时间、事件位置和真实搜索覆盖复核，保存匿名计数及独立公开查询。 [复算和证据边界](west_predated_facility_nosdra_coverage/RESULT_ZH.md)

两处先于采集的航海固定物，按海面实际支持和同一次 VH 实测波形复核。重建锁表与历史逐角色记录均逐字节复现。 [协议及源码](west_chart_asof_current_gate/RESULT_ZH.md)

特隆赫姆相机压缩档前缀的帧解码、时间戳与现有真回波母景目录配对。 [采集时钟核查](trondheim_mut_native_clock_admission/RESULT_ZH.md)

美国新增三个同期闸区聚焦产品的八段公开字节解码和 25×25 窗跨块核验。 [科学瓦片与计数](usace_gulf_florida_grd_lock_tiles/RESULT_ZH.md)

234 个 USACE 闸点与 145 个原始母景配对、三次同期过闸与 NOAA 目标日访问，以及 Valencia 两个匿名科学瓦片实读。 [船闸复算](usace_gulf_florida_independent_lock_native_join/RESULT_ZH.md) · [聚焦幅度复算](portia_valencia_public_grd_tiles/RESULT_ZH.md)

64 实际脉冲的双半窗峰漂移脚本、内圈错序与远轨及固定背景对照，七月冻结及晚日两次真波形复跑匹配。 [协议与核验](west_local_peak_drift_control/RESULT_ZH.md)

Valencia 七景和 11 个局部突发的覆盖与公开访问核证；以独立合成反例重算两半谱峰、相位频心与近距背景漂移的歧义。 [突发核证及回执](portia_valencia_all_iw_sources/RESULT_ZH.md) · [合成复算](west_rd_reciprocal_peak_phase_evidence/synthetic_receipt.json)

Ballard 同一物理采集的双极化真实 TIFF 瓦片按小范围解码，另附 NOAA 官方正确日档目录及公开摄像实读回执。 [聚焦数据与核算代码](ballard_lock_coincident_grd_tiles/RESULT_ZH.md) · [时间与公开观测范围](ballard_lock_independent_visibility/RESULT_ZH.md)

同频谱峰与半 PRF 对照实际使用相同 VH 读数。合成对照、七月锁、晚日记录和两次重跑的逐字节结果随报告可查。 [原生波形回放](west_native_flank_spectral_specificity/RESULT_ZH.md) · [复跑校验](west_native_flank_spectral_specificity/verification.json)

USACE 官方过闸实录、ASF 与 CDSE 同批目录及匿名范围访问，另读 Valencia 三个声学基准的窗口标签和镜像阳性对照。 [船闸实录](ballard_lock_operational_native_candidate/RESULT_ZH.md) · [声学标注同期](portia_valencia_public_raw_admission/RESULT_ZH.md)

纯 RD 剩余非船身份来源和间接证据由七份现有普通聚合独立上下界核算，两次运行逐字节相同。 [源及核算](west_rd_confirmed_nonship_evidence_bounds/RESULT_ZH.md)

三地民用独立观测的 145 景预筛，泰晤士两次 Range CRC 核验，另用 NASA CMR 正式四角复核 Solent 粗候选。 [来源、查询与回执](civil_lidar_rfinject_admission/RESULT_ZH.md)

纯 RD 分支窗长锁定、历史两日逐条匹配与独立波形重跑，SHA-256 一致。逐秒导航和挪威同期记录保留查询及聚合验算。 [原生重跑](west_branch_specific_native_apertures/verification.json) · [预算核算](west_branch_specific_native_apertures/aggregate_check.json) · [加拿大预筛](amundsen_second_navigation_iw_roster/RESULT_ZH.md) · [挪威精筛](norway_2bcb_ices_norvts_independent_join/RESULT_ZH.md)

Hovden 同次实测 VV 与 VH 校准、独立水陆格和相邻风场固定控制。 [公开科学读数](norway_2bcb_hovden_focused_controls/RESULT_ZH.md)

挪威 2BCB 历史函数修复和前后实际 GeoTIFF 块核验，Lillevik 另有公开原始回波及档案照核验。 [独立回归](norway_2bcb_hovden_focused_controls/HEIGHT_CORRECTION_ZH.md) · [照片与第 21 组](norway_2bcb_lillevik_camera_native_join/RESULT_ZH.md)

挪威 VMS 两次完整读取、夹逼模型与留中点误差；澳洲新独立船载导航和原像元对照。 [回执与复跑](norway_2bcb_vms_bracket_geometry/RESULT_ZH.md) · [像元查核](csiro_hobart_additional_ownship/RESULT_ZH.md)

挪威 VMS 全年 ZIP 内存复算、几何和时钟匿名聚合，以及 Hovden 航海通告三年代独立读数。 [实读与核验](norway_2bcb_vms_native_join/RESULT_ZH.md) · [固定控制来源](norway_2bcb_hovden_fixed_aids/RESULT_ZH.md)

挪威站定位的两次公开真回波复读和海上历史航标，以及澳洲另两次独立 GPS 的聚焦控制。 [原生窗口与参数](norway_2bcb_love_surface_geometry/RESULT_ZH.md) · [聚焦像元及控制](csiro_cross_take_focused_control/RESULT_ZH.md)

CSIRO 民用航次两种采样间隔、实际同窗、局部聚焦原像元及标准 RAW 请求回执。 [公开复算](csiro_public_ownship_iw_admission/RESULT_ZH.md)

2BCB 的第 12 组距压和实际 RD 算法对直接卷积核验，另有两个官方声学的近时访问记录。 [重算入口](norway_2bcb_love_acoustic_admission/RESULT_ZH.md)

欧洲三艘科研船 21 张 PANGAEA 同期位置表及 Pelagia 站位聚合，21/21 离线验算。 [可复算记录](pangaea_large_research_vessel_native_join/RESULT_ZH.md)

原双侧和峰门的同母波形连续脉冲截短与 44 项复核。 [检查与复算](west_pooled_ridge_nested_aperture/RESULT_ZH.md)

三套公开资料的官方成像身份重建与地理及日期约束，匿名回执另经离线重核。 [聚合与脚本](dartis_macvi_acquisition_label_join/RESULT_ZH.md)

巴斯海峡官方当月元数据、5A44 名义足迹和同期同批次聚焦影像阳性对照。 [实际范围读数](amsa_bass_strait_subarea_admission/RESULT_ZH.md)

西非同侧近轨与反向控制三项数值测试、冻结点二次复跑。 [脚本与复算](west_directional_flank_holdout/RESULT_ZH.md)

岸基 HAXR 档实读与 15 件候选母景精确足迹。 [查询复现](haxr_utc_native_iw_admission/RESULT_ZH.md)

澳大利亚 AMSA 完整月份类型及时间列的稀疏读取，按实际查询锚点和名义母景全幅聚合。 [列预算与复算](aodn_amsa_australasia_iw_admission/RESULT_ZH.md)

补录精确大学覆盖和 CEDA 目录试读，以及瑞典官方完整月表聚合。 [Piraeus](harbor_piraeus_public_raw_catalogue/RESULT_ZH.md) · [SHARK](smhi_ship_sample_native_join/RESULT_ZH.md)

原生 RD 双侧模板的七月锁、完整历史回放和三次早期名册支持复核。[脚本和双次复跑回执](west_adaptive_two_flank_transfer/RESULT_ZH.md)

比雷埃夫斯两景的 ASF SLC 突发目录、相邻 RAW 访问和全月 AIS 完整重算。 [程序与 CRC 回执](harbor_piraeus_burst_pairing/RESULT_ZH.md)

丹麦 44A7 跨来源公开光学查核和同次试阅一致性。 [查询及验算](baltic_44a7_independent_optical_support/RESULT_ZH.md)

西非三景与两景采购消融已完成，通过三项数值测试和 36 组匿名账本独立核对。 [运行入口](west_mixed_three_look_replay/RESULT_ZH.md)

拉布拉多联邦航空档实际目录与历史缩略图核查。 [复算脚本与读取账本](labrador_eodms_aerial_admission/RESULT_ZH.md)

独立现场泊位运动工作簿与西班牙港口 92 个公开原始目录按 UTC 和马德里时钟复算，保留三种每小时区间约定及实际匿名读取状态。 [程序与回执](langosteira_moored_ship_raw_admission/RESULT_ZH.md)

南非 SARmaps 下载档、交互点数据及 25 个源产品范围同时实际读取和核对，历史图面记录均沉淀匿名聚合。 [入场复算](sarmaps_za_mode_admission/RESULT_ZH.md)

沉船约略点按原海面格取同支持比较，复读六幅公开 VH 的真实 GeoTIFF 瓦片，三组同轨对照及600 m 位移，双进程回执逐字节一致。 [实读和复算](west_ukho_wreck_1406_measured_echo/RESULT_ZH.md)

复现最强历史混合点后，公开 ETOPO2022 四片高程实读 2,921,852 B，对全部残余报警按高程和油气设施分层，保留同覆盖东西偏移和正式面积状态。英国航海通告单独保存公开源和实际水格窗口。 [双重复算](west_mixed_bathymetry_recheck/RESULT_ZH.md) · [航海通告范围](west_ukho_wreck_1406_admission/RESULT_ZH.md)

公开世界银行 Light Every Night 同时段名义覆盖的原生 GeoTIFF 瓦片按字节解码，联合质量位读出昼夜状态，保存聚合及文件范围回执。 [方法与记录](viirs_public_nightlight_pixel_followup/RESULT_ZH.md)

43 个 RFInject 涉海母景与三个 VIIRS DNB 定位集合的官方范围和时刻复查保留 109 次逐源回执、三套正负对照及两处名义交会。 [复现入口](rfinject_viirs_dnb_nominal_admission/RESULT_ZH.md)

原强纯 RD 点的实测连续／交错等计数脉冲删样、非相干功率与原分对照已执行。两晚日波形 481／603 复现旧支持；独立进程的锁和聚合逐字节一致。 [协议、程序与回执](west_rd_pulse_block_rejection/RESULT_ZH.md)

公开 ALOS‑2 ScanSAR 与 43 个 RFInject 母景的范围和时钟复算，保留已知相交、任务前空窗、逐景响应及状态。 [目录实现与回执](rfinject_alos2_scansar_joint_admission/RESULT_ZH.md)

定量复测实际提议中心的跨半窗斜距偏移。五个早期母采集只锁定分数阈值，四个后期历史母采集只评估已有提议的共同支持。复算锁与结果逐字节一致。 [读分程序、锁和复核](native_rd_cross_half_recenter/RESULT_ZH.md)

JRC 船长量测的五个精确起始秒、官方同次 RAW 尾号和匿名范围请求结果已记录。 [逐景跟踪](jrc_ais_size_raw_screen/RESULT_ZH.md)

用普通训练 VH 参考做十母景留出锁定，再在作者两次公开验证采集复算三段 40 脉冲、多普勒环形对齐以及亮度／反号／不对齐／平均比较。独立两轮回执逐字节一致。 [协议、实现、复验](rd_disjoint_spectral_rank/RESULT_ZH.md)

从大贝尔特 DTU 同日发布档案按区间实读 17,491 个中心目录成员并 CRC 验证相关标签。重新核实 01CF 两极化各三件 DAT 请求状态。 [程序与回执](great_belt_01cf_dual_camera_admission/RESULT_ZH.md)

公开 OpenSAR Insight train／val 由精确 206 范围读入，保存复数 FFT、逆变换、同名缓存指纹、311 份名义锚定与分波束身份排序的可复算汇总。两份回执经独立联网读取和计算逐字节验证。 [协议与实测](opensar_public_signal_prefix/RESULT_ZH.md) · [XML 坐标核查](opensar_val_coordinate_audit/RESULT_ZH.md) · [ISS 同期目录](rfinject_iss_hsi_catalogue_join/RESULT_ZH.md)

固定版本复核全量 OpenSAR Insight XML、人工可见性清单、测试 SLC 与原始候选、名义海面及作者裁片归档前缀。独立复算全部结构化结论一致，九项原始目录正文指纹变动单独记录。 [程序、回执与复算记录](opensar_full_split_end_to_end_admission/RESULT_ZH.md)

新增了作者公开标注档案与 RFInject 的精确时空查询和发行格式筛选。 [HRSID 实读](hrs_ship_label_provenance/RESULT_ZH.md) · [光学整幅及船迹](spacenet6_ueikap_rfinject_admission/RESULT_ZH.md) · [GPS 全量核对](rfinject_public_maritime_annotation_metadata/RESULT_ZH.md) · [ESA 表 A1 复算](esa_s1cd_uncompressed_mode_admission/RESULT_ZH.md)

`finland_eb0c_fixed_aid_alerts/study.py` 在实际重读原两个组回波与复现匿名报警后，读取芬兰官方 WFS，逐格验证原位及对称同窗位置的固定航标对应。 [历史筛选和复算](finland_eb0c_fixed_aid_alerts/RESULT_ZH.md)

`rfinject_goes16_optical_clock/probe.py` 区间复读两次采集的独立天气和红光背景。`long_beach_feb02_fixed_alarm_chart_join/study.py` 复现原锁定 X 波段 CPHD 三臂、对照历史海图，`gec.py` 限量复读同次聚焦测量。 [GOES 范围读](rfinject_goes16_optical_clock/RESULT_ZH.md) · [长滩同阈点](long_beach_feb02_fixed_alarm_chart_join/RESULT_ZH.md)

`baltic_5996_false_alarm_certification_frontier/study.py` 复查官方 ASF 与 EEZ 几何、遍历同模式附加段并重算六条未决告警条件下的工程面积上界。 [回执与离线核查](baltic_5996_false_alarm_certification_frontier/RESULT_ZH.md)

`fixed_echo_spatial_phase_transfer/study.py` 重读 3244 和 3AED 的 50 个固定公开回波对象，固定校准并检验另一采集的相位与等容量对照。 [锁、复验及适用范围](fixed_echo_spatial_phase_transfer/RESULT_ZH.md)

`west_mixed133_two_key_gate_bounds/bounds.py` 重算设施内原位及反射对照的整数字段边界。`baltic_44a7_opera_weather/probe.py` 复读同期 ODIM 合成，`baltic_44a7_dea_fixed_register/verify.py` 检查固定物登记的距离、日期与范围。 [双证据](west_mixed133_two_key_gate_bounds/RESULT_ZH.md) · [时间窗口](baltic_44a7_opera_weather/RESULT_ZH.md) · [固定物](baltic_44a7_dea_fixed_register/RESULT_ZH.md)

`baltic_44a7_focus_window_detector/study.py` 用原真实回波和公开 AIS 日档回放原窗、近时窗及反向窗。三份匿名摘要由几何锁到报警汇总逐级关联，并复现整组既有原始告警摘要。 [命令、分母和结果](baltic_44a7_focus_window_detector/RESULT_ZH.md)

`baltic_44a7_focus_retimed_geometry/study.py` 复算两时钟与三指向的 64 脉冲窗。`baltic_a86f_e717_archive_admission/verify.py` 离线核验匿名档案回执。`west_september_car_cmems_archive/screen_maritime_archive.py` 核验独立历史日期和官方目录对照。 [丹麦几何](baltic_44a7_focus_retimed_geometry/RESULT_ZH.md) · [匿名入口](baltic_a86f_e717_archive_admission/RESULT_ZH.md) · [西非历史](west_september_car_cmems_archive/RESULT_ZH.md)

`baltic_44a7_measured_focused_lineage/study.py` 复读官方民用注记、manifest、burst 目录和已核实离线像元，重建原 250 m 水格与固定的 64 脉冲选窗。 [分层交集](baltic_44a7_measured_focused_lineage/RESULT_ZH.md)

`west_september_unknown_external_intake/september_reference.py` 复算普通已测面积并限量核查九月同次外部来源，保留真实日期和角色。 [范围与文件](west_september_unknown_external_intake/RESULT_ZH.md)

`annaba_473c_optical_water_context/scene_context.py` 重读旧两个公开光学窗并在内存核对相对固定岸界，输出分景叠加摘要和距离量化。 [核验方法](annaba_473c_optical_water_context/RESULT_ZH.md)

`annaba_473c_peak_focused_transfer/study.py` 在内存重建两个已验证错频事件的静止解，并以同次 VV／VH 原生图块和九个旧水面位置测量，公开复读字节相同。 [聚焦转移对照](annaba_473c_peak_focused_transfer/RESULT_ZH.md)

`44a7_socat_civil_utc/probe.py` 从公开 NOAA SOCAT 时间空间限量查与原生母景可能同期的民用科学船载和固定观测，`verify.py` 核对实际范围。 [工作记录](44a7_socat_civil_utc/RESULT_ZH.md)

`west_mixed133_overlap_counterfactual/typed_overlap.py` 从已复算匿名角色和同支撑门计算补集，不读候选坐标，输出记录精确值与有界剩余量。 [可复算汇总](west_mixed133_overlap_counterfactual/RESULT_ZH.md)

`baltic_44a7_professional_adjudication_dry_run/dry_run.py` 核验只读资料库、不携带个人坐标的合成匹配、以及既有模型试阅的资格边界。 [本轮回执](baltic_44a7_professional_adjudication_dry_run/RESULT_ZH.md)

`annaba_473c_residual_peak_geolocation/study.py` 从实际公开脉冲时钟与同次轨道反算两处已验证的偏频事件，独立重读摘要一致，原始样本和反算坐标不落盘。 [约束和结果](annaba_473c_residual_peak_geolocation/RESULT_ZH.md)

`annaba_473c_external_maritime_clock/probe.py` 实读民用海岸照片元数据、港口日表、独立漂流和验潮目录，`verify.py` 核对不同覆盖细则。 [来源与复算](annaba_473c_external_maritime_clock/RESULT_ZH.md)

`ivision_archive_source_provenance/probe.py` 限量重读 RAR5 快速目录、物理间隔及可核源图头，按 CRC 和公开来源承诺，不持久化临时交付链接。 [匿名复现](ivision_archive_source_provenance/RESULT_ZH.md)

`reverse_0315161_false_alarm_audit/verify_2025_and_area.py` 从 NOAA 限量读七段、确认原始过境的真实时空边界，并复算既有误报面积。 [复现记录](reverse_0315161_false_alarm_audit/RESULT_ZH.md)

`annaba_473c_native_wrong_bin_repeat/study.py` 在一组公开真实回波用中央窗定峰、两个不重合脉冲窗读冻结索引，用前序细网格读数和独立公开重复做校验。 [实现与范围](annaba_473c_native_wrong_bin_repeat/RESULT_ZH.md)

`noaa_0315137_8693_science_clock/screen_science_gps.py` 从 NOAA 逐文件用有限范围定位真实时钟，查原生同窗名义足迹和反向 Sentinel-1 公开目录。 [复算与范围](noaa_0315137_8693_science_clock/RESULT_ZH.md)

`embed2scale_rfinject_annotation_join/probe.py` 限量读取作者三份固定表，对 291,450 对地理和采集时钟做匹配，核查替代日期但只留匿名聚合。 [核查结果](embed2scale_rfinject_annotation_join/RESULT_ZH.md)

`annaba_473c_dualpol_grd/measure.py` 从同次公开 VH 读取等支撑聚焦窗口，对齐旧 VV 掩膜及原生 RD 地面中心，验收脚本复查原数值。 [结果与范围](annaba_473c_dualpol_grd/RESULT_ZH.md)

`annaba_473c_native_aperture_control/study.py` 用两个发射时钟、固定原三个中心和等物理频率网格，独立读 36 个公开对象，复现 64 脉冲并增加 128／256 与等脉冲非相干控制。 [方案和执行](annaba_473c_native_aperture_control/RESULT_ZH.md)

`ls_ssdd_gibraltar_institutional_routes/probe.py` 按同次 RAW 精确身份限量核查官方目录、实际原始对象响应和原 xView3 路径。 [公开请求回执](ls_ssdd_gibraltar_institutional_routes/RESULT_ZH.md)

`annaba_473c_native_jetty_controls/study.py` 读取 473C 原始回波并复查发射时钟、同次轨道、真实距离支持及两处历史固定物邻域。用直接内积与独立公开复读核验。 [方案与实现](annaba_473c_native_jetty_controls/RESULT_ZH.md)

`annaba_473c_grd_fixed_check/measure.py` 限量读取同次 VV TIFF 与完整注记，利用独立历史光学中心和九个等支撑海侧对照复查局部振幅。 [复算和证据](annaba_473c_grd_fixed_check/RESULT_ZH.md)

`dssdd_equal_calibration_20261207/equal_control_compare.py` 用完全相同的轨道、校准数据和既有留验参考中心重建两种几何。第二个脚本查询三个 NASA RAW 对应的六个公开桶前缀。 [复算与证据范围](dssdd_equal_calibration_20261207/RESULT_ZH.md)

`annaba_473c_historical_fixed_reference/probe.py` 限量读取 473C 同次目录、真实光学 COG 小窗和官方聚焦源文件头，`verify.py` 核对人工固定结构标记与范围。 [复算和口径](annaba_473c_historical_fixed_reference/RESULT_ZH.md)

`baltic_5996_fixed_alarm_phase_split/study.py` 对原 40.70 MB 公开回波做两时钟和同一固定高分峰的拆窗复读。匿名锁、特征和分项均逐字节复现。 [拆窗实验](baltic_5996_fixed_alarm_phase_split/RESULT_ZH.md)

`sarfish_ossdd_full_scope/probe.py` 复读作者对应表与 ZIP64 压缩目录，按平台、绝对轨道、datatake、相交时段校验三分区。 [完整准入核对](sarfish_ossdd_full_scope/RESULT_ZH.md)

`dssdd_third_geo_control/orbit_control_check.py` 用公开精轨和同次小窗重建局部对应，`common_holdout.py` 按固定边界阶跃和独立裁片检验。所有作者船框排除。 [取数与复算范围](dssdd_third_geo_control/RESULT_ZH.md)

`rfinject_danish_additional_clock/probe.py`、`check_published_survey_utc.py` 与 `verify.py` 从公开航空记录复核 17 件目录候选和两份明确 UTC 工作簿，保存匿名时间上下界及字节摘要。 [复读口径](rfinject_danish_additional_clock/RESULT_ZH.md)

`baltic_44a7_focus_shift_control/study.py` 从已许可公开输入重建 101 条固定报警，读 AIS 前锁 75／150 m 的纯聚焦成对共同支持特征，与两个 600 m 等机会对照比较。单元测试与独立公开复读均通过。 [复现结果](baltic_44a7_focus_shift_control/RESULT_ZH.md)

`splash_nonais_reference/probe.py` 从官方公开目录、GRIIDC 逐文件档案及其内嵌时钟复核墨西哥湾独立船载雷达分支，记录两个公开 Level-0 区间探测。 [复读和范围](splash_nonais_reference/RESULT_ZH.md)

`dssdd_crop_geo_tiepoints/experimental_match.py` 与 `refine.py` 读取同次公开小窗及 DSSDD 原作者裁片，以双极化、遮盖船框和异地留验复现两处局部配准。 [复算入口和范围](dssdd_crop_geo_tiepoints/RESULT_ZH.md)

`rfinject_danish_digital_ecology_aerial/verify.py` 核 41 个真实飞行日期、两套原始产品目录与公开 128 份 GPS 时钟附件，只有日期范围的候选不计为同期影像。 [公开航测复核](rfinject_danish_digital_ecology_aerial/RESULT_ZH.md)

丹麦固定原生报警的双极化聚焦反差从公开源完全独立复读。两个聚焦产品相同字节范围和原 117 块回波均复现，方案、测量与关联回执逐字节一致。 [独立核验](baltic_44a7_focused_alarm_audit/verification.json)

`baltic_44a7_offline_blind_review/prepare.py` 以原波段测量字节和发布者 LUT 重建掩膜及汇总。两套盲审数据的签发与完整性核验在本地，未同步影像。 [准备和操作](baltic_44a7_offline_blind_review/RESULT_ZH.md)

`dssdd_crop_geometry/check_crop_geometry.py` 从作者固定版本逐像素核实两阶段裁剪步幅和错轴控制，独立查询同次 RTC 读取及原 burst 注记访问结果。 [相对坐标与官方源](dssdd_crop_geometry/RESULT_ZH.md)

`baltic_44a7_focused_alarm_audit/study.py` 实读同一官方 103D／E717 的 25,740,958 B，核对原 TIFF 摘要及原 原生定位文件后，在读 AIS 前固定反差收据。 [聚焦支撑复现](baltic_44a7_focused_alarm_audit/RESULT_ZH.md)

丹麦固定报警的双极化聚焦反差诊断先锁定 101 条原报警、统一环背景和 ±150 m 同形对照，再读取官方 AIS 做分项。 [预登记](baltic_44a7_focused_alarm_audit/PROTOCOL_ZH.md)

`sar_ship_public_source_lineage/dssdd_acquisition_join.py` 按作者固定版 XML 恢复完整 SLC 键，并核实三件同次原始产品、轮廓交集和实际匿名状态。 [可复查回执](sar_ship_public_source_lineage/dssdd_acquisition_join.json)

`baltic_44a7_paired_reader_pilot/triad.py` 第二次复现 117 块回波和原 AIS 结果，并排除只在两两分配中成立的不同报位—报警组合。 [三方回执](baltic_44a7_paired_reader_pilot/triad.json)

丹麦双读者试点保存两份本地标记表的哈希，以及匿名位置对照。实读 117 个原始回波对象后复现原定位锁及评分，未发布逐对象坐标。 [试阅与原生复算](baltic_44a7_paired_reader_pilot/RESULT_ZH.md)

丹麦聚焦图双读者技术试点已锁定 20 个格号、同源 50／100 m 视觉一致性及 120／200／240 m 的固定原生和 AIS 空间诊断。独立模型阅读与正式人类真值分开登记。 [试点协议](baltic_44a7_paired_reader_pilot/PROTOCOL_ZH.md)

丹麦两幅聚焦图逐像元对比官方注记零多普勒时刻与原始脉冲包时标，完整范围的像元空间覆盖和时间相交分别报告。 [时标核验](baltic_44a7_focused_blind_corpus/time_scope.json)

`baltic_44a7_focused_blind_corpus` 仅按固定实际扫描海面的网格生成双极化盲审底图，两切片实读 25,740,958 B，预览和空白读者表留在本地。 [复现入口](baltic_44a7_focused_blind_corpus/RESULT_ZH.md)

`rfinject_geodes_venus_and_planet_tanager/verify.py` 复核 CNES 实拍时钟筛选、Tanager 单项记录及八个 AGEA 公共航片目录项。未验证的 PRISMA 与 GUGiK 匿名入口保留未评分。 [公共目录复算](rfinject_geodes_venus_and_planet_tanager/RESULT_ZH.md)

ICES 旧站和当前站均按完整 ASF 多边形复核，旧站 13698 位于 5996 第 31 组外约 0.636 km，实读 HDF5 的 13703 在外约 2.406 km。登记已核正式启停日期。 [站号与空间复核](baltic_independent_ices_noise/RESULT_ZH.md)

丹麦 44A7 联合重定位第二次实际读取全部旧波形及官方日档，同一三份几何、定位及关联匿名文件逐字节一致。 [两次读出核验](baltic_44a7_two_group_native_location/verification.json)

`baltic_independent_ices_noise/probe.py` 从官方月档重建 22 个站点与原始时间对照，记录起／中／终三种时间戳口径和现行站点版本。 [匿名回执](baltic_independent_ices_noise/results.json)

`baltic_44a7_two_group_native_location/study.py` 在第 1、4 组合计重取 117 个公开对象，先复核原组 1 地理摘要和原联合报警，再按两个既有定位法冻结结果并读取独立 AIS。 [定位与计数回执](baltic_44a7_two_group_native_location/RESULT_ZH.md)

`esa_mpc_raw_samples_admission/probe.py` 从发布者 ZIP 有界验证官方样例双极化数据包。`orthogonal.py` 复查 15,161 行 OSSDD 元数据、原 41 个产品及项目实际源划分的共同项。 [数据版本回执](esa_mpc_raw_samples_admission/RESULT_ZH.md)

丹麦 44A7 单侧源原生距压旁瓣对照第二次从公开源复读 117 个对象，几何锁、匿名报警和稀疏 AIS 配对三个回执逐字节相同。 [独立复算](baltic_44a7_chirp_sidelobe_control/verification.json)

`baltic_44a7_chirp_sidelobe_control/study.py OCEAN_GEOJSON OFFICIAL_DMA_ZIP` 复读两组固定波形和同一公开 AIS 日档。初次分组摘要失败的读前锁、修正后首跑及 3／6 dB 原门均保留。 [旁瓣实测](baltic_44a7_chirp_sidelobe_control/RESULT_ZH.md)

`rfinject_adriatic_crossband_and_human_labels/verify.py` 核验三景九个实采时窗、实际产品与计划区分、公开船舶资料及两份回执 SHA。 [结果及复现](rfinject_adriatic_crossband_and_human_labels/RESULT_ZH.md)

Ancona 两次年度档案连接中断之后，`ancona_e642_paired_transport_replay/replay.py` 成功从原正式站点重取七段，校验各段与原 7z 成员 SHA，再按原几何锁完成六次围定回波对象读取。 [完整成功回执](ancona_e642_paired_transport_replay/verification.json)

`rfinject_terrasar_noaa_flight_admission/verify.py` 核验 DLR 145 个时空查询、NGS 航摄日期与五个 NOAA InPort 地理外框的对接。独立实测水面保持未评分。 [目录回执](rfinject_terrasar_noaa_flight_admission/receipt_final.json)

两次公开重读波罗的海 5996 的两个 AUX_INS 重发版、两份清单和三个目录查询，逐字节复现聚合。长滩 NOAA 航图和两版 USCG PDF 的位置审核也独立重算。 [生产版本回执](baltic_5996_aux_ins_archive_check/verification.json) · [航标回执](long_beach_independent_chart_scope/verification.json)

`ancona_e642_public_echo_replay/replay.py` 在原年度 AIS 档案传输两次中断后，使用公开对象大小序列和原包头时标识别唯一回波窗。两次独立网络读取字节摘要一致，配对反差未复读。 [公开波形复算](ancona_e642_public_echo_replay/RESULT_ZH.md)

Ancona 单水面对照实测保留首次回波结果和读前锁。两次独立复读均因公开年度 AIS 档案区间传输连接重置，在回波读取前终止。 [独立复读回执](ancona_e642_native_tight_window/paired_verification_status.json)

[公开光学目录核查](rfinject_new_optical_flightline_admission/RESULT_ZH.md)登记 526 条成功、10 组正反控制。重复的 381 条科学查询结果相同，其中 236 条原响应相同，NASA 145 条的动态 feed 时间另计。

[Ancona 钟差和实际 ITU 船台记录](ancona_reference_clock_support/RESULT_ZH.md)以独立年度 7z 网络读件和归档解码复现，匹配字段、设备无采集日时钟证明。

[全谱早期固定门复算](west_early_full_spectrum_guard/RESULT_ZH.md)验证了相同早期名册、实测孔径、原峰门与全谱门分项。两次逐字节相同。

[全谱和已有峰读数的同名单回放](west_adaptive_full_spectrum_guard/RESULT_ZH.md)独立实测重建并逐字节复核七月锁、晚日聚合、删量对照及并交集计费。

[Ancona 五秒和十秒窗口](ancona_e642_terrestrial_ais/TIGHT_WINDOWS_ZH.md)独立第四次网络读取和流式解码复现 0／1／1／2 个突发报位的紧时钟敏感性。

[Ancona 实际陆基位置上报](ancona_e642_terrestrial_ais/RESULT_ZH.md)两次完整独立范围请求及 2022 年 SQL 流式解码的结果逐字节一致。用独立包头对齐 37 个官方突发。

[独立港区档案与原始回波准入](nonais_harbor_archive_admission/RESULT_ZH.md)保存受限前缀、官方 STAC/CMR 查询、匿名响应和独立网络重复的可比回执。

[实测包头时钟的子窗频率](october_quarter_residual_resolution/RESULT_ZH.md)保存 14 艘／16 接触的非均匀 DFT 聚合、静止与速度对照、三个合成检查及独立逐字节复现。

[三个早期母采集迁移](west_early_native_guard_ridge/RESULT_ZH.md)按发布的 .70／.80 阈重新实读 196 个已定位窗，锁及聚合由独立过程逐字节复验。临时依赖已清理。

[实测侧轨预测门](west_adaptive_guard_ridge_prediction/RESULT_ZH.md)复现 33 列自适应支持与七月锁，独立重读后锁与匿名结果逐字节相同。已登记三个早期母采集原样迁移与十月残余频率试验。

[双期保留报警和公开水路档案](west_retained_public_nonship_admission/RESULT_ZH.md)复算了历史父名单、20 m 实际掩膜交集、位置平移对照及现有民用水路资料。 [希腊及 Sentinel 目录二次网络读取](rbad_eopf_independent_admission/verification.json)保存出入场复核结果。

[港口多传感器档案核查](rbad_eopf_independent_admission/RESULT_ZH.md)保存 ZIP64 实测中心目录、七项 CRC 合格的日期摘要、EOPF 目录和 GTFS 清单，回执只含公开源摘要。

[103 等效轮有序蒸馏](native_rd_range_order_control_103/RESULT_ZH.md)复用五个拟合母采集、四个历史留出和三个配对种子。两项预算测试通过，独立重训核对锁和匿名结果字节。

[稳健复中心回放](west_adaptive_complex_robust_location/RESULT_ZH.md)复用候选及实测孔径校验，比较复平均、径向截尾与 Huber。独立重读后锁与晚日聚合逐字节一致。

[103 等效轮重训](west_rd_equal_103_epochs/RESULT_ZH.md)在原数据、采样及开发锁点上独立复跑，锁与历史聚合逐字节相同；两项步数测试通过。

[公开 ESA 学生的训练记录复算](esa_opensar_student_training_trace/RESULT_ZH.md)读取固定版公开权重的标量统计，核验 300 上限、103 末轮、73 选点及名义步数的条件。四项项目训练预算单元测试通过。

[格丁尼亚 115F 泊位](gdynia_115f_cruise_call_native/RESULT_ZH.md)保存精确原始组、现场旁证范围、距偏移与水面对照、独立原始块复读和动态公共接口摘要。

[剩余报警覆盖](west_retained_alarm_audit/RESULT_ZH.md)逐字节核验七月与晚日的真实宽窗、五档匹配和固定船身份的理想移除。无逐对象清单、波形或模型文件。

[NOAA 民船船载热盐位置](sumd_civil_trajectory_admission/RESULT_ZH.md)保存公开目录、船位角色聚合、GOSUD 原来源替代、插值误差和精确名义几何，与宽时及实际搜索格的不确定性分开。

[爱尔兰 D3C7 波况与原生 RD](ireland_d3c7_wave_buoy_native/RESULT_ZH.md)核对预锁站位、来源时间、实际回波与独立重读，保留 AMETS B 公布站位互相不一致的地面证据。

[错时护带向三个早期采集迁移](west_quarter_early_transport/RESULT_ZH.md)无重新拟合或选阈。基于既有独立于错时门选择的名册重建 183 个实测窗，固定锁和汇总在二次实际回波复算中逐字节一致。

[威尔士两处名义浮标站](wales_82c1_wavenet_native_control/RESULT_ZH.md)保存回波前几何计划，两次独立匿名读的实际波形摘要一致，并区分 NASA CMR 动态 HTTP 字节附随变化与稳定的官方几何、身份和时钟字段。

[对称侧带](west_rd_mirror_product/RESULT_ZH.md)保留真实、换偏移、幅度、反差四臂的独立复跑，以及固定支持与同删比较。[漂流参照](svp_argo_native_reference_admission/RESULT_ZH.md)保留两个官方数据源的有界查询与访问阳性核验。

[双侧护带与错时](west_quarter_splitguard_consensus/RESULT_ZH.md)重放同样的 64×17 原窗口，两个聚合逐字节复核，同时复现此前四时块的两份锁与结果。

[300 等效轮蒸馏预热](native_rd_distillation_warmup/RESULT_ZH.md)保留前 30 轮的损失权重调度、固定权重对照摘要、两项单元测试和五母采集折外校准。两预热臂独立复训后的锁与匿名汇总逐字节一致，临时队列已清理。


[Cardiff 近泊位公开回波](cardiff_82c1_berth_witness/RESULT_ZH.md)保存源时钟、距压实测、保护对照和重新读取的回执摘要。



[四时块与长短窗条件保护](west_guard_block_long_protection/RESULT_ZH.md)逐字节核对底层四时块、早期锁与晚日匿名回放及等补数对照。



[四时块护带变化](west_quarter_guard_exchange/RESULT_ZH.md)保留七月阈值、错块和等量对照、角色变化、定向测试及锁与结果逐字节独立复算。



[NOAA OMAO 逐秒自主导航](noaa_daily_gga_public_iw_admission/RESULT_ZH.md)保留完整时窗、前移对照、限定读取字节与匿名空间排除。



[128 脉冲固定护带](west_long_aperture_physical_guard/RESULT_ZH.md)含与短窗等量删警的历史对照、四种频域策略及两个进程逐字节复算。



[NOAA 公开导航与原始雷达目录](noaa_ex1605l3_ship_navigation_raw_admission/RESULT_ZH.md)保留有界 ZIP 字节范围、实际 NMEA 时钟和两个官方原始产品目录的阳性时空对照。



[固定多普勒带宽对照](native_rd_equal_object_bandwidth/RESULT_ZH.md)保存 30 条阈和匿名度量、共同宽度和原生峰重放、单测与独立字节核验。



两个独立观测入口保留精确时空交会、原目录发放限制及异时阳性对照。 [EVHOE 航迹与作业](evhoe_civil_navigation_admission/RESULT_ZH.md) · [SeePerSea 同步资料](seepersea_native_clock_admission/RESULT_ZH.md)



[同对象原生孔径](native_rd_equal_object_aperture/RESULT_ZH.md)包含 40 个折外阈、300／500 轮预算和完整匿名复算。[径向背景](west_radial_pedestal_calibration/RESULT_ZH.md)保存输入溯源、保船及角色对照和逐字节结果。



[Harmaja](harmaja_civil_camera_raw_coverage/RESULT_ZH.md)和[Jarosławiec](civil_shore_camera_new_admission/RESULT_ZH.md)保存公开独立观测与同次原始目录交会，保留匿名查询状态与实际读取字节。



[五列八脉冲适配和训练](west_adaptive_short_phase_training/RESULT_ZH.md)保存三次拟合来源、实际训练步数、公开父级掩膜、原静态对照和字节一致的独立回放。



[双极化联合尾率等量替代](west_empirical_polarimetric_admission/RESULT_ZH.md)含 RD 派生输入及掩膜溯源、同支撑控制、七月锁和独立精确复算。



[波士顿船载公开视频目录](mit_civil_video_level0_join/RESULT_ZH.md)保留固定时钟边界、官方计数、正对照及重新获取的响应散列。



[完整公共原始母景同期光学核验](rfinject_full_optical_catalogue_join/RESULT_ZH.md)含实际目录、正对照、原时窗和公开许可来源，使用无像元的元数据复现。



[跨半窗双极化协方差实验](west_crosspol_covariance_holdout/RESULT_ZH.md)含预登记、相同照射的两个极化、错时和对角对照、单测及独立字节一致回执。



[跨半窗静止线残能实测](west_held_stationary_line_residual/RESULT_ZH.md)包括保船校准锁、同支持错频和功率对照、原窗复读与逐字节核验。



[3244／CAB1 独立夜光及船载气象核查](deepowt_cab1_3244_independent_night_marine/RESULT_ZH.md)记录完整公共日档字节、时空筛选规则、同日正对照及匿名结果。



[挪威 06685C 地面定位](norway_06685c_peak_ground_transfer/RESULT_ZH.md)含锁定物理几何、匿名计数和测地距离、两项测试与实际完整复算。独立复算区分官方 AIS 传输摘要与科学结果。



[黄海 3244 的精轨定位迁移](deepowt_3244_native_peak_geolocation/RESULT_ZH.md)保存完整原生报警、首轮和最终的匿名位置锁、原定对照、已知非船配对及离线验证入口。



训练配方新增 DTKDP 三种子蒸馏设置及 YOLO-RC 固定版本。记录有效批量、实际更新、选点轮次与分阶段配方。 [可复核训练预算](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)



[历史目录候选替位](west_history_neighbor_reassignment/RESULT_ZH.md)含校准锁、三项测试、晚日聚合和逐字节完整复算。



[丹麦 44A7 同告警定位对照](baltic_44a7_native_peak_ground_transfer/RESULT_ZH.md)保存固定协议、回放及标签前摘要、来源字节核对、检查脚本与评分摘要。


芬兰 68.00 m 地面反演从头重读的独立回执已核验，定位锁及后关联逐字节一致。 [地面反演独立回执](finland_native_peak_ground_inversion/verification.json)

芬兰固定原生峰的地面反演封存每臂重新选点的匿名摘要，使用两传播钟和固定速度诊断，仅最后计算关联。 [检验与工程范围](finland_native_peak_ground_inversion/RESULT_ZH.md)

独立重读黄海全部原盲数据并检验固定记录，外部网络传输回执允许随服务变化，科学计数逐项重现。 [定点与对照复算](deepowt_3244_geographic_reference_diagnostic/RESULT_ZH.md)

芬兰固定盲收据完整复跑。用独立椭球距离、PROJ 与 UTM 互验投影，再对同一原生峰回放候选及去重。 [三阶段复核](finland_eb0c_partial_reference_diagnosis/RESULT_ZH.md)

黄海、法国固定目标位置与同窗三处预测的对照依原实测波形与原盲名单摘要复核；统一半径 JSON 键后复算通过。 [复算源码与匿名结果](native_rd_row_context/RESULT_ZH.md)

法国按真实包头、回波对象与原三臂锁后关联。西非双保护从真实双半窗重复测量后，七月锁及历史结果逐字节验证。 [法国](cab1_independent_water_blind/RESULT_ZH.md) · [西非](west_dual_lane_range_prominence/RESULT_ZH.md)

早期 300／500 等效轮实验与历史强点复算共用匹配种子、批量与逐母景留一。独立重训和回放逐字节核验，临时依赖及候选矩阵已清理。 [训练复现](west_early_spectrum_transfer/RESULT_ZH.md)

3244 先封存 221 对象与盲报警，后读 DeepOWT，报告同组同窗与三距配对。复算链验证预锁、回波、告警和参照计数。 [盲扫与回执](deepowt_3244_blind_fixed_controls/RESULT_ZH.md)

芬兰分块接力从公共仪器时标核对采样连续，盲封后才读船参照。西非静止补偿两次重读和三项控制逐字节与冻结锁一致。 [芬兰复算](finland_eb0c_partial_native_blind/RESULT_ZH.md) · [西非复算](west_stationary_center_coherence/RESULT_ZH.md)

芬兰补充回执从公开同期档重建名义足迹、内退全海格、双时钟天线支持及具体测量窗门槛。 [分母核查](finland_eb0c_fixed_positive_blind/REFERENCE_FUNNEL_ZH.md)

3244 先以同次生产记录、精轨与包头锁定风机合法区、实际对象预算和控制区，库中只保存预锁及匿名全／半窗回执。 [公开复算](deepowt_3244_fixed_native_response/RESULT_ZH.md)

芬兰 EB0C 原始数据实际重建两个完整突发，同一网格比较 OS-CFAR 和固定十月同频门，后续两个同期时钟的分母核验按匿名链记录。 [复算与回执](finland_eb0c_fixed_positive_blind/RESULT_ZH.md)

芬兰 EB0C 的公开全支持组已按固定面积和数据上限核验入场，先锁后读波形与同期参照。 [盲扫入口](finland_eb0c_fixed_positive_blind/study.py)

固定窄 K 值与真实、错位角度三臂，经两次公开历史回放及同删报警数检查；最终实测锁和回执逐字节核验。 [复算](west_incidence_k_guard_transport/RESULT_ZH.md)

跨半窗谱形的真实对齐与两错频对照从头重读两次，七月锁与晚日聚合逐字节一致。 [结果与核验](west_split_spectrum_affinity/RESULT_ZH.md)

44A7 同窗复算锁定原回波清单并在关联前验证盲告警。DeepOWT 早期原生组以精确传感时间、子波束和官方足迹核对，按首段包头与对象清单保留可复算回执。 [44A7](baltic_44a7_dual_ais_fixed_score/RESULT_ZH.md) · [DeepOWT](deepowt_older_iw_burst_admission/RESULT_ZH.md)

DeepOWT 目录联结记录可核产品、精确时间、Parquet 有界分块回执和四个原生 RD 已扫支持组的匿名对比。 [联结方法与复算](deepowt_native_iw_admission/RESULT_ZH.md)

重访两次独立重建发布的 631／447 点，随后计算三位置共同支持和双期同址非船诊断，锁与聚合逐字节核验。 [重访协议](west_locked_gate_revisit/PROTOCOL_ZH.md) · [复验回执](west_locked_gate_revisit/verification.json)

训练长度与作者配方汇总新增 300／500 等效轮的实测计时以及两条近期文献。丹麦第 15、18 组保留规划 SHA、盲扫、AIS、七组去重和独立重复回执。纯 RD 多窗谱线报告按聚合校正 568 条中匹配的 135 条船位，其中 64 脉冲组占 133 条。 [训练预算](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md) · [丹麦复算](denmark_0674b9_groups15_18_blind_rd/RESULT_ZH.md) · [谱线](west_held_multitaper_line/RESULT_ZH.md)

论文增量链接冻结点、输入及回放版，列出纯 RD 计费 447 和跨期混合 207 的适用差异。[结果稿](./paper_native_rd_comparison_20261203/RESULTS_UPDATE_ZH.md)

真实 VH 谱线两次实读取得相同锁与完整历史结果，普通临时件清理；丹麦分组计划限定 32 MiB／组、继承原实际水格和海区对照。[复核](./west_held_multitaper_line/verification.json) · [预案](./denmark_0674b9_groups15_18_blind_rd/PROTOCOL_ZH.md)

纯 RD 谱线留出实测重建两个母期与父级聚合，七月锁及匿名回放已记录，复读继续。[谱线锁](./west_held_multitaper_line/lock.json) · [结果](./west_held_multitaper_line/results.json)

跨半窗谱线测试已验证中心线、跨距共同谱线、整体复增益和短窗拒收；真实数据沿原五列父级 SAFE 支持。[实现](./west_held_multitaper_line/study.py) · [测试](./west_held_multitaper_line/test_line.py)

近设施复跑核对新七月锁与历史结果及两套上游回执的完整字节，普通临时目录已清理。[复验记录](./west_facility_held_real_mirror/verification.json)

独立运行重读完整地图和原普通候选，已有及新增两个阶段的科学回执逐字节通过，目录暂态网络故障和移除临时件的结果均保留。[复算回执](./west_coherence_support_release/verification.json)

长滩原盲锁及中央代表评分规则保留，严格逐窗另行输出时须核对同一候选对每个实际孔径的参考距离。[程序](./long_beach_feb02_disjoint_support/joint_matching.py) · [测试](./long_beach_feb02_disjoint_support/test_joint_matching.py)

仅普通 ASF 与 ArcGIS 公共目录的已知连接异常或指定暂态状态做有限原样重试；原地图段、匿名汇总及判别条件不变。[原位代码](./west_coherence_support_release/study.py) · [近设施代码](./west_facility_held_real_mirror/study.py)

固定相干与强 RD 历史锁、分数和候选逐字节复现。用现有授权普通 VH 实读近设施和镜像、四条侧带，两向预测及残差保护分别记。[结果](./west_facility_held_real_mirror/results.json)

西非同一海面和分母下的 133／224 与 133／207 均核对原始角色和配对身份。东移超出原实搜域单列。[范围和账本](./ordinary_progress_west_20261206_ZH.md)

长滩几何与盲算逐字节复现并清理临时原始件。西非相干复跑遇目录 HEAD 超时，后续沿用已独立核实的公共对象长度，仍核验每个实际 HTTP 206 段及完整地图摘要。[长滩复核](./long_beach_feb02_disjoint_support/verification.json) · [西非回放](./west_coherence_support_release/study.py)

新增原位相干支撑重读父级 60 个公开相干文件。父级七月锁与历史全回执逐字节复现。新增 165 条原位地图检测位置分角色，坐标未保存。[锁](./west_coherence_support_release/lock.json) · [汇总](./west_coherence_support_release/results.json)

E1 第二次真实运行核对几何锁、源段摘要与整份结果，同时清理临时原始件。[复验](./adriatic_e1_long_aperture/verification.json)

先锁 E1 锚点、四固定移位和实读块，再核对旧 64 及新 256 脉冲响应，共 1,962,277 B 原生回波。[锁](./adriatic_e1_long_aperture/lock.json) · [结果](./adriatic_e1_long_aperture/results.json)

长滩复用完整相位史元数据，传输前锁定窗口与水面，通过 ETag 比对三段实际源数据。[入口](./long_beach_feb02_disjoint_support/study.py)

西非原生 VH 设施真／镜像对照复用相干回放的普通候选，确认真实列、最长可测脉冲与固定护带，已通过三项算法检查。[程序](./west_facility_held_real_mirror/study.py) · [检查](./west_facility_held_real_mirror/test_study.py)

E1 扩展通过合成复相位和等支持读数检查，实际资格和两次执行另存。[实现](./adriatic_e1_long_aperture/aperture.py) · [测试](./adriatic_e1_long_aperture/test_steer.py)

可选回调在原相干回放中复用实际地图与候选状态，原输出格式保持原协议。新增测试核对范围和缺测。[入口](./west_coherence_support_release/study.py) · [测试](./west_coherence_support_release/test_support.py)

相干独立复跑用时 548.409 秒，匿名两份科学回执逐字节相同。两套临时目录已清理，作者季节归组及日历上界的限制单列。[核验](./west_residual_coherence/verification.json)

共同支撑可达性由相干匿名总览与共同覆盖逐日差分独立复算，固定角色和原一对一匹配边界写入工程表。[工程证据](./ordinary_progress_west_20261206_ZH.md)

以同一西非开发分母与 3,207.8956 km² 累计口径核对各分支。独立相位、E1 与月区缺测继续保留范围和结果。[当前工程证据](./ordinary_progress_west_20261206_ZH.md)

相干地图读取从完整响应超时改为受限 HTTP 206 分段，60 个公开对象总 31,656,628 B，首次成功四日期 527.417 s。现有强 RD 的原锁与匿名评分逐字节复现。[执行](./west_residual_coherence/study.py) · [运行收据](./west_residual_coherence/runtime.json)

月度读图复现校验对匿名科学字段逐项比较，原网传回执和可能随它改变的锁引用保留原样。原 SHA 及两项允许比较差异已记录。[核对回执](./west_monthly_water_control/verification.json)

挪威与丹麦复跑在新普通临时目录重新读取原回波、重建三份收据并逐字节核对，临时目录均已清理。[复验入口](./norway_denmark_fractional_phase_gate/verify.py)

月度水体回放复现年度原位／东移及原强 RD 匿名工作点。106 个实际 HTTP 206 分段共 1,493,124 B，网传分段与分类缺测区分记账。[月份覆盖与回放](./west_monthly_water_control/results.json)

挪威、丹麦短窗真实原始块进入同波形的整数、真实亚频格、反符号分支。已登记全部先验锁、匿名计数及挪威独立复核。[独立复跑入口](./norway_denmark_fractional_phase_gate/verify.py) · [报告](./norway_denmark_fractional_phase_gate/RESULT_ZH.md)

E1 原位及固定对照实读公开 3 个 VH 回波块及聚焦 VH 同次块。两次匿名输出和先验锁逐字节一致，临时件清理。[验证](./adriatic_e1_buoy_native/verification.json)

亚频格比较使用原 64 脉冲 Hann，中心间隔 18.7388215 个脉冲。实际同频、零和反号共用波形支撑，边界及正反频率合成测试已通过。[方案](./norway_denmark_fractional_phase_gate/PROTOCOL_ZH.md) · [测试](./norway_denmark_fractional_phase_gate/test_phase.py)

西非月度回放按原入口延迟装载候选几何以保持模块解析顺序。固定相干与亚得里亚海浮标保留预登记代码，执行回执另记。[月度入口](./west_monthly_water_control/study.py) · [相干复算](./west_residual_coherence/study.py) · [浮标复算](./adriatic_e1_buoy_native/study.py)

月度水体采用官方历史产品的匿名范围读取，精确核验瓦片索引、坐标及每个分段，只保存匿名汇总。[入口](./west_monthly_water_control/study.py) · [地图读取](./west_monthly_water_control/monthly.py)

斜距三臂 500 档独立重训核验记录包含两份完整字节摘要及复跑时长，普通临时队列与重复回执已清理。[复核记录](./native_rd_range_order_control_500/verification.json)

斜距三臂执行完整 500 等效轮与 180 步聚焦教师。保存五折各预算、长档选点锁、匿名评分和实际本机 CPU 用时。[500 档训练锁](./native_rd_range_order_control_500/lock.json) · [结果](./native_rd_range_order_control_500/results.json)

作者配方记录已区分 ESA 的 300 轮发布配置、真实未距压回波的 500 轮、机载双轴原生 RD 的 60 轮及近期聚焦方法。以各自公开输入和可核日程复现，项目学习消融继续对齐实际步数与母采集。[作者资料](./TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md)

斜距顺序延长档复用 300 档入口，向折任务传入目标轮数并自动重建原普通 cohort。已通过 Windows spawned worker 的实参和样本前缀单测，原 300 档收据不改。[长档入口](./native_rd_range_order_control_500/extension.py) · [核查](./native_rd_range_order_control_500/test_extension.py)

WorldCover v100 年度地表分类检查用官方 COG 的 168 个经验证 HTTP 206 分段，共 3,600,373 B。固定水面邻域、盘形支撑和东移对照，先锁选择再计历史晚日，原始分类块仅在内存。[聚合与程序](./west_outside_oil_worldcover/RESULT_ZH.md)

挪威固定组合的独立复跑对候选锁实行逐字节核验，对评分文件实行逐字段核验。原始响应长度为唯一差异，两个结果摘要和实际长度随[复核记录](./norway_06685c_civil_fixed_filters/verification.json)保存。

丹麦第 1 组原 39 个公开回波对象及原有效域两次重现。固定原告警后，每个片段分别从其余半窗选频距并回查 32 脉冲的实际留出值。 [留出复算](baltic_44a7_held_ship_gate/verification.json)

挪威各后筛先用旧摘要验证五个基准分支，再存三个联用锁，AIS 与年度船籍随后获取。丹麦第 4 组以官方几何摘要和两套公开档案选择相同真实搜索海格。 [挪威代码](norway_06685c_civil_fixed_filters/compare.py) · [丹麦代码](baltic_44a7_group4_civil_registry/study.py)

同频与异频背景、相位错频及其组合在原 512 块真实回波上运行。匿名候选摘要先于 AIS 和船籍查询锁定。 [复算实现](norway_06685c_civil_fixed_filters/compare.py)

挪威民船复配同时核对原两组波形的有序摘要、搜索收据、全体告警摘要、旧全局匹配和三种半径。只保存匿名计数与匹配距离。 [实际复算](norway_06685c_verified_civil_match/result.json)

挪威复配只用已登记的两个普通原始组，不固化逐船或雷达候选坐标。关联前先用原 SHA-256 核准波形缓存、物理搜索和全表顺序。 [运行实现](norway_06685c_verified_civil_match/match_civil.py)

挪威在原告警不变的情况下重算两组 250 m 几何、固定窗口和既有 AIS 位置信息，再用 Kystverket 同年度报告交叉查证，输出无标识聚合。 [船籍回执](norway_06685c_civil_ferrybox_join/static_result.json) · [入口](norway_06685c_civil_ferrybox_join/known_ais.py)

细频和真实／错频跨半窗消除共同使用原设施与候选波形，核对原粗频角色、范围和冻结结果后再匹配复跑摘要。挪威公开月档与整日点位说明读取范围。 [细频复验](west_facility_native_fine_residual/verification.json) · [挪威重建](norway_06685c_civil_ferrybox_join/RESULT_ZH.md)

西非同一设施和报警双航迹按共同父级实测窗运行，粗频固定点两次独立回放逐字节一致。两日 ICOADS 完整日档和港务页按独立规则保存匿名审计。 [原生复验](west_facility_current_native_rd/verification.json) · [日档复算](west_icoads_exact_days/RESULT_ZH.md)

婆罗洲筛选斜距峰和复核相位分处真实互斥半孔径，12 个公开原始对象版本与既有回执一致。西非同次试验现有代码和合成方向案例支持原上游复算。 [婆罗洲复验](borneo_fixed_held_phase/verification.json) · [西非入口](west_facility_current_native_rd/study.py)

完成第三次 500 等效轮实训，对照两个校准锁和两个结果的全部数据值。稳定序列化保留原始摘要和独立摘要，可直接核验不同并行顺序未改变任何阈值和指标。 [复现方式](native_rd_offset_robust_500/RESULT_ZH.md)

英文实验记录对照已核对的 300／500 轮真实候选与静态设施冲突，直接链接匿名汇总、阈值及面积限制。 [英文稿复现依据](paper_native_rd_comparison_20261203/MANUSCRIPT_RESULTS_EN.md)

沿用九月原同一设施四条，在本地普通同次 10 m 振幅和 20 m 原水面掩膜比对实际峰位，不另读影像或保存坐标。 [复算](west_facility_current_peak_alignment/RESULT_ZH.md)

巴尔的摩重复核实同一 NOAA 日源及 NTSB 事故身份，在内存重建同版 CPHD 排名。保留每个分支匿名计数、版本、归档核验状态和没有执行关联的标记。 [复算与阶段回执](baltimore_20240328_civil_ais/RESULT_ZH.md)

按原冻结锁的角色拆分重算查准率和计费密度。两期设施规则的后验读数、300／500 实际候选学习对照和独立场的不同分母并列。 [关联记录](ordinary_progress_west_20261206_ZH.md)

仅重读七月两个和九月四个设施邻域；标准 206 范围约束，同一官方桶的区域路径式入口恢复缺失注记。补读锁与原八月回放保留各自范围。500 轮修正折次序列化，核验原及复跑锁的完整内容、各自结果引用的锁摘要和所有匿名指标。 [原始范围补读](west_residual_facility_two_keys_recovery/RESULT_ZH.md) · [复训校验](native_rd_offset_robust_500/test_replay.py)

巴尔的摩仅用公开 CPHD 文件头、STAC、县水体和原背景条件恢复原共同水格，读取完整 NOAA Zstandard 日流，校验压缩与全对象 MD5。 [数据与域复算](baltimore_20240328_civil_ais/RESULT_ZH.md)

西非既有油气设施邻域只对预定位置复取两个历史 VH 影像的支持盘环，同位与反射错位使用相同实测强度和窗口。 [两期峰型复算](west_residual_facility_two_keys/RESULT_ZH.md)

在相同普通早期资料回构 137 个实际对象的中央及实测偏移，从五折与完整拟合比较各三个种子的原 300 轮曝光计数。500 轮首跑保留五折锁、实测候选聚合和首次本机计时。 [偏移复算](native_rd_offset_robust_500/verify_schedule.py) · [首跑](native_rd_offset_robust_500/RESULT_ZH.md)

西非油气名单按四次采集日期筛选，并在既有实测水域复算 20／50 m 和东移对照。输入、七月锁、晚日分角色匿名回执分别保留。 [设施复算](west_residual_reference_subtypes/FACILITY_RESULT_ZH.md)

西非早期目录、原强点、两处历史航海通告及东移对照，按原 200 m 计分程序同候选复算。保留七月锁、逐晚日匿名旁证计数和未确认的非船子类。 [复算及结果](west_residual_reference_subtypes/RESULT_ZH.md)

威尔士固定盲扫从原 15 个公开回波块重读，冻结搜索格和三档关联半径后，与官方航标、沉船和海上设施目录求交。离线复核验证原盲扫摘要及目录聚合。 [复算入口](wales_82c1_catalog_attribution/RESULT_ZH.md)

偏心增强长档先验证 300／500 大小、逐曝光采样前缀和实测偏移掩膜。原配方日程继续独立保留，500 轮训练使用普通历史开发输入，当前训练中。 [复算入口](native_rd_offset_robust_500/duration.py) · [单元检查](native_rd_offset_robust_500/test_schedule.py)

按作者原配置核对近期训练长度，用 4 项单元测试复核原生学生的样本曝光、采样前缀、余弦调度及同对象斜距控制。双门限真实父级窗复算、威尔士三个孔径和格丁尼亚公共参考单独保存锁、匿名聚合与复现入口。 [训练预算](TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md) · [双门短窗](west_short_empirical_tail/RESULT_ZH.md) · [威尔士复算](wales_82c1_blind_water/README_ZH.md) · [独立档案空间覆盖](wales_marine_institute_underway/RESULT_ZH.md) · [格丁尼亚配准](gdynia_2ae9_civil_berth_reference/RESULT_ZH.md)

重建原强点的父级中心、真实斜距和旧掩膜，最后缺测六条的真实 VH／VV 回波分别核验。原地微移和理想删减两次独立运行的匿名回执相同。 [实际回波](west_last_short_support/RESULT_ZH.md)

同源五列真实斜距、四档父级时窗以及两个侧列错频控制从普通资料独立重读，锁与回放逐字节一致。 [父级同频斜距](west_parent_range_compactness/RESULT_ZH.md)

格丁尼亚两次独立重读同六块公开回波，几何、实际告警摘要及后置九个固定灯标的结果一致。西非受限日期、候选密度、同景分位及错配条件以固定原评分顺序重算 16 臂历史证书。 [格丁尼亚盲扫](gdynia_2ae9_blind_ocean/RESULT_ZH.md) · [西非跨日证书](west_shore_scene_transport/RESULT_ZH.md)

父级 SAFE 逐行有效位使普通候选短窗新增可测支持，原档角色与范围核对，四个脉冲长度的匿名回执逐字节相同；跨日模型按训练区两个实际日期的固定配对采样与三种子完全重跑。 [父级短窗](west_short_vh_parent_support/RESULT_ZH.md) · [跨日训练](west_cross_date_phase_guard/RESULT_ZH.md)

同一候选由真实 64、32、16 脉冲构造等频网格，重读并逐候选核对旧支撑角色，错频与同窗对照同源。两次匿名结果逐字节一致。 [短窗留出频率](west_adaptive_short_rd/RESULT_ZH.md)

64／32／16 脉冲在相同普通中心和真实双半窗上重读，逐字节核对匿名覆盖。岸线后验整数复算加入重复及固定顺序，用穷举和原评分器独立核对。GFW 作者的测试 CSV 与基础 Zarr 测试标签精确一致，全量标签与普通原生目录的匹配两次匿名读回执一致。 [短窗覆盖](west_pulse_support_downshift/RESULT_ZH.md) · [历史计费证书](west_shore_operating_witness/RESULT_ZH.md) · [GFW 原始对照](industrial_ship_label_raw_join/RESULT_ZH.md)

丹麦十月两组独立复读 117 个对象，逐对象和两条原检测摘要一致，后置官方 AIS 只输出匿名身份不变计数。西非短 VH 原位保相位压限与 ±17 脉冲错位控制重跑，读出与阈锁逐字节一致。 [丹麦跨组](baltic_44a7_cross_group_alarm_union/RESULT_ZH.md) · [西非短脉冲](west_native_pulse_influence/RESULT_ZH.md)

复查波兰 CTD 公共三列、实际岸基时钟事件和公开 Level-0 目录。按原时空门复算 188 条剖面记录的交集，1C24 的五路匿名请求未取得科学回波。只保存匿名登记和复算入口。 [独立参照](baltic_nonais_log_frontier/RESULT_ZH.md)

四月两组原生 88 对象先锁实际网格与告警，再读官方 AIS。十月两组的精确空间并集由同一公开海图和原锁窗重建，逐格摘要与对象计划均一致。波兰两段各 32 脉冲通过两次真实输入重算，三回执逐字节一致。西非 256 脉冲四段留出的真实二次相位、三次相位对照和线性相位均独立重跑。 [四月实扫](denmark_0674b9_groups21_24_blind_rd/RESULT_ZH.md) · [面积核算](baltic_engineering_exposure_update/RESULT_ZH.md) · [波兰双段](baltic_5996_disjoint_aperture/RESULT_ZH.md) · [西非相位](west_crossfit_quadratic_motion/RESULT_ZH.md)

复核固定 300／500 轮日程及作者入口。西非同频斜距门和方位三点证据均独立重读普通数据，前后锁与回放摘要逐字节一致。丹麦第 4 组复现几何和对象清单，78 个对象实读后先记告警再匹配官方 AIS。波兰 5996 两组共 256 对象实测，直接匹配滤波核对与旧先导候选摘要均通过。发布范围仅含源码、协议及匿名汇总。 [作者配方](PEER_TRAINING_BUDGET_ZH.md) · [西非斜距迁移](west_baltic_range_gate_transfer/RESULT_ZH.md) · [同支持方位复制](west_azimuth_triplet/RESULT_ZH.md) · [丹麦第 4 组](baltic_44a7_group4_blind_transfer/RESULT_ZH.md) · [波兰两组盲扫](baltic_5996_two_group_blind/RESULT_ZH.md)

44A7 第二 AIS 档实际读取限定投影，与盲搜域摘要、已发布官方日档及五条参照条件核验。在精确涉及时空范围内只确认一条重合广播。 [第二接收档](baltic_44a7_group1_second_ais/RESULT_ZH.md)

44A7 同域逐船匿名配对复现真实回波、每窗统计和既有告警字节摘要。匹配先后顺序及集合去留由独立回执校验。 [复算](baltic_44a7_group1_paired_identity/RESULT_ZH.md)

汇总脚本验证独立波罗的海两景的几何、报警与后置参照相互绑定。西非 64×17 VH 同向频带对照独立复跑与原强点逐字节一致。 [验收范围](native_scope_after_baltic_blind/RESULT_ZH.md) · [静止参考频带](west_static_sideband_handedness/RESULT_ZH.md)

西非两次独立复算的历史目录锁和开发聚合完全相同，重建已有 RD 回放的回调不改变原收据。波罗的海两次实际盲扫都在引入外部参考前锁告警，随后按各自固定距离关联。 [西非复算](west_fixed_history_at_strong_point/RESULT_ZH.md) · [44A7 回执](baltic_44a7_group1_blind_water/RESULT_ZH.md) · [5996 回执](baltic_5996_group31_blind_pilot/RESULT_ZH.md)

5996 先锁十个固定民用设施和位移对照再读回波，实读 6,294,917 B。直接复匹配滤波核查与两时钟聚合保留。同桶授权与政府通告出处已复核。 [固定设施回波](baltic_5996_fixed_foundation_echo/RESULT_ZH.md)

44A7 先锁候选水格再接入官方报位，最终实读 15 个固定回波块。几何与匹配计划、读取长度、两读数结果独立核验。 [44A7 回执](baltic_44a7_iw3_groups1_4_reference/RESULT_ZH.md)

格丁尼亚当期设施通告及随后生效的通告已实读复核，核验十个固定位置进入两个旧几何模型的差异。数据回执仅存聚合和来源。 [固定参照](baltic_5996_dated_nongeneric_reference/RESULT_ZH.md)

墨西哥湾公开目录、五个同次 ASF 原始入口、对应 NOAA 文件头和唯一公有 RFInject 时钟冲突已经独立实读逐字节复现。 [原始数据准入](gulf_ship_scene_admission/RESULT_ZH.md)

强局部 RD 同候选处复做原五门、窄双极化 K 和局部叠加高召的已发布工作点，另外复测共同支持上的真实与错时振幅平稳读数。两项数值均独立字节核验。 [工作点组合](west_existing_gate_stack/RESULT_ZH.md) · [短窗平稳性](west_vh_local_envelope_stationarity/RESULT_ZH.md)

萨凡纳先复现候选银行摘要，再打开 NOAA 全天档做固定工作点与前 20 匹配。原货船对照逐项精确复现，匹配由两种方法独立核对。500 轮蒸馏的四个再生裁片核验后释放 38,354,793 B。 [萨凡纳匹配](savannah_aug03_fixed_noaa_alignment/RESULT_ZH.md) · [蒸馏复算](west_distill_training_length/RESULT_ZH.md)

同址聚焦蒸馏 100、160、300、500 个全批检查点走同一训练轨迹，独立复跑锁和结果逐字节一致，160 全部旧字段精确复现。丹麦组 21／24 回执以同真实组摘要与固定对照核验。 [训练长度与论文配方](west_distill_training_length/RESULT_ZH.md) · [丹麦两组](denmark_0674b9_groups21_24_new_looks/RESULT_ZH.md)

五门互补和两处海图核查已独立字节复算。萨凡纳按原雷达盲规则重放银行摘要，并用完整 NOAA 日档核验五种参照窗。 [五门](west_rd_registered_gate_complement/RESULT_ZH.md) · [海图](west_additional_nav_notice_fixed/RESULT_ZH.md) · [萨凡纳](savannah_aug03_official_ais_scope/RESULT_ZH.md)

旧金山三处独立中心的真实波形范围、原天线条件、匿名同船分母与全部九个既定 PVP 支撑均有前置锁及复算回执。 [三实读九核验](sf_dec05_nonconcentric_physical_looks/RESULT_ZH.md)

纽瓦克 64×2048 同一回波范围复验雷达锁，固定三个频率分支与长滩一致。部位锁后复读 2025-09-21 NOAA 全日，验明 ETag、官方 MD5 及五个同期定义的计数。 [匿名核验](newark_sep21_static_rd_blind_replay/verification.json)

新增纽瓦克独立采集的原 64 矢量、ETag、全日 AIS MD5 和时间范围。西非同边纹理使用现有合规普通同格功率和对侧读数，复查逐字节一致。 [纽瓦克](newark_sep21_native_civil_reference/RESULT_ZH.md) · [边纹理](west_dualpol_edge_texture/RESULT_ZH.md)

用普通 128×97 双极化复距压核验四个 32 脉冲段的留出频谱及时序错位。七月先冻结，后日 630 个可测高分保持共用输入，两次结果逐字节一致。 [复算记录](west_rd_quarter_spectral_trajectory/RESULT_ZH.md)

重验既有 1 MiB 波形、时钟、实际支持与盲锁，锁定后再次流式验证 NOAA 全日原文件 MD5。按三个固定距离和五种同期船位规则完成匿名匹配，雷达锁独立复现，未保留原始对象或单船位置。 [长滩复算](long_beach_feb02_static_rd_blind_replay/RESULT_ZH.md)

纽约湾固定粗／细取样、选窗、真实稀疏 CPHD 回波和 NOAA 当日回执按先后链校验；长滩沿用同一 64×2048 真窗、三物理方向和共同掩膜，锁后才关联逐船参照。 [纽约湾](ny_bight_oct01_geometry_blind_looks/RESULT_ZH.md) · [长滩盲锁](long_beach_feb02_static_rd_blind_replay/lock.json)

长滩 2 月 2 日的 NOAA 全日范围流并独立核验旧货船油轮计数，处理仅在内存。依旧中央 64 矢量窗、时钟、建模水域记录和匿名类型。 [公开数据复算](long_beach_feb02_official_ais_all_types/RESULT_ZH.md)

在固定 788 个高分候选上重建共享误报警约束，完整保留缺测与可测位置的一对一匹配。另一轮用已公开对齐的复合功率产品和真实斜距方向，对双图暗侧、镜像和错轴作同支持对照。两份匿名结果均逐字节核验。 [能力上界](west_rd_crossfit_spectral_capacity/RESULT_ZH.md) · [有向暗带](west_signed_range_dark_pair/RESULT_ZH.md)

真实同频背景跨半窗估计首复谱模态，用相同频带无投影和等秩频移作控制。七月先锁，630 个晚日可测候选重现已有共同支持。两次匿名聚合一致。 [投影和复算](west_rd_crossfit_spectral_subspace/RESULT_ZH.md)

核对公开发布完整页、145 商品名、56 个日期合格项、海区相交及唯一相交与三个最近排除景的官方几何。仅保留匿名目录验算。 [复算和校验](norway_rfinject_fresh_2024_coast/RESULT_ZH.md)

偏心增强复训已逐字节复现训练锁和结果，完成后退出有界临时目录。 [核验回执](native_rd_offset_robust_distill/verification.json)

偏心增强共用原始窗口及五种真实斜距偏移支持，单元检查已通过。首次训练保留五个早期留一折、各样本槽、阈值和两类真实候选的结果，复训回执待补。 [复现入口](native_rd_offset_robust_distill/study.py)

按普通发布归档独立复验 128×65 原生斜距跨半窗，晚日覆盖原高召 458／788 个候选，全域排序与冻结另列。挪威实读历史船位和锚泊，爱尔兰实读公开海洋设备轨迹与两个 HDF5，均仅保留匿名查询结果与覆盖。 [跨半窗](west_native_slant_crosslook_gate/RESULT_ZH.md) · [挪威](norway_d14f_2bcb_kystverket_archive/RESULT_ZH.md) · [爱尔兰](ireland_d3c7_noc_surface_audit/RESULT_ZH.md)

300 等效轮同址、同对象乱序和纯 RD 按原配方独立重训并反复重抽实际 128×33 候选窗。两种候选读取分别复现 136 和 137 个共同对象，原中心和四种护带读数复现。 [复算及匿名回执](native_rd_proposal_feature_replay/RESULT_ZH.md)

新增 60 等效轮三臂三种子实训与复训，沿用既有 167 个对象、首 418 步、完全余弦日程与历史回放。首级 630 个共测候选的同频、偏频及整频独立重放、后备报警公开 VH 几何和丹麦 84 个公开录波块的分半复算均有匿名回执。爱琴海只读公开母景目录、航线表及参考时间元数据。 [60 轮](west_rd_sixty_round_anchor/RESULT_ZH.md) · [双半窗](west_rd_half_local_ridge_gate/RESULT_ZH.md) · [后备测量](west_fallback_reference_axis/RESULT_ZH.md) · [丹麦复算](denmark_0674b9_group27_disjoint_pulse_morphology/RESULT_ZH.md) · [爱琴海核验](aegean_dd75_ferrybox_clock_audit/RESULT_ZH.md)

五月 14 日两个峰按相同原数据重建，完整训练独立复跑逐字节重现七月锁与晚日匿名聚合。同分的真实七月负例对照保留同一 2,375 步、替换槽和三种子。 [复验](west_may14_threshold_negative_training/verification.json)

同一丹麦 84 个波形对象的盲算输出逐字节复现后再读官方 AIS。CMR 原始序列化变动日志与匹配摘要分开，原记录保留。 [原始响应](denmark_0674b9_group27_ais_sensitivity/READ_CMR.md) · [锁与回执校验](denmark_0674b9_group27_ais_sensitivity/verify.py)

614D 的同次采集、已锁原生极化、首包及精确日期 NOAA 部分流都有公开源记录及匿名字节收据。 [公开原生复算](missouri_614d_ais_readout/probe.py) · [源与范围](missouri_614d_ais_readout/receipt.json)

5 月 14 日补读三个隔离参考，同时在相同实测归档复查旧候选与旧峰。独立局部读数复算逐字节一致。 [五月回执](west_may14_remaining_isolated/verification.json)

五月 11 日真实群峰按旧协议重新实测，采用同侧不同对象的七月物理复制、同分及相同训练槽控制。六臂三种子独立运行结果和锁逐字节一致。 [训练复验](west_may11_group_peak_training/verification.json)

英吉利海峡 CAB1 对两组真实回波分别用直接距压及 DFT 与批量变换核对，在场时间与官方同突发记录实测。逐船参考的来源准入条件各自登记。 [独立复算](manche_cab1_timestamp_reference/probe.py) · [回执](manche_cab1_timestamp_reference/receipt.json)

丹麦第 27 组的同窗匹配在盲告警摘要后才打开同期官方 AIS。固定原生窗、块总量、逐窗有效面积和位移抑制、AIS 时空绑定均可单独检查。 [盲扫回执](denmark_0674b9_group27_blind_rd/blind.json) · [验证入口](denmark_0674b9_group27_blind_rd/verify.py)

五月 14 日原生候选及背景面读取用旧三个归档原分控制，最大绝对误差 4.77×10⁻⁷，实测锁和匿名聚合独立复跑逐字节一致。 [复跑](west_may14_hard_background_admission/verification.json)

丹麦第 27 组的 1,548 包头、16 个实际 64 脉冲窗和原 161 格完全复现。已知参照只在几何锁后读入，并以等用量两核的配对重读确认重合计数为一。 [原生回执](denmark_0674b9_iw2_group27_moving_windows/audit.json) · [同一参照复验](denmark_0674b9_iw2_group27_moving_windows/verify_overlap.json)

在相同六组和同一真实原始裁片上从 65×65 读数同时复现 ±2 局部峰统计并执行 ±6 局部搜索。训练原分数值控制、锁和核心匿名聚合逐字节复现，事后只统计对称分带。 [拓窗复验](west_may11_nonship_group_wide/verification.json) · [分带](west_may11_nonship_group_wide/bands.json)

300 等效轮成对排名与跨阈比较独立重训，配对预测和所有工作点计数一致，损失及阈的浮点尾差最大 5.96×10⁻⁸。日期、三种子和窗口不变。 [完整复验](west_margin_pair_crossing_training/verification.json)

五月分六个 512 地块的同类身份群由公开原始裁片重建，旧分数控制误差 2.38×10⁻⁷，独立复跑逐字节相同。瓦伦西亚以真实 AIS 归档字节及卫星原生读数核对。 [群复验](west_may11_nonship_group_admission/verification.json) · [原生回波与 AIS 回执](valencia_ec7f_upc_ais/receipt.json)

挪威地形细网补测严格保持同一五个公开原波形块及门限。Long Beach 按预登记字节计划重建 CPHD 差分 RD，并独立范围读取当天 AIS 分区。 [配对回执](norway_2bcb_offaxis_geometry_pairs/audit.json) · [跨平台复算](long_beach_feb02_native_reference/receipt.json)

两个五月场景非船重新读取双极化并加入相同原分、相同采样索引的独立身份与复制对照，训练锁和晚日回放独立复现逐字节一致。挪威配对只沿预锁几何在两个原窗内小范围实读。 [五月复算](west_may11_near_identity_training/verification.json) · [岸水实测](norway_2bcb_terrain_matched_RD/audit.json)

按几何及全部当地参考锁定一个五月新中心和两个原分控制后，实际读取局部所需的八个双极化成员。独立复跑匿名入场回执逐字节一致。 [测格复验](west_may11_below_high_admission/verification.json)

两个五月对象从已有公开压缩归档按局部裁片重建，中心 5×5 与旧上下文逐值一致，新窗的独立重跑匿名聚合逐字节一致。挪威 2BCB 从公开包头、原始回波、精轨、高程与同源聚焦影像核实同场址窗口。 [五月复验](west_may11_surface_admission/verification.json) · [挪威波形和图幅回执](norway_2bcb_survey_geometry/receipt.json)

同侧析因的 52 个参考半侧和真实背景／原分切换经过内存单测，三个种子的拟合、冻结锁和匿名晚日回放独立重训逐字节一致。 [机制测试](west_margin_factorial_control/test_factor.py) · [重训回执](west_margin_factorial_control/verification.json)

三期早期留存候选重新按 200 m 球面和椭球距离核对同一参考，锁及聚合独立复跑逐字节一致。挪威 06685C 采用有过境前来源的固定航标与旧告警摘要，重读 31 个指定真回波窗并比较等用量偏移。 [早期分段复验](west_prejuly_operating_margin/verification.json) · [航标回执](norway_06685c_native_mark_axis_diagnostic/audit.json)

近阈读数补训与同对象距离控制共享 190 个身份、三种子、2,375 次更新及同槽位替换。独立复跑保持批序、操作点选择与全部计数，允许明确记录的末批浮点损失及阈值不超过 2×10⁻⁷ 的尾差。 [等预算训练协议](west_margin_observation_training/PROTOCOL_ZH.md) · [复验](west_margin_observation_training/verification.json)

公开双极化聚焦图只读取候选附近字节区间。七月已知非船完整 50 m 网格复算以及设施目录的当前索引和日期过滤均两次独立重跑逐字节相同。两个挪威独立来源保留原生波形的受限位置检查与轨道包头核对。 [近邻复验](west_closegrid_nonship_supervision/verification.json) · [设施复验](west_july_facility_label_admission/verification.json) · [航标回执](norway_06685c_historical_marks_native/audit.json) · [养殖场回执](norway_2bcb_aquaculture_raw_admission/receipt.json)

双极化两类单向误报约束按同一批序和初始化完整复跑，锁定及晚日汇总逐字节复现。阈值附近已知标签计数重新生成三个训练批次序列并独立核对。挪威仅检查既有盲扫告警在更新几何下是否存留，墨西哥湾保留匿名来源与母景配对回执。 [训练复验](west_ground_one_sided_guard/verification.json) · [曝光复验](west_train_margin_exposure/verification.json) · [挪威回执](norway_06685c_blind_hydrographic_retention/audit.json) · [墨西哥湾](gulf_shaya_194_raw_admission/receipt.json)

挪威逐格逐窗复现已发布的几何和原生 RD 测格，再独立引入官方水文高度和潮位并保持原读取掩膜。 [几何与测格复算](norway_06685c_hydrographic_matched_water/audit.json)

西非两原生读数共享候选摘要和 200 m 关联，保留实测可用性、强制重复及上下界。四折冻结分数独立复算，Santos 实读正式轨道和突发时间。 [支持复跑](west_rd_observed_support_frontier/verification.json) · [四折复跑](west_block_date_calibration/verification.json) · [轨道和突发](santos_1684_orbit_burst_clock/receipt.json)

地面背景面的真实、反向和零槽 300 等效轮逐档重播；历史非船时序比较覆盖五期历史日期的完整 120 种置换。挪威使用官方水位和高度重读同一批公开原始块，Santos 用量化幅度恢复精确逐块 BRC。 [训练复核](west_ground_background_surface/verification.json) · [历史复跑](west_history_temporal_balance/verification.json) · [挪威原生波形](norway_06685c_hydrographic_echo_transfer/audit.json) · [Santos 归档](santos_1684_brc_echo_alignment/receipt.json)

Santos 按实际响应校验范围验证公开复数数组完整行并独立构成 RD，另以公开港务派生表两钟与科学母景做设施级复核。 [实读与来源范围](santos_1684_waveform_berth_context/receipt.json)

Houston 056F 逐标准入口有界实读并用另一个 RFInject 正常母景作阳性对照，留存状态、访问规格、原生数据未取状态。 [官方访问回执](houston_056f_packed_delivery_recheck/receipt.json)

西非改分限制逐条复现原候选摘要和实际可测性，用最优一对一配对显式计入强制重复。实际过去名录剔警及纯错位对照独立复算。丹麦反查既有 32 个官方回波块并核水文投影，对每个九格形状统一 8 dB 和四个偏移对照。 [改分复算](west_residual_edit_budget/verification.json) · [名录复算](west_nonship_geographic_veto/verification.json) · [水文复测回执](denmark_0674b9_hydrographic_echo_replay/audit.json)

PANGAEA 原作者船载主航迹逐表比对原生日期与官方足迹，逐表保留身份无关的汇总与源字节回执，未保存轨迹位置。 [匿名实读回执](pangaea_northern_civil_navigation_join/receipt.json)

西非方向背景两环八扇区按 20 m 实测格计面积，候选级复算与 300 等效轮训练回执逐字节相同。报警身份计费免除为固定排名反事实另算；丹麦实读 DMI、官方海洋基准网格与旧实测包头校正几何。 [方向训练复跑](west_multiscale_background_excess/verification.json) · [身份计费核验](west_annotation_priority/verification.json) · [DMI 与海洋基准回执](denmark_0674b9_oeresund_tide_clock/audit.json)

复核原候选的首裁片与已发布半窗读数一致，重叠覆盖回执依普通公开裁片独立重跑。七月环带仅统计固定报警下可测水格和跨半径稳定角色。NORSE 以 ASF 和 CDSE 核同一突发，再实读同链 GRD SAFE 和公开 VV TIFF 两个块。丹麦追加同数据块里的互斥实测窗，保持前置 8 dB 及斜距对照。 [裁片复跑](west_duplicate_crop_reproducibility/verification.json) · [环带复跑](west_july_local_background_censoring/verification.json) · [突发回执](norse2019_iw3_burst_followup/receipt.json) · [丹麦回执](denmark_0674b9_signed_range_replay/audit.json)

500 等效轮延长头与 300 档共享拟合样本、三种子、初始权重及批序前缀，分别跑满自己的余弦调度。先七月锁，再晚日复播。NORSE2019 匿名脚本实读实测独立 GPS，双官方目录核定 RAW 名义重叠，报告仅保留出处、时差和聚合。 [延长复跑](west_original_halfwindow_rerank_500/verification.json) · [艇位读取回执](norse2019_sailbuoy_c3a7_reference/receipt.json)

原始全池三臂各三种子仅在普通短 VH 有效点改分，先锁定七月再打开两期晚日，独立重跑两个回执逐字节相同。七月半径试验固定发报分值并核查最大一对一基数。丹麦轴向扩窗对照先复现既有 0／2 与逐格分数，ICES 留存官方端点和匿名聚合。 [训练复跑](west_original_halfwindow_rerank/verification.json) · [半径复算](west_july_association_radius/verification.json) · [丹麦回执](denmark_0674b9_fixed_axis_frequency/audit.json) · [ICES 回执](ices_datras_haul_native_reference/receipt.json)

西非双极化短窗提前固定三来源的前 32 名，按同裁片同脉冲测真实共位与 +24 斜距和 +16 多普勒错位。两次真实数据重新获取并逐字节核对聚合。 [锁](west_july_dual_native_peak/lock.json) · [复跑](west_july_dual_native_peak/verification.json)

追加匹配容量的匿名二分图回执独立逐字节相同。丹麦两点复用同一普通官方日档且在回波前锁定参照，随后重新读 32 个官方原生波形块。Lund 未保存原始轨迹，范围查询只保留明细计数和官方数据指纹。 [追加复算](west_july_append_reach_bound/verification.json) · [丹麦预锁](denmark_0674b9_sparse_motion_local_transfer/prelock.json) · [GPS 回执](lund_experimental_sail_trajectory_join/receipt.json)

双半窗留出验证维持同一裁片、输入能量和 31,069 个有效窗。三来源的原始和整窗功率排名及匿名值逐项重放，新增各组先冻结再匹配。独立复算逐字节相同。 [半窗复验](west_july_half_window_confirmation/verification.json)

等量双来源位置确认复现原 31,069 合法短窗及功率基线的名单摘要，先冻结两路最佳邻近名次与移位分支再进行两日原匹配。 [独立复算](west_july_polar_vote/verification.json)

西非尾部同位置、同规模频带与同一裁片嵌套窗读数独立逐字节相同。挪威 97 个几何偏移对照先冻结，复核相同五个参照观测与原 32 回波块。特隆赫姆读作者真值的条件与 ASF／CDSE 全日实查回执均保留。 [西非独立复查](west_july_tail_matched_native_power/verification.json) · [挪威回执](norway_06685c_offset_water_local_controls/audit.json) · [同期来源](trondheim_ntnu_native_reference/receipt.json)

西非全近侧备选复算独立实读并比较 31,069 个合法短窗，先冻结三来源五排序的等量查询再使用历史标签。两次均重现原 71／316 与 2／0 及整个聚合。 [复跑记录](west_july_shortlist_local_rd/verification.json)

同对象斜距顺序的三臂 300 等效轮实训在另一普通临时目录独立复跑。各臂阈值与完整匿名聚合逐字节核对，两个临时训练队列已自动清理。 [复验记录](native_rd_range_order_control/verification.json)

同对象斜距变换的三个学生完整执行 300 等效轮，有序学生与固定护带的原档折外和留出值逐项相符。七月尾部两窗、挪威固定局部运动投影和 NOAA／EuroGOOS 的真实公共样本都保留聚合回执。 [有序蒸馏结果](native_rd_range_order_control/results.json) · [西非尾部核验](west_july_polar_tail_support/verification.json) · [挪威执行回执](norway_06685c_dual_aperture_motion_support/audit.json) · [公共参照回执](noaa_usv_euro_hfr_reference/receipt.json)

西非七月单极化候选补集先锁定与原池及原告警位置的 200 米规则和盲查询顺序，再实际验证 64×17 VH 可测支撑，最后使用既有参考匹配。 [独立复算](west_july_polar_proposal_complement/verification.json)

同对象斜距乱序使用逐拟合对象稳定分配的非恒等排列，三臂共享原训练器及 300 等效轮预算。合成测试核查保留元素、同对象和同折稳定性。 [控制协议](native_rd_range_order_control/PROTOCOL_ZH.md)

西非七月包络完整独立复跑，折中阈值、整数证书与晚日聚合逐字节相同。NASA Gulf 与 S-MODE 记录官方目录配对、实际图头和登录响应，供独立参考入场复查。 [七月复跑](west_early_shore_envelope/verification.json) · [NASA 回执](nasa_airborne_gulf_smode_reference/receipt.json)

公开光学核查采用两组正式雷达突发元数据、四个匿名目录的成功阳性对照、原盲扫水域边界与 20 m SCL 像元中心实际相交。西非日期容量的整数证书第二次执行得到相同匿名结果。 [云分类读数](rfinject_mar2024_commercial_optical_admission/danish_scl.json) · [日期容量复验](west_geographic_date_control/verification.json)

西非七月新包络复现三项先前无岸分区的每个整数证书，预锁新阈值后才重建八、九月。晚日三类岸区计数与原始分层逐项相符。 [七月锁](west_early_shore_envelope/lock.json) · [晚日回放](west_early_shore_envelope/results.json)

西非重新核验全部 30,606 条历史普通分数、实际模式支撑、原共享预算以及 200 米一对一匹配。单次固定种子置换逐组保持地理类别计数，同时计算取消日期条件的精确共享预算。 [整数结果](west_geographic_date_control/results.json)

七月固定阈值与岸区偏移的整套西非试验已独立重复执行，锁及晚日匿名结果逐字节一致。 [冻结岸线独立复验](west_shore_frozen_transfer/verification.json)

西非固定岸线转移已获取七月全 11,012 个候选的两代 300 等效轮评分，落盘共享阈和偏移后才读八、九月。晚日 30,606 个候选的三个岸区数量与刚核验的后验整数项目完全一致，首轮保留各日期、身份类别、高召与严格档的匿名回执。 [七月锁](west_shore_frozen_transfer/lock.json) · [晚日实测](west_shore_frozen_transfer/results.json)

西非固定岸线转移试验使用同一 11,012 条七月与 30,606 条后续普通候选，先测试分数同值和共享计费规则，再复算 300 等效轮来源读数。 [待执行完的早锁试验](west_shore_frozen_transfer/PROTOCOL_ZH.md)

同斜距蒸馏首训用三个工作进程，独立复训用四个，锁及完整匿名聚合逐字节匹配。西非岸线分层完整复现旧候选、原生读数、原共享预算和 55 条已核实非船的缩小范围，再进行同一工程约束的历史容量计算。 [训练复跑](native_rd_range_feature_distillation/verification.json) · [历史整数结果](west_geographic_multiaxis_budget/results.json)

丹麦新 AIS 补查先复现完全一致的盲扫回执，再从既有普通官方日档核验完整 CRC 并流式检查共同时间前缀。两次独立进程得到相同锁和聚合，无附加归档。 [独立复验](denmark_0674b9_ais_stream_followup/verification.json)

300 等效轮同斜距蒸馏的四个学习臂分别按同一批量、样本序列与逐折实际模型更新完成。纯 RD、聚焦教师分类分数及功率护带控制精度与原余弦实验逐项一致。 [本次锁](native_rd_range_feature_distillation/lock.json) · [首次计时](native_rd_range_feature_distillation/runtime.json)

荷兰高分辨率索引以 43 个 HTTP 区间限读官方 SQLite 空间索引与相符记录，对两份实测 CPHD 的正式足迹及 2 km 邻域完成两种时区核查。10 km 探查达到自定读限。 [复算与读入回执](rotterdam_highres_bmo_range/RESULT_ZH.md)

300 等效轮的主对照记录各臂真实更新数、样本槽位、初始化和选点。新增同斜距特征蒸馏使用同一母采集划分及早期校准，已通过斜距顺序和方位池化的合成核验，整组结果待实训。另核验荷兰政府曝光时刻索引、鹿特丹的两景公开 CPHD 和美国市政府泊位图层。 [预算规则](TRAINING_COMPARISON_POLICY_ZH.md) · [新训练协议](native_rd_range_feature_distillation/PROTOCOL_ZH.md) · [独立公开来源回执](rotterdam_bmo_oceanside_civil_reference/receipt.json)

丹麦独立过境按预锁水域与时钟实际读取 32 个公开回波块，同多普勒和偏移多普勒使用同数量的参考格，盲票后再核对公开 AIS 档案索引。西非同频强侧全部早期锁及晚日聚合均独立逐字节复验。 [丹麦复算](denmark_0674b9_signal_background_transfer/PROTOCOL.md) · [西非复验](west_rd_directional_frequency_guard/verification.json)

西非冻结分数融合先复现稳健排序的早锁、晚日分数聚合与既有轴系结果。逐候选位置与原分顺序精确匹配，重复继承轴不改变旧证书，融合主结果独立逐字节重放。 [复算回执](west_rd_score_fusion_capacity/verification.json) · [支配关系补充](west_rd_score_fusion_capacity/dominance.json)

挪威四个已公开组件的盲峰数组摘要复现，四条固定顺序组合的盲统计先于 AIS 与海图查询再提交。西非新增冻结分数的支配关系核查另登记为补充。 [组合盲扫提交](norway_06685c_signal_spatial_followup/blind_combined.json) · [西非支配核查协议](west_rd_score_fusion_capacity/DOMINANCE_ZH.md)

哥德堡以实际官方同次 SICD 与 CPHD 内部轨迹、帧间定位和有限瓦片交叉核查。西非双极化相位残余复用既有普通实测相邻复相关，读取、早期锁和开发回放逐字节独立验证。 [哥德堡实测回执](gothenburg_c18_native_clock_support/receipt.json) · [双极相位复算](west_rd_polar_phase_innovation/verification.json)

挪威完整复演原 14,478 个水域格和 512 块公开回波，重放摘要一致。同频与错频保留清单先盲提交，后重取独立 AIS 和固定航标。 [盲扫结果](norway_06685c_blind_signal_controls/blind_signal.json) · [参照回执](norway_06685c_blind_signal_controls/reference_comparison.json)

西非角色费用用匹配边与共享计费行构造整数约束，原 11/9 与 9/7 最少费用精确复现。从最优见证逐行排除，另直接穷举三次预算的日期容量，主证书和日期补充均独立逐字节复现。 [复算回执](west_shared_budget_role_frontier/verification.json)

哥德堡读取实际 CPHD 文件头、XML、三个 PVP 和连续的非零复样点，独立港方历史到离港接口均获真实事件。保留雷达时间差、业务滚动期、公开名单覆盖范围和匿名汇总。 [公开原始相位与港靠回执](usace_gothenburg_closed_reference/receipt.json)

挪威各去重候选摘要、规则、原分与数量先于 AIS 和海图请求固定。西非四角相位头、直接配对核验均独立重放，气象和相位相关的几何身份未以标签强加。 [挪威盲候选提交](norway_06685c_blind_duplicate_burden/blind_duplicates.json) · [四角相位复算](west_rd_mixed_phase_rectangle/verification.json) · [直接配对复算](west_rd_mixed_phase_rectangle/phase_probe_verification.json)

挪威固定航标关联先通过既有预锁回执、扫描数值和候选数组摘要核验，再读取航标。公共几何目录回应有四处传输摘要变化，计算字段和波形核验信息相同。官方航标应答复现先前独立检查。 [重放与海图回执](norway_06685c_blind_chart_match/chart_join.json)

西非稳健缩放的五个匹配头复用既有模型和三种子 413/863 步。主实验和共用旧阈结果独立逐字节复现，无物理读数分支保留同可测性及继承总分。 [旧来源校验](west_rd_robust_scale_controls/existing_arm_check.json) · [复算回执](west_rd_robust_scale_controls/verification.json)

挪威两组各 256 公开来源块按原始条件窗重放，分别有独立公有波形字节见证。盲扫匿名汇总 SHA 在首次 AIS 请求前保存。固定航标图层重读及现有 250 m 几何精确复算，保留日期和匿名计数。 [盲扫承诺](norway_06685c_blind_OS_CFAR/blind.json) · [航标来源](norway_06685c_chart_controls/receipt.json)

西非同频双带的实测 64×33 样本与零位移、反向、错频对照逐窗匹配。主早期锁、晚日回放和同一批已知船/非船的连续评分成对统计经独立进程复核。 [主复算](west_rd_cross_band_group_delay/verification.json) · [连续复算](west_rd_cross_band_group_delay/paired_controls_verification.json)

挪威满分辨率岸外锚点复核以固定 10 m 网格预锁 TIFF 读数，实际范围读取 VV 与 VH 及同尺度局部水面环。公开 AIS 响应、输运字节与局部亮度统计只保留汇总。 [范围读回执](norway_06685c_full_grd_ais_anchors/receipt.json)

挪威四条参照、五次组合先固定，再读取 32 个实际回波分块，等面积和等选优预算按 48 个位移比较。两份同次 VV 聚焦图复核使用 35 个严格验证的字节范围。西非分位小头三种子两折分别 413 与 863 步，整轮装配、锁点和结果独立复现。 [挪威回波回执](norway_06685c_fixed_AIS_echo_response/audit.json) · [聚焦实读](norway_06685c_focused_review_admission/receipt.json) · [分位复算](west_rd_scene_percentile_transfer/verification.json)

西非奇偶脉冲探针独立复读原位真实短窗，重现主早期锁、晚日汇总及使用相同船/非船配对的错频连续读数对照。 [主复算](west_rd_pulse_parity_alias/verification.json) · [连续对照复算](west_rd_pulse_parity_alias/paired_controls_verification.json)

挪威固定窗口与两尺度网格按先前条件计数重新复算；Kystverket 匿名查询重得同一历史范围的 91 条有效定位、10 个标识键与原 4 条去重参照。对照逐组时刻、窗口起止及插值门限；结果只留聚合。 [同期交集回执](norway_06685c_ais_grid_membership/audit.json)

西非四臂依已发布三种子各 1,775 步和 42,600 样本槽，旧配对头各 2,363 步。全流程独立复现早期锁与开发回放。挪威两组真回波和 ASF、首行、地址与反号时钟用同一窗复核，精确生产 AUX_INS 与 AUX_CAL 通过官方校验。 [西非重跑](west_range_mode_locked_envelope/verification.json) · [挪威来源](norway_06685c_focused_clock_water/audit.json)

远斜距探针独立重读、相位轴和错频控制、早期锁和晚日回放逐字节一致。丹麦和爱尔兰共实读 42 件公开 NetCDF，丹麦 39 件逐一独立重读并复现摘要。 [远翼复验](west_rd_far_range_carrier_probe/verification.json) · [船载实读回执](atlantic_baltic_ferrybox_raw_cohort/receipt.json)

西非四个单 VH 短窗头沿用三个种子、142 个早期拟合对象、每臂每种子 1,775 步与 42,600 样本槽。OpenBLAS 单线程复现原冻结锁与结果。新增整域联合实验复核相同候选顺序、两个范围各六个分支的整数最优证书以及全结果独立重跑散列。 [复算回执](west_range_mode_shared_capacity/verification.json)

Copernicus Marine July FerryBox 匿名读取 34 个官方 NetCDF，共 6,657,209 B。独立复读未分页目录和一个完整 NetCDF 均与回执散列相同。保留官方来源与时间窗口聚合。 [实读回执](baltic_5996_cmems_ferrybox/receipt.json)

波罗的海时钟实测采用六个固定 64 脉冲窗、48 个共同海面频带，两种频谱读数及时间锁存对照。回执保存公开源字节数与散列；两件后发仪器档案核对官方 MD5。西非载波残差四臂各三种子为 2,363 步和 56,712 样本槽；早期锁和历史回放经独立训练逐字节复现。 [波罗的海实测](baltic_5996_beam_clock_readout/audit.json) · [西非独立重训](west_rd_carrier_residual_axes/verification.json)

西非复现先前真实及错配配对读数的闭包，加同日外部海图和重复非船的已核验集合。八项最小化计费的求解结果与重新计算的匹配和整数下界逐项吻合，整个匿名结果独立复跑逐字节一致。三个小型反例核验共用报警、同船重复和固定约束不可行。 [整数证明回执](west_pair_verified_nonship_capacity/verification.json)

波罗的海 5996 两组全距 64×17,218 RD 窗按固定脉冲复读，已核对历史全读的 46,385,292 个索引组合。35 项公开输入和 5 项边界查询留存回执。Ofotfjord 实读 2019 查询和 2022 年阳性 JPEG 范围；CorpsCam 公开帧清单及最近帧头均已核验。 [全距离回执](baltic_5996_whole_water_steering/audit.json) · [相机回执](ofotfjord_corpscam_clock_admission/receipt.json)

单 VH 跨半窗斜距模态的四臂三种子各以 1,775 步、42,600 个样本槽执行 300 等效轮。相位对照保持逐样本功率、单轨半窗频谱功率和各半窗协方差特征值。独立重训与历史回放的锁和结果逐字节一致。 [复算凭证](west_rd_single_vh_range_mode_transfer/verification.json)

新共享额度诊断复现既有配对头每个种子 2,363 次更新、原冻结点、旧条件闭包和同一关联图。逐候选宽松额度单独记录，真实及错配均采用同支持分层和 0–3 次全域共享额度。两次独立运行的匿名计数逐字节一致。 [共享额度覆盖与复核](west_pair_evidence_shared_budget/verification.json)

芬兰光学数据实读 2,629,632 B 并逐个核对源标注 MD5，18 个精确 Sentinel-2 产品均核验原时标与足迹。14 个光学时钟的四批全球 Sentinel-1 RAW 目录查询完整并比对地理交集。发布范围为来源、计数和脚本。 [公开目录核查](finnish_manual_optical_native_admission/screen.json)

格丁尼亚六块公开回波、1,409 个包头与跨相邻同次生产切片的实际姿态完成核验，固定海图水域两网格及三个错频读数均保存聚合。西非只用公布的固定物坐标和已有历史搜索支持，预定圆和同支撑错位对照独立重跑逐字节相同。 [原始回执](gdynia_2ae9_water_steering/audit.json) · [独立复算](west_chart_nonship_linkage/verification.json)

西非在读取晚日参照前锁定两套逐日要求和已有配对头约 300 等效轮，复核同一批序、初始权重和冻结原点。额度锁和匿名结果独立重跑逐字节一致。NOAA 多波束、MGD77、PANGAEA 和 Eurofleets 航测核查留存成功响应、阳性对照、航期和全日几何。 [额度复核](west_rd_pair_quota_transfer/verification.json) · [地球物理档案回执](marine_geophysics_navigation_admission/receipt.json)

Swansea 全连续包头和同次生产姿态、精轨、地球定向及两套突发钟均保留匿名证据。原始首包吻合 ASF，CDSE 同标识时钟早 1 小时的差异另记。复用 Swansea 上一已核网格，保持正向、反向和固定时钟对照。西非峰间连通的锁和晚日匿名聚合独立重跑逐字节相同。 [波束回执](swansea_iw2_absolute_steering/audit.json) · [连通复核](west_rd_interpeak_bridge/verification.json)

西非可调整船／非船配对与全部配对重跑同预算训练和两晚日评分，锁与匿名结果逐字节一致。三个损失测试检查同梯度、分差门槛和无入场对。Swansea 实读五个回波块并独立复核包头，以官方海图深度和两种时钟作 250／500 m 栅格复算。 [训练预算与对照](west_rd_reversible_pair_ranking/comparison.json) · [公开源回执](swansea_iw2_water_support/receipts.json)

西非沿方位的同次聚焦确认复锁两个七月区并回放两晚日，锁和汇总逐字节一致，确定性改分需同次聚焦输入。EMODnet 按许可实读 CC BY-SA 的帆船数据，公开源指纹已复核，仅保留日期及覆盖聚合。 [回放复核](west_rd_azimuth_focus_confirmation/verification.json) · [源回执](emodnet_oceanrace_native_sailboat_admission/receipt.json)

Swansea 五个回波块合计 1,322,907 B，校验 20 个时域内积及 Hann FFT 能量，公开网络复算的数值、突发字段指纹及回波对象均一致，保留 CMR 外层响应变化。西非同 IW 配对条带使用普通旧特征逐字节复现阈值与晚日汇总。法国航摄三 ZIP 的档案体和实测几何分别复跑。S1C/D 的精确匿名目录、渡运和 NOAA 分段结果保留在各自回执。 [Swansea 复算](swansea_iw2_calibrated_rd/verification.json) · [西非复算](west_rd_symmetric_band_guard/verification.json) · [航摄回执](cerema_ortho_native_water_overlap/receipt.json) · [特殊归档回执](s1cd_uncompressed_seattle_admission/receipt.json)

西非 SAFE 轨道斜距闭合按两次日期的同版公开注记和 NGA EGM2008 指定头、块复算。九月 581 个候选先固定同裁片的几何，248 个可覆盖三个位置，之后读取普通旧参照并匿名记录。短窗实测复跑逐字节一致。 [元数据复算](west_rd_vertical_reference/datum_verification.json) · [短窗复算](west_rd_vertical_reference/native_verification.json)

Swansea 公开实读分块 255,270 B。组 8 包时钟与公开 VV 突发目录对齐 0.975 ms，64×1,505 的未距压 FFT 能量核验通过。脚本可重跑公开输入并选择精轨；公开回执亦保留单独精轨步骤的摘要。 [复算代码](swansea_static_vessel_native/verify_berths.py) · [公开输入回执](swansea_static_vessel_native/receipt.json)

丹麦高程对照实读 32 个原生回波块共 6,832,151 B 及 EGM96 公共网格 2,710,815 B。正负高度候选冻结之后读取同期参照，两个零高条件各自重现 Hann 与双 DPSS 的历史得分承诺及匿名关联。点投影两项测试通过。完整网络测量执行一次，可运行 `denmark_iw2_geoid_grid/height_grid.py`。 [证据和复算](denmark_iw2_geoid_grid/RESULT_ZH.md) · [复核](denmark_iw2_geoid_grid/verification.json)

波兰 2AE9 公开六块原始回波实收 1,669,212 B，元数据 2,596,469 B。以明确绑定同一次 RAW 的 3C91 生产注记及精轨校核，5613 邻片另记。两个 64×1,093 的 RD 窗均为非零，傅里叶直接复算最大相对误差 4.37×10⁻¹⁷。由 `gdansk_gdynia_2ae9_transfer/measure.py` 按锁复算。 [几何锁](gdansk_gdynia_2ae9_transfer/LOCK.json) · [匿名测量](gdansk_gdynia_2ae9_transfer/receipt.json)

训练长度已重新核对 ESA 发布模型与固定配置、FIHL-Net 表 6、SARES-DEIM v2 实验细节和 SLA-YOLO §4.1。两个既有 `test_length.py` 套件的三个测试全部通过。既有 300／500 等效轮和延长更新数的实训结果可按各发布复算入口复查。 [论文和已执行预算](PEER_TRAINING_BUDGET_ZH.md)

波兰 PL-geoid2021 官方格仅实读两个小范围。正常高零点的参考场景高度写入几何锁，重读与原相同且哈希一致的七个已公开波形块。椭球零高分支复算最大差 4.44×10⁻¹⁵ dB。 [高程回执](gdansk_gdynia_geoid_sensitivity/receipt.json) · [校正锁](gdansk_gdynia_geoid_locked_rescore/LOCK.json) · [两类高度的实测回执](gdansk_gdynia_geoid_locked_rescore/receipt.json)

波兰 44A7 原生 RD 按精轨、格点及实际包头锁定两个泊位读出，保留合并前范围和七块负载校验值。直接匹配滤波内积及 DFT 与正常计算相符。 [几何锁](gdansk_gdynia_native_geometry/LOCK.json) · [实测回执](gdansk_gdynia_native_geometry/receipt.json)

西非三种子分差比较锁定相同候选、等 RMS 及同原分档和支持的权重交换，重新验证固定 0.25 倍分支，完整结果逐字节一致。五月与七月初的既有候选以球面与 WGS84 同日唯一身份核查复算。VENµS 和 ShipWakes 保留完整索引边界和公开时空查询。 [三种子复验](west_rd_residual_seed_spread/both_tails_verification.json) · [较早候选复验](west_rd_pre_july_input_admission/verification.json) · [光学回执](venus_shipwakes_native_clock_screen/receipt.json)

同角色分组只读取七月训练区候选与公开参考，用 200 m 同角色图及 50／100／200 m 代表检查，不使用校准或晚日成绩。匿名准入记录逐字节复算。 [分组复核](west_rd_nonship_group_supervision/verification.json)

西非两日原训练去重前峰数与 240 m 候选位置精确复现，实读新峰短 VH 支持，独立核对匿名总量。近距补样从同一训练域核对真实双极化、共位上下文和短 VH，三种子配对及七月阈锁独立复跑。CLS 保存作者 60 景时标表对照和官方 5 个目录核验，波兰保存所读两个同次突发包时钟与复数支持。 [关联复核](west_rd_train_proposal_admission/verification.json) · [补样复验](west_rd_missed_nonship_training/verification.json) · [CLS 回执](cls_label_archive_complete_screen/table_receipt.json) · [波兰回波回执](gdansk_gdynia_static_civil_pair/receipt.json)

西非两种原拟合头的中心校正、等幅度缩小及固定系数全量重跑。四份匿名锁和聚合逐字节一致。正式评估候选不参与。无身份改分约束累计相同的训练暴露，复跑核对批次、初值、早期已知标签匹配与整域结果。公开光学与爱尔兰港区保留服务时空交集、照片或资料读取字节及边界。 [中心与幅度](west_rd_residual_centering/RESULT_ZH.md) · [固定系数复验](west_rd_residual_centering/point_fixed_verification.json) · [无身份约束复验](west_rd_unknown_score_anchor/verification.json) · [光学查询回执](openaerialmap_rf_coastal_intake/oam_receipt.json) · [爱尔兰时空回执](ireland_d3c7_harbour_archive/receipt.json)

西非 ±1 logit 双向改分与三个等预算排序损失的早日锁及晚日汇总均逐字节复算，排序臂及点损失配对检查相同批顺序、初始权重、数据覆盖与基线。NOAA 船载测深核验实际母景几何、三个时间窗及公开查询阳性对照。Limhamn 核验 9 个公开媒体地址的目标日档案，并实读非同期参照的 JPEG 页首。 [双向复验](west_rd_signed_union/verification.json) · [排序预算比对](west_rd_tail_objective/comparison.json) · [测深回执](noaa_csb_native_coastal_reference/receipt.json) · [相机回执](oresund_limhamn_camera_archive/receipt.json)

西非三种覆盖的 200 m 一对一乐观上界独立重放，逐项对齐旧共同支持的有限幅度结果。锁与完整聚合逐字节一致，并按只计明确非船复核相同上界。 [支持边界复验](west_rd_support_expansion_envelope/verification.json)

挪威不重叠双窗按 128 脉冲的起点间隔锁定，并与同数量重叠双窗及 16 窗原分比较，双窗和上轮裁剪的完整锁与聚合均通过独立复算。西非在原 30,606 候选、200 m 关联和冻结分数上复算漏检分类及单阈乐观上界。亚得里亚海使用两个相机机构和 CMR 的同次聚焦突发，ADC5 使用官方统计成员、PortWatch 船次日统计及光学查询。 [双窗复验](norway_rd_disjoint_pair/verification.json) · [漏船上界复验](west_rd_missed_ship_opportunity/verification.json) · [相机回执](adriatic_e642_camera_archive/receipt.json) · [港口回执](ecuador_adc5_independent_port_scope/receipt.json)

西非弱船配对在共同 30,606 候选和每种子 1,988 次更新下独立重训，七月锁与整域聚合逐字节一致。挪威七臂和核心海面窗重叠统计各独立复算。Labrador 使用 Amundsen 公开船载导航与近时固定站档，ADC5 使用 NASA 足迹、同轨聚焦突发和公开原始 Zarr 实读回执。 [弱船复验](west_rd_weak_positive_pair_weight/verification.json) · [挪威复验](norway_rd_window_robustness/verification.json) · [脉冲支持](norway_rd_window_robustness/window_overlap.json) · [导航回执](labrador_sep2022_independent_nav/receipt.json) · [ADC5 回执](ecuador_adc5_port_admission/receipt.json)

挪威六臂全候选的排序及三种并集在读取 AIS 前锁定，二分前缀和独立匹配复核 200 m 首次可达排名。ICOS 船载航次使用经公开目录绑定的日期 CSV 和 Zarr 时空样本，另外核验近时观测确为固定站。 [排位复验](norway_rd_rank_suppression/verification.json) · [原档回执](baltic_icos_ship_admission/receipt.json)

挪威后置标准分融合完整复算两个真实组的原 Hann 和 DPSS 分数、16 窗选择、候选和配对。原先的含源 CNN 固定 16 窗执行入口也独立逐字节复验。 [局部融合复核](norway_rd_postscore_fusion/verification.json) · [旧入口复验](norway_dpss_guided_window/verification.json)

西非功率指数三臂各三个配对种子独立重训，七月锁和完整候选聚合逐字节一致。芬兰船载档案使用原母片、近三分钟与目标日查询，包含实际时空过滤阳性对照及三组完整 VV 突发多边形复核。 [训练复验](west_rd_exponent_agreement/verification.json) · [船载复算](baltic_syke_ferrybox_reference/check.py)

大贝尔特按公开 ZIP 的精确范围、成员长度与 CRC 读取原图、标签和时标，只保留匿名汇总。伊比利亚和英爱按完整日期、轨道和产品名核实的公开目录绑定五次 RFInject echo，对官方船载导航做完整日或时间包络复核。 [原帧回执](great_belt_camera_frame_validation/receipt.json) · [回波和船载回执](iberian_open_fleet_admission/receipt.json)

丹麦等能量融合先复现原三臂，同两组的两个复读取数据及锁逐字节一致。挪威两臂共用原短窗指引和实际128脉冲窗，独立复现固定阈和等量诊断。查尔斯顿公开相机以同次 CPHD 与 GEC 目录及实际 HTTP 受限回执核验覆盖。 [丹麦复验](denmark_iw2_equal_power_mix/verification.json) · [挪威复验](norway_dpss_hann_equal_blend/verification.json) · [相机源码](charleston_webcoos_reference/check.py)

丹麦三窗谱线和正交分支在锁日前通过纯复指数与整体缩放试验，两次完整公开波形复读和配对承诺一致。西非四臂按共同实际 64×17 支撑及 300 等效轮双复跑，独立重读锁与聚合。 [谱线复验](denmark_iw2_spectral_line/verification.json) · [训练复验](west_rd_dpss_residual_transfer/verification.json)

挪威 16 窗对照独立复现原短窗指引、128 脉冲 Hann 谱和原固定点评价。波形在内存逐窗读出，三类统一几何及原指引，匿名锁后匹配四条同期公开航迹。 [16 窗复算](norway_dpss_guided_window/verification.json)

丹麦同谱宽双 Hann 两次独立复读 32 个波形对象，保持原三臂并逐字节复算匿名锁。挪威另一次真实采集按每组 81 个原生谱窗和原评价规则重建 Hann及两种 DPSS，独立复核与输入来源逐项记录。渔业 DCA 以官方归档中央目录和限量可校验前缀核对完整目标日。 [等宽复验](denmark_iw2_bandwidth_control/verification.json) · [挪威复验](norway_dpss_cross_acquisition/verification.json) · [DCA 回执](norway_ers_reference_intake/receipt.json)

丹麦双窗谱两次独立取得 32 个公开波形对象，各次复现原 Hann 承诺及所有分支匿名结果。西非多间隔相位闭合三臂各三种子的校准锁和回放逐字节复现。大贝尔特科学／元数据两个编号分别取同名 CMR 公共记录，匿名交付用 64 字节限额。 [丹麦复验](denmark_iw2_multitaper/verification.json) · [西非复验](west_rd_lag_phase_closure/verification.json) · [交付回执](great_belt_raw_delivery_crosscheck/receipt.json)

大贝尔特用公开相机 ZIP 范围目录和小标签成员复核同期计数，同时核对 CDSE、CMR 及分突发时空条件。丹麦第 30、33 组以原冻结候选复算峰值和两种质心，固定计数与半径，先锁中心再读官方 AIS。 [相机复算](great_belt_camera_raw_admission/screen.py) · [定位复验](denmark_nms_centroid_ablation/verification.json)

十月 IW2 复算 11 个公开回波元数据、ASF 同次聚焦几何和官方 AIS 窗口。Ai2 两次独立读取固定 SQLite 快照，匿名聚合逐字节一致。西非 300 等效轮四臂各三种子独立重训，冻结锁和回放字节一致。 [十月复算](denmark_october_iw2_refcheck/check.py) · [Ai2 复算](ai2_manual_reference_join/verification.json) · [训练复算](west_rd_neighbor_score_stability/verification.json)

丹麦新增十组的公用精轨、包头、几何和官方 AIS 聚合重读一致。第 30 组固定盲检波形逐块通过三次独立字节复核，锁和关联结果一致。事后诊断独立输出。 [覆盖复核](denmark_other_iw2_admission/verification.json) · [盲检复核](denmark_iw2_group30_blind/verification.json)

丹麦第 33 组的盲搜索锁和同期 AIS 匹配两次逐字节一致，每次核对 26 个公开源对象。原生已知位置与紧凑注记聚焦结果独立重复。西非固定 300 轮强脉冲删样及错移对照逐字节重现。 [盲检复算](denmark_april_iw2_focused_reference/blind_support_verification.json) · [可见性复验](denmark_april_iw2_focused_reference/visibility_verification.json) · [西非复验](west_pulse_trim_leverage/verification.json)

丹麦公开 AIS 日包本地原版本与远端中央目录核验一致，两次顺序扫描到 05:28:09，匿名结果逐字节重现。西非固定 300 轮复侧轨对照锁和回放逐字节重现。缺地理的科考记录使用官方航次和位置档补核。 [船位复验](denmark_april_iw2_focused_reference/official_reference_verification.json) · [训练回放复验](west_guard_conjugate_prediction/verification.json) · [科考复算](research_ship_missing_geography/RESULT_ZH.md)

丹麦同次 VV/VH COG 只读四个几何小窗，累计 6,724 对实际样本，两次独立读取聚合逐字节一致。西非 2019/2020 的两次年度工作簿覆盖和冻结分数回放也逐字节一致，旧 2017/2018 结果逐项复现。 [成像复验](denmark_april_iw2_focused_reference/verification.json) · [年度对照复验](west_year2020_thermal_replay/verification.json)

丹麦 IW2 完整 64 个原始脉冲重建 64×20,688 RD，原生波束与几何计数经独立包头及精轨复读。NASA 双载荷标准表两次完整响应的源指纹及 84 个固定项目一致。NOAA、R2R 和分钟船载导航分别用公开接口核对。 [丹麦几何复核](denmark_april_iw2_geometry/verification.json) · [NASA 复核](west_same_date_thermal_reference/verification.json) · [科考复算](research_ship_track_admission/RESULT_ZH.md)

威尔士 82C1 的原始回波和精轨、生产标定公开载荷独立复读一致。CMR 传输文本发生变化，实际使用的名字、时刻和多边形按规范化内容核对一致，报告科学数值变化为零。另核对 Erebus 调查现场停档、RNLI 事件时段和 Cefas GPS 档的时间间断。 [回波复算](celtic_82c1_georeferenced_rd/verification.json) · [事件与 GPS](wales_82c1_event_evidence/RESULT_ZH.md)

威尔士同一 CMR 母景用于 NASA 地图瓦片、S2／Landsat 目录、两套 VIIRS 阳性对照和 M5 小时站点校验。West 同极化内外环的真实、幅度、相位和匹配错置在同一原候选及固定日期重放，锁及汇总独立复跑字节一致。 [光学回执](wales_optical_support/verification.json) · [位置回执](wales_external_nonship_sites/verification.json) · [尾部复验](west_rd_antipodal_tail/verification.json)

`houston_full_scene_ais/scan_scene.py` 用单个连续 HTTP 响应独立复读 NOAA 同一日档，与离散连续范围所获完整源指纹相同。保持 27 个候选地理形状和原时间检查，匿名复算全部同次突发。 [字节与结果核验](houston_full_scene_ais/verification.json)

`houston_full_ais_time/full_day.py` 核对官方日档连续范围、ETag 和完整压缩帧，并在绑定海图后仅保存聚合。 `wales_icoads_reference/evaluate.py` 独立读取官方五字段 DAP，复现日档源指纹与 威尔士母景时序统计。西非主试与原分锚定的锁和回放均独立逐字节复现。 [完整 AIS 复验](houston_full_ais_time/verification.json) · [ICOADS 复验](wales_icoads_reference/verification.json) · [西非复验](west_rd_ring_spread/anchored_verification.json)

`houston_ais_clock_sensitivity/sensitivity.py` 用两个精确公开范围重现 4 MiB 源指纹，并逐突发核对原时间计数及报告速度的正反号比较。 `houston_iw_acquisition_plan/plan.py` 枚举 16,383 个组合，按水域分层和重叠去除给出名义取数顺序。 [AIS 核验](houston_ais_clock_sensitivity/verification.json) · [面积规划](houston_iw_acquisition_plan/result.json)

休斯敦先锁官方海图掩膜和 27 个公开突发几何，再读取准确 4 MiB NOAA 前缀并以同突发的时间及水域关联，匿名保留来源与计数。A50C 的匿名精确范围两次读取一致，独立比较逐包和批量复数解码，并比较直接相关与密集 DFT 的读数。 [休斯敦验证](houston_ais_scene_coverage/verification.json) · [双极化核验](a50c_native_dualpol_rd/RESULT_ZH.md)

`houston_iw_burst_area/burst_area.py` 实读官方 VV 注记与 NOAA ENC，将 27 个真实同次目录突发的候选水域按 UTM 并集复核。 `west_range_psf_persistence/range_psf.py` 的同支持、相位无关和扰时对照在七月预锁，另进程复算锁及匿名统计。 [休斯敦复算](houston_iw_burst_area/RESULT_ZH.md) · [西非复验](west_range_psf_persistence/verification.json)

`west_mamba_500_extension/extend.py` 使用相同的 204 个拟合候选和三种子，先锁 500 轮七月校准，再做历史晚日回放。第二进程重训的锁和匿名聚合逐字节一致。纽约湾固定三窗显式保留末窗零差分时延支撑，先写实测支持网格摘要，随后对整个 NOAA 档案实施映射和短窗参照复算。 [训练验证](west_mamba_500_extension/verification.json) · [纽约湾验证](ny_bight_oct01_wide_reference/verification.json)

`norway_rd_velocity_bank/velocity.py` 在同一有效面积和窗口上先锁定速度假设候选聚合，再匹配历史 AIS。两个独立进程的搜索锁和回放聚合逐字节一致。 [对照预案](norway_rd_velocity_bank/PROTOCOL_ZH.md) · [复算摘要](norway_rd_velocity_bank/verification.json)

`west_guard_timing_loss_budget/loss_budget.py` 在七月锁定允许一至两艘损失的备选模型与等实测支持的原分对照，晚日结果独立复算。`borneo_two_date_focused_persistence/persistence.py` 两日期同几何锁定后只读原生 COG 瓦片，比较同一地点和邻近水域。 [规则与核验](west_guard_timing_loss_budget/RESULT_ZH.md) · [跨日期读取](borneo_two_date_focused_persistence/RESULT_ZH.md)

`borneo_3aed_grd_fixed_crosscheck/grd.py` 先锁定公开海图、海域定位点、几何水面对照和公开 COG 范围，随后实读两个极化各三块；独立回放锁和结果逐字节一致。`borneo_disjoint_facility_echo/repeat.py` 保持原对照且加入互不重叠的真实波形。`west_guard_timing_interaction/interaction.py` 重建七月隔离拟合、逐阈锁定和晚日匿名结果。`new_orleans_feb09_official_reference/verify_scene.py` 与同目录地图验证分别核对公开 CPHD、官方 NOAA 船位前缀和公开制图水面。 [GRD](borneo_3aed_grd_fixed_crosscheck/RESULT_ZH.md) · [波形](borneo_disjoint_facility_echo/RESULT_ZH.md) · [剔警](west_guard_timing_interaction/RESULT_ZH.md) · [候选参照](new_orleans_feb09_official_reference/RESULT_ZH.md)

旧金山 `sf_dec04_official_projection` 保留 NOAA 日期档时间全扫描、逐页几何范围和六分钟窗口的公开船类及速度复核收据；原始船位在内存筛选。`west_carrier_envelope_transfer/carrier.py` 按两份事先规定的脉冲长度重建历史数据支持，对真实残余多普勒预测与反号作冻结评估，锁与匿名结果分别复算。 [NOAA 抽取](sf_dec04_official_projection/RESULT_ZH.md) · [残余多普勒对照](west_carrier_envelope_transfer/RESULT_ZH.md)

`borneo_3aed_facility_echo/contrast.py` 先按同次公开姿态代理、地面与方位增益范围锁定两个 64 脉冲窗，再实读对象，以同窗近水、异相和非相干量作对照。`baltic_clutter_scan_transfer/scan.py NEW_RESULT.json` 复算两组真实距压回波，按固定左带偶数块拟合循环频率偏差，保留同组和跨组留出，匿名聚合独立重读字节一致。 [波形对照](borneo_3aed_facility_echo/RESULT_ZH.md) · [扫频复验](baltic_clutter_scan_transfer/RESULT_ZH.md)

`borneo_3aed_fixed_calibrated_pattern/pattern.py` 实读两份同采集生产清单和对应 AUX_CAL，延续首尾包、同次轨道和既有设施几何，独立计算每个轴偏以及同一窗的数量。 [代码和回执](borneo_3aed_fixed_calibrated_pattern/RESULT_ZH.md)

`borneo_3aed_fixed_range_controls/controls.py` 复用公开轨道和合规海图入口，实读两组首尾脉冲，核算完整斜距、居中及偏零多普勒几何。发布仅含匿名汇总。 [源码和回执](borneo_3aed_fixed_range_controls/RESULT_ZH.md)

`baltic_production_antenna_support/study.py OCEAN_GEOJSON NEW_RESULT.json` 使用同次清单和 AUX_CAL 实读复算原海格，不追加科学回波。两次扩展复算逐字节一致。`borneo_3aed_water_read/probe.py` 在真实 Sentinel-1 回波核查距离相关、方位 DFT 和 Parseval。`boston_march15_official_reference/read_boston.py` 流式核实公开 AIS 日档的一部分。`west_range_ambiguity_admission/admit.py` 用普通裁片头核查距离模糊的母点支持。 [生产标定](baltic_production_antenna_support/RESULT_ZH.md) · [原生窗口](borneo_3aed_water_read/RESULT_ZH.md) · [独立参考](boston_march15_official_reference/RESULT_ZH.md) · [母点可见性](west_range_ambiguity_admission/RESULT_ZH.md)

`west_shared_guard_resolution/study.py PROJECT DATA NEW_RESULT.json` 复现三组已有七月小头及两历史过境的共用规则上界，两次执行的匿名结果字节一致。`west_receiver_common_mode/study.py` 独立复核四日真实 VH 距压窗的跨远距离块同时瞬态。`borneo_3aed_fixed_reference/probe.py` 与 `commercial_simultaneous_civil_looks/verify_pair.py` 分别核查固定设施参照和两星同刻 CPHD 元数据。正式工程确认资料保持原未评分状态。 [共用规则](west_shared_guard_resolution/RESULT_ZH.md) · [物理脉冲](west_receiver_common_mode/RESULT_ZH.md) · [固定设施](borneo_3aed_fixed_reference/RESULT_ZH.md) · [独立几何](commercial_simultaneous_civil_looks/RESULT_ZH.md)

`long_beach_aug16_official_references/score.py WAVE_DIR VERIFY_DIR RESULTS_DIR` 核对两套独立当前实测候选和原子档全部命中，再流式校验 NOAA 完整日档。`sf_dec06_rd_detection/study.py` 复现双岸线搜索、实际 1 MiB 波形和固定报警的真实参照，独立重跑逐字节一致。直布罗陀海陆分别用岸线和原生 10 m 像元核查，公开 SARFish 留出目录与洪都拉斯湾海洋观测均另有有限请求复查。 [长滩回执](long_beach_aug16_official_references/RESULT_ZH.md) · [旧金山回执](sf_dec06_rd_detection/RESULT_ZH.md) · [直布罗陀参照](ls_ssdd_gibraltar_coast_reference/RESULT_ZH.md) · [留出与海洋观测](sarfish_holdout_honduras_reference/RESULT_ZH.md)

`ls_ssdd_gibraltar_registration/read_author_tiles.py TEMP` 匿名读取登记的 56 个小成员。`register.py` 固定概览配准，`native.py` 在原生四块复核后，由 `footprint.py` 生成匿名名义覆盖统计。两次回放的冻结与三个计算输出逐字节一致。 [复算入口与回执](ls_ssdd_gibraltar_registration/RESULT_ZH.md) · [高雄 CPHD 元数据](umbra_thesis_taiwan_match/RESULT_ZH.md)

`ls_ssdd_test_grd_source_geometry/probe.py AUTHOR_ZIP_CENTRAL_DIRECTORY` 限量实读官方 VV 定位和作者 JPEG 头、VOC 元数据，核对手册产品和地区。`non_sar_catalogue_coastal_screen/screen.py CMR_CACHE replay.json` 检查外部光学目录时空交会。`umbra_thesis_scene_match/probe.py` 用有限头和 PVP 验证三港孔径推荐网格。 [源图几何](ls_ssdd_test_grd_source_geometry/RESULT_ZH.md) · [光学目录](non_sar_catalogue_coastal_screen/RESULT_ZH.md) · [Umbra 研究](umbra_thesis_scene_match/RESULT_ZH.md)

`october_fixed_alarm_motion/audit.py PROJECT DATA` 先重现纠正后的雷达锁，再固定四个原报警排序及同一报警配对，最后读取历史速度计分。`--verify` 从头核对冻结和匿名聚合完整字节。`ls_ssdd_whole_scene_l0_admission/probe.py RF_INJECT_NAMES_JSON` 用限额范围请求、作者划分和官方目录复查五幅测试影像的同次 Level‑0 与可读范围。 [位置复核](october_fixed_alarm_motion/RESULT_ZH.md) · [整景入场](ls_ssdd_whole_scene_l0_admission/RESULT_ZH.md)

`october_corrected_split_ranking/split_rank.py PROJECT DATA` 检查固定真实脉冲序号、正确距离半区、分数和位置摘要，在开启历史 AIS 前冻结十种评分。加 `--verify` 核验锁与匿名聚合完整字节。历史交叉配对独立保留；外部日栅格与 NASA GIS 核查各自有有限请求复现入口。 [距离半区修正](october_corrected_split_ranking/RESULT_ZH.md) · [交叉配对](october_disjoint_split_ranking/RESULT_ZH.md) · [外部日栅格](october_daily_external_raster/RESULT_ZH.md) · [NASA GIS](iss_optical_overlap_probe/RESULT_ZH.md)

`independent_reflector_crosscheck/probe.py` 验证澳大利亚、CEOS 和 BGS 标定参考点与公开原始母景的空间交集，并复查 Wettzell 独立正射影像及坐标证据。 [反射器坐标检查](independent_reflector_crosscheck/RESULT_ZH.md)

`sf_dec05_aperture_length/compare_aperture.py` 在同一 2,048 频率样本下重建 Umbra 的 64／256 脉冲孔径对照，并复查中间 64 个脉冲的复数值摘要。`--verify` 逐字节核验锁与评分。 [孔径对照](sf_dec05_aperture_length/RESULT_ZH.md)

`wettzell_calibration_admission/probe.py` 可重建另一公开 IW2 过境的突发匹配、同次生产时标，以及两组三十二脉冲的有限波形区间目录。结果是标定入场证据。 [Wettzell 报告](wettzell_calibration_admission/RESULT_ZH.md)

`sf_dec05_rd_detection/replay.py` 重读 64 个实测波形脉冲并锁阈后评分，`--verify` 逐字节复算。`sf_dec05_beam_mask/audit_water.py` 独立核验厂商方向图和共同水面。`ireland_d3c7_reference/probe.py` 复算爱尔兰 IW 公共原生块及观测入口。

`west_norway_d14f_reference/probe.py` 读取确切公开 SLC 目录、有限 IW 原生包头与一块复回波，并复核独立科考、光学和港口参照能否用于同次过境。 [挪威入场核验](west_norway_d14f_reference/RESULT_ZH.md)

`valencia_physical_timing/physical_timing.py` 在两处已锁定的固定地物上复算生产距离零点和双程光程，并用 `--verify` 核验数字结果。`valencia_slc_burst_time_reference` 内两程序独立重建公开突发时标和同次生产 PP1。`sf_authoritative_water_pair/water_pair.py` 复取官方岸线及独立船位，核验公开 FX 采集的潜在参照集合。 `sf_dec05_supported_refs/check_support.py` 复核其中 12 月 5 日五个参照的 64 脉冲共同几何入场。

`west_mamba_length_profile/duration.py DATA` 以相同三种子和 204 个候选全批复算 100、160、300 轮。先为所有分支锁定七月阈值，再跑两个历史晚日。`--verify` 对照锁和匿名聚合的完整字节，临时权重和候选级缓存自动清理。 [实测和复算](west_mamba_length_profile/RESULT_ZH.md)

[公开训练长度口径](PEER_TRAINING_BUDGET_ZH.md)汇总近期各层级 SAR 船检的公开配方、更新数证据和项目的主训练档。`valencia_electronic_beam/probe.py` 可匿名复取同次生产清单、历史 AUX 和实际包头，复查相对方位代码及俯仰图样。

`october_envelope_position/correct_envelope.py` 重建同一 75 个报警，匿名实读具名官方 AUX_CAL，冻结包络位移后复核历史航迹。`--verify` 逐字节核验，`--diagnose` 重建事后方向检查。

`valencia_attitude_frames/probe.py` 复核姿态旋转约定、精密地球定向及物理右视。`iceland_polar_holdout/polar_holdout.py` 复算同一原生裁片的双极化共同支持和 互斥脉冲留出。

`valencia_downlink_attitude/probe.py` 匿名复取同次姿态记录、官方目录和实测头部时间。`opensar_rfi_florida_reference/probe.py` 与 `daily_prefix.py` 复查发布裁片、PMEL 历史查询和 NOAA 日档的有限前缀。

`october_tops_window_transfer/transfer_windows.py` 用相同海面和冻结模型复算七段 16 窗对照，`--verify` 独立重跑并对照匿名回执。`valencia_grd_second_locality` 保持选定参数做原生第二处空间留出。`west_chart_native_rd_short` 复核 32 脉冲的固定对照覆盖和公开访问边界。

`baltic_2024_aisstream_points/probe.py --verify --compare-dma` 复读第二套 AIS 并与本地普通官方档做匿名重叠核验。`west_chart_native_rd_tiepoint/measure_native.py` 与 `pulse_ceiling.py` 复核海图位置的原生完整窗与连续脉冲上限。

`norway_beam_window_gate/gate.py` 按实际经验中心复算 16 窗与等量 PRF 对照，`--verify` 独立反复检查输出。`valencia_grd_static_alignment/align_static.py` 复算分区建筑与局部邻窗。`west_chart_grd_tiepoint/measure_tiepoint.py` 复算五期公开 GRD 固定点。`us_2024_iw_point_admission` 记录真实 NOAA 投影组与 ESA 目录足迹。

`inland_missouri_july08_iw/probe.py` 复核 NOAA 日期档的定量读取边界，`probe_support.py` 复核公开 VV 数组元数据和 USGS 局部水文地图。

`west_rd_update_count_anchor/update_count.py` 复用固定训练对象、种子、候选输入和七月锁点规则，复算 42,800 次更新。加 `--reference esa` 复算 7,800 次，加 `--verify` 独立重训并核对匿名回执。 [训练预算说明](west_rd_update_count_anchor/RESULT_ZH.md)

`valencia_port_ground_readout/static_readout.py` 与 `grd_annotation.py` 分别复算码头邻窗诊断、同次 GRD 注记和精轨的一致性。`west_2020_chart_independent_reference/source_receipt.json` 保存西非固定设施、光学质量及船载气象档案的匿名核验摘要。

`valencia_port_target_window/target_window.py` 复算同次港区较晚窗的波束指令筛选、斜距检查、限量公开回波读取及 RD 变换。大范围波形保留在内存，仅公开匿名回执。

`labrador_iw_march15_admission/probe.py` 复核同次原始目录、母产品海域交集、匿名波形元数据及公开船位来源的实证覆盖边界。

`west_review_budget/review.py` 复用父级 SAFE 护带拟合，按六档原分优先复核尝试冻结七月阈。`prefix_capacity.py` 用增广路复算理想最小复核量。`valencia_rd_footprint/footprint.py` 用同次 POEORB 和逐脉冲包头核对早段瓦伦西亚两个 RD 窗的斜距范围，`aux_probe.py` 复核公开仪器注记。

`s1_iw_valencia_may2025/probe_echo.py` 重建已核实的回波短窗，`probe_port.py` 核查同期港口真实到离时间及证据边界，`probe_ship_weather.py` 提供实际限窗公开来源查询；逐点参考档选择依据另见 `valencia_may_point_sources`。

`west_vh_time_boundary_recovery/recovery.py` 在既有工作点分解可测范围与不可调阈值界，`raw_axis_audit.py` 核对 47 个明确非船的已记录矩形、裁片边界及 SAFE 注记。`west_vh_parent_mask/parent_mask.py` 训练三路小头并复算七月锁点，`--verify` 核对匿名结果。

`baltic_ground_search/official_auxiliary.py` 核对同版 ESA 公共 AUX_INS，`blind_grid.py` 执行两个 64 脉冲中心窗口的实际地面网格读数。

旧金山湾辅助核验的 USGS 水面及同期 AIS 汇总见 `sf_federal_water_mask/sf_nhd_water.py`，另用 `independent_sf_fx64_probe` 的公开回波读出程序复算双景的测量 RD 窄带。水面地图交集、信号窗口和检测器实际搜索面积使用独立字段。

`independent_open_pair_novel/sf_pair.py` 复核同次原始相位历史、聚焦产品和目录共同足迹及同期 AIS。`independent_open_pair_novel/boston_pair.py` 保留 NOAA 前缀尚未覆盖目标时窗的证据，不据此估计船数。

`west_early_shared_guard/guard_admission.py` 用同定义 64×17 原生 VH 读数复算三个辅助日期，供应 133 艘船与 50 个明确非船。`west_early_guard_expansion/expansion.py PROJECT DATA` 在 2,088 步/种子比较等容量监督及置换。`--verify` 复核三个匿名聚合。

`baltic_full64_signal_validation/validate_bursts.py` 复算完整 RFInject VV 两组回波的长脉冲序列和所有滚动 64 脉冲变换，`clock_geometry.py` 对照更新后的时间容差和名义覆盖。两个程序均不生成正式独立评分。

`west_rd_training_length_profile/length.py PROJECT DATA` 在同一个 337 参数模型家族上复算四个完整余弦日程。每种子更新为 696、1,392、2,088、3,480 次。四档使用相同的七月普通拟合和单独空间校准，300 轮旧锁与回放逐项核对。加 `--verify` 独立重训并逐字节核验。

三个学生均为 337 参数、每种子 2,088 步，等效 300 轮。`west_rd_cutoff_training_300/train_cutoff.py` 复现固定阈锁定与匿名历史聚合；`west_rd_cutoff_training_recal/recalibrate_students.py` 用同样训练和预先分离的七月校准区重选统一阈。两套结果独立逐字节复核。

`charleston_aug26_first_complete/read_afternoon.py` 按时间、几何和身份依次读官方点档，两个配对实现一致。`baltic_azimuth_support/azimuth_support.py` 对固定回波块核算零多普勒与名义 TOPS 共享窗口，并以实读的两个跨块窗口单独验证脉冲连贯性。`baltic_july_regional_access` 保存区域覆盖和历史接口阳性对照。

`charleston_aug11_morning_complete/read_morning.py` 完整验证十组时间、三个活跃组地理、一个有扩框记录组的身份与类型。全部锁定时间规则均核查，两个独立插值实现一致。

`west_rd_verified_nonship_neighbors/neighbors.py` 保持既有切分阈，用明确非船和已知船的七月邻域重新选择只降分幅度。`west_rd_nonship_recalibration/recalibrate.py` 复用相同三类分数和候选，在相同七月两日独立校准合计 80% 召回和严格档。两套锁和匿名结果独立逐字节复算。

`baltic_sea_chunk_support/chunk_support.py` 复算波兰名义海面所需公开块与字节，通过两处近岸地理约束的实测 VV 窗核查计划。`baltic_ais_resilient_stream/range_stream.py` 用同一 ETag 的顺序前缀复核 05:00 附近报位，保留未完成全日 CRC 和母足迹外未知。

`charleston_aug26_complete_brackets/read_brackets.py` 先完整验证 NOAA 四个行组的时间列，再仅提取有同期时间记录的两组几何、身份、船型，在内存做全量跨组配对。两套插值核验逐项对账，实际接收 33,294,968 B。

波罗的海独立准入代码 `baltic_rf_free_coverage/coverage.py` 用官方突发及实读首包复核 36 组时钟。`range_geometry.py` 用真精轨和名义脉压滞后构造斜距诊断。新增 IW2 三段和 IW3 两段取件生成原生 RD 短窗；IW1 两段不足的失败保留。`echo_budget.py` 复算未下载的候选三组公开对象清单大小。

`west_rd_confirm_only_demote/confirm.py PROJECT DATA` 基于两个既有的 136 艘高召回工作点，用七月保护每日期命中的规则拟合降分幅度，不移动原最终切分阈。小测试核对并列和缺测；`--verify` 从独立运行逐字节复核两份公开汇总。

查尔斯顿 18:20 的两个读取阶段复核四个官方 GeoParquet 组，补查的 8／9 组只读时间、位置、身份与类型。两阶段共同足迹与直接及近时报位为零，跨行组插值保留未知。丹麦压缩档前缀和失败区间的 64 KiB 子范围核验均保留计数。

`independent_anonymous_raw_routes/check_baltic_echo.py` 两次匿名取件得到相同的 VV 复数小窗计算汇总，直接复数相关和 DFT 校验一致。`baltic_july_ais_alternatives/access.py` 实读丹麦官方同日日档的有界字节前缀，仅说明文件可读和首段时序，不用于卫星 05:00 过境参照。

`west_guard_learned_alignment/alignment.py PROJECT DATA` 基于共同七月分区和相同七参数排序器检验三轴原位、置零与匹配错位。`--verify` 独立复现锁、匿名聚合和共同支持三个文件。既有原分与六轴的工作点选择和计数一致，跨版本阈值浮点尾差不超过 4.45×10⁻¹⁶。

`charleston_all_ais_projected_read/projected_read.py` 以固定 ETag 和精确 206 范围读取覆盖 23:19 公共采集的两个官方点文件行组及五列，按时间和公开足迹计算匿名入场。内存投影与身份作用域三个测试已核验；完整投影结果和十个列块大小均复核。

300 等效轮蒸馏的两次完整运行以 3 和 4 个 CPU 工作进程完成，冻结锁及匿名聚合逐字节一致。`charleston_all_ais_aug11/geoparquet_footer.py` 与 `geoparquet_page_probe.py` 分别验证两件官方逐点日文件的结构、时段预计读取量及缺少文件页级索引。全国 ZIP 只完成已核范围部分传输，没有报位输出。

`native_rd_distillation_schedule/compare.py` 用 300 等效轮、固定与余弦学习率、纯 RD／同址／错配三组，保存匿名锁、聚合和独立计时。已有固定率三臂和护带的冻结点及历史留出聚合精确复现。`independent_civil_next_admission/aug26.py` 两次核验公开货船与油轮日档和两次采集范围。

`west_joint_guard_capacity_placebo/capacity.py` 复算真实三轴与三种匹配置换的整数预算。支持、原分分层、日期和参考匹配图固定。用 `--verify` 核对匿名聚合摘要。

同一 300 等效轮比较用 `west_short_cnn_cosine_300/compare.py PROJECT DATA`，加 `--verify` 从普通数据重训并核对锁和聚合。两训练臂对齐 1,413 步、33,912 个样本槽位、三种子和每步采样。运行时间单独记录，不进入可重复聚合。权重没有落盘。

新增公开复算包括七月六轴单调模型的三种比较、等量原生候选空间多样性、查尔斯顿四幅采集覆盖核定及 NOAA 全船型报位目录检查。全船型日档仅校验 ZIP 尾部，月度轨迹仅校验 Parquet 元数据。本轮未提取这些档案的报位行。

联合匹配精确求解将同依赖的报警组按实际数量加权，逐项复查原计费并集与唯一船匹配，重现早拟合与 0–3 预算，新增结果两次运行逐字节一致。原生谱峰增加同位真实功率与扰相读数回调，旧调用锁和成绩完全复现，新调用也独立复算。[匹配复验](west_joint_guard_target_budget/verification.json) · [新同位读数复验](west_paired_phase_peak_gate/verification.json) · [原调用复验](west_native_spectral_proposals/verification.json)

萨凡纳 Aug11 以同一 64 个精确原生范围校验 CI4，重现既有均值标准差排序，再用完全相同的 144 格环带比较中位数／MAD。六套分数盲锁后才复读完整 AIS 日成员。USGS 官方 48 个水域对象与面积两次独立查询完全相同，未存原始几何。专用临时候选库、海图解码依赖均已清理。[实测盲锁](savannah_aug11_robust_guard/blind_lock.json) · [USGS 核验](charleston_usgs_water_access/verification.json)

新谱峰二级筛选逐项重现双 CPU 线程、三种子既有短窗训练回执，并验证七月和两晚日真实候选支持。跨半窗预测复核相同 64／128 个原生短窗和身份回执。共享预算把纯侧轨物理标量与同支撑、功率及错位对照分别比较。三项独立重跑均逐字节一致。[短窗训练复验](west_spectral_proposal_cascade/verification.json) · [跨半窗复验](west_native_peak_guard_prediction/verification.json) · [预算复验](west_sync_guard_budget_closure/verification.json)

同量重排序逐景核对原始分数多重集，验证隔离域复用同一位点；原生谱峰的七月锁在晚日评价前完成，记录真实、扰相、功率等查询对照。同步侧轨以两个 32 脉冲半窗互作留出预测。前三项匿名回执逐字节复算。Savannah 复读同一公开 1 MiB 并重现原盲筛候选库指纹，AIS 及临时数组清理完毕。[重排序](west_preserved_score_distribution/verification.json) · [原生提议](west_native_spectral_proposals/verification.json) · [侧轨验证](west_short_vh_guard_iq_prediction/verification.json) · [Savannah 复核](savannah_oct08_reference_neighborhood/reproduction.json)

Savannah Oct08 的 64 个已注册精确区间及 CI4 格式获得完整验证，读入总 1,048,576 字节。独立 AIS 在排名锁定以后另行复读，完整 CRC 通过。无波形入库，派生候选库和专用临时输入已清除。[盲锁](savannah_oct08_capella_pilot/blind_lock.json) · [匿名得分](savannah_oct08_capella_pilot/score.json)

Capella 的官方相位历史 PVP 时钟独立用轨迹匹配，四景均按预登记范围验证 NOAA 派生完整日成员。滤除默认名义时段与实测发射时段偏差。发布匿名聚合及复查代码，信号实读待单独执行。[Capella 入场回执](adjacent_maritime_admission/capella_receipt.json)

按官方目录校核 ASAR 和 ERS 准入及官方原始对象的匿名响应头。两景 Newark ASAR 复查一致。对 NOAA 只读同月 ZIP 中央目录并严格核对 206 区间，无航迹和原始回波数据落盘。[精确核验](legacy_asar_public_intake/verification.json)

新增共享三次报警上界先逐项复现原 CNN 和新的同分档模型拟合，再在公共候选支撑上分别加入缺测分层和实测值。拥挤次峰从普通 RD 图重新局部运行原网络，核验原锚点得分，再比较真实双半窗和频移对照。沿轨条带保留与 90° 共测的精确支撑。三项均独立重跑逐字节一致。[共享预算](west_score_conditional_budget_closure/verification.json) · [次峰](west_crowded_second_peak/verification.json) · [沿轨](west_rd_fringe_continuity/verification.json)

同分档反差校正用七月空间训练区统计量拟合与早日校准，晚日只读无标签完整域的候选特征估分布。保留全局基线、相邻档错配和地理隔离域，预锁阈和聚合逐字节复算。[训练与复算](west_score_conditional_normalization/verification.json)

以同一官方 CPHD 的 ETag 和区间摘要验证 64 个原始范围。记录初次超时、客户端兼容错误和更正后的实际续传。先冻结无身份候选，再独立复读并 CRC 校验 AIS 日成员。临时派生候选库及本轮专用目录清理完毕。[范围与候选锁](newark_feb15_band_pilot/corrected_lock.json) · [匿名评分](newark_feb15_band_pilot/score.json)

实测 RD 学生的 300／500 等效曝光分别为完整拟合 1,713／2,855 次更新。每折教师固定 180 步，三个训练臂逐批匹配。三组 180 步聚合与旧报告逐项一致，两个长预算独立重训字节一致。已区分 ESA 模型卡的发布权重轮数和示例源码配置。[模型对照锁](native_rd_distillation_length/lock.json) · [独立复验](native_rd_distillation_length/verification.json)

500 等效曝光整域复跑匹配原 100／300 轮拟合、七月冻结及晚日全部聚合，并在相同 300 轮批次前缀继续 942 步。扩展结果独立重跑逐字节一致。[500 轮锁与重现](west_short_cnn_500_extension/verification.json)

固定原始 180 步批次前缀，实测五折分别按各折对象数匹配 300／500 等效曝光轮数。同址、同母采集同类错配、无教师共用训练批次与初始化。两项预算代码回归检验通过，运行结果待核验。跨半窗差谱的锁和汇总已逐字节复验。[训练协议](native_rd_distillation_length/PROTOCOL_ZH.md) · [差谱复验](west_cross_taper_point_profile/verification.json)

新增离线 Sentinel‑1 L0 元数据窗口定位。四个合成用例通过；ESA 公开样例的两份配套件按严格 206 与 CRC 校验，校订一基包序号后两次 CLI 输出逐字节一致。没有读取波形；两份本地临时文件已清理。[字节核验](s1_l0_packet_span/a50c_verification.json) · [传输及清理记录](a50c_ancillary_transport/transport.json)

三组新的普通开发分支均先用七月模型或规则冻结，再读八、九月参考；弱风险、局部功率路径、双干扰似然三项分别独立复算。巴塞罗那匿名访问按同一官方对象逐条核对目录与分文件响应，只保存元数据。[弱风险](west_weak_mixture_risk/verification.json) · [功率路径](west_rd_path_prominence/verification.json) · [干扰似然](west_physical_nuisance_likelihood/verification.json) · [访问审计](barcelona_raw_access_audit/RESULT_ZH.md)

Barcelona 独立资料核验链接同次 RAW/SLC 的绝对轨道与采集号，完整 UPC AIS 日成员由精确 206 区间与 CRC 确认。在内存关联合船类与定位并转换 UTC，发布逐子孔径匿名总数。CDSE 产品树另复核真实 VV/VH 对象、附属包索引与匿名交付拒绝，全程无雷达数据存储。[数据准入及交付复核](expanded_independent_barcelona/RESULT_ZH.md)

从普通训练数据精确重现两档短窗 CNN 的既有拟合核查，再从既有配对逻辑匿名重构两个理想删除组。原两级分数联合范围与预算逐项复现。两次独立运行的锁及删除汇总逐字节相同。[检验锁](west_recurrent_budget_closure/lock.json) · [重复计算](west_recurrent_budget_closure/verification.json)

新增时间顺序的 50 m 双向唯一规则、27／35 对理想删除与跨极化坐标试验。过去一景只读取候选和支持，固定阈和身份计分于当前日。三类聚合结果各自逐字节复算。普通缓存及正式确认保持独立，未保存候选数组。[过滤重算](west_causal_unique_revisit/verification.json) · [配对移除重算](west_recurring_nonship_removal/verification.json) · [坐标试验重算](west_crosspol_static_coordinate/verification.json)

共用非船预算的精确枚举用最大一对一匹配，120 个小例与穷举一致。复现既有 100／300 轮拟合，实际锁和全域两级聚合逐字节相同。另复算共测海面及双向唯一报警配对，保存合成子带校准误差及实测合法窗口数。Long Beach 公开 ZIP 日成员核对精确 206 长度和 CRC，只留同期支持计数。[预算](west_budget_score_closure/verification.json) · [重复地点](west_common_water_nonship_recurrence/verification.json) · [窗口准入](west_static_range_band_rigidity/verification.json) · [独立资料](independent_ais_day_recovery/RESULT_ZH.md)

独立采集预检记录 NOAA 与第三方筛查档的读数边界、三景预计共同支持和官方 GEC 小图元数据。航迹参照只发布准入聚合，无波形与像素。[数据准入](unscored_short_cphd_reference/RESULT_ZH.md)

原生短窗中心隔离控制使用同一原始窗与 100／300 轮、同批次种子的两支独立训练模型，分别指定中心段与固定侧向段。使用锁定的七月阈值重放两次开发过境。[位置试验协议](west_short_cnn_range_isolation/PROTOCOL_ZH.md) · [结果](west_short_cnn_range_isolation/RESULT_ZH.md)

检查全部旧池以外的实测信号，固定 220 m 排除、20 m 海面格与 200 m 同日一对一边界。保存无标签七月门限、等预算对照和聚合结果，重放逐字节一致。[位置试验协议](west_rd_outside_pool_proposals/PROTOCOL_ZH.md) · [复验记录](west_rd_outside_pool_proposals/verification.json)

发布的短窗候选训练入口使用 7 月 24 日空间训练分区，验证与当日校准区候选中心不交叉。原生 VH 64×17 与独立覆盖计数相符，实际训练按三种子固定批量、更新步和学习率复算。独立执行两次，校准阈值和整域汇总逐字节一致。[读取核验](west_short_cnn_scene/READER_ZH.md) · [训练入口](west_short_cnn_scene/scene_train.py) · [复验记录](west_short_cnn_scene/verification.json)

新训练预算研究在相同五母采集留一折外及四留出采集上运行。原 180 步聚合与旧稿完全一致，三种子复跑的预算锁与结果逐字节匹配。短窗逐频 Q75、等边际联合结构正反对照、分支独立阈值和 CFAR 尾部训练时长也均完成复核。独立的 Savannah 限量原生回波满足物理评分规则，仅一个有效宽时间关联参照，继续按弱证据记录。 [训练复算](native_rd_cnn_training_budget/RESULT_ZH.md) · [相同边际](west_short_rd_joint_shape/RESULT_ZH.md) · [真实 CPHD 入场](independent_cphd_band_preflight/RESULT_ZH.md)

春季相干只为七月拟合读取五张公开瓦片，学生推理仅使用真实单次 RD 和既有原分。公开代码可直接读取相干源或用普通临时缓存，其冻结锁和评分已逐字节重放。按原高分候选明确定义 64 脉冲可测／97 格 CFAR 缺测的子组并报告已知角色。 [试验说明](west_coherence_teacher_rd/RESULT_ZH.md) · [复算核验](west_coherence_teacher_rd/verification.json)

复验了 64／48 脉冲短窗与旧 CFAR 的四支撑层及低分晋升上界。经典六输入的二次尾部训练仅用七月 24 日隔离拟合区，冻结规则和结果逐字节复算。Newark 保留有界终止回执，开窗和打分都未完成。 [身份分层复算](west_union_stratified_limits/RESULT_ZH.md) · [非线性训练复验](west_cfar_nonlinear_confirmed_tail/verification.json) · [终止证据](newark_march19_bounded_rd/terminal.json)

支持并集角色以固定原高分的稳定索引逐项核验，且明确非船候选没有可重新关联的船参考。并集 K、短窗和两路优先排序的七月锁与晚日汇总逐字节重放。Newark 保留已经实际读取的元数据、水面支持和预定盲筛入口，尚无该采集的评分产物。 [固定回退复核](west_short_vh_support/FALLBACK_ROLES_ZH.md) · [并集排序复验](west_joint_measured_rd_rerank/verification.json) · [独立入场](newark_march19_bounded_rd/INTAKE_ZH.md)

新增短窗完整真实样本的独立容量计算及同候选冻结高召、严格点排序。使用旧 200 m 去重角色和同面积。新支持、阈值锁与评分重播一致。六分数支配审计使用固定既有高分候选，放宽位置匹配和未知报警以给出有利上界。 [容量和实读](west_short_vh_support/RESULT_ZH.md) · [排序复验](west_guard_aperture_adaptation/verification.json) · [支配审计复验](west_confirmed_nonship_score_dominance/verification.json)

斜距剖面蒸馏使用 93 拟合船、119 母采集隔离的留出船。三种子重训复现模型摘要、锁和评分。实测候选斜距偏移由普通源逐行重建，另外按模型锁核对回放和焦后教师信号，三个关键聚合结果均逐字节复现。完整代码与匿名统计留存。 [实验与复算](rd_range_profile_distillation/RESULT_ZH.md) · [主回执](rd_range_profile_distillation/verification.json) · [补充回执](rd_range_profile_distillation/secondary_verification.json)

本轮在普通缓存重放严格 428 个共同候选的同协议评分及宽松 VH 支撑所有原提案的覆盖、有效性和保守门槛。两条 West 入口锁与结果均逐字节复验。原 128×33 配对窗口在同对象上替换历史提案中心并逐轴对照，重复精确。Capella 混合地表名单上界仅从已核验证据复算，无新增回波读取。 [严格移植](west_rd_guard_transfer/RESULT_ZH.md) · [覆盖复算](west_vh_guard_coverage/RESULT_ZH.md) · [历史中心](native_rd_guard_center_sensitivity/RESULT_ZH.md) · [跨采集名单](capella_shortlist_transfer_bound/RESULT_ZH.md)

新增母采集隔离的实测距压、原生 RD、聚焦 VH 学习对照。五母采集折外重训逐字节一致，先锁 OOF 阈值再进行四母采集留出评估，聚合锁和评分再次精确复放。已知对象窗口不提供整景面积虚警分母。另只用普通已核验的匿名聚合复算 CFAR 与相位低误报边界。 [可执行配对流程](native_rd_parent_teacher/RESULT_ZH.md) · [逐字节折外训练回执](native_rd_parent_teacher/oof_replay_verification.json) · [整景角色审计](west_cfar_engineering_bound/RESULT_ZH.md)

新增逐字节复算入口。设置 `SAR_RD_RESEARCH_ROOT=PROJECT`，在 CPU 上执行 `replay.py DATA PROJECT --verify` 和 `compare_classical.py DATA PROJECT --verify`，先按七月冻结，后读开发参考；按 615 共同候选重放主对照及融合增量。先前 630 个共同候选的经典独立比较也保留。`plot_results.py` 由匿名聚合文件绘制原生可编辑 SVG。Savannah 保留独立锁定和两套评分摘要，原海水面掩膜无有效支持；另有按母采集分组的公开实读裁片准入。 [相位和经典融合](west_cfar_phase_confirmation/RESULT_ZH.md) · [绘图入口](paper_native_rd_comparison_20261203/plot_results.py) · [Savannah](savannah_native_rd_trial/RESULT_ZH.md) · [准入](native_rd_parent_split_admission/RESULT_ZH.md)

新增 Joshi 式预筛距线、按频率海杂波白化和 K 尾部，与 CA／OS、原分和同支持局部头做相同七月锁。Charleston 按 256 个实测脉冲嵌套窗冻结两种几何范围的候选，AIS 与民用航标独立匹配。 [CFAR 源码](west_joshi_rd_cfar_baseline/cfar.py) · [同支持核验](west_joshi_rd_cfar_baseline/compare_local.py) · [Charleston 候选](charleston_native_rd_trial/lock.py) · [独立评分](charleston_native_rd_trial/score.py) · [文献可复现与数据口径](paper_native_rd_comparison_20261203/PRIOR_COMPARATORS_ZH.md)

Charleston AIS 复验接收期按已核验 CPHD 发射 UTC 和 GEC 同次足迹，公开 day member 经 CRC 固定。固定设施以 NOAA ENC 与前后 USCG 年度表轨迹交叉验证，点位仅临时返回。西非实际扫描时刻前后做降水片同址时移对照，预锁门回放至晚日。 [AIS 读出](charleston_civil_ais_reference/ais_reference.py) · [设施读出](charleston_civil_fixed_aids/reference.py) · [NOAA 场验证](west_cmorph_rain_gate/rain.py)

Charleston 下午优先验证景的独立 AIS 已按同采集 CPHD/GEC 交集与轨道修正发射时钟实际重算。固定时间组及缺测日期见聚合表。 [校正复读](capella_civil_ais_intake/registered_reference.py) · [实测计数](capella_civil_ais_intake/screen_observations.json)

港区扩展先在全类 Capella CPHD 目录查覆盖，实读 XML 与少量 PVP、I/Q，拟合同次 GEC 轨道时钟并核对留出。再以公开 AIS 观察名义足迹，并记录未测日期及严格时间条件。 [时钟脚本](capella_civil_ais_intake/native_clock.py) · [AIS 读出](capella_civil_ais_intake/author_paired.py) · [独立参照计数](capella_civil_ais_intake/screen_observations.json)

苏伊士 256 脉冲正反号重合另从公开 XML 和 PVP 重建同一网格，按照 PRF 周期折叠计算本档原生频格分离。99,934 字节独立读出不含波形，原共同域有效格和首位距离复核一致。 [源码](suez_directional_alias/diagnose.py) · [筛选与分离诊断](suez_directional_alias/diagnostic.json)

同次苏伊士 CPHD 中央实读 256 脉冲，嵌套各窗同支持后先锁排序再关联事故报告位置。西非两个实验使用既有普通 20 m 有效掩膜和功率派生格，七月保护原命中，在八九月历史开发域用相同候选、去重和关联复算。 [苏伊士入口](suez_nested_civil_rd/run_nested.py) · [双极化空间相位复算](west_rd_crosspol_spatial_phase/replay.py) · [掩膜实验复算](west_support_boundary_topology/topology.py)

北海按同一公网 CPHD 读取连续 256 个向量，嵌套取 64／128／256 脉冲，九臂使用同一个 24 m 共同支持区域。按原始频格滑移数量校验错频，原本的 64 个向量索引复现。排序冻结后以同一公开航标聚合对照。 [固定规则](north_sea_nested_rd/PROTOCOL_ZH.md) · [执行入口](north_sea_nested_rd/run_nested.py)

苏伊士 2021-03-25 同集 CPHD/GEC 在实际 PVP 时钟下进行 64 脉冲全共同区域筛选。排序固定后读取独立事故公告，以预先规定的窄与宽半径汇报。第二次候选银行字节同一。 [协议](suez_grounded_civil_phase/PROTOCOL_ZH.md) · [冻结排序](suez_grounded_civil_phase/blind.py) · [独立评分](suez_grounded_civil_phase/score.py) · [复测核验](suez_grounded_civil_phase/verification.json)

西非先读六个公开历史 VH 资产与八个更早的春季相干瓦片，七月锁定规则，再对晚日做对象计数与独立复读。联合、单源、移位和旋转对照共享可测支撑。 [锁定与对照](west_repeat_coherence_joint/PROTOCOL_ZH.md) · [复算入口](west_repeat_coherence_joint/joint.py) · [独立核对](west_repeat_coherence_joint/verification.json)

北海相同中央 64 脉冲做原 RD、连续频率和四倍延迟格逐脉冲相干匹配，各做反号和移频。合成点检验、真实共同支持复算以及独立航标盲评已完成。西非使用已有成对 VH 图在留出格检验同宽真实／旋转展宽。 [北海协议](north_sea_fractional_rd/PROTOCOL_ZH.md) · [北海复算](north_sea_fractional_rd/run.py) · [北海检查](north_sea_fractional_rd/check.py) · [西非复算](west_focused_response_prediction/audit_response.py)

## 2026-12-03 七月严格点的双期历史 GRD 复算

只定位七月固定严阈的 12 个普通候选，调用已归档的 −12／−24 天官方 VH，单产品读取限额 16 MiB。保持已发的 160 m 圆盘、8 dB、60 m 与旋转对照的对应网格。先记录实读与空间支持，再关联身份。早期复访参数沿既有事后诊断，不将其称作新的确认分割。 [源代码](west_july_strict_repeat/measure_july.py) · [早期测量](west_july_strict_repeat/RESULT_ZH.md)

## 2026-12-03 北海三窗公开字节范围复算

固定三处序位各读 64 个脉冲，源对象版本与中央单窗一致，实取 8,918,919 B。先锁共同位置和排行，再用独立公开航海通告的锚泊位置评分。日期、相位、网格、排序、控制与外部评分记录分别可查，仅发布匿名聚合和代码。 [三窗盲筛源码](north_sea_anchored_multiwindow/blind_three.py) · [判定源码](north_sea_anchored_multiwindow/score_three.py) · [结果](north_sea_anchored_multiwindow/association.json)

## 2026-12-03 公开北海原生单窗与固定设施来源复核

北海公开 CI4 FX 产品读取 2,986,391 B，先锁候选排序与共同面积，再评分无坐标公开的独立一处静态参考。PVP 与 STAC 时间原点差异单列，无绝对钟值或运动结论。西非历史峰聚合按原候选 0.01 m 容差匹配，真实双峰与同支持 180 度旋转对照都重做一对一关联。 [盲筛代码](north_sea_anchored_case/blind.py) · [独立关联](north_sea_anchored_case/association.json) · [严格点重放](west_strict_facility_attribution/attribute_strict.py)

## 2026-12-03 条件二维结构与逐频经验位置复算

共用原生双极化采集及范围支持。四窗试验在去除两轴边际后，计算两个互斥脉冲组的二维结构内积，使用错频与错距对照。逐频试验以另一半窗的 30 个同数供体作经验尾部读数，比较真实、错频、宽带和几何相位，七月固定工作点。两组代码与晚日结果复算逐文件一致。 [四窗复核](rd_native_joint_recurrence/verification.json) · [逐频复核](rd_native_empirical_doppler_cfar/verification.json)

## 2026-12-03 物理扫描率接入候选排序的复算

沿用 256 脉冲的相同距离轨，按两半交叉估计背景谱中心并用同一个软抑制核。VV／VH 共同支持要求不变，小头只读七月训练区已知身份。主试验以后补的 VV 单路约定先锁七月再打开晚日逐日角色。只发布聚合与脚本。 [试验规定](rd_native_steering_filter/PROTOCOL_ZH.md) · [代码](rd_native_steering_filter/steering.py) · [主回放](rd_native_steering_filter/results.json) · [VV 单路](rd_native_steering_filter/vv_only/results.json)

## 2026-12-03 扫描相位、OCN 读取与侧轨污染复算

同一真实原生窗分别用几何二次项、仅线性、几何反号、官方扫描率和扫描反号读取两半频差。三个日期信号、八月窗口覆盖和 32 对既有身份诊断都重算一致；逐候选 OCN 比较因公开文件读取超时未评分。另立早期锁定侧轨剔除，八九月和空间隔离计数逐字节复算。仅保留代码和聚合。 [相位回执](west_ocn_native_compare/verification.json) · [亮轨回执](rd_native_reference_censoring/verification.json) · [OCN 读取边界](west_ocn_more_days/RESULT_ZH.md)

## 2026-12-03 候选保护的跨半窗背景谱复算

普通 VV、VH 回波每候选固定保护区和两个半窗。训练仅用 7 月 24 日空间训练，7 月 19 日按缺测回到原分。四个同支持分支逐区保船锁分，再回放八、九月。已复算七月锁和所有晚日结果，SHA‑256 逐项相同；未额外保留回波、原标注和中间分数。 [实现](rd_native_spectral_filter/rd_filter.py) · [复核](rd_native_spectral_filter/verification.json) · [文献与代码索引](rd_filter_literature_50/README_ZH.md)

## 2026-12-03 原生条带读取与稀疏阈值复算

公开 TIFF 整块读取超时后按头、条带偏移、像元编码及对象版本取所需原生字节区间。选取的 6 个不邻接像元与整块核对相同。真实读取 21,923,420 B，对应原对象 72,462,738 B。七月先分别锁定各日的最小保留船数，两次拟合同批数据和晚日重关联完全一致。 [代码](west_sparse_clutter_gate/evaluate_sparse.py) · [像元核验](west_sparse_clutter_gate/verification.json) · [结果](west_sparse_clutter_gate/results.json)

## 2026-12-03 海洋径向速度背景复算

先按公开产品目录验证同次传感器与足迹，再从匿名档案的 VV NetCDF 内存解出海洋速度和多普勒字段。样本要求最近网格满足距离、海面标识和实测字段的共同支持，按四个 8 km 偏移保留相同条件。只发布匿名计数和分位。 [代码](west_ocn_radial_background/audit_rvl.py) · [8 月实测](west_ocn_radial_background/measurement.json) · [目录](west_ocn_radial_background/nominal.json)

## 2026-12-03 入射角分层的可复算比较

七月两个 Sentinel-1 VH 公开注记实际读取共 3,903,905 B，八九月复用已核验普通注记。地理逆解得到候选入射角；错址对照保留同日、岸带、原分层内角度分布及支持。两次核算复现主要计数。保留七月锁和晚日两种工作点，数据缺测、标准关联、面积及原名录沿用固定约定。 [方法](west_incidence_strata/PROTOCOL_ZH.md) · [锁](west_incidence_strata/lock.json) · [回放](west_incidence_strata/results.json)

## 2026-12-03 独立公开参考入口核对

东京湾取作者论文所列 UTC 接收范围，以同绝对轨道与数据获取编号核对 RAW、SLC、GRD，逐路记录匿名读取状态。加拿大读 CPHD 首尾平台参数和部分同次聚焦头，仅报告可读元数据与 UTC 范围。核对记录不含逐船报位、回波或整景得分。 [参考入口](japan_canada_reference_intake/RESULT_ZH.md) · [聚合](japan_canada_reference_intake/intake.json)

## 2026-12-03 工作点阈值边界

从普通原始候选重建历史名录母集合并复现其逐日角色，使用已发布的多间隔校准分项与风场最大扣分 0.5，推导仅上移共同阈值的最有利容量。按日期做 200 m 一对一最优匹配，完整域和隔离域各自计算。`role_gap.py DATA PROJECT --check` 重算并核验聚合文件，`test_role_gap.py` 检查边界计数与匹配；计算无需重新读取相干影像。 [约定](west_current_reference_gap/PROTOCOL_ZH.md) · [程序](west_current_reference_gap/role_gap.py) · [结果](west_current_reference_gap/results.json)

## 2026-12-03 多间隔和塞得港的复算边界

四组公开春季 COH 和同源强度原生读取，地理像元边界及零缺测核验。四个重访指标公开读取 31,656,628 B，辅助亮度 40,806,110 B，未留原始图件。七月先锁连续幅度与固定规则，再读晚日角色；同一内存测量的两次重拟合和评分逐字节一致。塞得港计算仅在预定水域有效支持，读取 1,619,712 B 真实相位信号，和同次聚焦图比较，三个 RD 分支共空间。 [计分代码](west_coherence_decay/evaluate_curve.py) · [可复算回执](west_coherence_decay/verification.json) · [塞得港回执](port_said_static_phase_pilot/result.json)

## 2026-12-03 季节相干、同源亮度与风场复算

季节相干与同源 γ⁰ 在同有效支持取中心和 1 km 对照，零编码缺测。历史非船名录和固定 0.60 重配使用原 200 m 规则。风场读真实作者 XML，四角和各日投影带独立核对，候选共享真实与同日同波束远处矢量测量资格，两个七月训练区与空间留出各有回执。组合完成独立复算。原始图和逐候选数据不发布。 [亮度和配对](west_repeat_pass_coherence/AMPLITUDE_ZH.md) · [七月小头](west_wind_conditioned_tail/verification.json) · [组合回执](west_repeat_pass_coherence/FUSION_VERIFY.json)

## 2026-12-03 长滩中央频带和真实共同支持

完整频带读取超时后，在接入精确位置和执行候选评估前登记固定三个短窗的中央 16,384 频格恢复策略，实际读取 25,165,824 B 复数信号。候选和共测域保存锁之后才读同一日的独立公开货船/油轮小档。记录 17,575 个共同支持中心及剪裁水面，档案和弱参考与正式评估分开。 [实验预锁](long_beach_aug16_blind_rd/PROTOCOL_ZH.md) · [读数与峰锁](long_beach_aug16_blind_rd/lock.json)

## 2026-12-03 候选级反向轨道和独立预锁复算

两晚日复用公共升轨 103 同日信号，九月缺测用升轨 1 的两真实日期补足。当前和早期同向加反向实际字节范围为 545,950,099 B，原生瓦片尺度、局部共同陆海强度和有效掩膜有回执。只在锁定工作点的普通候选上重放，主结果、补充及重复独立计分逐字节相等，清理临时读数。长滩新数据用匿名 CPHD 头、XML 和 PVP 建立独立时钟，候选实际搜域须另实测。 [原生范围](west_opposite_track_measured/measurement.json) · [复算](west_opposite_track_measured/verification.json) · [独立时钟和水域](long_beach_aug16_pvp_intake/intake.json)

## 2026-12-03 工程盘点复算与水面纹理诊断

依实际汇总复核完整及隔离域的固定查准、召回、密度与额外角色。工程盘点分别列纯 RD、辅助输入、固定幅度及扩大域。新纹理试验沿用既有场景、模型及阈值，四窗要求全部有值时无样本。依据仅查看掩膜的覆盖条件追加每窗 90% 的加权规格，同位置的空间重排和方向旋转留作对照。发布聚合、缺测与方向核验和脚本。 [工程评估](ENGINEERING_READINESS_20261203_ZH.md) · [登记](west_water_periodicity/PROTOCOL_ZH.md) 反向资料只读 NASA ASF 元数据，另以小范围读取作者 15 港区的货船油轮参考。无原始雷达文件或逐船记录落盘。 [异轨回执](west_opposite_track_history/catalogue.json) · [美国参考入场](us_port_cphd_reference_screen/RESULT_ZH.md)

## 2026-12-03 ICEYE 视频的有界复算

时钟核查只读开放元数据和 MP4 时序索引，保留完整采集窗口与条件轨道反演的区分。两港各用 1、7、13、19、25 波段的 4× 概览。Rotterdam 位移复算 TIFF 读取 9,895,937 B，先报告无拟合侧有效样本的首轮，随后仅凭水陆图和有效像元列分布重设岸上分组，水域不改。Durban TIFF 读取 32,314,011 B，沿岸内外缓冲、独立陆面拟合和留出，报告共同支持与固定换序。两套追踪规则都完整保留，各自独立解释。两景未保存原始影像、候选轨迹清单或船位行，汇总及离线核验与源码同目录。 [Rotterdam 脚本](iceye_rotterdam_displacement/evaluate.py) · [Durban 协议](iceye_durban_displacement/PROTOCOL_ZH.md) · [计时回执](iceye_video_timing/availability.json)

西非固定 19 槽和 119 艘、67 个明确非船，比较点损失、均匀配对及保边际的三种配对加权，保留弱背景未知，两个七月空间区锁后回放晚日。日期权重敏感性和源基线分别复算。巴尔的摩两路公共 64 脉冲的 ETag 与字节回执保存，候选锁后才读取光学参考坐标，按固定模糊区和一对一规则重算。条带与名单在临时处理后清理，独立手工位置回执仅本机留证。[配对核验](west_balanced_pair_rank/verification.json) · [光学复算](baltimore_two_look_static/verification.json) · [几何岸形](west_background_feature_audit/RESULT_ZH.md)

第 10 段固定五个公开短窗，中心窗选同一距离偏置，另四窗分别相干累积后比较幅度时间形状。包头精确时标采用分开存的 UTC 秒和秒内数，核对短窗 PRI 时标量化级。独立普通 GRD 使用真实块读取而非名义代替。第 25 段按预设最小可分陆地样本方案选取，按同样窗和空间分折检验。公开扫描元数据和真实回波回执分列。[幅度预设](denmark_october_illumination/PROTOCOL_ZH.md) · [跨段检验登记](denmark_october_illumination/TRANSFER_ZH.md) · [聚焦数据](denmark_october_focus_control/RESULT_ZH.md)

丹麦两次开发批的候选位置与测格来自已完成的普通候选并集缓存。按实接收包头求每段中点，官方 AIS 双侧唯一报位插值，局部实测三角和最近中心两个口径分列。十月结果字节级复算，最大匹配由两算法核对。四月十段的实际时钟可由公开射频档案头尾范围独立复查，无需回波样本。固定风场的 WFS 与已完成普通格直接比对，潮位与光学仅作记录范围核查。[配准协议](denmark_measured_center_ais/PROTOCOL_ZH.md) · [十月复算](denmark_measured_center_ais/verification_20241026.json) · [四月计时](denmark_public_burst_geometry/timing_20240403.json)

孔径和局部尺度联合试验各臂共用 19 槽、67 艘及 61 个明确非船，7 月 24 日训练和校准候选最近相隔 1,300 m。独立的七月校准分母 88 艘，先锁高召与严格点再回放。主试验、扩局部支持与三环共同尾值均复算一致。官方设施用 SCL 入场及八个偏移对照，在三期早期资料复核一个位置，面积和报警身份不由名义足迹确定。[RD 锁点](west_rd_aperture_scale_coupling/verification.json) · [局部支持扩展](west_rd_aperture_scale_coupling/local_support/verification.json) · [同址尾值](west_cross_stream_energy_probe/results.json) · [光学设施测量](west_public_clutter_corroboration/measurement.json)

候选联合使用四个 10.24 km 地理折与 300 m 标签缓冲，按七月选择有界伴随特征，晚日作开发回放。真实与打乱伴随特征使用同容量，补做二级 120 m 去重。两种锁及各锁点均精确复算。墨尔本 64 脉冲窗口及 GEC 对照仅读公开对象必要字节，六路输出在看光学前冻结。两位光学读者的 40 m 匹配及共同晴水复算一致，输出不存在合格船体分母。[候选联合复现](west_rd_focused_fusion/RESULT_ZH.md) · [光学锁和复算](melbourne_optical_radar_pilot/verification.json)

中心精修仅改变已去重候选的坐标，使用七月训练配对拟合四系数，从真实支持选格，阈与名录留在原锚点。聚合锁与晚日匹配重复逐字节一致。使用保守 120 m 关联严格保持原候选参照唯一性。五月例因 150 MiB 原预算在读取科学脉冲前固定三个 48 脉冲窗，通用接口仍保留 64 脉冲默认。按原生时钟锁后才取独立 AIS 日成员。同域 32 倍 GEC 小体积读出和逐前缀关联均可复算，为事后诊断。[位置复算](west_rd_center_refine/RESULT_ZH.md) · [新长滩运行入口](long_beach_may02_motion/RESULT_ZH.md) · [关联备选验证](west_alternate_proposal_headroom/RESULT_ZH.md)

邻域模型只用普通两极化候选缓存，把分数与邻居数分档后远置中位数作同槽对照，三项解析检查、七月重拟合和全域晚日计分完成，阈和结果逐字节一致。支持边界逐组穷举核对。长滩新例先读取原生首末时标再锁三窗及搜域，之后有限区间读取货船／油轮日成员，重复完整匹配结果逐字节一致。未在新例估计无覆盖的误警率。[配对读出入口](west_rd_peer_contrast/RESULT_ZH.md) · [匹配容差复算](west_alarm_match_tolerance/RESULT_ZH.md) · [独立源核验](bounded_umbra_ais_intake/RESULT_ZH.md) · [长滩锁与复算](long_beach_dec19_motion/RESULT_ZH.md)

整组误警诊断复现原和名录的固定候选，然后按同日或跨日 400、800、1,600 m 构连通组，允许有利逐对象操作并穷举核对动态规划。尾部测量从普通多极化功率窗即时读格，先训练七月形状和锁阈再处理晚日，结果逐字节复播，无新逐候选中间数据。跨极化实测公开运行只保存汇总。悉尼足迹用官方 STAC 和 NSW 开放图层，独立 AIS 预检只投影报告时刻和粗网格，分开保留尺度及无覆盖边界。[整组复算](west_alarm_group_resolution/RESULT_ZH.md) · [尾部复算](west_rd_pareto_tail/RESULT_ZH.md) · [首模式](west_crosspol_first_mode_july/RESULT_ZH.md) · [悉尼入口](sydney_public_phase_reference/RESULT_ZH.md)

固定候选阈值训练从七月两个普通空间训练区取 119 艘、67 个明确非船，两个空间校准区有 88 艘。须先运行原上限和宽上限训练，复核整数界后再锁阈值和晚日回放。独立重复复播使用本轮临时系数得到相同锁文件及聚合结果，求解时限内重训可行解可能变化。只发布配方、源码和聚合回执。无边距七月诊断单列，三个正式确认留出。[入口及复算顺序](west_rd_budget_integer/RESULT_ZH.md) · [运行核验](west_rd_budget_integer/verification.json) · [公开参考交集脚本](new_public_reference_intake/check_overlap.py)

[四期固定地点](west_prejuly_persistent_sites/RESULT_ZH.md) 先由 prepare_sources.py 核验官方 COG；extract_sites.py 为四个历史开发日分开取同次 VH 和四期过去位置。sites_bank.py 守住候选与同支持，study.py 依次锁定、回放、复核，capacity_sites.py 重算已触达位置的有限与无限压分界限。另保留[热红外火炬旁证](west_thermal_flare_history/RESULT_ZH.md) 的只读年度工作簿、匿名覆盖和固定七月阈值回放的复现工具，工作簿及候选坐标不发布。

[三窗验证](public_motion_rd_transfer/RESULT_ZH.md) 用 measure.py 读取三个独立公开 CPHD 范围，保存固定地面域和临时候选后独立读选定 AIS 日分区。休斯敦首轮和重跑一致，支持回退是事后诊断。福尔雄先以[公开轨道代码](physical_motion_data_access/verify_port_fourchon.py) 复核绝对时间，再按逐速度支持锁定域，运行 score_fourchon.py 只读官方日档规定前缀。并行的[实际 PVP 几何](motion_reference_uncertainty_extension/RESULT_ZH.md) 与[纽瓦克复回波留出](motion_heldout_pilot/RESULT_ZH.md) 分别保留无身份几何与小样本实测界限。

[候选暗条带](west_grd_wake_context/RESULT_ZH.md) 使用 extract_wake.py 重建四日 120–400 m 双极化三线取样，训练与两个平移对照采用共同支持。eval_wake.py 依次完成校准、历史回放和逐字节复算。各路均用原 RD 提案及评分口径。独立的[母散射体物理试验](west_parent_echo_residual/RESULT_ZH.md) 流式读取同一八月普通公开归档，并比较互不重叠半窗的复数残差。[RD 响应局部连通对照](west_rd_basin_topology/RESULT_ZH.md) 重新计算原两种子连续响应并验证与原候选中心分数一致。study_topology.py 固定已登记七月的同一空间分割、共同支持的环内置换和晚日历史工作点。[NISAR 匿名测量入口](nisar_public_transfer/RANGE_ACCESS_ZH.md) 记录实际范围 GET 结果。

[五月同次双极化扩充](west_grd_polar_expanded/RESULT_ZH.md) 固定五月实测来源、候选与语义角色。先运行 extract_expanded.py 的六个注册日期，普通候选中间文件通过同目录空间保存。随后使用 eval_expanded.py 分开七月校准与晚日回放，verify 对逐字节重跑核验。budget.py 明确分开存在性与身份权重，并提供原阈抽样对照。中间缓存按原规则释放。

[同期聚焦极化对照](west_grd_polar_contrast/RESULT_ZH.md) 复用四日普通公开 GRD 资产和跨块真实采样。通过 extract_polar.py 构造 VV VH 共支持特征与 VV 镜像，再用 cal_centers.py 只访问官方 LUT，加上中心噪声条件对照。拟合和门槛使用七月，晚日回放和复跑用 study_polar.py 的 replay、verify。释放逐候选中间缓存，正式确认无评分。

[当期 GRD 跨块补测](west_grd_tile_recovery/RESULT_ZH.md) 用 extract_edge.py 在同一清单中计算原三像素、单块一像素和跨块有效三个输入。按 study_edge.py calibrate/replay/verify 重现原锁点与新臂，capacity.py 与 monotone.py 分别复算支持与两分数排序的上界。实际裁片及临时逐候选结果按原发布范围处理，确认数据继续留出。

[单期聚焦支持](west_current_grd_support/RESULT_ZH.md) 复用 [三期公开资产](west_grd_novelty/sources.json)，对同次 VH GRD 和旧三期共同采样分别核查。通过确定性区间清单一次请求每个缺块，影像只在内存中解码。按 extract_current.py、study_current.py 的 calibrate/replay/verify 与 ceiling_current.py 的顺序运行。小头只用 7 月 24 日训练区，两个七月校准区域锁点后才能晚日回放。旧三期和名录合用分支重现，三个正式确认未评分。

同期及前两期 Sentinel-1 GRD 的实测变化由 [公开索引](west_grd_novelty/sources.json) 和匿名按需 Range 实现。measure.py 对四个普通开发日期各写取样汇总，实测影像留内存。随后按 [复算命令](west_grd_novelty/RESULT_ZH.md) 执行 early calibrate、late replay、verify、oracle 和探索 combine。正式确认无评分。另提供 [NISAR 官方目录配对复查](nisar_public_transfer/INTAKE_ZH.md)，单独记录产品成熟度、访问条件、官方 AIS 和固定设施来源。

斜距—多普勒有向结构实验用 [普通三日双极化取样](west_range_tilt_repeat/extract.py) 与 [七月 19 日取样](west_range_tilt_repeat/july19_tilt.py) 从既有发布裁片流式提取。按 [协议](west_range_tilt_repeat/PROTOCOL_ZH.md) 对照边际、无符号、错频和同波束近分换后半窗。现有候选缓存按原流程重建后，运行 study_tilt.py 的 calibrate、replay、verify，参数依次为数据根和独立研究根。校准只用七月，回放读取两次历史开发采集，输出 [锁点](west_range_tilt_repeat/lock.json)、[逐域汇总](west_range_tilt_repeat/results.json) 与 [一致性核验](west_range_tilt_repeat/verification.json)。四个可重建中间缓存用后清理。

在 `west_residual_coast` 以 `coast.py` 复核 GSHHG 与 Natural Earth 有符号岸距，`optical_water.py` 仅读普通公开 Landsat 年度清晰计数影像区段，`rd_template.py` 做同观测位置的外圈预测。`workpoints.py` 先预锁七月再评晚日，`hard_joint.py` 复算固定组合，`residual_audit.py` 独立恢复前一设施及历史理想并集的 144 条未关联。所有输出的逐候选坐标保持在发布范围外。[岸线和光学复算](west_residual_coast/RESULT_ZH.md)

`west_facility_conditional/catalog.py` 获取当前公开目录并与固定原候选及可测水面配准。`experiment.py` 只用七月锁阈，`history_combo.py` 核验旧历史对照和联合，`ceiling_study.py` 精确遍历受影响候选的理想降分。`test_model.py` 核验掩膜和信号方向。逐设施和候选文件仍在发布范围外。[设施复算流程](west_facility_conditional/RESULT_ZH.md)

`west_azimuth_ambiguity/geometry.py` 从普通上游 SAFE 估原候选的一阶方位位移，`sample.py` 比较相同支持的 200 m 母点圆，`experiment.py` 先校准再回放、可复算，`raw_diagnostic.py` 检查原始亮度。`west_burst_dual_look` 独立检查时分突发，`west_dated_fixed_catalog` 保留在线设施服务器查询和匿名计数。[复算详情](west_azimuth_ambiguity/RESULT_ZH.md)

`west_early_extreme_rank/may_maps.py` 从已有普通全归档流读小范围真实双极化窗口。`may_admission.py` 用球面与 WGS84 独立核对身份。`evaluate.py` 按七月锁阈、晚日回放并重复验证，`may_holdout.py` 只评价留出日已知对象。记录同口径无界改分与地理隔离域，逐候选派生物保持在发布范围之外。[复算入口](west_early_extreme_rank/RESULT_ZH.md)

在 `west_paired_identity_distill` 通过普通聚焦及 RD 20 m 地面格提取 9×9 同址教师窗。`experiment.py calibrate` 与 `replay` 先锁后评，`verify` 重新拟合并检查匿名汇总。学生只读原双极化 5×5 RD 派生及掩膜。`decrement_bound.py` 独立算有限分数区间的理想端点。[训练和工程边界](west_paired_identity_distill/RESULT_ZH.md)

在 `west_native_window_transfer` 用 `extract.py` 从普通发布方归档流读 7 月 24 日、8 月 24 日和 9 月 10 日，`july19.py` 恢复另一天校准窗口。`experiment.py calibrate` 先锁阈，`evaluate` 使用同候选和预算；`verify.py` 复算两步、原掩膜和 32 项支持分层。仅保存源码、普通汇总与未达标状态。 [短窗复算](west_native_window_transfer/RESULT_ZH.md)

在 `west_object_identity_factorization` 可用普通四窗候选和公开母景参照独立恢复训练标签。`study.py calibrate` 固定原阈允许的降分幅度，`calibrate-common` 独立记录预设0.5幅度的补充阈值，`replay` 和 `verify.py` 复算日级及隔离域结果。两个优化目标的有限差分、两种切点及未关联记账均入记录。[复现入口](west_object_identity_factorization/RESULT_ZH.md)

在 `port_historical_rd_clutter` 依次运行 `lock.py`、`score.py`、`verify.py`。严格复用原海面候选。纽瓦克 1 月 23 日的普通 NOAA 整日档结合 CPHD 几何和 TIGER 水面重建，另外两景使用旧匿名参照。`enc_overlap.py` 可独立读取 NOAA 当前海图快照。[复现入口](port_historical_rd_clutter/RESULT_ZH.md)

长滩 1 月 25 日用 `long_beach_jan25_replay/study.py` 先 `lock` 后 `score`。重用准确范围读取、官方聚焦概览和两县水面。`verify.py` 重做匿名报警锁与水域，核验冻结时序、整档及 270 个关联表项。普通临时资料与 AIS 原始内容不入发布。[复现入口](long_beach_jan25_replay/RESULT_ZH.md)

用 `west_seed_consensus/infer.py` 重跑两个已训练双极化模型的四日普通共格，`score.py calibrate` 只从七月公开参考重建口径选阈，`score.py replay` 读取阈值回放晚日，`origin_sensitivity.py` 验证局部坐标扰动。覆盖、阈值来源和剩余准入差异详见[复现入口](west_seed_consensus/RESULT_ZH.md)。

在 `west_budget_recovery` 运行 `replay.py DATA PROJECT OUTPUT` 对固定双极化候选复算双门、原 3／0 次预算逐船去留和候选原因。`proposals.py DATA PROJECT OUTPUT` 用相同地面参考核对既有学生与种子提议的复合覆盖。普通派生分数只读取，输出无坐标和逐船标识。[复现入口](west_budget_recovery/RESULT_ZH.md)

从两次历史开发过境的普通数据用 `focused_teacher_hard_pairs/study.py DATA PROJECT OUTPUT` 复算固定 RD 候选的一对一难例配对、真实聚焦和投影 RD 的固定格读出，以及原真实聚焦峰。全窗、部分环、稀疏峰的支持分别记录。七月参考的普通副本重建未达到原未决口径，未评分。[规则与结果](focused_teacher_hard_pairs/RESULT_ZH.md)

从普通 `newark_january_search`、`newark_jan28_search`、`savannah_time_alignment` 的公共数据派生图，按 `newark_focus_background/study.py lock`、`score`、`verify` 顺序得到背景两折和既有 AIS 分母的复核。西非同范围随机分组从 `range_band_randomized_control/audit.py --project PROJECT --data DATA --output PATH` 复算，可核对五种子、两个区域及原一对一各个整数见证。[背景复现](newark_focus_background/RESULT_ZH.md) · [西非复现](range_band_randomized_control/RESULT_ZH.md)

在 `port_peak_correspondence` 运行 `replay_long_beach.py` 可按原闭合回执重建三个普通长滩短窗，再按 `study.py lock`、`score`、`verify` 运行。另两处从普通萨凡纳和纽瓦克缓存复用。经锁定的水面、全部锚位和参照通过既有公式计算，公开保留各臂匿名结果、全扫点数和回执，临时信号与峰位置仅用于本机。西非错位残差说明列出可复算数组、原锁点与置换规则。[跨窗复现](port_peak_correspondence/RESULT_ZH.md) · [西非复核](west_range_doppler_joint/RESIDUAL_READOUT_ZH.md)

长滩 1 月 28 日以 `range_transport.py probe` 复核同对象的严格字节分段，`range_transport.py measure` 进入原三窗锁点，`score.py` 使用已核验 NOAA 整日档，`verify_results.py` 重算报警与固定参照。可用 `gec_transport.py` 有界重读相同官方概览，核对三窗用的聚焦格。临时回波分段只用于拼装，发布内容限于公共配方、匿名统计与校验摘要。[运行范围](long_beach_clock_check/RESULT_ZH.md) · [独立复算](long_beach_clock_check/verification.json)

长滩 1 月 9 日原封存后运行 `long_beach_first_blind/score.py` 已复算官方整档，发布整件 MD5、字节范围和流解压回执。1 月 28 日先运行 `long_beach_clock_check/verify_clock.py` 复算 PVP 时钟，`measure.py` 读取实际回波、锁定同域后可运行 `score.py` 复用 1 月 28 日 NOAA 官方日档。完整档由此前 `newark_jan28_reference` 通过官方来源校验，长滩复用时不复制文件。坐标和回波仍通过普通本机数据提供。[1 月 9 日官方回执](long_beach_first_blind/archive.json) · [1 月 28 日预检](long_beach_clock_check/CLOCK_ZH.md)

长滩独立过境先复用 `independent_us_port_reference` 的同次数据入场，再运行 `long_beach_first_blind/measure.py`，只读公开 CPHD 范围、官方 GEC 概览和两县水域档。锁定后用 `score_selected.py` 复放货船／油轮的分段 ZIP 验证，用 `score.py` 读取完整 NOAA 日档并单独输出。后者依赖 requests、zstandard，前者另需 pandas、PyArrow。几何依赖 NumPy、rasterio、SciPy、pyproj、Shapely 和 PyShp。两档的参照计数和状态分别记录。[盲检和来源口径](long_beach_first_blind/PROTOCOL_ZH.md)

分半相位在普通研究数据副本按 `west_half_background_phase/measure.py calibrate DATA PROJECT`、`measure`、`evaluate`、`pairs` 顺序运行。复用西非仅回波的普通 8 月 24 日和 9 月 10 日候选缓存。十二月续作只保留匿名汇总、代码和协议。休斯敦来源检查运行 `houston_public_reference/probe.py`，依赖 requests、Shapely 与 zstandard，读取两个目录和 AIS 4 MiB 前缀到内存后输出匿名计数，原始回波仅做官方匿名字节范围可用性检查。[西非复算回执](west_half_background_phase/verification.json) · [休斯敦来源回执](houston_public_reference/receipt.json)

萨凡纳设备实读和匿名历史关联由两个独立流程完成。`public_xband_phase_history/admit.py` 核查同次 CPHD 与 SICD，`reference.py` 筛出公开历史广播；`associate.py` 锁定面积与历史时钟后复核已封存候选，`verify.py` 重算一对一匹配。`phase_history_rd/multiview.py` 在五个固定矢量百分位重算独立时窗，`water.py` 对一个中窗与五窗均值分别锁定报警，`multi_associate.py` 再读取现场统计。丹麦十月附加的速度解释见 `october_motion_diagnostic/physical.py`、`diagnose.py` 和 `verify.py`，原位置与表观位置的历史评分并存。[萨凡纳来源与核验](public_xband_phase_history/RESULT_ZH.md) · [丹麦运行规则](october_motion_diagnostic/PROTOCOL_ZH.md)

X 波段的可重复码使用厂商同一公开源目录下的 CPHD、SICD 与 GEC。依次运行 `phase_history_rd/sample.py`、`plane.py`、`water.py`，前两个从 CPHD 指定字节区间读取真实信号，聚焦地理栅格采用原作者 TIFF 的概览层。`water.py` 还读 2024 Area Water 的两县官方档案，固定水面背景与盲报警。源 URL、范围和格式见 [实测报告](phase_history_rd/RESULT_ZH.md)。 复算需要 NumPy、SciPy、Rasterio、pyproj、Shapely、requests 与 PyShp。数据阵列和位置缓存均保持本机。斯堪的纳维亚的固定候选排名与双支并集分别由各目录的 `rank_pool.py` 和 `materialize.py` 构造，先锁定位置，再读公开历史参考。[排名实验](scandinavia_candidate_context/RESULT_ZH.md) · [候选并集](scandinavia_candidate_union/RESULT_ZH.md)

芬兰整域先按 `finnish_full_water/PROTOCOL_ZH.md` 及 `PHYSICAL_ZH.md` 生成 14 个独立实际海格和逐段时刻。运行 `score_water.py PROJECT DATA` 锁定主域和短段敏感域，再用 `match_water.py PROJECT DATA` 加入公开参考。逐值重算见 `independent_public_coastal_pairs/full_verify.py`，按官方聚焦坐标反核核心格准入见 `reference_funnel.py`。双输出源域模型按 `coarse_three_class/fit_hierarchy.py PROJECT DATA` 运行，接着对 `norway` 与 `finland` 分别运行 `scan_hierarchy.py` 和 `assess_hierarchy.py`。挪威从同一回波校正二次相位的流程见该模块的`drift.py`、`scan_drift.py`。[芬兰整域评分](finnish_full_water/RESULT_ZH.md) · [源训练配方](coarse_three_class/PROTOCOL_ZH.md) · [地面频率补偿](norway_doppler_drift/PROTOCOL_ZH.md)

挪威两段海面可在独立普通数据目录复算。先依次运行 `north_atlantic_source_check` 的目录与时间核查、`norway_rd_search` 的两段解码、几何、海图投影和 `lock_peaks.py`。`SAR_RD_RESEARCH_ROOT` 指向本研究源工程，`SAR_RD_DATA_ROOT` 指向原始和派生缓存。`norway_focused_cnn/scan.py source` 和 `blind` 均接受这两个目录作位置参数。生成总报警并锁定后，再用 `assess.py`、`classical_assess.py` 和 `extended_reference.py` 对照原母目录和完整海域；`null_coverage.py` 的末参数分别为 `parent` 和 `full`。`visibility.py` 复算真实信号分位数，`plot.py` 从汇总生成图。`coarse_sea_training/train.py` 复用历史三种子并训练同预算重复明确非船的对照，再用 `scan_models.py`、`assess_locked.py` 和 `verify.py` 复算新训练。独立检查覆盖前向计算、海图坐标、两次搜索边界和所有阈值计数。[回波与海格](norway_rd_search/RESULT_ZH.md) · [固定模型与图](norway_focused_cnn/RESULT_ZH.md) · [独立验证汇总](norway_focused_cnn/verification.json) · [弱海面训练](coarse_sea_training/RESULT_ZH.md)

独立洪水母采集的公开前缀由 `external_range_pair/admit.py` 读取，需指定普通数据根，并以环境变量 `SAR_RD_RESEARCH_ROOT` 指向普通项目根的既有船舶产品登记。`audit_input.py` 从同档成员独立重算 35 对输入；`score.py`、`range_profile_control/compare.py` 比较同一 48 维聚焦特征目标上的正确／错图和亮度／卷积预测。原生 512 窗与原生 513 经截取的结果按产品分开。两日海域同期第三方资料登记附原始来源、时间和覆盖复核。[信号入场](external_range_pair/INPUT_CHECK_ZH.md) · [外部配对](external_range_pair/RESULT_ZH.md) · [朴素信号基线](range_profile_control/RESULT_ZH.md) · [身份资料分母](public_identity_evidence/METHOD_ZH.md)

四日实测 VH 原生 RD 的 13 个名义距离带与所有既有地面候选四角关联，保留聚焦训练、映射拟合、七月校准、八九月后日检验的分隔。首先用 `native_rd_candidate_band/bands.py` 的 `features`、`locations` 两步，随后用该目录 `evaluate.py` 的 `calibrate`、`evaluate`；新训练依次运行 `native_rd_band_alignment/alignment.py fit`、`charts` 和 `sea.py calibrate`、`evaluate`。上述每步依次接入普通研究根、普通数据根作为参数。`pair_check.py` 与 `sea_verify.py` 分别从双域观测和海面警报独立重算。逐图最优解、细化分带最优解、同图排名损失、局部历史筛选及中心遮挡另有各自的对照。[原生距离带](native_rd_candidate_band/RESULT_ZH.md) · [共享特征及整海计分](native_rd_band_alignment/RESULT_ZH.md) · [独立海面复核](native_rd_band_alignment/sea_verification.json) · [逐图、逐带计数](range_band_order_limit/RESULT_ZH.md) · [同图排序](native_rd_within_band_training/RESULT_ZH.md) · [局部历史](local_history_presence/RESULT_ZH.md) · [中心与周边](central_rd_transfer/RESULT_ZH.md)

普通聚焦海面作为弱背景的三种子训练、同槽重复非船对照、补零程度与曝光次数的对照，以及整幅分数在地面候选的准入和回放可分别复算。三种子概率先平均再由七月聚焦图定裁片门槛；整海面门槛另由七月空间校准集确定。[弱背景训练](native_rd_empty_training/RESULT_ZH.md) · [信号有效范围对照](native_rd_empty_support/RESULT_ZH.md) · [地面候选验收](weak_background_chart_rerank/RESULT_ZH.md)

裁片外推由两个互不重叠的新增输入层复验：133 张多对象和 174 张两岸线全海、同波束有其他参考的图内未登记窗。汇总程序从匿名结果读出每一类分母，每个方法分别回放；整图迁移及两级海域候选另外校准。四日期实际 1,231 张 VH 图与作者完整档案逐元素核对。[三类图幅汇总](historical_site_replay/CHIP_MIX_ZH.md) · [完整地面搜索](native_rd_chart_rerank/RESULT_ZH.md) · [亮度分布映射](native_rd_marginal_transfer/RESULT_ZH.md)

带公开图幅的聚焦源模型可从一份复数距压或原生 RD 功率输入运行。154 个后日分数全部重新生成，另用去除当期参考字段的元数据和 6 份公开复数输入核对。四段原生 RD、岸距加减分、IHO 海域与设施目录各有分开的信号和范围复核。[裁片工作点与推理](historical_site_replay/CROP_RESULT_ZH.md) · [四段原生谱](native_rd_time_views/RESULT_ZH.md) · [岸距工作点](coastal_working_point/RESULT_ZH.md) · [设施时空资料](historical_chart_validity/RESULT_ZH.md)

五日历史名录和原高召回模型可在四个积分区域上独立重算。对两个后日，另以直接距离矩阵核对全部盲候选的历史标记、命中船的得失、200 m 规则的理论界限，以及与历史影像亮峰的交集。历史影像有独立像元复读。原生 RD 地点加权训练保留三种子、普通/真实权重/乱权重对照和只含汇总的阈值、报告。[历史名录与命令](historical_site_replay/REPRO_ZH.md) · [历史影像入口](historical_image_repeat/PROTOCOL_ZH.md) · [训练与复核](geo_balanced_native/RESULT_ZH.md)

同一份早期多物体训练名录在聚焦 SAR 端的三个等预算类别模型、仅聚焦域校准门槛与后期实际 RD 推理可分别复现。单文件入口可从作者原生 VH 复数距压文件或全孔径的线性功率谱开始，核验覆盖 154 个后期结果。斜距标注的坐标方向、边界和独立依据另行记录。[纯源训练](native_rd_bag_sar_transfer/RESULT_ZH.md) · [模型入口](native_rd_predict/README_ZH.md) · [原生位置核验](native_rd_range_localization/RESULT_ZH.md)

原生 RD 可进一步复算完整公开 MoCo 骨干、同构随机骨干与双极化匹配；训练日期×子波束等曝光；同幅实测复数的相邻频格交叉量、随机相位与纯功率；以及在原测试窗不变时扩大五日多物体训练池。逐例作用域、母采集检查与本机缓存入口见各独立记录。[单 VH 预训练](native_rd_large_sar/RESULT_ZH.md) · [真实 VV/VH](native_rd_dual_polar_probe/RESULT_ZH.md) · [分组训练](native_rd_stratified_training/RESULT_ZH.md) · [相对相位](native_rd_phase_readout/RESULT_ZH.md) · [多物体存在性监督](native_rd_bag_expansion/RESULT_ZH.md)

从作者原始 XML、上游参考、复数距压与 SLC 成对取整窗，独立逐日复核原生二维 RD 的 531 例准入分母、实测谱轴、能量与傅里叶移位性质。分别复算聚焦训练后直接读 RD、正确/错配蒸馏、原生标签监督、多普勒/斜距带汇总、无图子波束先验、同日期同子波束排序、所有阈值与 2.1 km 距离分组。[信号与单一身份分母](native_rd_crop_classification/RESULT_ZH.md) · [SAR 迁移](native_rd_focus_transfer/RESULT_ZH.md) · [频带与斜距带](native_rd_range_pool/RESULT_ZH.md) · [门槛上限](native_rd_operating_points/RESULT_ZH.md) · [原生移位对照](native_rd_shift_audit/RESULT_ZH.md)

用相同查询重现像元秩、不同池化尺度、三个网络种子及同类命中变化；双路裁片逐格重现后再检查训练中心与评估海域的地理间隔。中央保留、外围取不同供体另按自然窗和整海面检验。小检测器的逐实例反向传播覆盖、等权损失以及公开源模型的训练名单和独立标签来源可各自复查。[无训练检索](raw_pair_retrieval/RESULT_ZH.md) · [来源位置与海格](paired_embedding_geography/RESULT_ZH.md) · [独立外围供体](foreground_pair_training/RESULT_ZH.md) · [全覆盖身份训练](covered_identity_detector/RESULT_ZH.md) · [新来源核验](semantic_source_intake/README_ZH.md)

复现同一物体的跨视图检索时应保留同日同类换配、整窗与中央/外围遮挡、以及同一批候选的海面重排。阈值先在七月校准，逐事件核对后来两日的船命中集合和完整窗/缺窗的报警变化。另以公开对应观测量出三波段的亮核细长程度、径向功率份额及缺失覆盖。[配对表示与整片评分顺序](paired_semantic_space/RESULT_ZH.md) · [亮核配对和旋转、反射与增益复核](reference_appearance_pairs/RESULT_ZH.md)

在每个当天搜索域内，从没有输入标签的峰重新计算两个物理距离环上的测量覆盖、密度和分数。比较只用中心、只加覆盖、密度、完整邻域，以及在相同日期、中心分数和有效覆盖分组内打乱的对照；日期和子域边界内分别重算，避免用周边未搜索的面积作背景。[邻域预登记与实算](within_scene_context/RESULT_ZH.md)

从谱集中度的已知位置对照转到整片海面时，用七月单日空间训练区拟合真实或扰相读出，分别锁定同日隔离校准区阈值，在全部后日候选保留缺窗回退。配对记录由直接离散傅里叶矩阵核查，另有相同带内功率、改变谱形和换用真实权重的对照。[九频格与整海面积分](azimuth_shape_transfer/RESULT_ZH.md) · [已知非船的固定点查准率上界](paired_dense_teacher/label_bounds.json)

从官方公共档案的 14 份双极化距压复数样本反向核对完整频谱、带时刻的局部谱、匹配投影和实际网络输入；13,692 个 10 m 格的两通道量化值另由裁片重算。比较聚焦教师与原 RD 学生时，两路各用自己的七月阈值和原分母，根据所有合法的参考归属复算共同误报数的上下界。[信号链样本与计算](rd_input_provenance/RESULT_ZH.md) · [船与非船逐事件核验](focused_rd_agreement/RESULT_ZH.md)

先对七月原 RD 训练窗的全部数值核实同一地面网格上的聚焦窗。训练好单通道聚焦教师后，比较教师分数空间对齐、逐窗保分布乱序及纯标签三种 RD 学生。先搜七月隔离水面并定阈，再搜后两日及地理隔离子域。另有直接从复数计算多普勒谱形、显式离散傅里叶复核及追溯作者原 XML 与人工筛选文件的入口。[整海面配对教师与学生](paired_dense_teacher/RESULT_ZH.md) · [真实方位谱的统计](azimuth_spectrum_observability/RESULT_ZH.md) · [人工筛选分母](manual_review_coverage/RESULT_ZH.md)

用相同的单景船与阴性样本，比较加入同一公开合成归档的设施或候选噪声。两个物理窗宽（640 m、160 m）各自保留基准网格与输入双通道自身有效两种支持规则，所有分支均先在七月定阈、再对后日相同候选回放。无完整窗处沿用原分，完整窗的实测功率另作独立取样核对。[公开源训练和四种测试范围](gfw_facility_control/RESULT_ZH.md)

九日聚焦源身份分的融合强度允许为零。只用两日七月校准资料，在五个预定强度中为真标签与乱标签模型分别选择阈值，再去两个后日和隔离子域逐项复算。海域岸距分层从原有效范围的每个 20 m 格开始，参考和报警各自按位置归类，并核对两种公开岸线与原全域的一对一计数。[只在七月选择身份权重](focused_calibrated_fusion/RESULT_ZH.md) · [海面与报警分母](coastal_scope_density/RESULT_ZH.md)

将七月同日同块、距全部登记参考超过 600 m 的未关联峰按两种规则抽取。比较各 190 个高分或随机弱背景在同一组船/非船训练锚点上的增量，逐块核对资格、同数同权、相互重叠及未知身份，并与既有整海检测的原始排序核对。[训练与独立复算](candidate_background_control/RESULT_ZH.md)

对于外部九日聚焦源模型，先复现 203 个源留出对象的概率，再从四日同链 RD 的有效 VH 像元按统一米制方向读取 640 m 方窗。有窗者可重新排序，缺窗者沿用原分。分别保存要求双表示共覆盖及仅要求实际输入通道有效两套量测，再核对七月锁定值与八、九月全部候选的回放结果。图横跨已知物体的 AUROC 及整海面定召回比较，两边的分母直接读自计分表。[输入与源码](focused_identity_full_sea/RESULT_ZH.md) · [可编辑图与出图依据](identity_transfer_figure/README_ZH.md)

改变训练特征的位置前，在七月训练内区独立提候选，用 200 m 内唯一关联找到中心与检测峰都可测量的 190 个事件。中心和峰两路使用同样本、权重与候选。在七月校准并冻结后，复核八、九月完整海面和地理隔离子域，独立复算全部 182,944 行分数与四组回归。另有稀疏读取三份公共归档的程序，从设施图块、浮冰人工实例与实测强度剖面验证可用标签和实际分母。[候选与对照](peak_aligned_identity/RESULT_ZH.md) · [公开资料校验](external_nonship_sources/RESULT_ZH.md)

身份监督的作用用三份材料交叉复核。先重放实际抽到的训练窗，数出船和非船各有多少个不同实例，再训练真身份、分层乱标及仅中心三路等容量模型。在按原范围整片搜索之外，沿用上一代双极化模型的候选位置，逐点重算身份分数并在七月另行锁阈值，即可分辨收益来自提候选还是排候选。[曝光计数](identity_exposure_audit/RESULT_ZH.md) · [双头训练](dense_identity_heads/RESULT_ZH.md) · [逐候选与 CPU 比对](fixed_candidates_identity/RESULT_ZH.md)

四日期实验可分三步复算。先用同裁片距压输入核对两个接收通道，再生成早日和后日相同的支持格，记录实际海面面积。随后用七月训练区和校准区建立阈值，最后在八、九月输出整片海面的告警并与完整参考表关联。两模型表现的差异可用相同事件的交集以及每种多报的计数核对。逐海域输出和权重保存在许可范围内的普通本机缓存，公开包提供代码、分组汇总、固定阈值与工作点复核。[复数通道实测](complex_pol_support/RESULT_ZH.md) · [整域双极化](dense_polar_channels/RESULT_ZH.md) · [源标签对照](dual_source_control/RESULT_ZH.md) · [逐船交叉复核](paired_polar_hits/RESULT_ZH.md) · [长度缺失的独立复算](length_recall_audit/RESULT_ZH.md)

可复算第二个训练日期的空间准入及后续试验：训练迭代数、初始化和每批实际可用的船中心数有独立记录；后日完整区域和距两个早日海域超过 2.1 km 的实际子域分别计分。另保留 3 月 21 日两份处理清单与真实原始回波访问状态的普通核验入口。[双日期控制实验](multidate_dense_control/RESULT_ZH.md) · [原始父源核验](march_raw_intake/README.md)

8 月和 9 月两次后续过境的通用重放程序会从注册的 488 张裁片成图、复用七月锁定的参数，再对全部可搜索水面积分。另有同一设置的已知非船惩罚／等形随机海面惩罚对照，及按不同参考位置重计的七月高召回错误下界。[后续日期复算](dense_later_replay/RESULT_ZH.md) · [同预算训练](dense_hard_background/RESULT_ZH.md) · [误报下界](dense_error_floor/RESULT_ZH.md)

可从作者标注和公开实测资料复算三幅四月裁片的采样覆盖，十段真实观测内逐点核对全部 85 个方位窗。该入口记录投影更正、实际距离样本和按面积覆盖的参考范围。[从矢量交集到接收样本](ueikap_signal_coverage/README.md)

对另两次公开观测的表征回放，可在完成七月冻结模型与特征统计后，复算丹麦两日 282 个不重叠海面窗；全部 225 组指标表已重新计数。[外部检索的复算步骤](paired_feature_external/RESULT_ZH.md)

2026-12-02 增加五组已执行的通用入口。先由 OSSDD 源域影像训练整图中心检测器，生成两日共同地面格并按日期回放。随后可复算无船位的同位置特征检索，或用早日空间隔离的训练区与校准区进行同预算适配。另两组程序复算全海面候选分类和按物体位置合并的明确非船报告。各模块的阈值、实际样本数、独立复核与负结果列在相应报告中。[整图训练与输入](ossdd_dense_detector/RESULT_ZH.md) · [配对特征](paired_feature_space/RESULT_ZH.md) · [早日适配](ossdd_dense_adaptation/RESULT_ZH.md) · [整域候选](full_scene_adapted_rerank/RESULT_ZH.md) · [非船身份](nonship_event_audit/RESULT_ZH.md)

在十月已知船位对照中，`october_focus_scale` 用同一个实际二维网格重建三种不同的候选选择及相对同片海面的排名。七月 `proposal_order` 单独复现旧路径，并只在较早日期选择各自阈值。母产品独立性另外核对上海交大原始发布档案与 Copernicus 的完整产品名。[分辨率与标准分](october_focus_scale/RESULT_ZH.md) · [换候选形成顺序](proposal_order/RESULT_ZH.md) · [OSSDD 日期与产品证据](ossdd_source_registry/RESULT_ZH.md)

对早期 174 个配对候选进行等预算适配的程序、冻结点和空间分组不确定性分别见 `ossdd_adaptation`。将两个独立过境的已知漏船数合并，可直接由公开计数重建有限报警量下的召回上界，无需读取任一逐船位置。[适配记录](ossdd_adaptation/RESULT_ZH.md) · [报警量与验收的关系](two_pass_feasibility/RESULT_ZH.md)

OSSDD 的两极化训练窗和采集分组由作者公开归档重建，发布源码与聚合。相同的冻结模型按源真实标签、同采集打乱标签、无训练三种条件，在同一批真实 RD 候选上复算。另一项实测将完全相同的四段复数贡献按保留相位和强度求和两路处理，训练保持相同预算。[源档案与训练窗](ossdd_source/RESULT_ZH.md) · [跨域候选检验](ossdd_source_transfer/RESULT_ZH.md) · [同一复数 RD 的子孔径训练](subaperture_comparison/RESULT_ZH.md)

十月第二次独立过境已完成。按当次 7 段的时刻和实际内区封存全部 15 个工作点后，用 `october_reference_scoring/score.py` 运行匿名匹配，再用 `verify_results.py` 独立复核。聚焦 VV、实测 RD 和源训练模型共用 14 艘参考与 5,615.08 km² 分母。另用 `october_candidate_coverage/coverage.py` 在评分完成后复核选点前后逐阶段的损失。两次过境的对照图仅使用已发布汇总。[数据、方法和基准](october_independent_pass/RESULT_ZH.md) · [15 个工作点](october_reference_scoring/RESULT_ZH.md) · [候选逐层复核](october_candidate_coverage/RESULT_ZH.md) · [可编辑图与重建入口](oct_two_pass_figure/README_ZH.md)

所有计数按历史采集记录。卫星路线按海面内一对一的船舶事件计分；独立雷达的标记点、谱格和船舶事件各有自己的分母。复算下载采用作者公开的普通数据副本。这里的实验与 NORA 聚焦成像域论文分别记录。

| 复现问题 | 数据、执行顺序与核对项 |
|---|---|
| 一次卫星观测如何得到两种图 | 从 OpenSAR Insight 的同次 SLC、复数距离压缩裁片和地理注记开始。先生成带时刻的局部 RD，再将其实测响应投回地面；同一片海跑固定模型。检查 7/24 的 379 个图块、3,256.20 km²，以及 154 艘参考中心是否都具有双极化支持。[官方发布](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset) · [RD 生成](local_rd_input/README_ZH.md) · [冻结网络对照](teacher_direct_rd/RESULT_ZH.md) |
| 同样预算下，喂聚焦图、RD 或配对教师有什么不同 | 先按事件唯一邻域生成裁窗。五个早期日期的 377 个事件用于 96＋96 次更新，三个种子为 11、29、47。运行本模块的 `fit.py`，再运行 `verify.py`。独立计数核对 50 个排序指标和两套阈值。7/19 和后三个日期保留逐日结果。[裁窗入场与源数据](gfw_candidate_transfer/RESULT_ZH.md) · [学习配方](paired_candidate_training/PROTOCOL_ZH.md) · [结果](paired_candidate_training/RESULT_ZH.md) |
| 更多外部聚焦图能否替代 RD 标注 | 按 SARFish 的产品对应表与原作者目标表选择另外 13 件官方 GRD；每第四个日期作源端留出。依次运行该模块的 `acquire_objects.py`、`train_objects.py`、`check_overlap.py`，三个入口的 `--cache` 指向同一普通数据目录。另用 `source_audit.py` 核对原生像元取样和地理复用。实际为 503 个训练对象、203 个源留出对象。[聚焦来源与标签](external_focused_objects/PROTOCOL_ZH.md) · [独立取样与源端审计](external_focused_objects/SOURCE_AUDIT_ZH.md) |
| 独立卫星历史回波是否能映到地面 | 按来源记录取得 ESA Φ-lab 已测未注入的基线回波、同次官方平地成像参考、精密轨道、标定注记及丹麦历史民船广播。原始回波生成距压复数、每 64 脉冲以 16 脉冲步进生成局部功率，再依各段自身快时采样数投影。扩展十段先完成 `denmark_iw3_repeat/prepare.py` 的无广播海面图，然后 `assess.py` 才关联具备时效和海格支持的参考。[公开入口](new_public_intake/README_ZH.md) · [数据和轴的核验](rd_power_land/RESULT_ZH.md) · [十段协议](denmark_iw3_repeat/PROTOCOL_ZH.md) |
| 独立水面雷达能看到什么 | KuRALS-PD 的 `marine_public_rd/inspect_sea.py` 从作者 PD 档案读海面序列的目录及六帧，验证谱、稀疏和密集标注。WaterScenes 使用官方 100 帧样例，先按来源核对时间戳、返回点类别与实例，再按 UTC 日期拆 6 日拟合、2 日校准、4 日留出，逐点分类。SeaSondeR 另用公开环境谱和配对海流表检查物理轴。[KuRALS 样例](marine_public_rd/RESULT_ZH.md) · [WaterScenes 分类](water_sparse_classification/RESULT_ZH.md) · [SeaSondeR 实测](shore_rd_intake/RESULT_ZH.md) |

复核工程状态时使用同一阈值下的查准率、召回率和每 1,000 km² 实际可核验海面误报数。面积、独立身份或完整背景缺失时对应项保持未评分。7 月 24 日和后续开发日期已多次用于研究选择；它们的新增对照具有时间顺序，不能当成从未见过的正式确认。三次原定确认航过均未计分，其与某些源教师的训练重合已登记。[验收定义](GOAL_ZH.md) · [数据重合核验](teacher_split_audit/RESULT_ZH.md) · [最新进度](STATUS_ZH.md)

丹麦十段完成后运行 `denmark_iw3_repeat/verify.py` 核对输入尺寸、信号误差和广播计数。已知位置外围的背景普查见 `denmark_iw3_null`。整片海面报警的复现顺序是 `denmark_rd_blind_search/search.py`、`associate.py`、`verify.py`；后两步才关联独立历史广播。KuRALS 的实际训练分别在 `marine_public_rd/appearance_probe` 和 `marine_public_rd/window_adaptation` 中复现，后者保留两个方向、两档样本量、三组初值和三个种子共 36 次训练及独立重算。[丹麦范围及计数](denmark_rd_blind_search/RESULT_ZH.md) · [已知谱窗排序](marine_public_rd/appearance_probe/RESULTS_ZH.md) · [少量谱窗适配](marine_public_rd/window_adaptation/RESULTS_ZH.md)

**第二次独立卫星观测。** 先从 145 个公开原始产品的实际足迹选择另一日期、另一轨道的丹麦海面过境，再在 2024-10-26 原始 VV 的全部合格 IW3 段内依次解码、距离压缩并生成带时刻的局部功率谱。本次从普通源归档重算 896 块实测数据；每个段的原始数组、谱及源压缩块按官方入口在本地重建。`october_independent_pass/vv_workpoints.py` 只在 2020-07-19 的开发海面定阈值。`geometry.py` 和 `map_pass.py` 使用 10 月的精密轨道和当次 VV 辅助标定；`blind.py build` 在民船参考关联前确定 120 m 内区、面积和固定强度报警。`verify_domain.py` 用另一种卷积方式重算可搜格并复核面积。源训练卷积比较固定 2020 年参数和阈值；搜索评分清单通过后，再运行独立的 `october_reference_scoring/score.py`。复算时将大容量普通回波与本地测量缓存指向具备空间的数据盘。[公开日期与覆盖审计](independent_pass_inventory/RESULT_ZH.md) · [七段解码和频谱校验](october_echo_intake/RESULT_ZH.md) · [十月盲评方案](october_independent_pass/PROTOCOL_ZH.md)
