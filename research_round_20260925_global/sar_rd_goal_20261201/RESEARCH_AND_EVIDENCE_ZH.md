# 聚焦 SAR 与成像前 RD 的研究进展及本项目实测

公开的海上非船标签覆盖了不同观测方式。Global Fishing Watch 的 30,305 条油气和风电训练记录来自六个月双极化合成图；同一设施可能多次出现。中山大学 DSI-Net 归档的 1,206 张图对应人工浮冰实例与冰水语义图。DLR 的 DeepOWT 将单次聚焦 SAR 汇聚为一维强度剖面，可按观测日期、轨向与设施登记单元关联人工事件。已有 xView3、SARFish 与 OpenSAR 在标签来源上有继承关系，训练资料的份数因此不等于独立判读的次数。[三份归档的实读与使用范围](external_nonship_sources/RESULT_ZH.md) · [GFW 原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10764273/) · [DSI-Net 作者发布](https://zenodo.org/records/20233826) · [DeepOWT 作者发布](https://zenodo.org/records/18735421)

在 2020 年两次后续过境上，用 SSL4EO-S12 的双极化 SAR 自监督 ResNet-50 早层提取特征，和同结构固定随机早层使用相同训练窗与检测头，直接搜索海面。跨日共同阈值事后找到同样 132/165 艘时，预训练与随机早层分别多报 476、752 次；覆盖全部阈值的合计 AP 则为 0.3011、0.3839。固定七月高召回阈值后，预训练早层找回 150 艘、多报 8,887 次。大量聚焦 SAR 的早层表征能改变这一段排序；适用范围是这一预处理、所取网络层与短预算训练。原研究的自监督目标与本研究的低误报整片海面检测任务各自有独立的评估标准。[SSL4EO-S12 原论文](https://arxiv.org/abs/2211.07044) · [固定随机骨干对照](dense_ssl_probe/RESULT_ZH.md)

OpenSAR Insight 的 15 个 Sentinel-1 场景同时提供原始、距离压缩、聚焦复数与地距强度裁片，适合检验同一观测的跨域迁移。作者提到 VH 通常有利于船海对比，VV 也携带海面特征。实际检验中，固定七月阈值，八九月同位置加入 VV 后总的多报下降 593 次；两路都对明确非船报了 210 次。真实配对有一定信息增量，其类别意义还依赖场景。控制 VH 对比度与作者框尺寸后，在地理隔离区以外的海面，船的 VV 更亮者为 23/45 对，中位差仅 +0.04 dB。[作者数据说明](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset) · [受控双极化训练](dense_polar_channels/RESULT_ZH.md) · [逐船计数](paired_polar_hits/RESULT_ZH.md) · [匹配亮度、尺度的对照](polar_matched_reference/RESULT_ZH.md)

关于聚焦域如何提供监督，正确船中心、同图错置中心和随机权重三个起点回答了不同问题。相同真实双通道 RD 适配后，正确船中心组比错置中心组在单日 80% 召回位置少报 171 次和 244 次，但相对随机组却多报 2 次和 3 次。这个对照只涵盖 118 张有位置标签的聚焦源训练图。SSL4EO-S12 则有全球 251,079 个地点的无标签多时相观测，提供在大量聚焦 SAR 上训练的公开卷积编码器。它的取样着重地表覆盖，移到含船海面的成像前信号仍要检验。[源标签控制](dual_source_control/RESULT_ZH.md) · [SSL4EO-S12 原论文](https://arxiv.org/abs/2211.07044) · [原作者采样说明](https://elib.dlr.de/199502/2/2211.07044.pdf)

在两个额外的丹麦过境、原生约 120 m 网格上，沿用七月的 20 m 源网络及两域标准化，16 选 1 同位置检索分别得到 9.38% 和 15.00%。四月平移源标注的网络也得到 9.38%；十月亮度统计为 12.50%，仅差两个首位命中。域内不同位置的区分能力随场景、极化与空间尺度改变，现有设计未逐项分离这些因素。[两次外部实测](paired_feature_external/RESULT_ZH.md)

本项目补充两项直接检验，分别回答“能否共享表征”和“共享表征能否满足海域检测要求”。仅用公开聚焦船中心训练的网络在未知船位的 16 选 1 同位置检索中得到 23.75%，亮度基线为 15.74%。同一网络在开发日两域均找到 88/153 艘船，RD 有 93 次基准额外报警；进一步用早日实测 RD 监督，相比同预算同位置聚焦监督，三种初始化的后日 RD AP 均较高，源域初始化的增益则不稳定。统一坐标系重算后，外部 UEIKAP 有 3 幅尾迹裁片与旧海域相交，裁片交集约 43.48 km²，可用作同景参考案例。高精度的联合要求仍在验证。[同位置特征](paired_feature_space/RESULT_ZH.md) · [整幅检测](ossdd_dense_detector/RESULT_ZH.md) · [同预算适配](ossdd_dense_adaptation/RESULT_ZH.md) · [外部资料交集](channel_independent_sources/README.md)

从“已知船大致在哪里”到“全区只报少数位置”会损失多少命中，可以在同一次十月观测直接拆开。14 艘船各配 39 个同片海面位置，在同格聚焦 VV 上用近邻峰值与海面背景比较，14/14 在各自局部前 5%。换到实际盲搜规则，用局部标准分找峰则只有 6 艘附近有候选，再取全区前 56 个只剩 3 艘。实测 RD 同规则依次是 5 艘、0 艘。聚焦域已知位置的高排名无法代替成像前的整海域结果。[同一张网格逐步交叉核查](october_focus_scale/RESULT_ZH.md) · [两日工程上限](two_pass_feasibility/RESULT_ZH.md)

Hammer 等的 OSSDD 提供聚焦 VV/VH、水平框与旋转框栅格掩膜，发表于 2026 年的预印本评估 Faster R-CNN、FCOS 和 DETR。我们实读作者归档并核对两种框计数，再以小型卷积模型直接迁移到真实 RD。公开聚焦源留出中 112 个船与弱背景窗口均可分开，同一阈值用于 203 个真实 RD 候选时，查准 50.3%、召回 80.8%。在后者的相同位置改看聚焦图，排序也有限。这组数据同时支持两项判断：源域监督可以获得，选什么训练负例会改变所验证的任务。[Hammer 等原文](https://arxiv.org/abs/2608.01963) · [归档与分组复核](ossdd_source/RESULT_ZH.md) · [源模型跨域训练](ossdd_source_transfer/RESULT_ZH.md)

截至 2026 年 12 月 2 日。下表按用户要解决的问题串联原作者工作、可取得的数据和本项目实测。文献覆盖成像前检测、物理配准、跨模态学习、少标注适配和独立海面雷达。检索范围与数据级别见定向综述。[原始文献矩阵及检索范围](../sar_rd_20261130/SOURCES_ZH.md) · [原设计综述](../sar_rd_20261130/REVIEW_AND_DESIGN_ZH.md)

第二次独立过境补充了同次回波与聚焦图的证据。在十月预登记的 5,615.08 km² 内区中，14 艘有广播，RD 两种源训练卷积模型各报 56 次、各关联 1 艘。退回局部强度选点时，全部 RD 候选只能关联 5/14，同一工作点前 56 项为 0/14。该观测支持分别检验几何对齐、候选覆盖和分类排序，尚无证据证明纯 SAR 源训练能在新 RD 海域满足工程验收。[跨极化盲测](october_reference_scoring/RESULT_ZH.md) · [候选覆盖分析](october_candidate_coverage/RESULT_ZH.md)

| 要解决的事 | 直接先例与边界 | 本项目目前量到的结果 |
|---|---|---|
| 在成像前找到船 | Joshi 等在实测机载局部 RD 上使用 CFAR，Loran 等在实测机载距离压缩回波的慢时间／多普勒表示上使用 Faster R-CNN。两者建立了成像前可检测的先例，传感器和评价协议与星载宽幅海域不同。[Joshi 等](https://doi.org/10.3390/rs11111270) · [Loran 等](https://elib.dlr.de/189078/) | 7 月 24 日保持聚焦 SAR 网络和阈值固定，154 艘中，真实聚焦图检出 79 艘、14 个基准误报；同位置双极化 RD 检出 62 艘、26 个基准误报。[同一网络、同一海面](teacher_direct_rd/RESULT_ZH.md) |
| 给两个域找共同坐标 | ESA 的产品和处理说明区分原始回波、保存相位的 SLC 以及检波多视 GRD。RCShip 研究包含从复数成像产品逆算的距压数据；FM-DETR 在自己的距压框协议上报告 AP@0.5。普通幅度图缺少恢复同次实测脉冲序列所需的相位和采样信息。[ESA 产品](https://sentiwiki.copernicus.eu/web/s1-products) · [RCShip](https://doi.org/10.1109/LGRS.2024.3366749) · [FM-DETR](https://doi.org/10.3390/rs18213669) | 公开丹麦原始回波的两个已核脉冲段，以带时刻的 RD 对到地面，留出陆地与同次官方聚焦强度的相关为 0.290、0.390。把每段压成一张整孔径功率图后降到 0.018、0.046。该量检验静止地物是否落回正确区域。[聚焦前后的配准实验](rd_time_index/RESULT_ZH.md) |
| 大量源图怎样帮助少标签 RD | Gupta 等已证明，可由有标签模态的教师向配对模态传递监督。源端和目标端的类别含义及条件分布不同，会限制迁移；仅匹配输入分布不能确定任务精度。[跨模态蒸馏](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Gupta_Cross_Modal_Distillation_CVPR_2016_paper.html) · [域适配理论](https://proceedings.mlr.press/v97/zhao19a.html) | 在后三景选出的 434 个已知船／非船候选上，同位聚焦教师传分给 RD 学生的 AUROC 是 0.742，传给同景其他位置是 0.443。7 月 19 日仅 4 个合格非船，结果方向相反。仅用另外九个日期的聚焦船／非船标签训练，对后三景为 0.630；另一个外部船／噪声模型为 0.412。[同位和错配](paired_candidate_training/RESULT_ZH.md) · [额外聚焦监督](external_focused_objects/RESULT_ZH.md) |
| 到底哪种误报最难 | JRC 长时间序列研究采用同处反复出现的检测判断固定目标，并讨论设施附近长期停留船只的混淆。Paolo 等对海上生产活动采用公开卫星影像、船舶广播和大范围时序信息，其误报上界依赖海域选择。[JRC 报告](https://publications.jrc.ec.europa.eu/repository/bitstream/JRC98532/marsecs1report2015_v32.pdf#page=44) · [Paolo 等](https://doi.org/10.1038/s41586-023-06825-8) | 在同片海前两期都亮的地方，7 月 24 日包括 61/112 个有覆盖的明确非船，也包括 36/137 艘船。加历史降分后，另外两次过境的严格档从报对 20 艘、报错 6 次变为 18 艘、2 次；两景要求 80% 召回时误报由 339 增至 783。[重复亮点](archive_background/RESULT_ZH.md) · [历史降分](archive_background_soft/RESULT_ZH.md) |
| 换一部雷达还能验证什么 | KuRALS 给出选定海面小船的径向距离–多普勒栅格和 GPS 辅助的模板标注；WaterScenes 给出移动内河平台的带类别雷达返回点；SeaSondeR 提供岸站海流频谱。三者的输出对象和坐标不同。[KuRALS](https://www.mdpi.com/2072-4292/18/1/173) · [WaterScenes](https://doi.org/10.1109/TITS.2024.3415772) · [SeaSondeR](https://github.com/GOFUVI/SeaSondeR) | KuRALS 海面两段 203 帧有配套标注，六帧实读的密集船区各占 15/51,200 格。WaterScenes 的四日留出有 18,767 个点，固定点级工作点查准率 52.9%、召回率 15.2%。五份 SeaSondeR 谱能核对海流量，缺同次逐船标注。[海面真实 RD](marine_public_rd/RESULT_ZH.md) · [已检出点的分类](water_sparse_classification/RESULT_ZH.md) · [岸站海谱](shore_rd_intake/RESULT_ZH.md) |

**工程验收。** 查准率 ≥90%、召回率 ≥80% 是本项目预定目标；每 1,000 km² 有效海面至多一次虚假报警借鉴公开宽幅 SAR 任务设计。三项须由同一模型在同一预锁阈值、同一独立搜索海域同时满足。现有三个开发航过覆盖 6,706.78 km²，有 324 艘参考船，换算为至少 260 艘、至多 6 次基准误报。即便将所有未匹配和重复报警剔除，九个既有模型中每天事后选最优，仍至少有 70 条报警靠近明确非船。该结果约束已试模型，真实海面虚警还需独立身份核验。[工程来源与计分](ENGINEERING_ZH.md) · [误报分解](label_uncertainty_ceiling/RESULT_ZH.md)

**确认范围。** 三次原定确认采集均未评分。新引入的公开 xView3 聚焦教师训练名单含这三景，涉及该教师的模型需要新的确认采集。2024 年丹麦的实测回波和历史民船广播在时间上独立，广播只覆盖部分船。它可以检查已知船位、搜索范围与报警对应；完整海面的查准率仍需要同步独立参考。[训练名单复核](teacher_split_audit/RESULT_ZH.md) · [丹麦数据来源](new_public_intake/README_ZH.md)

**独立回波与跨雷达训练更新。** 丹麦十个额外的 IW3 段中，13/36 个不同民船位置的 RD 达到周围海面的前 5%，聚焦 VH 为 26/36。以每次过境实际并集 9,662 km²、96 个总报警搜索，RD、聚焦和打乱 RD 分别匹配 7、23、0 个独立广播参考（可评内区共 34 个）。在 KuRALS 另一部雷达的同日两段真实海面谱上，36 次等预算训练未显示聚焦 SAR 初始化优于同架构随机初始化；有 12 个本域标注窗的跨段配对胜率分别为 0.900、0.956，对应随机初始化为 1.000、0.982。[海面盲搜索](denmark_rd_blind_search/RESULT_ZH.md) · [背景普查](denmark_iw3_null/RESULT_ZH.md) · [窗内少样本适配](marine_public_rd/window_adaptation/RESULTS_ZH.md)

**迁移到整片未知背景时能否达到 80% 召回。** 按约 120 m 地面间距重新提取 13 景聚焦测量，真／乱标签小卷积模型在独立源端留出上区分船与非船的 AUROC 为 0.715／0.466。在丹麦整片内区报 96 个位置时，两种源模型分别匹配 1／3 个广播参考，真标签模型没有提高已知民船的命中。在当前资格和 240 m 一对一规则下，即使 96 个报警全为不同真船，真标模型召回也至多为 74.42%。搜集验收真值时，以卫星、轨道、采集批号与时段交叉检查 145 个 RFInject 回波与 SARFish 的 603 个训练及验证景，全部 87,435 对中同次采集为 0。三个原定确认航过仍未评分。[同尺度外域测试](denmark_source_transfer/RESULT_ZH.md) · [召回的算术上限](denmark_recall_bound/RESULT_ZH.md) · [公开数据的可配对范围](independent_truth_overlap/RESULT_ZH.md)
