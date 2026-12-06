# 2026 年 12 月 6 日 SAR→同链 RD 训练长度对照

103 等效轮同对象斜距顺序蒸馏每臂每种子 588 步。历史已定位窗同检 96 艘时，有序、乱序、均值为 24／28／27 个明确非船，固定功率护带为 12。 [103 轮实训](native_rd_range_order_control_103/RESULT_ZH.md)

已执行 ESA 实际停训长度的 **103 等效轮**额外对照。三臂各三个配对种子，每臂每种子实际 **717 次更新**，历史锁定结果均为 **136／165 艘及 538 次计费额外报警**。其独立 103 轮余弦日程用于对齐经历的轮数，ESA 原模型从 300 轮学习率日程上早停。 [实测对照](west_rd_equal_103_epochs/RESULT_ZH.md)

原生斜距 × 方位多普勒（RD）学习对照采用 **300 等效轮作为主表，500 等效轮作为延长档**。最贴近的是 ESA OpenSAR Insight 的 Sentinel-1 同链距压慢时间特征蒸馏学生。发布模型卡标注 300 轮，作者固定配置也设置 300 轮、640 像素、有效批量 16、AdamW、余弦学习率和 30 轮早停耐心。固定发布权重内附记录已核实实际到第 **103 轮**，第 **73 轮**与权重内八项验证指标唯一匹配。若 405 条记录各装载一次且保留尾批，末轮累计约 2,678 次优化器调用，7,800 次是跑满 300 轮的名义上限。实际成功更新数待核。 [权重内记录](esa_opensar_student_training_trace/RESULT_ZH.md) [ESA 发布模型](https://huggingface.co/opensar-insight/vessel-detection-model/resolve/d585f64625f03d7240f554a78eaec1f462139e65/README.md) · [固定配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/config.yaml#L33-L95) · [更新估算及实测](west_rd_update_count_anchor/RESULT_ZH.md)

## 公开原文与预算

| 研究 | 输入、训练与可比范围 |
| --- | --- |
| OpenSAR Insight | 同一 Sentinel-1 链的斜距 × 方位慢时间。学生配置上限 300 轮，实跑 103 轮，第 73 轮选点。以 103 等效轮对齐实跑长度，以 300／500 等效轮检验完整预算。 |
| MEGFNet，2026-11-24 | 聚焦 SAR。在 SSDD 同一 812／116／232 划分上，八个对照从头训练 300 轮，输入 640×640。YOLO 组批量 16、SGD 和线性衰减，Faster R-CNN 使用不同批量与累积。论文未列单轮更新数或早停规则。 [原文 §3.2](https://www.mdpi.com/2072-4292/18/23/4043#sec3dot2-remotesensing-18-04043) |
| FIHL-Net，2026-11-28 | 聚焦 SAR。SSDD 300 轮，HRSID 500 轮。输入 640×640、批量 4、AdamW。 [原文 §3.2](https://www.mdpi.com/1424-8220/26/23/7529#sec3dot2-sensors-26-07529) |
| TLTA，2026 年 10 月卷期 | 聚焦 SAR。SGD 320 轮，第 280 和第 300 轮将学习率乘 0.1。SSDD 批量 4、800×800，HRSID 批量 2、1024×1024。正式复现 TLTA 保留其 320 轮。 [原文 §4.2](https://doi.org/10.3390/rs18193268) · [作者代码](https://github.com/RUIZHU1217/TLTA#training) |
| SeaMamba，2026-09-16 | 聚焦 SAR。SeaMamba 与 YOLOv8n 在固定的 SSDD／HRSID 五折用同配方训练 100 轮，批量 16、SGD、640×640。 [原文 §4.1](https://www.mdpi.com/2079-9292/15/18/4213#sec4dot1) |
| FM-DETR，2026 年 10 月 | 逆处理的距压慢时间图。最多 100 轮，有效批量 32、预训练骨干、StepLR 和 15 轮早停耐心。 [原文 §2.6](https://www.mdpi.com/2072-4292/18/21/3669) |
| Loran 等，Faster R-CNN | 飞机采集的实测斜距 × 方位多普勒，训练 60 轮。坐标与本项目直接对应，传感器和训练规模分别报告。 [作者全文 §III](https://elib.dlr.de/189078/1/Ship_Detection_Based_on_Faster_R-CNN_Using_Range-Compressed_Airborne_Radar_Data.pdf#page=2) |
| De Sousa 等，IEEE JSTARS，2024 | 同类 Sentinel-1 实测，原始 Stripmap VV I/Q 与聚焦 SLC 幅度对照均为 500 轮，按最低损失取模型。原始回波处于距离压缩之前，可为长档提供星载前成像侧参照。 [作者全文 §III-B.2](https://www.researchgate.net/publication/380483405_Ship_Detection_from_raw_SAR_echoes_using_Convolutional_Neural_Networks) · [DOI](https://doi.org/10.1109/JSTARS.2024.3399021) |
| Li 等，2026 年 TGRS | 成像前距离压缩数据，经距离徙动校正及双门限自适应 CFAR 检测。分布参数在检测时估计，无优化器训练轮数。 [原文](https://doi.org/10.1109/TGRS.2026.3712415) |
| CAPR-Net，2026 年 12 月 | 出版方摘要公开聚焦 SAR 的 HRSID 方法与成绩。当前训练长度仍待核实。 [出版方记录](https://signalprocessingsociety.org/publications-resources/ieee-signal-processing-letters/2026/12/capr-net-clutter-aware-polyphase-and-receptive-field-routing-sar-ship-detection) |
| FSARNet，2026 年 12 月卷期 | 聚焦 SAR。出版方预览确认使用 SSDD、OpenSARShip 与 HRSID 的旋转标签，当前可见原文未核实训练轮数。 [出版方预览](https://www.sciencedirect.com/science/article/pii/S0263224126030666) |

复现公开基线沿用各自的官方划分、可核初始化、训练日程和选点。原分类分数蒸馏的 300／500 属于同一固定学习率轨迹的两个检查点。斜距特征蒸馏等预算比较的 300／500 是各自独立的余弦日程。内部做等预算比较时，纯 RD、真实同址蒸馏、错配／乱序教师和对照组训练使用同一母采集切分、可见对象、有效批量、配对种子、初始化、学习率与实际更新数。检查点和工作阈值根据开发验证确定。教师预训练、学生训练、特征生成和整域推理分别计时。平衡抽样有放回时，等效轮等于实际送入模型的样本槽位除以不同拟合对象数，可能反复看见同一候选。跨研究另记实际更新数、训练对象与母采集数量、硬件和时间。

## 已执行的预算对照

| 项目分支 | 每臂每种子 300 → 500 的实际更新 | 经核验的适用范围 |
| --- | ---: | --- |
| 原生 RD 整域排序头，167 对象、批量 24 | 2,088 → 3,480 | 西非历史开发域高召点，两档均为 136／165 艘及 538 次计费。加到实际 42,800 步的最好同锁结果为 136／165 艘及 534 次。 [轮数对照](west_rd_training_length_profile/RESULT_ZH.md) · [步数对照](west_rd_update_count_anchor/RESULT_ZH.md) |
| 纯 RD、同址与错配教师的分类分数蒸馏，137 对象、批量 24 | 1,713 → 2,855 | 四次历史留出的已定位候选窗。在事后同检 96／119 艘时，同址教师误判 26 → 27 个明确非船，两档冻结阈值均为 119 艘及 36 个明确非船。 [蒸馏长度对照](native_rd_distillation_length/RESULT_ZH.md) |
| 同对象斜距特征蒸馏有序／乱序／均值，137 对象、批量 24 | 1,713 → 2,855 | 在四次历史留出已定位窗，同检 96 艘时，有序 23→23、乱序 25→28、均值 28→24 个明确非船。固定护带 12→12。两档冻结点都未同时达到 90% 查准和 80% 召回。 [300 轮](native_rd_range_order_control/RESULT_ZH.md) · [500 轮](native_rd_range_order_control_500/RESULT_ZH.md) |
| 原序与乱序 Mamba、卷积，204 对象、全批 | 300 → 500 | 原序 Mamba 事后同检 132 艘，计费额外由 651 降至 496。该试验的原检测器为 370，预锁主点依然未达面积预算。 [Mamba 延长对照](west_mamba_500_extension/RESULT_ZH.md) |

本次重跑斜距顺序单元测试、蒸馏轮数与采样前缀测试、整域排序头调度测试，共 4 项通过。同对象斜距顺序对照新增 500 等效轮，其余行沿用已有训练回执。独立整景验收仍未评分。成像图框检测 mAP、已定位 RD 窗分类和原生 RD 海面扫描使用各自评估口径。

## 训练长度、数据规模与运行时间

RD 主表的纯 RD 学生、真实配对 SAR 蒸馏和错配教师每臂使用三个配对随机种子，完整运行相同的 300 等效轮日程。500 等效轮各自从相同初始化重跑，按 500 轮设置余弦衰减。检查点和工作阈值由开发数据选定，独立母采集只做冻结评估。ESA 的教师和学生均用距压输入，300 轮是本项目训练长度的近期星载同链参照。该发布配方在方位慢时间上检测，本项目输入的那一轴是方位多普勒。 [ESA 模型说明](https://huggingface.co/opensar-insight/vessel-detection-model#model-description)

在 137 个拟合对象的斜距顺序对照中，每臂每种子从 1,713 次更新增加到 2,855 次。三种特征目标的拟合、折外校准和留出预测在同一台 CPU、四个工作进程上合计约 **9 分 25 秒和 15 分 59 秒**，均从数据重建结束时起计。在同检 96 艘的历史候选窗中，有序教师两档均误判 23 个明确非船。固定功率护带两档均误判 12 个。该读数约束已定位窗上的配方，独立整景未评分。 [300 轮运行记录](native_rd_range_order_control/runtime.json) · [500 轮运行记录](native_rd_range_order_control_500/runtime.json)

### 追加核实的同期对照

| 研究 | 可核实的训练配置与范围 |
| --- | --- |
| DDA-SSD，2026 年 12 月卷期 | 跨传感器聚焦 SAR。作者发布的源域单独训练脚本为 200 轮、批量 16、960 像素；同仓梯度反转示例脚本为 200 轮、批量 16、640 像素，README 将其列作城市域适配用法示例；源域训练入口自身默认 300 轮。发布树没有示例调用的 train_GRL.py。论文六项船检域适配任务实际执行的配置和停止轮数仍待核实。 [论文](https://doi.org/10.1016/j.patcog.2026.114593) · [作者源域启动脚本](https://github.com/GY-monkey/DDA-SSD/blob/6c1ed38daddcc5f11f6742fbe1db6997d439cd69/train.sh) · [域适配示例](https://github.com/GY-monkey/DDA-SSD/blob/6c1ed38daddcc5f11f6742fbe1db6997d439cd69/train_GRL.sh) · [训练入口](https://github.com/GY-monkey/DDA-SSD/blob/6c1ed38daddcc5f11f6742fbe1db6997d439cd69/train.py#L511-L522) |
| ACmixSAR-YOLO11，2026 | 聚焦 SAR。SSDD 单段，最多 500 轮；HRSID 两阶段，上限 500 加 150 轮，后段冻结 Noise Gate，初始学习率 0.0001。第一段训练配置为批量 8、416 像素、AdamW、余弦、10 轮预热和 50 轮验证早停耐心。实际停止轮数待核实。 [原文 §§3.1–3.2](https://www.mdpi.com/1424-8220/26/21/6749) |

### 追加核实的蒸馏和距压训练配方

| 研究或实现 | 可核实的训练设置 | 在本项目中的用途 |
| --- | --- | --- |
| DTKDP，2026 年 9 月 | 聚焦 SAR 旋转船框。SSDD 150 轮、批量 1，RSDD-SAR 210 轮、批量 4，AdamW。稀疏训练另做 60 轮；蒸馏沿相应基线训练设置。三种子用于蒸馏方法比较，报告使用末轮权重。发布正文未给逐步训练日志。 | 保留源模型、压缩和蒸馏各阶段的训练账目，引用其三种子配对对照口径。以同链 Sentinel-1 的 ESA 学生确定本项目 RD 主档。 [原文 §§4.1–4.2](https://www.mdpi.com/2072-4292/18/18/3172#sec4dot2-remotesensing-18-03172) |
| YOLO-RC，2024 年论文及公开轻量改版 | 论文对象为斜距 × 未聚焦方位慢时间。公开改版 README 给出 300 轮、批量 2、1024×1024、空初始权重。其训练入口按示例使用 SGD 与余弦日程，配置 3 轮预热。公开改版缺实际运行日志，论文作者与该仓的关系未核实。 | 作为 300 轮距压架构配方旁证。若将结构迁移到实测方位多普勒，使用本项目同数据和同预算重训后再比较。 [论文 DOI](https://doi.org/10.1109/JSTARS.2024.3478390) · [固定公开代码](https://github.com/veastwa/YOLO-RC/tree/12d043f44639b074f4d0d98277d54097781a6bf4) |

**可复现对照口径。** 同一数据和模型架构下，主表以 300 等效轮为训练上限，500 等效轮重新运行独立的延长日程。每种方法披露实际更新、不同训练对象数、有效批量和选中权重的轮次。公开基线分别照作者公开日程复现；发表任何优越性判断前，需要以同一母采集划分、同一 RD 表示、同一阈值选择和同一整域评分重跑。300／500 轮的历史冻结高召排序头均为 136／165 艘、538 次计费额外；对同一小模型延到 7,800／42,800 次实际更新后分别是 538／534 次。独立工程验收仍未评分。 [实际步数](west_rd_update_count_anchor/RESULT_ZH.md)


后续完整短窗对照从三个早期母采集拟合 196 个真目标，批量 24，每臂每种子实际 **2,450／4,084** 步。四类输入各用三个相同种子和各自同预算余弦更新。晚日 602 条固定报警全部获得 8–64 脉冲的五列实测支持。以七月锁定的原身份保护和明确非船减量要求，300／500 轮均未启用新阈。历史开发点维持 136／165 艘与 446 次计费。 [可复算新训练](west_adaptive_short_phase_training/RESULT_ZH.md)

### 训练长度一致，蒸馏日程仍需分开核对

ESA 训练入口传入 300 轮、余弦学习率、有效批量 16 和早停耐心 30。配置在 `kd` 下另设前 30 轮线性提升蒸馏损失系数，代码在第 30 轮达到完整系数。公开教师与学生吃同一个距压慢时间输入，发布学生用于框和方向关键点。本项目迁移的是聚焦 SAR 教师到方位多普勒学生。已执行的主对照以 300 等效轮为训练长度，分别报告各自的学习率与蒸馏强度。 [作者固定训练入口](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/train_KD.py#L123-L151) · [权重调度及同输入实现](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/utilities/kd_utilities.py#L506-L580)

| 来源 | 作者报告的训练长度 | 对应输入与用途 |
| --- | --- | --- |
| 谭向东等，2026，《雷达学报》 | 500 轮，批量 32，Adam 与余弦学习率。各训练阶段实际更新数待核实。 | Sentinel-1 成像前的距压慢时间数据。500 等效轮延长档的近期星载参照。 [期刊原文](https://radars.ac.cn/en/article/doi/10.12000/JR25185) · [§4.2 表 2](https://radars.ac.cn/cn/article/pdf/preview/10.12000/JR25185.pdf) |
| SURGE，2026 修订版 | 卷积检测器 50 轮，DETR 微调 300 轮，批量 4，ImageNet 初始化。 | 教师和学生处理同一聚焦 SAR 图。原文给出架构不同的蒸馏日程和收益，作为作者配方单列。 [作者全文 §4](https://arxiv.org/html/2605.30380v2#S4) |
| YOSDet，2026 | SSDD+ 和 HRSID 均 300 轮，批量 4，SGD，分别 512 和 800 像素。 | 聚焦图旋转框检测。已确认原文训练设置。 [期刊原文 §4.2](https://www.mdpi.com/2072-4292/18/4/645#sec4dot2-remotesensing-18-00645) |
| MSA-DET，2026 | 训练上限 100 轮，批量 32，随机初始化，验证早停耐心 10。 | 聚焦图检测。正文未发布可直接领取的训练代码。 [期刊原文 §4.2 与数据可用性](https://www.mdpi.com/1424-8220/26/13/3970) |

统一训练口径记录拟合母采集、不同训练对象、每臂每种子的批量与实际更新、采样槽位、优化器、调度、选中检查点和运行设备。外部代码复现继续采用作者日程。内部架构和蒸馏对照共享原生 RD 输入、分组、随机种子和工作点规则。等效轮统计包括重复抽样。报告历史开发结论时保留实际面积和计费规则。正式独立整域工程指标保持未评分。

### 近期基线的训练阶段与选点

| 来源 | 已核实的预算及使用范围 |
| --- | --- |
| SARVim，2026-11-30 | 600 轮用于 MillionSAR 的 1,066,055 幅图和 32 块 GH200 上的 Mamba-3 基础预训练。原文未单列 SSDD 检测微调轮数。预算记录应区分教师预训练和 RD 学生学习。 [原文附录 C](https://arxiv.org/html/2611.40319v1#A3) |
| NSFA–AQE CenterOBB，2026-11-09 | 聚焦图 SSDD+ 共 400 轮，批量 4，主表使用末轮 EMA。HRSID 从 SSDD+ 权重累积微调 100 轮，并在看过 HRSID 测试表现后选置信阈值。作者公开配置的固定调度与原训练中未记录的人工学习率修改有差异。公开配方可以按 400 轮复现，论文原分数和实际学习率轨迹分别标注。 [出版方在线稿](https://www.nature.com/articles/s41598-026-79138-1_reference.pdf) |
| Liu 等的改进 YOLOv8，2026 | 正文报告统一 200 轮，批量 16，320×320。主训练基准为聚焦 SAR-Ship 2021，按裁片随机切分。迁移直接测试独立列出。 [正文训练设置](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1943050/full) |
| Yang 等 ResNet-ID42，2026 | WORCship-1.0 的星载距压慢时间块分类为 20 轮、批量 16、Adam；聚焦图上的后续 YOLOv8 确认为 100 轮。分别统计快速筛查和后续成像的预算。 [论文 §§IV-B、IV-C](https://doi.org/10.1109/JSTARS.2026.3655013) |

聚焦图训练时长覆盖 100 至 500 轮，以及个别模型的更长预训练阶段。300／500 用于本项目配对比较，具体外部方法有对应的原始日程。当前 12 月 CAPR-Net 入口和 PASE-Det 正文跳转仅提供摘要，训练长度保留待核。 [CAPR-Net](https://signalprocessingsociety.org/index.php/publications-resources/ieee-signal-processing-letters/2026/12/capr-net-clutter-aware-polyphase-and-receptive-field-routing-sar-ship-detection) · [PASE-Det](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1942026/abstract)
