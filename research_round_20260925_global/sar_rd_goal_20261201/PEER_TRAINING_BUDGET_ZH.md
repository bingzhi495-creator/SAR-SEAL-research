# 公开海事 SAR 和 RD 船检的训练预算口径

训练长度继续以 ESA Sentinel‑1 同链距压蒸馏学生公开的 **300 等效轮**为 RD 主档，500 用于延长，外部基线沿各自配方。复核固定模型卡和配置的 640 像素、批量 16、AdamW、余弦、30 轮蒸馏损失权重预热与耐心 30，公开学生权重记录到第 103 轮，第 73 轮获选，逐步参数更新仍待核。 [逐轮记录复算](esa_opensar_student_training_trace/RESULT_ZH.md)两次历史开发回放的 300／500 轮整域排序均为 136／165 艘与 538 次计费额外。更早 FastRCDet 用 200 轮，基于聚焦图和时频描述的 2026 多模态法中精检用 100 轮，均单列输入和阶段。12 月 CAPR-Net 出版方入口仍未给出训练轮数，PASE-Det 正文入口仍返回摘要。 [ESA 权重](https://huggingface.co/opensar-insight/vessel-detection-model/resolve/d585f64625f03d7240f554a78eaec1f462139e65/README.md) · [作者配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/config.yaml#L33-L95) · [FastRCDet §5.2](https://www.mdpi.com/2072-4292/16/17/3284#sec5dot2) · [多模态精检 §3.4.1](https://www.mdpi.com/2072-4292/18/8/1166#sec3dot4dot1) · [CAPR-Net](https://ieeexplore.ieee.org/document/11802948/) · [PASE-Det](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1942026/abstract)

### 跨域 Mamba、教师与学生的训练长度

星载同链蒸馏继续以 ESA 可核发布的 **300 轮**为 RD 学生主档，**500 等效轮**检查延长影响。物理输入最接近的机载原生 RD 对照（Loran 等）正式复现用其原 **60 轮**。跨成像域的 Mamba-UDA §III-A 明确采用 **源域预训练 300 轮、教师学生域适配 150 轮**。适配输入边长 640，文中批量 2、初始学习率 0.01、EMA 0.99，实际更新数和训练用时尚未核实。将其复现时保留两个阶段的预算。将其机制迁移到我们原生 RD 时，150 轮可作为专门的适配敏感性，三种学生统一目标域批次和优化器步数后再解释差别。这一适配档尚未在原生 RD 成组执行。 [ESA 发布模型卡](https://huggingface.co/opensar-insight/vessel-detection-model/blob/d585f64625f03d7240f554a78eaec1f462139e65/README.md) · [Loran 原文 §III](https://elib.dlr.de/189078/1/Ship_Detection_Based_on_Faster_R-CNN_Using_Range-Compressed_Airborne_Radar_Data.pdf#page=2) · [Mamba-UDA 作者稿 §III-A](https://www.researchgate.net/publication/394335910_Mamba-UDA_Mamba_Unsupervised_Domain_Adaptation_for_SAR_Ship_Detection)

跨域方法的可执行配方还包括 2026 年 TAPO（单卡，1 源域图＋1 目标域图，12,000 次迭代，SGD）和 DAIR（配置上限 70,000 次迭代，全局批量 2，SGD，500 步预热、50,000 步衰减，训练循环可跳过更新）。两者的任务是聚焦图之间的训练，原始运行的实际步数和用时待核实。2026 年 SGDANet 作者稿件索引确认光学到聚焦 SAR 的少样本适配，列出的作者仓库当前匿名查询 404，轮数、批量和更新数待核实。 [TAPO §4.2](https://www.mdpi.com/2072-4292/18/17/2953#sec4dot2) · [DAIR 固定配置](https://github.com/whatbb/DAIR/blob/48c3d4adb77151a9a6564be57f26f982f6f5dbe4/configs/DAIR_sar/e2e_da_faster_rcnn_R_50_C4_SARdior_to_sar.yaml#L24-L41) · [DAIR 训练循环](https://github.com/whatbb/DAIR/blob/48c3d4adb77151a9a6564be57f26f982f6f5dbe4/maskrcnn_benchmark/engine/trainer.py#L137-L158) · [SGDANet](https://doi.org/10.1109/TNNLS.2026.3699093)

独立记录训练输入、不同实物量、有效批量、实际更新和运行时间。最近的双极化地图排序头在 190 个已知对象上以每批 24 训练，300 等效轮对应每臂每种子 2,375 次实际更新，含标签和无身份样本各 57,000 个槽。同一历史开发域，单向升分约束严格点检出 18／165 艘且计费额外 2 次，未达到整体召回门槛。七月原高召截止±0.25 logit 中只有 10 艘船，明确非船为 0，累计 85,500 个负样本槽未改变这一覆盖。对已测配方的增训结果继续保持原范围，后续重点测试含阈值附近难负样本的有身份覆盖。 [300 轮新控制](west_ground_one_sided_guard/RESULT_ZH.md) · [训练曝光实证](west_train_margin_exposure/RESULT_ZH.md)

### 近期配方复核与本项目采用口径

最近核实的成像域参照中，11 月下旬 FIHL-Net 在 SSDD／HRSID 分别用 300／500 轮。SARES-DEIM v2 的聚焦图自复现 DETR、YOLO 及消融共享 300 轮、640×640、批量 8；主模型采用 AdamW，最后 12 轮停用 Mosaic、Mixup。SLA-YOLO 的自复现组使用 400 轮、640×640、批量 4 与 SGD。最新可检索但只获摘要的 PASE-Det、CAPR-Net 仍保留为训练长度待核实。复现各外部模型时保留对应数据、配方与停训规则。原生 RD 的配对主表维持 300 等效轮，最接近的星载同链蒸馏参照是 ESA 发布的 300 轮距压学生。500 等效轮用作延长核验。 [FIHL-Net §3.2](https://www.mdpi.com/1424-8220/26/23/7529#sec3dot2-sensors-26-07529) · [SARES-DEIM v2 实验设置](https://arxiv.org/html/2604.04127v2#S4.SS1) · [SLA-YOLO §4.1](https://www.mdpi.com/1424-8220/26/19/6317#sec4dot1-sensors-26-06317) · [ESA 公开模型卡](https://huggingface.co/opensar-insight/vessel-detection-model)

同输入、同母景划分及同批量对照按每臂每种子**实际成功的参数更新**对齐。跨配方同时记录等效轮、有效批量、采样与有效图幅、从头或预训练初始化、停止与最佳检查点轮次、计时设备。以现有 167 个独立拟合候选和有效批量 24 为例，300／500 等效轮实做 2,088／3,480 次更新。历史开发回放两档的冻结高召结果同为 136／165 艘、538 次计费额外报警。将同一小模型延长至 ESA、FM-DETR 名义更新数后，最好为 136／165 艘、534 次计费额外。外部估算步数、真实运行步数与不同训练集提供的独立样本数分别保留。正式独立验收未评分。 [原生 RD 日程](west_rd_training_length_profile/RESULT_ZH.md) · [公开配方更新数核算与实训](west_rd_update_count_anchor/RESULT_ZH.md)

2026 年 12 月 5 日确认，**原生斜距 × 方位多普勒的论文主对照用 300 等效轮，500 等效轮用于延长核验**。纯 RD、同址 SAR 蒸馏、错配教师和时序模型在各自的配对实验中共用母景划分、拟合样本、有效批量、实际更新次数、初始化来源和学习率日程。下一批新方案以每臂三个配对种子的完整日程为准，记录学习率、最终权重及校准选点，在独立采集前冻结阈值。复现有可信公开配方的外部方法时，按作者自己的输入、训练长度和早停规则另行运行。预训练教师与 RD 学生的预算分别记录。

新增核对了 11 月的两份聚焦 SAR 原文。MEGFNet 与 YOLO11n、YOLO26n 等七个对照共用 SSDD 划分与 300 轮训练上限，从头训练；其 YOLO 系列采用批量 16、SGD 和线性衰减，Faster R-CNN 的批量与累积另计。Scientific Reports 在线预发表的 NSFA–AQE CenterOBB 在 SSDD+ 使用 400 轮，并在 HRSID 累计微调 100 轮。后文明确记载 400 轮原始训练含没有留日志的人工学习率调整，公开配方只能近似该训练日程。两条给出成像域的近期参照，RD 学生依 ESA 的同链距压 300 轮确定主档。 [MEGFNet §3.2](https://www.mdpi.com/2072-4292/18/23/4043) · [NSFA–AQE CenterOBB 实验设置与代码可用性](https://www.nature.com/articles/s41598-026-79138-1_reference.pdf) · [ESA 学生模型卡](https://huggingface.co/opensar-insight/vessel-detection-model) · [训练入口与配置](https://github.com/ESA-PhiLab/OpenSARInsight/tree/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model)

等效轮数衡量重复样本曝光。以现有 167 个拟合候选、有效批量 24 的整域排序头为例，300 与 500 等效轮分别执行 2,088 与 3,480 次优化器更新。西非两次历史开发过境的冻结高召点均检出 136／165 艘、计费额外 538 次。本次重新通过原生蒸馏曝光换算、采样前缀和整域排序头学习率调度的三个现有测试，未新增完整训练。后续报告逐臂列出数据规模、实际更新数、计算设备和用时。正式独立过境仍待评分。 [现有完整日程](west_rd_training_length_profile/RESULT_ZH.md) · [实际更新数对照](west_rd_update_count_anchor/RESULT_ZH.md)

500 轮延长档已覆盖实测脉冲 Mamba 和等预算卷积、乱序两项对照。使用 204 个拟合候选时每臂每种子 500 次更新、102,000 个样本槽位。原序同检 132 艘的计费额外降到 496，预锁高召点为 136 艘及 1,237 次额外。两份独立训练进程得出的锁和汇总逐字节一致。FM-DETR 配方见原文 §2.6。 [500 轮实证](west_mamba_500_extension/RESULT_ZH.md) · [FM-DETR 原文](https://www.mdpi.com/2072-4292/18/21/3669)

补充核对两条 2026 年作者配方。OSSDD 的 Sentinel‑1 聚焦 GRD 在 VV、VH 分开训练，每极化 25 轮、批量 8、余弦与初始学习率 1e−4。母景隔离的训练、验证、测试为 10,666／1,495／3,036 切片。每轮陆地比例超过 5% 的样本取两个随机裁片，实际更新数未报告。其短配方适合作为聚焦教师参照。StreamAZ v2 的实测距压输入用于学习聚焦，状态空间学生最多 300 轮、有效批量 122，选中第 57 轮。下游船检使用聚焦输出的 CFAR。两篇分别约束聚焦教师训练和成像模块训练，当前原生 RD 学生仍执行 300／500 等效轮。 [OSSDD §§5–6](https://arxiv.org/html/2608.01963v1#S6.SS2) · [StreamAZ 附录 A.5](https://arxiv.org/html/2605.10340v2#A1.SS5)

截至 2026 年 12 月 4 日，后续原生斜距 × 方位多普勒学生以 **300 等效轮为主档，500 等效轮为延长档**。100 轮用于较短训练和聚焦 SAR 的 SeaMamba 参照。外部方法若有可复现的官方实现和配方，先用其原输入、原数据划分和原日程核对；论文的机制对照再在相同 RD 数据、候选、初始化来源、批量、实际更新数和评估规则下进行。三种子与预锁工作点沿用已有项目口径。已拟合外部权重的训练轮数、公开配置的名义轮数和实测优化器更新分别记录。

| 研究 | 输入与训练 | 可用证据 |
| --- | --- | --- |
| Loran 等 Faster R-CNN | 机载 X 波段实测斜距 × 方位多普勒，60 轮 | 与项目的输入两轴最接近。使用另一平台和孔径，见 §III。[作者全文](https://elib.dlr.de/189078/1/Ship_Detection_Based_on_Faster_R-CNN_Using_Range-Compressed_Airborne_Radar_Data.pdf#page=2) |
| ESA OpenSAR Insight | Sentinel‑1 距压慢时间，YOLO26n-Pose 特征蒸馏学生 300 轮。公开配置为 640 像素、名义批量 16、AdamW 和余弦，配置早停耐心 30 轮 | 作为项目主预算的最近同链参照。按 405 条训练清单、每轮保留尾批且跑满，名义 7,800 次更新；公开学生权重实际记录 103 轮，第 73 轮获选。按同一假设，末轮约 2,678 次调用，实际成功更新数未核。 [逐轮记录复算](esa_opensar_student_training_trace/RESULT_ZH.md)[发布权重说明](https://huggingface.co/opensar-insight/vessel-detection-model/blob/d585f64625f03d7240f554a78eaec1f462139e65/README.md) · [固定配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/config.yaml#L34-L75) · [步数核算](west_rd_update_count_anchor/RESULT_ZH.md) |
| FM-DETR，2026 年 10 月 | 13,689 个合成训练切片、有效批量 32、最多 100 轮、验证早停耐心 15。其测试是由独立聚焦场景重建的距压慢时间表示 | 公开配方按保留尾批且跑满估算 42,800 次更新，实际末轮未核实。[原文 §§2.1、2.5](https://www.mdpi.com/2072-4292/18/21/3669) |
| Yang 等 ResNet‑ID42，2026 年 IEEE JSTARS | 星载实测距压慢时间的候选切片分类用 20 轮，256×512、批量 16、Adam。后级成像域 YOLOv8 用 100 轮 | 分别保留两部分的轮数。公开论文报告训练配方，逐步日志与作者代码未核实。[原文 §§IV‑B、IV‑C](https://www.researchgate.net/publication/399855641_Ship_Target_Rapid_Detection_and_Signal_Extraction_in_Wide-Area_Oceanic_Scenes_Based_on_ResNet-ID42_Network_for_Spaceborne_SAR_Range-Compressed_Domain_Data) |
| 谭向东等，2026 年《雷达学报》 | 实测 Sentinel‑1 VV/VH 距压复数剖面，单剖面 1,024 个距离单元。表 2 为 500 轮、批量 32、Adam 与余弦 | 模型按距离单元作决策；分阶段训练的逐阶段轮数和实际更新未核实。[原文 §§4.1–4.2及表 2](https://radars.ac.cn/cn/article/pdf/preview/10.12000/JR25185.pdf#page=13) |
| FIHL-Net，2026 年 11 月 28 日 | 聚焦 SAR，SSDD 300 轮、HRSID 500 轮，640×640、批量 4、AdamW | 取 500 为延长档；图像检测指标与实测 RD 整域工作点分别报告。[原文 §3.2](https://www.mdpi.com/1424-8220/26/23/7529#sec3dot2-sensors-26-07529) |
| DSSA-RT-DETR，2026 年 10 月 | 聚焦 SAR 强对照 RT-DETR-R18 和新增结构使用 300 轮。输入 640×640、批量 4、AdamW、3 轮预热。30 轮多种子用于模块筛选 | 支持将筛选预算与主表预算区分。该论文按自己的 HRSID 三分划分评估。[原文表 1–3](https://www.mdpi.com/2073-8994/18/10/1731) |
| TLTA，2026 年 10 月卷期 | 聚焦 SAR，SGD 320 轮，在 280／300 轮把学习率乘 0.1。SSDD 批量 4，HRSID 批量 2 | 正式复现该方法时保留其 320 轮和里程碑。原报告没有逐步训练日志。[原文 §4.2](https://doi.org/10.3390/rs18193268) |
| SeaMamba，2026 | 聚焦 SAR，SSDD／HRSID 100 轮、640×640、批量 16、SGD，按折比较 | 取 100 轮为时序架构的较短预算。公开论文中的视觉扫描与本项目沿真实脉冲扫描的输入不同。[原文 §4.1](https://www.mdpi.com/2079-9292/15/18/4213#sec4dot1) |

更近的聚焦 SAR 研究也在跟踪。11 月 30 日接收的 PASE-Det 当前仅有发布方摘要。IEEE 12 月 CAPR-Net 公开页面给出 HRSID 实验和性能，尚未获得训练长度。两条记录都不用于推断轮数。[PASE-Det 发布页](https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2026.1942026/abstract) · [IEEE CAPR-Net 发布页](https://signalprocessingsociety.org/index.php/publications-resources/ieee-signal-processing-letters/2026/12/capr-net-clutter-aware-polyphase-and-receptive-field-routing-sar-ship-detection)

11 月 30 日发布的 SARVim 预印本报告 Mamba‑3 骨干在约 107 万张聚焦 SAR 图像上做 600 轮自监督预训练，批量 4,096，使用 32 颗 GH200 GPU。原文未列下游船检的数值轮数。采用这类骨干或教师时，单列其预训练阶段，RD 学生仍按主档与延长档记录。[SARVim §5.1 与附录 C](https://arxiv.org/html/2611.40319v1#A4)

## 正式比较的预算约定

外部基线复现采用作者报告的训练长度及配方，若作者同时给出训练上限与早停耐心，二者都记录。近期可核实的 ESA 距压 SAR 蒸馏学生使用 300 轮，项目正式 RD 消融据此覆盖 300 等效轮。500 等效轮用于检验延长训练后结论是否维持。同一预算档比较纯 RD、正确同址蒸馏、同母景同类错配蒸馏和时序模块时，共用数据划分、拟合对象、有效批量和优化器步数，记录初始化、预热、学习率降幅及选点。各档先用校准集选择阈值，再冻结做整域或独立过境评估。运行分钟数和峰值资源消耗作为单独工程指标。

补核 12 月卷期的 DDA-SSD。作者在 SSDD、HRSID 和 AIRSAR-SHIP 的聚焦图像之间做跨传感器适配。仓库示例脚本设置 200 轮、名义批量 16、640 像素，路径引用尚未核实可执行的 SAR 域配置。现有公开材料无法核实论文各任务的实际训练长度、批量累积及最佳权重轮次。该研究提供聚焦图像跨域对照参照，当前同链距压学生的 300 轮主档仍按 ESA 已公开的学生配置。 [DDA-SSD 原文](https://www.sciencedirect.com/science/article/pii/S0031320326015578) · [作者示例训练脚本](https://github.com/GY-monkey/DDA-SSD/blob/main/train_GRL.sh#L3-L24)

项目对比的 300 轮按全程样本槽位和独立拟合对象数定义。137 个对象、每批 24 的学生完整拟合为 1,713 次更新，167 个对象和同样批量的整域排序头为 2,088 次更新，204 个候选全批训练的脉冲 Mamba 为 300 次更新。平衡有放回抽样的等效轮数按累计处理样本槽位除以不同拟合对象数计算，逐对象出现次数可以不同。拟合、校准、推理和全流程时间单列，分别记录硬件、训练分辨率及预训练来源。

已执行的 CNN 和蒸馏证据见 [原生 RD 蒸馏 300／500 轮](native_rd_distillation_length/RESULT_ZH.md)、[300 轮同预算学习率对照](native_rd_distillation_schedule/RESULT_ZH.md)、[整域分段训练](west_rd_training_length_profile/RESULT_ZH.md) 和 [7,800／42,800 步诊断](west_rd_update_count_anchor/RESULT_ZH.md)。历史回放用于解释现象；独立过境须另行给出锁定后的联合查准、召回、已验证面积和计费误报。

当前蒸馏与整域排序头已核验 300／500 轮。整域排序头也已实际达到两个外部配方估算的 7,800／42,800 步。两次历史过境的高召冻结点分别是检出 136／165 艘并计费 538、534 个额外报警，300／500 轮均为 136／165 与 538。现有模型需要改善整域排序与锁点，不由重复训练同一小样本补齐独立真值。
