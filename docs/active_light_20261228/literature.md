# 一张首图之后，哪一个灯向值得再拍？

主动照明缺陷分割文献研读与可检验假设　｜　2026-12-28

## 研究判断

已有工作分别覆盖了多光源缺陷分割、看图选择下一束光、分区域预测改进量、从完整观测蒸馏取证策略、动作去均值和折外训练。工业技术文件甚至已披露按局部不确定性定制二次照明。**最值得检验的问题是，在固定机位和两次曝光的约束下，首帧局部线索能否预测不同方向补光对同一工件分割的相对价值。** 这比证明多拍一张有用更难，因为一对固定灯可能已覆盖大多数缺陷，某些缺陷在首帧也可能毫无线索。

直接检验以[预设方案](protocol.md)为准。主任务给每件相同的两次曝光，固定首灯 501，再从 504、507、510 选一个。批内只给部分工件补拍是另一个问题。本文给出选题依据和对照理由，不报告本项目实验成绩。

**阅读范围。** 按工业检测、光度立体、区域收益预测、主动取证、训练方法追溯公开资料。下列“正文”指核读了原文对应段落或公式，“摘要”只支持摘要明示的内容，“预印本”按所引版本解读。专利公开文本和厂商技术文只用于确认已披露的设计。检索词包括 illumination planning、multi-illumination defect segmentation、adaptive re-inspection、accuracy gain map、block-based dynamic resolution、error over union、active feature acquisition 和 oracle distillation。此次检索不能证明不存在更早的同构方案。

## 一、工业表面检测与补拍

| 资料、出处与核查位置 | 先例采用的做法及适用范围 | 与本题的重叠及应做的对照 |
|---|---|---|
| **01** Honzátko 等，2021，Machine Vision and Applications。[Defect segmentation for multi-illumination quality control systems](https://link.springer.com/content/pdf/10.1007/s00138-021-01244-z.pdf) · 正文 §3、§4.1、§4.5.1 图10、结论 | 固定机位采集不同方向的照明栈，分割网络直接处理多图。旋转增强与照明通道位置联动。文中对照 2、6、24 等图数，提示方向覆盖和材料反射性质必须一起考虑。 | 与本题数据和像素级目标直接相同。要独立报告单灯、固定双灯、逐件双灯，给出同一候选集的比较。四灯候选限制了能声称的范围。 |
| **02** Cheng 与 Tsai，2022，Journal of Intelligent Manufacturing。[Enhanced detection of diverse defects by developing lighting strategies using multiple light sources based on reinforcement learning](https://doi.org/10.1007/s10845-021-01800-4) · [摘要](https://ideas.repec.org/a/spr/joinma/v33y2022i8d10.1007_s10845-021-01800-4.html) | 用缺陷样片、图像处理和强化学习联合调整光源与相机参数。摘要没有交代能否只凭新件的一张首图选择第二个固定方位。 | 已有学习式多源打光。把光源参数整批寻优与逐件选灯分开，固定曝光、增益和候选灯功率，防止变亮造成混淆。 |
| **03** Cao 等，2022，Sensors。[Photometric-Stereo-Based Defect Detection System for Metal Parts](https://www.mdpi.com/1424-8220/22/21/8374) · 正文检索“18 LED beads”，另见 §3、图11 | 在金属件上先估计法向再检缺陷，依据法向误差、相机采图和预测开销选取固定灯数。文中还给出漏检样例与整件耗时。 | 可借鉴光源数和时延的同步核算。限定两张图时直接优化分割，不能据此声称得到高质量三维法向。 |
| **04** Lin Wu 等，2025，Scientific Data。[A dataset for surface defect detection on complex structured parts based on photometric stereo](https://www.nature.com/articles/s41597-025-04454-6.pdf) · 正文图2、Data Records 中 OrigImages 与 JPEGImages 的对应图 | 频闪多角度照明，经通道混合形成伪彩色检测图。原始多角度图和融合图对应同一组观测，标注采用目标框。 | 可作跨数据采集流程参考。首图策略只可访问已取得的原始图。融合图带有未来观测，框标注不能直接充当精细缺陷掩膜。 |
| **05** Nan Li 等，2026，Expert Systems with Applications。[Imaging-sensitive defect detection for high-surface-quality products](https://doi.org/10.1016/j.eswa.2026.133408) · [出版页摘要](https://www.sciencedirect.com/science/article/abs/pii/S0957417426023171) | 给定标称三维模型和最小缺陷尺寸，联合规划局部表面、工作距离、覆盖范围、照明方向和投影尺寸，再转换为机器人可执行位姿。 | 先检查缺陷在当前光学条件下是否可见。实验应固定相机、尺寸标定与工件姿态，单独改变第二灯向，避免位置变化替代照明收益。 |
| **06** Jingyuan Wang 与 Ming Wu，2026，Sensors。[ActiveInspect](https://www.mdpi.com/1424-8220/26/15/4932) · 正文 §3.2、算法1、§5–6 | 从初始 RGB 出发，按工件选择视点、模态、局部放大和停止。作者明确说明主要基于预先采集的观测池，计数单位是模型输入事件。 | 离线回放可隔离动作选择。硬件结论另需实测切灯、稳定、曝光、传输、推理、失败重试及端到端耗时。模型输入次数不能折算成节拍。 |

[CSEM-MISD 数据说明](https://zenodo.org/records/7410513)与文献 01 配套。每件有 9 个仰角层、每层 12 个方位。垫圈全是缺陷件，只能支持缺陷件上的定位分析。螺钉和齿轮具有正常件，适合另看误剔。单张图上缺陷不可见时，同件公共标注仍代表真实缺陷范围，不能把这张图直接改标成正常。灯号是离散索引，物理角度以光向文件和实际标定为准。

### 与补拍直接相关的技术披露

| 来源及证据类型 | 设计重叠与边界 |
|---|---|
| **07** UTECHZONE，2024，[CN118706833A 多重复检的自动化光学复判系统与方法](https://patents.google.com/patent/CN118706833A/zh) · 公开说明书中“第一复判结果”与“萤光成分图像”段落 | 先做白光复判，再决定哪些位置继续荧光复判。已披露条件触发的二次采集。应设固定第二灯、仅判断是否补拍的对照，将停拍和选方向拆开。 |
| **08** Dongguan Weixin Intelligent Technology 等，2026，[CN122866154A 基于 AI 视觉的 PCBA 外观缺陷检测](https://eureka.patsnap.com/patent/CN122866154A) · 公开说明书译文 [0019]–[0027]、[0062]–[0069] | 首轮多角度多通道图经过粗检，局部图和不确定度驱动轻量策略网络，为可疑区生成分区光照编码后重拍。本题限制为一张单灯首图、整件只能共用一个第二灯向，并以折外分割变化监督。重点对比“哪里不确定”和“哪束光能使误差下降”。 |
| **09** Naruse 等，2021，OMRON TECHNICS 53。[Optimization of Multi-Channel Lighting by Lighting Simulation for Visual Inspection](https://www.omron.com/global/en/technology/omrontechnics/vol53/009.html) · 厂商技术文 §4.5–4.6、图3–4 | 用单通道基图模拟候选照明，在信噪比和曝光条件下优化设置。近饱和区域会出现模拟和实拍偏差。若做合灯基线需独立校验响应线性与饱和，分时拍两张和同时开两灯应各自计费。 |

## 二、选灯与光度立体

| 资料、出处与核查位置 | 已有方法及边界 | 给本题的启发 |
|---|---|---|
| **10** Arieda 与 Okabe，MVA 2021。[Illumination Planning for Measuring Per-Pixel Surface Roughness](https://www.mva-org.jp/Proceedings/2021/papers/P2-13.pdf) · 正文式10、§4、结尾 | 多灯初始化后，用噪声传播估计参数不确定性，枚举下一灯使协方差迹之和尽量小。实物为平面磨砂玻璃，以全栈估计作参考。 | 已有逐像素估计再聚合选一个灯的设计。可比较简单反光、方向和饱和度特征，验证学习控制器有无额外贡献。 |
| **11** Chan 等，ICCV 2023。[ReLeaPS](https://openaccess.thecvf.com/content/ICCV2023/papers/Chan_ReLeaPS__Reinforcement_Learning-based_Illumination_Planning_for_Generalized_Photometric_Stereo_ICCV_2023_paper.pdf) · 正文定义1、§4.1–4.2 | 固定第一灯，将已采图像及光向作为状态，用相邻状态法向角误差的变化构造奖励，在线选择后续光向。优化目标是表面法向估计。 | 固定首灯后自适应选灯已经出现。仅剩一次补拍时，可为每个候选直接构造监督标签，先检验单步预测是否足够。 |
| **12** Tiwari、Sutariya 与 Raman，WACV 2025。[LIPIDS](https://openaccess.thecvf.com/content/WACV2025/papers/Tiwari_LIPIDS_Learning-Based_Illumination_Planning_in_Discretized_Light_Space_for_Photometric_WACV_2025_paper.pdf) · 正文 §3.3、§4 | 在离散光向空间联合训练光源选择与法向回归网络，为给定灯数寻找可通用于各物体的离线配置。 | 对应强固定方案。在四灯设定下可枚举六组无序双灯，用训练折外结果选定固定组合。还需单列同首灯下三个候选的最优固定值。 |
| **13** Chan 等，Optics Express 2026。[COIL-PS](https://doi.org/10.1364/OE.587541) · [摘要](https://pubmed.ncbi.nlm.nih.gov/42071382/) | 用中间法向反馈在连续半球上回归光向，包含机器人验证。与离散灯阵列的可达方向和切换成本不同。 | 可学习光向和机械执行已有先例。现阶段把问题限制在已校准的离散实灯，机械转动和连续角度只适合另行验证。 |

## 三、局部误差、区域收益预测与分块处理

与候选算法最接近的是下表前四项。它们分别涉及粗细预测差、区域是否值得重算、分块损失去均值和共享分母的误差分解。

| 资料、出处与核查位置 | 具体算法 | 重叠、限制与应排除的替代解释 |
|---|---|---|
| **14** Gao 等，CVPR 2018。[Dynamic Zoom-in Network for Fast Object Detection in Large Images](https://openaccess.thecvf.com/content_cvpr_2018/papers/Gao_Dynamic_Zoom-In_Network_CVPR_2018_paper.pdf#page=4) · 正文式2–3及图2 | 匹配低分辨率和高分辨率检测框，以两者相对真值的绝对误差差值监督 R-net，再将预测收益均摊到框内形成收益图，交由 Q-net 选区域。 | 已有带正负号的局部收益图。该方法依赖对应框，操作是放大局部。本题需覆盖没有首帧候选框的区域，并把多块意见汇总成一个整件灯向。可对照仅在首帧高响应区聚合的版本。 |
| **15** Dong 等，DLMIA 2018。[Reinforced Auto-Zoom Net](https://www.sysu-hcp.net/userfiles/files/2021/02/28/399b220ba6442c7c.pdf) · 正文式1、式4及相邻段落 | 不同尺度的全卷积分割器各自预测，用缩放前后的分割损失差及归一化项训练区域缩放决策。 | 已把额外观测的局部作用与分割任务直接关联。两套尺度网络同时改变容量与输入，本题以共享分割器控制容量。实现时显式验证“改善为正、恶化为负”，不要机械移植奖励符号。 |
| **16** Verelst 与 Tuytelaars，IEEE TPAMI 2023。[SegBlocks](https://arxiv.org/abs/2011.12025) · [期刊信息](https://pubmed.ncbi.nlm.nih.gov/35349431/)，正文 §3.1.2 式8–9 | 策略逐块选择分辨率。块级任务奖励使用本块损失减全图损失，再依高低分辨率动作确定符号，与计算预算奖励结合。 | 已有空间分块和减均值降方差。它减的是空间平均损失，本题减同一工件同一块在不同候选灯下的平均收益。对照“只按首图难度”和“不减候选均值”，避免混同两种中心化。 |
| **17** Bernhard 等，WACV 2024。[What’s Outside the Intersection?](https://openaccess.thecvf.com/content/WACV2024/papers/Bernhard_Whats_Outside_the_Intersection_Fine-Grained_Error_Analysis_for_Semantic_Segmentation_WACV_2024_paper.pdf) · 正文 §3、Error over Union 定义 | 把错误按边界、范围及整段错误划分，借助统一并集分母分解 IoU 损失，主要用于事后分析。 | 同一分母下加和分解已有先例。此处针对每个灯向计算整件 Dice 的分块贡献，再比较动作间变化。应验证分块求和与整件变化的恒等关系，并单独记录整段漏检。 |
| **18** Back 等，ICRA 2025。[QuBER](https://arxiv.org/abs/2306.16132) · [会议记录与摘要](https://scholar.gist.ac.kr/handle/local/32275)，原文检索“quadruple boundary errors” | 四类像素标签刻画初始分割的边界误差，用预测误差引导掩膜细化。侧重现有实例边界。 | 首图误差图可以是有力对照。它能描述当前可能错在哪里，却不能单独指出哪一方向更有用。应分别分析新出现的漏检修复和新增误报。 |

## 四、完整观测监督、动作中心化与折外预测

| 资料、出处与核查位置 | 先例与边界 | 实验启发 |
|---|---|---|
| **19** Gadgil、Covert 与 Lee，ICLR 2024。[Estimating Conditional Mutual Information for Dynamic Feature Selection](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf) · [正文 §4.1–4.3](https://arxiv.org/html/2306.03301v3) | 在当前已观测变量下，回归增加候选变量前后的损失差，讨论先验、非均匀成本和停止。条件互信息解释有贝叶斯分类器与交叉熵前提。 | 对照直接回归整件 Dice 增益。任意分割器上的 Dice 差只能称经验效用变化，不宜解释成互信息。 |
| **20** Meng 等，2026，[Active Feature Acquisition by Distilling an Oracle Teacher](https://arxiv.org/abs/2611.26598) · 预印本，图1及 OracleImitator 方法段 | 训练期间用真实标签和所有候选值，在冻结预测器下按 Brier 分数变化构造排序，学生只看已获得的观测，学习软排序。 | 完整观测教师和受限学生已经出现。可设仅模仿最优灯、软排序、整件增益回归三种对照，检验空间监督的独立作用。 |
| **21** Zhao、Xu 与 Ni，2026，[Learning When to Stop](https://arxiv.org/abs/2609.14299) · 预印本，摘要、图1与 PF-RB 方法段 | 在固定采集顺序下，根据预测概率变化的平方学习继续采集的价值，把停止与选择顺序拆开。涉及概率预测和特征组，结论不能直接外推到 Dice。 | 只在跨件调度部分需要此对照。固定补拍方向后按首图决定是否拍第二张，在相同补拍总数下比较。 |
| **22** Ziyu Wang 等，ICML 2016。[Dueling Network Architectures for Deep Reinforcement Learning](https://proceedings.mlr.press/v48/wangf16.pdf#page=5) · 正文式9 | 合并状态价值与各动作相对优势时减去动作均值。原文在模型输出层处理动作价值的分解。 | 本题可把同类代数作用于监督标签。相对收益能给灯排序，丢失的公共项不能凭排序恢复。保留绝对收益头，才可解释跨件补拍价值。 |
| **23** Wolpert，1992，Neural Networks。[Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1) · [摘要及原文](https://www.researchgate.net/publication/222467943_Stacked_Generalization) | 用未参与一级模型训练的样本构造二级学习问题，也讨论单一预测器的误差估计。 | 用分组折外预测监督决策器有明确方法先例。所有灯位、裁块、重复件与增强版本要随工件同进同出。折外训练不能代替独立测试。 |

## 五、如何严谨地定义局部收益

以下是供核对标签与实现的数学条件。同一整件得分有多种分解，实际采用哪一种须与程序一致。不能从热图形状反推局部物理因果。

设工件掩膜为 $G$，首图预测为 $P_0$，加入候选灯 $a$ 后的预测为 $P_a$。各预测均采用一致的二值化规则。把图像拆成无重叠且覆盖全图的块 $b$，令 $M_a=|G|+|P_a|$。当 $M_a>0$ 时，可以用错误像素对整件 Dice 损失的贡献定义

$$
e_{a,b}=\frac{FP_{a,b}+FN_{a,b}}{M_a},\qquad
g_{a,b}=e_{0,b}-e_{a,b},\qquad
\sum_b g_{a,b}=D(P_a,G)-D(P_0,G).
$$

这一定义把归一化错误贡献的下降记为正值，上升记为负值。也可用 $2TP_{a,b}/M_a$ 的前后差分解整件得分。两者的整件和相同，局部归因不同。后一种会把纯误报块的代价经全局分母分摊到其他块。前一种也会受其他块的预测面积变化影响。**每块各算一个 Dice 再简单平均通常不能保持该恒等式。** 空真值且空预测时分母为零，按预先约定的空掩膜规则单独处理。若约定双空 Dice 为 1，可令此时所有错误贡献为零。洁净件还应单列误报事件。

对固定首图，在同件同块上按候选去均值，设 $A$ 为三个可选灯向。则

$$
h_{a,b}=g_{a,b}-\frac{1}{|A|}\sum_{j\in A}g_{j,b}
=\frac{1}{|A|}\sum_{j\in A}e_{j,b}-e_{a,b}.
$$

由此可得两个可检验的限制。

1. **首图公共基准在标签中消去。** 首图仍是推理输入。若只训练 $h$，任务是预测各候选相对同件平均水平的位置。某块对首图确有改进，仍可能低于候选平均值。图例必须写清“相对首图”或“相对候选平均”，不能交换这两个符号含义。
2. **选方向与是否值得补拍不同。** 统一的第二灯必须在全图聚合后再选。逐块先取最大再求和隐含每块可以使用不同灯向，超出了整件单次补拍的能力。仅有中心化输出时，跨件排序还缺同件的平均增益，应用未中心化标签单独估计。若三个灯都会让结果恶化，最优相对分仍可能为正。

## 六、能改变研究结论的检查

| 要区分的问题 | 最小检验与解释边界 |
|---|---|
| 所有灯都不够好，还是首图选不准？ | 同一分割器下比较固定双灯和事后按真值选出的整件最佳灯。后者仅表示当前候选与模型的事后上限。若上限差很小，先换候选几何或首灯。差很大也不能证明首图有足够信息。 |
| 学到了特定工件与方向的匹配，还是偏爱一个常胜灯？ | 在相同数据划分下比较最佳固定对、按训练频率采样及保持灯向频数的跨件置换。置换时保留每个工件的真实候选结果。额外探索须单列，避免测试后修改主判据。 |
| 空间监督真的比整件监督有用吗？ | 固定首图特征、训练件和可训练参数预算，依次对照整件回归、首图难度图、局部未中心化增益、局部中心化增益。分块数只增加监督位置，不增加独立工件数。 |
| 标签与读图是否泄漏？ | 对每件记录训练组、一级模型折号与候选灯。生成全部候选标签时，一级分割器没有见过该组。控制器推理先锁定灯号，再调取第二图。禁止用全栈归一化、由多帧算出的前景、后验掩膜或图名编码预测。 |
| 折外控制器对最终分割器是否仍适配？ | 在开发数据内部比较折外模型与重训模型产生的首图特征分布、预测面积和置信度。若再用折外样本评估二级控制器，需要二级留出或嵌套分折。最终检验保留官方测试件。 |
| 物理端怎样复验？ | 固定相机和工装，锁定自动曝光与自动增益，记录灯向、功率、切换稳定等待及时间戳。用相同独立工件随机化策略执行顺序，分开报告失败重试、耗时和能耗。两拍固定对照下，核心主张是定位质量，不能据图数推断速度优势。 |

**可用的贡献表述。** 在一张固定首图和一次整件追加照明的约束下，研究分组折外生成的局部分割效用能否预测候选方向的相对价值。将这套组合与既有区域收益预测、光度立体选灯和完整观测蒸馏逐项比较。此次纳入的来源没有直接验证这一完整组合在 CSEM-MISD 上的效用。实际贡献的强弱取决于预设对照、跨件复核以及真实灯阵列验证。
