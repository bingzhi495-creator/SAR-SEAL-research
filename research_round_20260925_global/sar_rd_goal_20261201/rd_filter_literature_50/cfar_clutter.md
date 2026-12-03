# SAR 海杂波与低虚警 CFAR 的 13 篇原始研究

核查范围为海上民船检测，重点是背景样本污染、空间非平稳、低尾概率以及像素告警到对象告警的转换。检索使用论文标题及其与 CFAR、SAR、海杂波、superpixel、truncation、multiscale、G⁰、K 分布、wave age、GitHub 和 source code 的组合。纳入可从期刊、作者预印本或作者机构库取得方法与结果全文的原始研究。同一论文的预印本、作者稿和期刊版只计一次。下文记录可核查的章节和题录，公开代码状态只限本轮检索。原文的像素虚警率、候选虚警率和每千平方公里对象额外报警是不同口径。

## CF01 · Tao、Anfinsen 与 Brekke，2016，TS-CFAR

**Robust CFAR Detector Based on Truncated Statistics in Multiple-Target Situations**。IEEE TGRS 54(1)，117–134，DOI `10.1109/TGRS.2015.2451311`。核读 UiT 机构库全文 §II–V，特别是式 (1)、图 4–9、表 I–II 与图 12–16。

- 设截断位置为 t，拟合右截断样本的条件密度 p(x)／F(t)，而后由恢复的未截断背景分布求检测门槛。对单视强度推导指数模型，对多视强度推导 Gamma 模型。简单丢掉亮格后按原 Gamma 似然拟合会把真实尾部估偏，这和 TS-CFAR 有实质差异。
- 仿真对照污染比例 1%、5%、10%、20%，表 I–II 对应名义 10⁻⁵、1,000 次 Monte Carlo、每次 1,024 样本；真实／组合 HV SAR 场景对比 CA、OS、迭代截断等。作者报告 TS 有更稳定的实现虚警及抗遮蔽，和迭代法接近。文章还显示多视会模糊或合并邻近弱目标。
- 截断深度属于经验设置，推导依赖指定海杂波模型。可把它作为固定候选中「污染截断并纠偏」的对照，同时比较同裁片实测掩膜、较弱船的漏检和观察到的对象级额外报警。
- **代码**　期刊题录、UiT 全文和题名加作者检索未定位公开作者实现。文章公式足以写独立实现，但应标明自行复现。[UiT 作者机构全文](https://munin.uit.no/bitstream/handle/10037/9245/paper_III.pdf?isAllowed=y&sequence=5) · [IEEE 论文 DOI](https://doi.org/10.1109/TGRS.2015.2451311)

## CF02 · Ji、Xing、Zou 与 Sun，2015，VIE-CFAR

**A Novel Variable Index and Excision CFAR Based Ship Detection Method on SAR Imagery**。Journal of Sensors 2015，437083，DOI `10.1155/2015/437083`。核读 Wiley §2–6、表 1–2 和图 4–11。

- 以半窗变异度 VI 与均值比 MR 判断背景。两个半窗稳定且同均值时合并，稳定却异均值时取大均值，有单侧污染时取稳定半窗，两边都不稳时迭代剔除异常并重算。二维 SAR 版本在选出的参考格拟合 G⁰，再用形态学形成对象。
- 指数背景加 Swerling I 污染仿真比较 CA、GO、SO、OS（k = 21）、VI。ENVISAT 与 TerraSAR‑X 两幅合计 80 个视觉参考船，方法检出 80、额外 8，CA 为 75、额外 3，VI 为 77、额外 8。收益体现在同一研究里的召回，实际误报计数比 CA 高。
- 可把局部背景切边与多个亮峰分别设成试验，固定匹配、支持和候选，检查切换是否仍优于同尺度的 GO／SO／OS，尤其要保留海面无目标区域和窄岸边。
- **代码**　原文与题名加作者检索未定位公开作者实现。[Wiley 全文](https://onlinelibrary.wiley.com/doi/10.1155/2015/437083)

## CF03 · Greidanus 等，2017，SUMO

**The SUMO Ship Detector Algorithm for Satellite Radar Images**。Remote Sensing 9(3)，246，DOI `10.3390/rs9030246`。核读期刊全文 §3.2–3.6、§5–6 与式 (2)–(5)。

- 用有效视数 ENL 区分多视斑点与真实海面纹理，近似以 K 分布建模功率，但在代码中用幅度坐标实现。背景估计剔除亮异常，再用预计算表纠正截断偏差；实际阈值对高于背景均值的部分乘经验系数，论文示例给常见同极化 1.5、交叉极化 1.2。再按多阈连通分组，并独立标记可能的方位模糊等。
- 作者明确记录真实尾部可比拟合 K 尾重，实测虚警常高于名义值。§5 的 AIS 例里，未配 AIS 有较小船也有数小时插值的定位误差。§6 解释完整海域的真查准与真虚警很难独立获得；文章没有提供可供本项目直接迁移的统一面积验收结果。
- **官方代码已读**　欧盟 JRC 的 `ec-europa/sumo`，固定提交 `1a0a151d31ac048f568ac6e01ad937042eee581d`，BSD-2-Clause；仅静态阅读。检查了 ENL 选表、`estimate` 的两次裁剪和更新、截断标准差的插值、阈值偏移、掩膜与连通聚合。表内量及幅度单位应在迁移前单独核对，尤其不要把实际经验因子当作当前 RD 的标定值。[期刊全文](https://www.mdpi.com/2072-4292/9/3/246) · [统计估计与迭代 214–232](https://github.com/ec-europa/sumo/blob/1a0a151d31ac048f568ac6e01ad937042eee581d/GeoImageAnalysis/src/main/java/org/geoimage/analysis/KDistributionEstimation.java#L214-L232) · [查表 203–246](https://github.com/ec-europa/sumo/blob/1a0a151d31ac048f568ac6e01ad937042eee581d/GeoImageAnalysis/src/main/java/org/geoimage/analysis/LookUpTable.java#L203-L246) · [阈值调节 19–24](https://github.com/ec-europa/sumo/blob/1a0a151d31ac048f568ac6e01ad937042eee581d/GeoImageAnalysis/src/main/java/org/geoimage/analysis/AnalysisUtil.java#L19-L24) · [检测与分组入口](https://github.com/ec-europa/sumo/blob/1a0a151d31ac048f568ac6e01ad937042eee581d/GeoImageAnalysis/src/main/java/org/geoimage/analysis/VDSAnalysis.java#L306-L326) · [聚合](https://github.com/ec-europa/sumo/blob/1a0a151d31ac048f568ac6e01ad937042eee581d/GeoImageAnalysis/src/main/java/org/geoimage/analysis/VDSAnalysis.java#L425-L539)

## CF04 · Leng、Ji、Zhou、Xing 与 Zou，2016，自适应尺度

**An Adaptive Ship Detection Scheme for Spaceborne SAR Imagery**。Sensors 16(9)，1345，DOI `10.3390/s16091345`。核读期刊全文 §2.2.3、§3–5、表 2–4 与图 13–17。

- K 分布同一检测思路按分辨率切换背景拓扑。粗分辨率采用约 300／600／660 m 的目标、保护和背景窗示例，高分辨率用 512×512 瓦片边圈估计背景，瓦片内用点测试。再以置信度与场景复杂性对候选做后判。
- 表 4 的视觉真值实验有六组，预筛没有漏掉已标船，但复杂场景仍有多报，例如 Image 1 为 19 个标注船全部检测、9 次额外。作者指出两种背景窗均未检查窗内是否含船，密集船会污染估计。粗细分辨率和窗口策略不同，示例时间比较不能独立归因于分布。
- 对 RD 可用米和可观测几何分别固定物理范围，再核对真实支持和候选拥挤；不要复制成图像素窗的米制参数。
- **代码**　期刊、题名及作者检索未定位公开原实现。[期刊全文](https://www.mdpi.com/1424-8220/16/9/1345)

## CF05 · Pappas、Achim 与 Bull，2018，SP-CFAR 邻接拓扑

**Superpixel-Level CFAR Detectors for Ship Detection in SAR Imagery**。IEEE GRSL 15(9)，1397–1401，DOI `10.1109/LGRS.2018.2838263`。核读 Bristol 机构版全文 §II–V、图 1–4、表 I。

- 以 SLIC 得到尺寸通常大于目标的区域。仍逐像素测试，从背景剔除被测像元所在整块，采用与其共边的邻块作背景。保持 CA、Weibull、TS 三种估计作为窗口拓扑比较，使保护窗形状与分布模型两项能分别追溯。
- TerraSAR-X 和 Sentinel‑1 VH 图块采用视觉标注，缺独立海上真值。图 4 两个 Sentinel‑1 裁片中的 5、17 个目标在 Weibull 两臂均保留，空间邻块臂减少多报。图 3 的 TS 与 TS-SP 近似，作者明确指出两个机制可能都在处理参考污染，叠加未必增加收益。
- 邻块可能正好含第二艘船，分割尺度及边界依赖图像，不能直接套用到拉长的原生 RD 响应。可先用现成稀疏候选的排空掩膜替代全图分块，以等面积同支持的随机遮挡作对照。
- **代码**　Bristol 与 IEEE 入口未链接公开作者代码；另一篇文章致谢作者提供若干 CFAR 程序，有沿用线索，未找到公开可固定版本的仓库。[Bristol 全文](https://research-information.bris.ac.uk/ws/portalfiles/portal/164063460/08392373.pdf) · [恰切的后续引用](https://www.mdpi.com/1424-8220/21/5/1643)

## CF06 · Zhang 等，2022，非滑窗超像素 CFAR

**Fast Superpixel-Based Non-Window CFAR Ship Detector for SAR Imagery**。Remote Sensing 14(9)，2092，DOI `10.3390/rs14092092`。核读期刊 §3–5、式 (4)、(12)–(13) 与表 1–4。

- 快速 DBSCAN 超像素先排除部分背景。对可能目标区域，按 Gamma 统计不相似度与空间接近性选背景超像素，拟合 Gamma 尾概率，再用局部超像素反差压制人造地物。对照 CF05 的共边邻接策略，此处也改变了候选路由。
- 四幅真实图包含两幅 TerraSAR、GF‑3 和 Sentinel‑1A。表 2 的 Sentinel‑1A 行，二参数 CFAR 的 FAR/ADR 为 1.25%/81.5%，方法为 0.70%/98.4%。论文 FAR 是该研究自己的输出口径。表 1 的工况下分块数由 8,000 到 10,000 出现 ADR 下降、FAR 上升。表 3 运行时间比较依赖 MATLAB 设置，描述中说明分割作为预处理。
- 作者 §5.3 指出分割紧致性和形态、反差图会影响效果。适合试验「同一候选下按背景相似与空间邻近共同限制参考」，独立控制采样规模和告警密度。
- **代码**　全文说明实验语言，题名加作者检索未定位公开实现。[期刊全文](https://www.mdpi.com/2072-4292/14/9/2092)

## CF07 · Liang、Sun、Zeng、Li 与 Xing，2020，粗到细与分块 KDE

**An Adaptive Hierarchical Detection Method for Ship Targets in High-Resolution SAR Images**。Remote Sensing 12(2)，303，DOI `10.3390/rs12020303`。核读期刊 §3–5、图 2–6 与图 11–12、表 1–2。

- 图像域局部显著性与频域对数谱显著性联合粗搜，均值二分从图中逐次细化粗筛阈。最后在块内核密度估计背景，以 FFT 加速，提高对分布错配的适应性。粗筛选的是区域，后一级才检验阈值。
- 1 m GF‑III 图的选定背景块中，图 6 与表 1 显示 BKDE 对经验分布的 KS／KL 拟合优于作者对照的 Gaussian／Gamma／Weibull。图 11–12、表 2 在 GF‑III 与机载示例的对比报告较高召回，但作者仍指出像素强度导致海面亮斑误检与较低查准。
- 候选选中后再估计背景会改变误报总体。用于当前试验时，应保留原固定候选，单独比较秩／KDE 背景与等支持的 CA／OS，按整个海面统计对象报警。
- **代码**　期刊正文与作者题名检索未定位公开作者实现。[期刊全文](https://www.mdpi.com/2072-4292/12/2/303)


## CF08 · 孟祥伟，2024，Wilcoxon 秩和 CFAR

**SAR图像中舰船目标恒虚警率检测技术的研究**。电子与信息学报 46(9)，3739–3748，DOI `10.11999/JEIT231436`。核读期刊全文 §2–5、图 1–10。作者预印本作为同一方法的补充入口。

- 对检测小窗样本与外部参考样本排序，累加检测样本的秩，等价于计数两组的大小比较。分布无关的零假设需要连续、独立同分布样本。相关像元、量化同秩和不同海况会改变实际尾概率。
- Radarsat‑2、ICEYE‑X6、Gaofen‑3 三个裁片中，§5 报告同一 Wilcoxon 名义虚警 10⁻⁸ 对应实现虚警在 10⁻⁴ 以内，二参数和 Weibull 要到相近实现虚警，名义值分别变化四个和三个数量级。图 8 的弱船轮廓在相近实现虚警下收益明显，强反射船的收益有限。扩大检测小窗提升覆盖，也提高杂波响应并产生块效应。
- RD 使用分辨率可追溯的目标小窗与分离参考窗，保留候选同秩处理及有效参考数。用独立日期检验秩评分的实际告警代价。
- **代码**　期刊、作者页及题名检索中未定位公开作者实现。图 1 和 §2 给出独立复现依据。[中文期刊全文](https://jeit.ac.cn/cn/article/pdf/preview/10.11999/JEIT231436.pdf) · [作者预印本](https://arxiv.org/pdf/2402.18579v2)

## CF09 · Wang、Liao 与 Li，2008，Alpha-stable 重尾背景

**Ship Detection in SAR Image Based on the Alpha-stable Distribution**。Sensors 8(8)，4948–4960，DOI `10.3390/s8084948`。核读期刊 §2.1–2.2、§3.2–3.3、图 2 与表 1–3。

- 用四参数 α-stable 拟合强度背景，与 Gaussian 和 K 比较，先用 100×100 格做宽松检测，再在候选周围精查。选定尾族及背景窗大小会同时改变候选结果。
- Bering Sea 的 RADARSAT‑1 ScanSAR 中，有 13 个捕捞船位参考。13×13 保护窗、41×41 背景窗下 α-stable 检出 12、视觉记为额外 52，Gaussian 检出 11、视觉额外 53。名义虚警及文中按窗口摆放次数推算的实现虚警不同。缩到 25×25 背景后多报明显，作者强调稳定估计需数千样本。
- 对于小支持 RD，先比较宽背景与本地背景在同一固定切点下的表现，再判断是否有足够有效样本拟合四个尾参数。
- **代码**　期刊正文和题名加作者检索未定位公开原实现。[期刊全文](https://www.mdpi.com/1424-8220/8/8/4948)

## CF10 · Bezerra、Lorenzzetti 与 Paes，2023，波龄和条件尾校准

**Marine Environmental Impact on CFAR Ship Detection as Measured by Wave Age in SAR Images**。Remote Sensing 15(13)，3441，DOI `10.3390/rs15133441`。核读期刊 §2–5、图 3–4 及表 1–4。

- 以 446 景 Sentinel‑1 VV 合计 26,657 块 667×667 裁片做海杂波分析，融合 ERA5 海况按波龄分年轻风浪、成熟风浪、涌浪。对广义 Gamma 阈值按类别做经验修正，表 2 名义 10⁻⁶ 对应修正因子 1.49、1.80、1.90。
- 表 3 的 8 块挑战性涌浪示例在名义 10⁻⁶ 时，论文列示额外簇 678→27，AIS 相关命中两臂均为 8，漏船均为 4。表中“总簇”与“命中簇 + 额外簇”相差 4，无法从该表闭合，因此按原作者的三项各自陈列。§4 的整景例亦有 SAR 未配 AIS 实例，不能只按 AIS 判定余项。
- 高风浪／涌浪分层可先作为负结果解释。若条件数据在采集时可得，预先固定分档或做留日期的轻量校准，单独报告样本少和缺失的档位。
- **代码**　论文数据入口主要给 Sentinel‑1，未定位公开作者实现。[期刊全文](https://www.mdpi.com/2072-4292/15/13/3441)

## CF11 · Liu、Yang、Marino、Gao 与 Yang，2020，全极化截断统计

**Robust CFAR Detector Based on Truncated Statistics for Polarimetric Synthetic Aperture Radar**。IEEE TGRS 58(9)，6731–6747，DOI `10.1109/TGRS.2020.2979252`。核读 Stirling 接收稿 §II–V、图 2–3、表 II、VI–IX。

- 极化白化滤波先将协方差转成标量响应，截断参考，再对矩阵、标量统计和有效视数迭代重估。广义 Gamma 截断模型面向污染的重尾背景，包含不截断、其他截断模型及最大似然比较。
- 仿真有 0%／20% 污染设定，实测用 RADARSAT‑2。表 IX 的 C 区，GTD 列检出／误检为 5／0，无截断条件为 2／0，ML 条件为 5／3。论文还用 DBSCAN 对至少两个且相距 25 m 内的检测像元成组，剔除孤点并可能过滤很小的船。
- 论文依赖全极化协方差及有效视数。对只有 VV/VH 的 RD，落地的受控问题是每通道截断清洁后稳定性和同支持的参考替换效果。
- **代码**　机构库与题名加作者检索未定位公开原实现。[Stirling 接收稿全文](https://dspace.stir.ac.uk/bitstream/1893/30976/1/1Robust%20CFAR%20Detector%20Based%20on%20Truncated%20Statistics%20GGD_AM6_AM.pdf) · [机构题录与版本](https://dspace.stir.ac.uk/handle/1893/30976)

## CF12 · Li、Lai、Zhang、Meng、Liu 与 Zhang，2019，Sentinel‑1 的 G⁰ 等候选尾族

**Analysis of Sea Clutter Distribution and Evaluation of Ship Detection Performance for Sentinel-1 SAR Data**。Springer Lecture Notes in Electrical Engineering 606，97–104，DOI `10.1007/978-3-030-30825-4_9`。核读 EasyChair 作者预印本 v3（编号 699）全文 §II–V、表 I–III 与图 3，并核对正式题录。

- 用对数累积量拟合 lognormal、Weibull、K-root、广义 Gamma 和 G⁰，以马六甲海峡 7 景 C 波段 VV/VH、人工选取避岸的 30 对裁片比较像素幅度 KL，再以 G⁰ 给 CFAR 阈值。
- 表 III 的 G⁰ KL 是 VV 0.085、VH 0.032，平均 0.058。平均 lognormal 为 0.064、K-root 为 0.063。检测在 304 个 AIS 与视觉组合参考下比较多个名义阈值，作者事后选 VH 10⁻⁷、VV 10⁻⁶。拟合优势集中在该样本的整体分布，极尾精度和独立场景泛化仍需验证。
- RD 的背景族可用这一组小规模对照，优先看校准日期的尾部超阈次数和未见日期的面积报警，并保留置信支持，避免主要凭整体 KL 选模型。
- **代码**　会议全文、正式题录及作者加题名检索未定位公开作者实现。[作者会议全文](https://easychair.org/publications/preprint/6qC6/open) · [正式章节入口](https://link.springer.com/chapter/10.1007/978-3-030-30825-4_9)

## CF13 · Li、Pan、Yang、Huang、Wu 与 Zheng，2022，强度与纹理后重估背景

**Adaptive CFAR Method for SAR Ship Detection Using Intensity and Texture Feature Fusion Attention Contrast Mechanism**。Sensors 22(21)，8116，DOI `10.3390/s22218116`。核读期刊全文 §2–3、示例图、表 1–3。

- 先联合局部灰度块差异和非均匀 LBP 的纹理反差，产生增强响应图，再以广义 Gamma 估计其中的背景。前处理既改变目标可分性，也改变用来设门槛的统计总体。
- 五幅示例上的表 3 给出对象 FoM。例如 Scene 3 有 16 个参考船，所提 0.9412、CA 0.6667、原 GΓD 0.7273。文中也用 HRSID 与 LS-SSDD v1.0 的切片。该指标、面积覆盖和验证方式与低发生率的整景 RD 不同。
- 用同支持的强度单支、纹理单支和强度加纹理三路作机制消融，且背景建模必须在各自输出上重估。舰迹、斑点和几何条纹都可能使非船局部纹理显著。
- **代码**　公开全文的数据可用性声明未给作者代码，作者与题名检索也未定位匹配仓库。[期刊全文](https://www.mdpi.com/1424-8220/22/21/8116) · [PMC 期刊全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9659258/)

## 与实际 RD 过滤对照的衔接

1. **先核对参考支持，再比较估计方法。** 固定真实数据的候选坐标与物理保护区。用同一块有效海杂波参考比较均值、基本 OS、按目标窗和背景窗比较的秩分数，条件允许再加入截断似然。保护区内的船舶响应、参考窗中邻船与岸杂波要分开诊断。不同背景选择用等有效格数的移位或角向错位对照。相关文献提供空间背景假设和相应去污染方法。[CF01](https://munin.uit.no/bitstream/handle/10037/9245/paper_III.pdf?isAllowed=y&sequence=5) · [CF02](https://onlinelibrary.wiley.com/doi/10.1155/2015/437083) · [CF05](https://research-information.bris.ac.uk/ws/portalfiles/portal/164063460/08392373.pdf)
2. **将局部统计量与整个区域的运营误报分开核验。** 图像或 RD 均有多个单元组成一个报警，已有候选又是高分条件样本。保留原匹配和去重规则，只用开发日期确定分数合成与切点，再在后期日期逐个报告命中、已知非船、重复和未决。对不同可观测支持与环境条件报告覆盖，以及实际对象额外报警数和分母面积。拟合 KS/KL、名义虚警和单景事后选阈分别记录。[CF03](https://www.mdpi.com/2072-4292/9/3/246) · [CF08](https://jeit.ac.cn/cn/article/pdf/preview/10.11999/JEIT231436.pdf) · [CF10](https://www.mdpi.com/2072-4292/15/13/3441)
3. **低有效样本下优先对照简单分数。** 保护窗与背景窗至少给物理尺度、可用海面格数和较粗的相关分辨率。秩和分数在 CUT 只有一格时等价于本地百分位。用相同参考数、同秩规则和缺测策略对照，后续具备独立尾样本后才检验更重的 K、G⁰、α-stable 或 KDE。在实际结果中标注哪些是上限或回放，哪些是真正提前锁定的过滤器。[CF07](https://www.mdpi.com/2072-4292/12/2/303) · [CF09](https://www.mdpi.com/1424-8220/8/8/4948) · [CF12](https://easychair.org/publications/preprint/6qC6/open)

13 项均有可核查的方法与结果全文。其中 1 项已静态阅读公开官方实现，12 项未定位公开作者实现。代码检索说明的是本轮可获取性。文献结果用于建立对照，本节未另行训练或计分。


## 本轮实际 RD 筛选结果

本轮主试验使用同次 RD 的双极化半孔径，把候选中心三条轨迹和保护带外六条背景轨迹分开。在一半估计中位功率和邻频平滑谱，在另一半计算响应，另作宽带单系数、频槽循环错移、距离轨偏移对照。七月训练与校准先锁定，随后在 8 月 24 日与 9 月 10 日按原候选和原匹配复查。7 月 19 日缺同结构输入，依照方案回退原分，因此其约束只检验回退一致性。[主试验方案](../rd_native_spectral_filter/PROTOCOL_ZH.md) · [锁定记录](../rd_native_spectral_filter/lock.json) · [过滤实现](../rd_native_spectral_filter/rd_filter.py)

完整覆盖口径的基准为命中 136、额外 631。真实对齐频谱为 136／596，宽带为 136／594，错频为 136／594，错距为 136／593。真实谱臂减少的 35 个额外中，有 34 个未决、1 个明确非船，重复计数仍为 1。该试验支持局部背景统计在固定候选上的有限降报，尚未显示真实频率与空间对齐带来独有增益。CF01、CF02、CF05、CF08 支持再用相同物理支持验证截断与秩对照，它们未在此主试验中运行。正式确认仍未评分。[原始聚合结果](../rd_native_spectral_filter/results.json)

