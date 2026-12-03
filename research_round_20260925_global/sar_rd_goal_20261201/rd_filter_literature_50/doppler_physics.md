# 海面多普勒背景、船舶运动与相干滤波的 12 篇原始研究

复核更新。F15 的 Zenodo 两个作者脚本现已公开读到并检查关键入口，包含 SAR 分析、CDOP/KaDOP 调用、现场处理和估计误差流程。此前记录的是初次端点状态。 [作者分析代码](https://zenodo.org/records/10992561) · [详细代码范围](CODE_AUDIT_ZH.md)

本节对应 F14–F25。每项记录实际核读的公式、对照和观测范围。检索使用论文题名、作者和 `source code`、`GitHub`、`Zenodo` 的组合，全文以期刊、作者或作者机构为来源。没有读到全文的方法只进入文末候选。代码核查采用源文件静态阅读，代码和论文原件留在提供方。各论文分别报告海面速度误差、候选运动估计误差、像素虚警或对象告警，比较时保留原评价单位。

## F14 · Chapron、Collard 与 Ardhuin，2005

*Direct measurements of ocean surface velocity from space: Interpretation and validation*，DOI `10.1029/2004JC002809`。核读 §2–3、附录 A–B、图 5 及宽幅观测例。[Wiley 全文](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2004JC002809)

- 从观测多普勒中心减去轨道、地球自转及固定视线几何贡献，在地距投影下用 \(U_D\simeq U_{c,\parallel}+\gamma U_{10,\parallel}\) 表示海面流动与风相关波面贡献。附录结合倾斜调制和水动力调制，解释为何 SAR 散射加权的径向速度会随风向和观测方位变。不同论文或处理器对朝向平台的符号定义需单独核对。
- 图 5 分析一个 Envisat 循环的约 35 天波模式，筛选后在约 23° 入射、较成熟海况下，风向投影响应的峰值量级约为 10 m 风速的 0.3 倍。另有英吉利海峡潮流和湾流宽幅例，支持背景具有海洋结构。没有单船速度或对象告警密度验证。
- **代码**　期刊和作者检索未定位本文作者公开实现。可据公式构造外部中心初值及反号对照，绝对偏移需要本地观测和几何验证。

## F15 · Elyouncha、Broström 与 Johnsen，2024

*Synergistic Utilization of Spaceborne SAR Observations for Monitoring the Baltic Sea Flow Through the Danish Straits*，DOI `10.1029/2024EA003794`。核读 §3–5、式 (8)、表 2 和数据声明。[Wiley 全文](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024EA003794)

- 结合 Sentinel‑1A/B 单通道多普勒异常与 TanDEM‑X 沿轨干涉速度，通过水平地距向量投影到同一观测量，按式 (8) 的定义向雷达为正。采用 CDOP 和 KaDOP 去除波致偏移，再把结果与海洋环流模型和现场原位流速比较。
- 2020 年 6–7 月观测的多星综合平均重访约 1.2 天。表 2 中 CDOP、KaDOP 与水深约 10 m 的原位径向流速的 RMSE 分别 0.15、0.12 m/s，海洋模型为 0.31 m/s，三者相关性为 0.73、0.75、0.73。该评价支持站点尺度风波校正，误差包含深度、空间采样、波模型和现场参照的差异。对单船或跨传感器瞬时同步的判断仍需另做实验。
- **代码**　作者在正文数据声明引用 Zenodo DOI `10.5281/zenodo.10992561`。发行页实际列出 `JGR2024_FehmarnBelt_SAR.py` 和 `JGR2024_FehmarnBelt_insitu.py`；本轮对文件端点尝试后未取得脚本正文，先标记为已定位，正文访问待复核。论文说明该代码用于结果分析和图表，另外提供已经处理的两星数据。 [作者代码发行](https://zenodo.org/records/10992561) · [处理后数据的独立 DOI](https://doi.org/10.5281/zenodo.10974142)

## F16 · Moiseev、Johnsen、Johannessen、Collard 与 Guitton，2020

*On Removal of Sea State Contribution to Sentinel-1 Doppler Shift for Retrieving Reliable Ocean Surface Current*，DOI `10.1029/2020JC016288`。核读 §2–4、表 1、式 (4)/(11)、图 6 和数据声明。[Wiley 全文](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2020JC016288)

- 从 Sentinel‑1B WV L2 多普勒观测移除卫星姿态和海况贡献。对传统 CDOP 重新拟合获得 CDOP‑S，再把随入射角变化的风浪、涌浪统计信息加入 CDOP‑3S。以 ECMWF 风和 WAVEWATCH III 波场配准，各模态使用各自入射角。处理上可写为 \(f_{\rm osc}=f_{\rm RVL}-\widehat f_{\rm sea\ state}\)，然后按式 (4) 和所用符号转出地距速度。
- 2017 年 12 月到 2018 年 1 月约 78,190 个候选波模式小图，比较约 23°、36° 两档。对月尺度流场统计的开放洋区域，文中比较展示 CDOP‑S 的 RMS 量级分别 0.30、0.11 m/s，CDOP‑3S 约 0.22、0.11 m/s。低入射角海况影响较强。这些结果来自全球海况和月平均验证，不能给单个近岸 RD 短窗指定准确中心或窄带宽度。
- **代码**　正文给出模型和数据渠道。未定位论文实现，姿态遥测的可用性应与公开 L2 产品分别核对。

## F17 · Moiseev、Johannessen 与 Johnsen，2022

*Towards Retrieving Reliable Ocean Surface Currents in the Coastal Zone From the Sentinel-1 Doppler Shift Observations*，DOI `10.1029/2021JC018201`。核读 §2.1、§3–4、表 2–3 和图 6–7。[Wiley 全文](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021JC018201)

- 式 (1) 把几何差减后的中心拆成天线电子偏指、姿态偏差、TOPSAR 斑纹项、海面分量和其余误差。使用姿态遥测和跨幅天线校准，再在近岸按风浪形成距离、涌浪等展开海况残差。
- 在 31 个雨林校准场景的约 210 万像素，姿态和天线校准后的陆地偏移标准差 3.8 Hz，折合 0.15–0.21 m/s 地距径向速度，视入射角而变。表 3 的近岸向岸风关系约随 31–46° 由 0.123 降到 0.074。图 6 中仅用 CDOP 有明显近距海浪残留，进一步校正后能识别挪威沿岸流结构并与 ROMS 作定性比较。这提供了处理后误差的量级和空间非平稳性。
- **代码**　公开 PANGAEA 校准和配准数据已定位，未定位原方法实现。要用雨林残差作为 West 的量级参考，需逐景核查同样的姿态和天线校准是否存在。 [作者数据集 DOI](https://doi.org/10.1594/PANGAEA.943627)

## F18 · Martin 等，2022

*First multi-year assessment of Sentinel-1 radial velocity products using HF radar currents in a coastal environment*，DOI `10.1016/j.rse.2021.112758`。核读 §2–5、表 1 及德国湾空间图。[作者机构全文](https://nora.nerc.ac.uk/id/eprint/532190/1/1-s2.0-S0034425721004788-main.pdf)

- 对 Sentinel‑1A IW 使用陆地校准、子幅／爆发几何处理和 KaDOP 波致速度校正，按实际 SAR 方位角把 HF 雷达流速投影至地距，保留约 km 尺度的可比观测。
- 共 78 次德国湾获取，其中 56 次可与 HF 雷达配对。表 1A 汇总同域 551,725 个配准格点，约 0.29 m/s 的标准差与约 0.73 的相关性。表 1B–C 的区域中位数汇总每框有 50 个配对，954 框从 0.77 降到 0.25 m/s、相关系数 0.42 升到 0.84，东侧框由 0.67 降到 0.26、相关 0.47 升到 0.93。格点密集且时空相关，报告中的格点数不代表独立的试验次数。过采样、近岸潮汐和风浪修正仍约束局部外推。
- **代码**　作者公开全文能追溯各类模型和数据来源，未定位本研究专用完整实现。West 最重要的独立对照是直接比较同窗原生海杂波谱与任何外部 RVL 的误差范围，避免直接采用厂家产品中的单格 STD 作为误差上限。

## F19 · Joshi 与 Baumgartner，2018

*Sea clutter model comparison for ship detection using single channel airborne raw SAR data*，EUSAR 2018。核读 §3.1–3.2、式 (7)、表 1，图 4–11。[DLR 全文](https://elib.dlr.de/122697/1/EUSAR%20paper_final.pdf)

- 对距离压缩慢时间做方位 FFT，观察目标回波既可能落在主海杂波波束内，也可能进入波束外。用独立、无船的距离训练单元的谱 \(N_r(f)\) 计算 \(A(f)=R^{-1}\sum_r N_r(f)\)，再用目标窗的 \(S_r(f)/A(f)\) 抑制谱内杂波。采用 K 与 3MD 两种模型拟合尾部。
- 该航空场景的杂波 3 dB 宽 609.27 Hz、中心 271.63 Hz。慢时间名义 \(P_{fa}=10^{-6}\) 下，K 与 3MD 阈值分别 26.29、19.80、检出格数 134,011 和 201,176。图 11 对白化恢复回波轨迹提供可视证据。格数的评价单位是雷达单元，作者明确指出其示例依赖无目标且均质的杂波训练。
- **代码**　未定位作者公开实现。该式是 West 任何 RD 谱白化新增机制的必备直接先例和可复现对照。

## F20 · Joshi、Baumgartner、da Silva 与 Krieger，2019

*Range-Doppler Based CFAR Ship Detection with Automatic Training Data Selection*，DOI `10.3390/rs11111270`。核读 §2–4、式 (10)–(13)、§6 和表 5–6。[期刊全文](https://www.mdpi.com/2072-4292/11/11/1270)

- 在距离压缩慢时间数据中预先排除目标候选，再到 RD 按局部背景功率谱归一化。训练与检测位置分离，比较环形与直线飞行获取的数据、不同入射范围与尾分布。阈值按右尾积分 \(P_{fa}=\int_\eta^\infty p_I(i)\,di\) 给定。
- DLR F‑SAR 实飞为 X 波段 HH、384 MHz 数据。表 5–6 中，名义 \(10^{-6}\) 时近／中测距 K‑Rayleigh 的实测与名义虚警率比，直线飞行约为 1.31／1.68、环形飞行约 2.03／2.08。远距的 3MD 直线飞行约 1.56、环形飞行 7.73。直线飞行近／中距的 3MD 达 149.2／135.9，说明 F19 从均质训练得到的拟合表现随观测几何改变。该比值来自背景样本级。§6.2 仍有非船亮响应和照射造成的覆盖缺口。
- **代码**　未定位作者公开实现。与 F19 相比，此文已处理训练污染和背景更新。若 West 的改动只从全局标尺换成无船局部标尺，先与它的污染处理公平比较。

## F21 · Bovenga 等，2014

*Multi-Chromatic Analysis of SAR Images for Coherent Target Detection*，DOI `10.3390/rs6098822`。核读 §2–4，特别是 §4 式 (5) 及图 7–11。[期刊全文](https://www.mdpi.com/2072-4292/6/9/8822)

- 把同一次观测的距离频谱分成实际频带，补偿子带中心差对应的干涉相位，并在相同空间窗估计复相干。式 (5) 的无相关分布散射模型给出 γ 随子带重叠比例 \(1-\Delta\nu/B\) 下降。对海面而言，这提供了明确的配对物理对照。作者也讨论方位分视，船动会造成不同视图的失焦和位移，破坏真实目标的相干。
- 四景 TerraSAR‑X spotlight 场景，比较 21 个 40 MHz 或 100 MHz 子带。采用 5×5 相干窗和 3×3 平滑，40 MHz 方案对比更清楚，代价是相对全带横向分辨率损失约 7.5 倍。海面即使无频带重叠，有限窗估计仍残留约 0.15。图 10–11 的船只例显示强度与相干两路有互补漏检。作者明确把有独立真值的大样本检测精度留作后续，固定港口散射体也可相干。
- **代码**　未定位论文作者代码。ESA PhiLab 发布了另外一套可核查的分视工具，入口和实现范围见文末。

## F22 · Reggiannini 等，2024

*Remote Sensing for Maritime Traffic Understanding*，DOI `10.3390/rs16030557`。核读 §6–7、图 4–7 和表 6–7。[期刊全文](https://www.mdpi.com/2072-4292/16/3/557)

- 目标与局部无目标参考区分别用 SLC 方位复序列估计功率谱，再在多个距离行汇总并取中心差。对照速度由尾迹与船体表观方位差推得。原文 §6 写 \(\Delta f=-v_r/\lambda\)，与采用明确双程相位的 F23/F24 几何标尺不可直接混用，移植前需从本机 FFT 和元数据重建符号与因子。
- 荷兰近海两景 Sentinel‑1 Stripmap SLC 从视觉选出的 15 个移动目标作配对。表 6/图 5 的 2、4、5、13 号有明显偏离，作者指出小目标方位样本可能不足。表 7 同时报告全部和删去 4 项后的统计。参照是同一成像情景的尾迹几何代理；后面 AIS 融合模块的 299 个人工参考属于另一实验。有效边界是给保留目标增加一项可靠度带条件的运动线索。
- **代码**　未定位其运动模块的公开源文件。正文和补充流程图可核对计算步骤。

## F23 · Won，2018

*Doppler Frequency Estimation of Point Targets in the Single-Channel SAR Image by Linear Least Squares*，DOI `10.3390/rs10071160`。核读 §2–4、表 1/3 及图 3–5。[期刊全文](https://www.mdpi.com/2072-4292/10/7/1160)

- 在单通道聚焦 SLC 中按不同方位间隔取样，由 ESPRIT 得到各相位旋转估计，线性最小二乘拟合相位对间隔的斜率。用 |频率估计| 与拟合误差的比值选择可用子样本，初始筛选用 5.0，实测船例取 17。拟合有足够相位支撑时可以估计亚频格偏移，估计误差须随实际样本变化。
- TerraSAR‑X 受控载车角反射器和 KOMPSAT‑5 受控船分别检查点响应。示例船总速 16.4 km/h，径向参考速度量值 2.91 km/h；在约 31.7 dB SCR 的案例中估计 24.8 Hz，约 2.85±0.15 km/h。另一艘快速船缺独立速度，使用船尾迹导致的方位偏移辅助比较。结果针对极少数高可辨目标，速度精度不能当作低虚警对象检测性能。
- **代码**　表 1 有算法步骤，未定位真实公开作者实现。

## F24 · Back、D. Kim、S.-W. Kim 与 Won，2019

*Two-Dimensional Ship Velocity Estimation Based on KOMPSAT-5 Synthetic Aperture Radar Data*，DOI `10.3390/rs11121474`。核读 §2–4、表 1–3 和图 2–4。[期刊全文](https://www.mdpi.com/2072-4292/11/12/1474)

- 地距运动通过复谱中心线性项导致多普勒偏移，沿轨速度通过二次项即残余调频率影响聚焦。作者按多普勒中心估第一量，用分数傅里叶变换和图像最小熵恢复第二量，地面速度换算包含轨道几何。船上加速度、横摇和散射中心构型同样影响调频结果。
- 2017 与 2018 年两次 KOMPSAT‑5 场测，48 个雷达和 AIS 共同观察的目标中最后有 26 个用于速度验证，既含受控 GPS/AIS 船，也含普通 AIS。正文 §3 给径向、沿轨 RMSE 1.15、1.33 m/s，船速和航向合并误差 1.52 m/s、24.3°。按同批样本经验选 >20 m、>7.7 dB 的 19 艘后为 1.09 m/s、17.9°。图 2 图注的径向 \(R^2\) 与正文不一致，本节不选择其一。门槛是在这批数据观察后得到，独立验证仍待完成。
- **代码**　未定位论文作者实现。该文是相位斜率、沿轨二次项和实际 AIS/GPS 速度同验的直接先例。

## F25 · Liu、Z. Yang、Marino、Gao 与 J. Yang，2021

*PolSAR Ship Detection Based on Neighborhood Polarimetric Covariance Matrix*，DOI `10.1109/TGRS.2020.3022181`。核读作者稿 §II–VI、式 (5)/(7)–(10)、表 I–II 和图 6、14–18。[作者机构题录](https://dspace.stir.ac.uk/handle/1893/31755?mode=full) · [作者稿全文](https://www.storre.stir.ac.uk/retrieve/70149ac8-7198-410f-80a3-6363520d8c0c/3FINAL%20VERSION.pdf)

- 将邻域像素的复极化向量拼成高维向量，一个 3×3 全极化窗对应 27 维。对目标位置及独立近邻背景估计协方差，用 \(z=\operatorname{tr}(\widehat{\Sigma}^{-1}C)\) 白化打分，在 Wishart 假定下推导 Gamma 尾。背景样本数、秩、背景非同质性和计算代价是可比较条件。作者也给降维和加速版本。
- 用真实 RADARSAT‑2 海面驱动嵌入仿真，再用实测数据比较。AIRSAR 例表 II 的 3×3 NPCM_SQ 检出 21、额外 1，传统 PWF 为 20、额外 15。RADARSAT‑2 对象级表 I 同检出 11 时，该 3×3 方法额外 20，降维 NPCM_3D 额外 12，PWF 额外 49。图 14 像素 ROC 和表 I 对象级的首位不同。原始实测包含极化通道和聚类处理，单通道 RD 的增益需要独立测量。
- **代码**　未定位作者公开实现。对于单通道分视输入，采用带收缩的局部复协方差、有相同样本支持的对角项以及保幅随机重相位对照，能检验增益是否来自跨视复互相关。

## 实现核查与 West 对照

- **可复用的独立官方实现**　ESA PhiLab `sarpyx` 固定到 `2aadee306f7a85407330a53d78d5eb75b21fa28d`，已静态读取 `sarpyx/sla/core/meta.py` 的注释和元数据读入、`sarpyx/sla/core/spectrum.py` 中 `frequencyComputation`、`SpectrumComputation`、`SpectrumDeWeighting` 和 `Generation`。实现包含带间隔和带宽检查，沿选择轴做 FFT 及频移，按子视去权重和生成。此工具对应 SLC 分视和基于元数据的坐标选择。F21 的室外对象评价与 F20 的原始 RD 训练污染控制仍需依各论文单独实现。 [固定版本元数据](https://github.com/ESA-PhiLab/sarpyx/blob/2aadee306f7a85407330a53d78d5eb75b21fa28d/sarpyx/sla/core/meta.py#L35-L113) · [固定版本频带参数](https://github.com/ESA-PhiLab/sarpyx/blob/2aadee306f7a85407330a53d78d5eb75b21fa28d/sarpyx/sla/core/spectrum.py#L194-L271) · [FFT 和子视去权重](https://github.com/ESA-PhiLab/sarpyx/blob/2aadee306f7a85407330a53d78d5eb75b21fa28d/sarpyx/sla/core/spectrum.py#L272-L348) · [分视生成](https://github.com/ESA-PhiLab/sarpyx/blob/2aadee306f7a85407330a53d78d5eb75b21fa28d/sarpyx/sla/core/spectrum.py#L408-L510)
- **无需现场速度的第一条实测检验**　外部海面中心仅作初值。先在固定原生几何下、同爆发且与候选隔离的海样本估计 \(\hat f_c(r)\)，保持候选、阈值网格、有效窗和缺测回退一致，对比同窗实际中心、零偏、反号、同支持位移及 F19 的全谱归一化。显式区分中心偏移和窗宽，双程单站标尺在给定 FFT 符号时为 \(\Delta f = -2v_{\mathrm{LOS}}/\lambda\)。外部 RVL 的海面 LOS 或地距定义需随注释确认，再和短窗的频率分辨率、位置误差及校准残差比较。最小结果包含共同支持数、轨道／爆发分层的中心误差以及锁定点的对象召回和额外报警。缺测按原分数回退并单列。
- **现有 West 普通实测举例**　既有 2020 年 8 月 L2 OCN 探针中，207 个被查候选中心有 175 个取得 RVL，98 个具备同规则的 8 km 对照，中心—对照绝对差的分组摘要量级 0.106–0.242 m/s。OCN 的软件版本、天线项和 STD 的适用范围需要核对。F17 的 0.15–0.21 m/s 是额外校准后陆地结果，同量级更适合用作敏感性范围。这次文献核查未据此跑 West 检测，也没有凭中间量宣布达到工程验收点。 [既有 West 实测摘要](../west_ocn_radial_background/RESULT_ZH.md)
- **查到题录、暂未纳入计数**　Renga 与 Moccia 2016 DOI `10.1109/TGRS.2016.2533023` 的对象/背景多普勒谱和亮海响应／方位模糊排除很接近单候选滤波。作者机构只给题录与摘要，本轮未核读全文，先留为优先补读；不能用摘要判断其与 West 方案的具体重合。 [作者机构题名检索](https://www.iris.unina.it/handle/11588/635996) · [期刊 DOI](https://doi.org/10.1109/TGRS.2016.2533023)
