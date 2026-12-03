# RD 筛选文献复核 F44–F50

本组核读 7 篇原始公开全文的信号假设、处理流程与实验结果。代码检查限定在公开的固定提交，无第三方代码运行或论文数值复算。文献中的图像复原、等效视数和场景结构保真，与本项目真实斜距 × 方位多普勒的船舶召回及单位面积误报分开记录。

## F44 MERLIN

Dalsasso、Denis 与 Tupin，IEEE TGRS，2021 在线发表。原文 §§II–V 和附录 A/B。条件为校准后圆对称复高斯散射、实虚分量在已考虑成像系统传递函数之后具备相应独立性。用 SLC 实部预测统计强度，以虚部平方构造无干净标签的损失，或交换两者。该条件允许每个分量内部存在空间相关。合成散斑和实际 TerraSAR-X、机载 SAR 结果支持焦后复值复原。作者指出分开处理会使单分量信噪比降至联合使用时的 1/√2，末端融合部分补回。RD 可比较实虚分支、原幅度和相位扰乱控制，先量化真实 RD 窗的跨分量相关，尤其是强固定散射周边。原文链接的机构仓库提供两个真实产品的推理 notebook 与复数产品读取，固定公开树中未见训练入口。 [正式记录](https://doi.org/10.1109/TGRS.2021.3128621) · [作者全文 §§II–V、附录](https://arxiv.org/html/2110.13148) · [原推理 notebook 固定版本](https://gitlab.telecom-paris.fr/api/v4/projects/ring%2FMERLIN/repository/files/MERLIN-TSX-stripmap-test.ipynb/raw?ref=73efd09945c5a66475e26a3e0501333a9ef7b288)

## F45 Speckle2Void

Molini 等，IEEE TGRS，2021 在线发表。原文 §§III–V。盲点网络从邻域估计后向散射逆 Gamma 先验，并将原中心像元纳入贝叶斯后验以保留观测。真实数据的空间散斑相关需要先白化或扩展盲点。论文图 9 给出同一 TerraSAR-X 例的 ENL 1.28、14.5、88.5，对应原数据训练、白化后训练、论文完整方案，说明相关性处理明显影响焦后去斑效果。作者实现有训练和推理、对数似然、可变盲点及可选强散射像元剔除参数。RD 上可用低成本对照检验候选保留，同时用明确的强固定物控制检验后验保真是否捎带误报。 [期刊记录](https://doi.org/10.1109/TGRS.2021.3065461) · [作者全文 §§III–V](https://arxiv.org/html/2007.02075) · [原实现训练和损失](https://github.com/diegovalsesia/speckle2void/blob/ca4e83e7b8c9880dd12805430d0de2fd9c990f2b/Speckle2Void.py#L310) · [原实现参数说明](https://github.com/diegovalsesia/speckle2void/blob/ca4e83e7b8c9880dd12805430d0de2fd9c990f2b/README.md#L43)

## F46 Exploiting Multi-Temporal Information for Improved Speckle Reduction

Dalsasso、Meraoumia、Denis 与 Tupin，IGARSS 2021。原文 §§2–4。多景配准平均得到低散斑参考，当前影像除以该参考后的比值先经分布和动态范围调节，再由 SAR2SAR 滤波后乘回参考。实验为 Lelystad 的 25 景 Sentinel-1 例，图 1 对比单景复原、加入参考及缺少适当归一化时的结果。RD 可测试历史相干几何下的背景比值，用事前日期，并保留当前原始幅度分支及瞬变散射门限。历史前后时相泄漏及运动散射平均化均会使结论失真。相邻 SAR2SAR 原作可检索，本篇独立比值扩展的作者完整代码未核到。 [正式会议页面](https://igarss2021.com/view_paper.php?PaperNum=4009) · [作者全文 §§2–4](https://arxiv.org/html/2102.00682)

## F47 Deep Learning Based Speckle Filtering for Polarimetric SAR Images

Mestre-Quereda 与 López-Sánchez，IEEE TGRS 2025。原文 §§2–4。双极化 Sentinel-1 的 C2 协方差分量接受联合 DnCNN 处理。训练先用多日期平均构造参考，再以 omnibus 变化检测屏蔽发生变化的像元，降低把地物变化当噪声的风险。在 Munich 的三个均质区中，NL-SAR ENL 较高且有过度平滑，作者方法在 San Francisco 的边缘度量对照保持较好。作者源文件含协方差归一化、模型和测试入口，固定树未见论文整套训练数据生成入口。转换到原生 RD 要求 VV/VH 同步标定及同一空间、时频支撑，不能直接把焦后 C2 像素当作 RD 协方差。 [期刊记录](https://ieeexplore.ieee.org/abstract/document/10857417) · [作者全文 §§2–4](https://arxiv.org/html/2408.15678) · [原协方差预处理](https://github.com/alejandromestrequereda/CNN_PolSAR_Despeckling/blob/b7f7808c0b6d6d968f6475f6c8d1d1f2e88c0832/preprocessing_polsar_data.py) · [原 DnCNN 源文件](https://github.com/alejandromestrequereda/CNN_PolSAR_Despeckling/blob/b7f7808c0b6d6d968f6475f6c8d1d1f2e88c0832/models.py)

## F48 GNLM

Vitale 等，IEEE TGRS 2019。原文 §§III–V。光学图指导相似 patch 权重，SAR 统计距离先剔除不可信邻块，实际平均只使用 SAR 值。图 7 演示门限全开产生明显假结构，门限过严则抑制去斑能力。T-SAR 与 COSMO 实验分开报告 ENL 和细节，由此可构造“无指导、指导无否决、指导带否决”的固定预算对照。用于 RD 时可让同采集焦后图只给候选相似性，要求 RD 自身支持后才融合。官方项目含 MATLAB 入口和底层加速接口，已读带 `th_sar` 参数的实现。 [期刊记录](https://doi.org/10.1109/TGRS.2019.2906412) · [作者全文 §§III–V](https://arxiv.org/html/1811.11872) · [作者项目](https://grip-unina.github.io/GNLM/) · [原 MATLAB 入口](https://github.com/grip-unina/GNLM/blob/a29009cb95f2827751b8aacda1a7adba68d7846a/matlab/guidedNLMeans.m)

## F49 SAR Image Despeckling Algorithms Using Stochastic Distances and Nonlocal Means

核到 Torres 等作者公开稿，arXiv 2013，未将相近题名的 PolSAR 期刊文认作同一成果。原文 §§II–V。用 Gamma 强度模型及随机距离检验邻域样本一致性，只让通过拟合优度比较的邻块进入估计，原文比较两种 patch 设定、以及边缘和齐质区均值与方差。分布检验依赖实测多普勒窗的背景支撑，RD 下应先在无已知目标的同距离带核查适用性。可将检验接在固定背景滤波器前作为轻量否决，另保留不作统计同质性裁剪的对照。未核到该确切题名对应的作者实现。 [作者全文 §§II–V](https://arxiv.org/html/1308.4338)

## F50 SAR Images Despeckling Using Subaperture Decomposition and Non-Local Low-Rank Tensor Approximation

Remote Sensing 2025。原文 §§2–5。按方位频带将已成像数据分解成子孔径图像，把共性结构作为低秩三维张量，结合非局部相似块和边缘正则去斑。图 11 与表 3 职责清楚，逐步消融子孔径拆分、非局部去噪和边缘正则。论文讨论子孔径越窄时分辨率损失，迭代加深也可能损失细节，使用 ENL、复原与边缘质量评价。RD 可用低秩背景、残差、原幅度并排检验短时船回波和固定设施响应，保留相同有效频带与孔径。数据声明给 ESA 官方获取入口，全文未找到作者可以直接读取的实现。 [期刊原文 §§2–5、数据声明](https://www.mdpi.com/2072-4292/17/15/2716)

## RD 验证边界

先在共有的有效带宽与水域支撑内分开测原幅度、滤波结果、滤波残差。同期独立参照覆盖内记录船舶保留与定位偏差，统计强固定设施通过率，并将参照稀疏范围的报警记为未关联。ENL、平滑程度和结构保真可以用于解释变化，同时单独报告实际 RD 的检测结果与噪声条件。
