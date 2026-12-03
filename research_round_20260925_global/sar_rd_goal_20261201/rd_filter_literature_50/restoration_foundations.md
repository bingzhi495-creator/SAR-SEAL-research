# F38–F43 去斑统计、非局部权重与相位保护

逐篇检查公开全文的方法、有关公式与实验结果，并按源码实际可读性登记。读入作者档案仅用于核对，未运行第三方实现。测试报告的图像质量、相位误差及算时各自保留原任务口径。

## F38 PPB · Deledalle、Denis、Tupin，2009

全文第 II–IV 节从加权极大似然出发，用斑点模型下的图块相似性替代高斯欧氏距离；迭代时将上一步估计带入相似性权重。第 V 节及表 I 同时比较已知白噪声、已知视数的乘性斑点和真实图像，区分不迭代与多次迭代。作者在真实图上对结构和噪声抑制做视觉比较；它没有检测阈和整海对象误报。对 RD 可借用分布匹配的背景挑选，重复相似并不能验证相似的亮目标属于杂波。[作者全文](https://www.charles-deledalle.fr/pages/files/articleTIP2009.pdf) · [发表 DOI](https://doi.org/10.1109/TIP.2009.2029593)

已读作者公开 PPB 乘性斑点版本 `ppbNakagami130517.zip` 的 `ppbNakagami/ppb_nakagami.m`。第 57–71 行给分位数校准，第 122–135 行调用平台对应的 MEX，第 179–204 行计算 Nakagami 相似性分位。该档案提供 MATLAB 控制代码和编译实现，未取得其中 MEX 的 C++ 源码。档案 SHA‑256 为 `ae86675e5b3dfdaae529d82a88222e90b0f4ceccc3cb19df7a1006c9eebf0066`。[作者软件页](https://www.charles-deledalle.fr/pages/ppb.php)

## F39 NL-SAR · Deledalle 等，2015

全文第 II–IV 节先在协方差模型下较稳健估计图块相似，再以原分辨率样本作加权似然，最后按局部偏差与等效视数选取不同图块／平滑尺度。式 (15) 在亮目标可能扩散到背景时，重新混入原观测以保护点。第 V 节的模拟重复结构、点目标、相关散斑和机载多通道图分开评估。第 V-B 节比较说明背景降噪和点状结构保持都需测。对本项目最直接是单列保护区与目标掉点，不将纯背景的 ENL 当成船身份收益。[作者全文](https://perso.telecom-paristech.fr/tupin/PUB/nl_sar.pdf) · [发表 DOI](https://doi.org/10.1109/TGRS.2014.2352555)

已读作者 NL-SAR v0.9，档案目录标识 `6a60bd5881e5`，核对 `algos/nlsar/getweights.c` 第 139–140 行重新分配自身权重、`nlsar.c` 的 `compute_alpha` 及第 412–417 行局部修正，以及 `sarsim_glrwishart.c` 的 Wishart GLR 接口。版本包含后续的对角加载调整。研究包不包含源代码副本。[作者软件页](https://www.charles-deledalle.fr/pages/nlsar.php) · [固定版本源码](https://bitbucket.org/charles_deledalle/nlsar/src/v0.9/algos/nlsar/)

## F40 MuLoG · Deledalle、Denis、Tabti、Tupin，2017

全文第 III–IV 节先建立斑点观测的似然，再把多通道协方差映到实值对数分量，按通道去噪和迭代的数据项校正，回到合法协方差。第 V 节分别做仿真、SAR 强度与真实多通道图；p. 11 的讨论指出，普通同态处理可能过度平滑亮目标，并留下暗斑。文末表 I 单列处理耗时。这里能借用的是具有边界的多通道归一化和还原前检查，不能从聚焦协方差去斑推定原生 RD 误报会下降。[作者全文](https://www.charles-deledalle.fr/pages/files/mulog_high_quality_version.pdf) · [作者算法与版本页](https://www.charles-deledalle.fr/pages/mulog.php)

已读作者所链接的 Python v0.0.4 的 `mulog_algorithm.py` 第 120、153–155、212、217 行，核对协方差与对数通道变换、似然近端项和逆变换；另读 `pnp_admm.py` 第 54 行起及 `prox.py` 第 200 行起。它是后续维护版本，作者说明含对 2017 实现的更新。源码档案 SHA‑256 为 `3b8dc1d5c43635e558e830e19831e48ae91079a6f90a60072fb51882cd858b1e`。[版本源码](https://pypi.org/project/mulog/0.0.4/)

## F41 SAR2SAR · Dalsasso、Denis、Tupin，2021

全文第 III–IV 节将 Noise2Noise 改成斑点统计适用的损失，在对数域做残差估计。真实重访训练先处理变化，以免把地物差异学成噪声。第 V 节表 I 单列合成斑点的有参考结果，表 II 记录实际残余斑点统计，图 6 比较变化处理与预训练。参考变化仍会影响恢复，文中读法适于同一地点的稳定区域；开阔海况、船位、方位时钟变化必须单独检验。[作者全文](https://arxiv.org/pdf/2006.15037v3) · [发表 DOI](https://doi.org/10.1109/JSTARS.2021.3071864)

已读官方固定提交的单视与 GRD 测试 notebooks，确认它们把振幅切片送入推理包并有默认步长选择；原始训练入口本轮未取得。另静态阅读课题组公开的后续推理包第 28、62、98、114–145 行，核对加载模型、逐片拼接与幅度恢复。该推理代码检视不等价于复跑论文训练。[官方固定单视流程](https://gitlab.telecom-paris.fr/ring/sar2sar/-/blob/ca3c783333cbe072743f0b8060b5f168b9f0db11/SAR2SAR_Single_Look_test.ipynb) · [后续推理代码](https://github.com/hi-paris/deepdespeckling/blob/b9bf54a013933a8dbfa63d5e02cd5b0a7acd7efc/deepdespeckling/sar2sar/sar2sar_denoiser.py#L62)

## F42 CNN-NLM · Cozzolino 等，2020

全文第 3 节保留非局部加权平均这个透明确切输出，CNN 只产生 25×25 个归一化权重。比较局部 CNN 与采用可微近邻层的 CNN，第 4–5 节分别用合成参考、真实 SAR、ENL 和比值结构检查。表 5 的 ENL 做得好，表 6 及图 12 在真实图上仍显示地物泄漏。作者把部分现象联系到训练参考的季节变化。对原生 RD 可把“估计背景权重”限定在保护区外，做相同容量的权重置换对照，保持候选原幅度可读。[全文与 DOI](https://doi.org/10.3390/rs12061006)

已读作者 Cozzolino 公开固定版本的 `models/NlmCNN.py` 第 10–64、91–112 行和 `experiment_nlmcnn.py` 第 31–45 行，核对对数特征、非负归一化权重、原强度域图块乘加及损失。仓库许可证限制用途，仅作核读，本项目滤波源码独立实现。[权重与输出代码](https://github.com/davin11/CNN-NLM/blob/148ae8861b9e7178eb8fe7afb02b99864e4cfc16/models/NlmCNN.py#L33) · [训练目标](https://github.com/davin11/CNN-NLM/blob/148ae8861b9e7178eb8fe7afb02b99864e4cfc16/experiment_nlmcnn.py#L31)

## F43 偏置补偿非局部相位滤波 · Sica 等，2018

全文第 3 节以可估计常量相位偏移扩展相似图块集合。Algorithm 1 对局部功率谱作门控，仅当中高频出现明显的主峰时启用补偿。第 4 节分别比较有斜率的模拟干涉图和实际 TanDEM-X；第 5 节说明相位梯度中等时，额外偏移估计可以增加误差，高相干情形下改进亦不明显。对本项目可作“只有背景频率读数明确、变化幅度超出不确定度时才加校正”的结构参照。干涉相位梯度的物理对象和单次 RD 的径向多普勒原点应分别估计。[DLR 全文](https://elib.dlr.de/121489/1/remotesensing-10-01359.pdf) · [发表 DOI](https://doi.org/10.3390/rs10091359)

正文公告的实验可执行程序在旧作者下载页，实测该页 HTTP 404。未核实本方法原始代码，现有作者的 InSAR-BM3D 实现不能作为同一方法证据。[原公告地址](https://www.grip.unina.it/web-download.html)
