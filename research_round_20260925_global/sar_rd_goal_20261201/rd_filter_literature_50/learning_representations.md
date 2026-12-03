# RD 筛选文献复核 F26–F37

## 阅读及代码核验口径

本组核读 12 篇原始论文的公开方法与结果。F28 按会议原文 PDF 分页核读，F31 按作者上传的全文核读，其余使用期刊正文或作者全文。会议或期刊状态、源码归属和源码可读性逐条记录。带提交号的代码链接指向本次核读的版本。本轮未运行第三方代码、训练模型或复算论文数值。研究对象是同一成像链中的**斜距 × 方位多普勒**。以下焦后 GRD/SLC、逆生成距离压缩数据、原生斜距 × 多普勒分开解释。

## F26–F31 检测与验证

### F26 SARDet-100K / MSFA

NeurIPS 2024。原文 §§3–5 比较图像预训练、光学遥感检测过渡和 SAR 微调，并在固定检测器下比较输入滤波。数据合并为 116,598 图、245,653 实例、六类。小波散射是所试输入滤波中表现最好的，拼接多个滤波没有进一步显著收益。对 RD 可先保留相同的原始幅度通道，单加一个局部纹理或梯度通道，在等预算下辨别收益。论文的相似性和检测结果覆盖光学到焦后 SAR。已核对作者仓库固定版本 SSDD 小波配置和模型数据流水线实例。 [会议记录](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e7eb8128eb26eafbe901348df1dbacdc-Abstract-Conference.html) · [作者全文 §§3–5](https://arxiv.org/html/2403.06534v3) · [原实现配置](https://github.com/zcablii/SARDet_100K/blob/b289569419dd47a57240a46666fe2a69227f29f4/MSFA/local_configs/SSDD/ssdd_frcnn_van_b_sar_wavelet.py)

### F27 xView3-SAR

NeurIPS 2022 数据集与基准。原文 §§3–4 说明 AIS 时间相关、SAR 图像人工核查、标注置信等级和全景、近岸分项。基准计分对象含人工标注或高置信 AIS 关联的人造海上目标，需再使用对象类型。官方 `score` 默认 200 m 位置容差及 2 km 近岸范围，并有低置信先匹配路径。可借鉴单独报告岸边、固定设施、独立参考不足的区域和未关联报警。项目自己测得的匹配半径及已核验水域仍须明示。 [作者全文 §§3–4](https://arxiv.org/html/2206.00897) · [原参考评分代码](https://github.com/DIUx-xView/xview3-reference/blob/5ea1034e826f2f335810ff976bf521291ff95a75/reference/metric.py#L396)

### F28 SARFish

WACV Workshop 2024。原文 §§3–5 提供对应同一景的 Sentinel-1 IW SLC 与 GRD，SLC 含 VV/VH 复值及三子条带。标签沿用 xView3，并通过场景定位转换到 SLC，论文说明不同产品和子条带的标注及评分匹配。作者脚注给出参考仓库，核读其中 `score`、200 m 默认容差及岸线分项。这个数据源可用于检验同采集复值/强度表征，以及标签投影的误差。复值样本经过方位聚焦，原始 RD 的独立证据仍需实际回波和外部参照。 [会议全文 §§3–5](https://openaccess.thecvf.com/content/WACV2024W/CDL/papers/Luckett_The_SARFish_Dataset_and_Challenge_WACVW_2024_paper.pdf) · [作者参考实现](https://github.com/RitwikGupta/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/SARFish_metric.py#L732)

### F29 RSAR

CVPR 2025。原文 §§3–5 以单位圆约束处理旋转框角度周期与边界不连续。数据由多源 SAR 重整、去重和补正，区分弱监督训练标注与人工旋转框评估，覆盖约 9.58 万图及六类。方法比较覆盖多个旋转检测框架及更严格的定位门槛。RD 只能借鉴周期变量编码与角度反例的测试原则。RD 图上的候选斜率须保留轴单位和观测几何，焦后框方向不能充作船首向标签。已看作者 UCR 配置入口，未执行检测。 [会议全文](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_RSAR_Restricted_State_Angle_Resolver_and_Rotated_SAR_Benchmark_CVPR_2025_paper.pdf) · [作者全文 §§3–5](https://arxiv.org/html/2501.04440) · [原实现 UCR 配置](https://github.com/zhasion/RSAR/blob/6594e685de1e592bd66bff5451763380d0d36c53/configs/h2rbox_v2/h2rbox_v2-le90_r50_fpn-1x_dota_ucr_2d.py)

### F30 CORE-Net

Sensors 2026。原文 §§3–4 把方向特征、角度回归和样本质量处理分到 RCFP、PCR Head、OAREU、UARS。固定 YOLOv8-OBB 的 RSDD-SAR 消融中，三个被消融模块合用，近岸 AP50/AP50:95 从 0.7811/0.5096 到 0.8087/0.5353。近岸与离岸各自报告，支持把复杂固定环境设为独立分层。论文说明其数据缺乏像素级船体掩膜，正文结果不能据此评价船体轮廓。已核对文中代码声明、作者仓库模型配置及模块源文件。 [期刊全文 §§3–4](https://www.mdpi.com/1424-8220/26/12/3707) · [原模型配置](https://github.com/yongqi011210/CORE-Net/blob/684db131a7a202e73438e5af33b3755987edbcbd/CORE-Net/Model.yaml) · [原模块源文件](https://github.com/yongqi011210/CORE-Net/blob/684db131a7a202e73438e5af33b3755987edbcbd/CORE-Net/ultralytics/nn/modules/block.py)

### F31 YOLO-RC

IEEE JSTARS 2024。原文 §§III–IV 的 AGGFE 利用距离和方位方向的幅度梯度差异，LRFP 用大感受野覆盖长条状回波，RCShip 报告 F1 83.78%、AP 84.09%。RCShip 中的回波通过 Sentinel-1 SLC 逆 Chirp Scaling 后重新距离匹配滤波构成，方位轴还在慢时间。它为轴向不对称滤波提供最接近本项目的设计先例。借鉴时应将真实方位多普勒、等距转轴及频带错配都纳入对照。可读仓库明确采用轻量化改版，已核读其中实际 AGGFE 配置及 YOLOv7 源文件。论文作者控制该仓库的关系未独立核实。 [期刊记录](https://doi.org/10.1109/JSTARS.2024.3478390) · [作者上传全文 §§III–IV](https://www.researchgate.net/publication/384848963_YOLO-RC_SAR_Ship_Detection_Guided_by_Characteristics_of_Range-Compressed_Domain) · [公开改版配置](https://github.com/veastwa/YOLO-RC/blob/12d043f44639b074f4d0d98277d54097781a6bf4/cfg/training/yolo-rc.yaml)

## F32–F37 表征与结构

### F32 SAR-JEPA

ISPRS JPRS 2024。原文 §§3–4 用局部掩蔽、多尺度窗上的区域均值比梯度和固定目标分支做自监督。论文给出可比掩蔽目标分支控制，如 FUSAR-Ship 40-shot 线性探针上像素 MIM 对照 84.0%，SAR-JEPA 85.2%。这个船舶识别例的增益有限，值得做本项目少量样本可重复的区域均值比对照。作者实现检查到多尺度特征目标后进入遮蔽位置损失。 [期刊全文](https://doi.org/10.1016/j.isprsjprs.2024.09.013) · [作者方法和消融全文](https://arxiv.org/html/2311.15153) · [原实现目标损失](https://github.com/waterdisappear/SAR-JEPA/blob/1f17f9007481c563653066c0c49dbd55c0846298/Pretraining/models_lomar.py#L473)

### F33 SARATR-X

IEEE Transactions on Image Processing 2025。原文 §§III–V 比较 HiViT 与 ViT、ImageNet 后做 SAR 自监督的两阶段初始化、低通、HOG、深层、SAR-HOG 与区域梯度比目标。分类线性探针及检测实验支持先把骨干、初始化和目标信号分开评估。焦后数据下强散射区的散斑干扰，为 RD 上添加区域对比的假设提供参照，RD 噪声结构尚待实测。已核读作者检测版本 HiViT 特征路径。 [期刊记录](https://ieeexplore.ieee.org/document/10856784) · [作者全文 §§III–V](https://arxiv.org/html/2405.09365) · [原检测骨干](https://github.com/waterdisappear/SARATR-X/blob/8f110555e32e5777034c5ab6729d23bcf9741936/detection/models/models_hivit.py#L238)

### F34 FG-MAE

IEEE JSTARS，2024 在线发表。原文 §§III、V 使用 Sentinel-1 双通道 HOG 作为遮蔽预测目标。BigEarthNet 线性 mAP 从原 MAE 的 70.4 到 72.3，微调 mAP 从 81.3 到 82.7。EuroSAT-SAR 中海与湖这一类未随模型变化，光学与 SAR 的基准配对也只有粗略年份约束。可优先评估固定局部梯度，后验有益时再将它用于自监督。核读作者实现的 HOG 算子和遮蔽损失。 [期刊记录](https://doi.org/10.1109/JSTARS.2024.3493237) · [作者全文 §§III–V](https://arxiv.org/html/2310.18653) · [原实现 HOG 和损失](https://github.com/zhu-xlab/FGMAE/blob/97eb9d50d0edacf14c35a94af6548cae6f2efd8f/src/pretrain_ssl/models/mae/models_mae.py#L353)

### F35 SARMAE

CVPR 2026。原文 §§3–4 的 SARE 向 SAR 输入加受控噪声并复原结构，SARC 对齐配对光学图的语义特征。SAR-1M 内部比较统一使用 ViT-B/300 epoch，表 5 的 SSDD 列从仅含噪声分支的 64.40 到含两分支的 68.10，同时数据组合从仅 SAR 变配对 SAR/光学，两部分的作用应连同数据变化解释。已核读作者 `sar_noise.py` Gamma 扰动以及模型入口含 noisy/clean 两输入。可先做固定强度扰动检验稳定性，真实 RD 的配对目标不应由光学表征直接替代。 [会议全文](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_SARMAE_Masked_Autoencoder_for_SAR_Representation_Learning_CVPR_2026_paper.pdf) · [作者全文 §§3–4](https://arxiv.org/html/2512.16635) · [原扰动实现](https://github.com/MiliLab/SARMAE/blob/c657755e713a861c6056500b5655dccd45952e28/SARMAE_Pretrain/util/sar_noise.py) · [原模型实现](https://github.com/MiliLab/SARMAE/blob/c657755e713a861c6056500b5655dccd45952e28/SARMAE_Pretrain/models/models_mae.py#L281)

### F36 SAMBA

核到作者 arXiv v2 预印本。原文 §§III–IV 用双向 Mamba、散射引导三层掩蔽及 SpatialMix。船舶 SSDD 表 IV 报告 71.3 mAP、85.6 AP75，表中 SUMMIT 对应 70.4、86.3。结果是焦后 SAR 的指标混合变化，比较数据和训练条件仍要逐项对齐。对本项目可以比较同输入、相同计算预算的 CNN 与沿多普勒方向顺序建模。作者链接存在，核到固定公开树仅含 README、许可证和忽略配置，当前未获得可执行作者源码。 [作者全文 §§III–IV](https://arxiv.org/html/2606.31668) · [作者仓库所核版本](https://github.com/mynswkk/SAMBA/tree/eadbf06fcef94ca7106c182435e9a5d1b12365ae)

### F37 CV-YOLO

Remote Sensing 2025。原文 §§2–3 构建单极化 SLC 的复值卷积、归一化及旋转框识别，并讨论复值增强。表 3 的同结构对照里，未增强 CVBase 的 AP50、AP50:95 较 YOLOBase 高约 4、0.7 个百分点，但召回低约 3.8 个百分点，且参数及 FLOPs 分别约为对照的二倍和四倍。论文数据声明限制 CSRSDD 发布，未核到作者可读源码。RD 若使用复值，宜同时做参数/计算量匹配以及相位扰乱控制，检验相位是否在同一采集链和充分校准下提供信息。 [期刊全文、表 3 和数据可用性声明](https://www.mdpi.com/2072-4292/17/8/1478)

## 建议先测的筛选机制

1. **固定归一化和方向响应。** 同一候选范围先比较原幅度与单加局部区域均值比、轴向梯度或小波散射。分别对比方向交换、等尺寸无方向滤波和频移，避免把额外感受野误解为多普勒证据。依据 F26、F31、F32、F34。
2. **同一采集几何配对。** 在真实 RD 和原产品已聚焦输出都能投影到的公共支撑区内锁定候选，再用低成本描述符和现有基线对照。船和固定设施的独立参照分开，参考不全区域报告未关联报警，不外推出错误率。依据 F27、F28、F30。
3. **学习结构留作后续等预算对照。** 优先检验局部方向对比是否跨日期保留有用信息。达到基本可重复性后，才比较小 CNN、沿多普勒方向的状态空间模型，以及可校准的复值特征。依据 F32–F37。

