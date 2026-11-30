# SAR 与 RD 配对和迁移的文献与数据证据

检索日期 2026-11-30（北京时间）。本表为定向综述。范围覆盖公开原始实测、同源多阶段数据、距压重建、成像前船舶检测、聚焦和多普勒融合、独立海面 RD、配对蒸馏与无配对对齐。优先 2023–2026，同时追溯必要的经典工作。本文献矩阵每个 ID 只列一次，同一 arXiv 条目采用最新可核版本。没有使用商业索引全量导出，平台搜索没有稳定总命中数，因此不给出 PRISMA 计数和“无任何先例”结论。文献效果沿作者各自数据与评价，不据此做统一排名。

| 概念块 | 检索词与术语区分 |
| --- | --- |
| 成像状态 | `"range-compressed"`, `"azimuth Doppler"`, `SAR raw echo`, `phase history`, `SLC`, `RCMC`, `inverse chirp scaling`, `距压域`, `方位多普勒`, `零多普勒` |
| 主任务 | `ship OR vessel`, `detection OR segmentation`, `defocused`, `refocusing`, `instance masks`, `舰船检测`, `运动失焦` |
| 迁移 | `"cross-level representation"`, `"cross-modal distillation"`, `paired`, `low-label`, `few-shot`, `self-supervised`, `alignment`, `teacher-student` |
| 独立 RD | `maritime range-Doppler`, `coastal radar`, `AIS`, `CPI`, `passive radar`, `海面雷达`, `回波簇` |

用于发现和交叉检查的查询包括 `SAR range Doppler domain complex ship target FM DETR RCShip OpenSAR-Insight range compressed ship Sentinel-1 raw paired`、`SAR unfocused paired distillation Sentinel-1 raw echo image ship detector intermediate student teacher phase deep learning same acquisition dataset 2026`、`SAR phase history focused image distillation paired domain learning SAR image formation signal domain target recognition cross-domain reconstruction 111117`、`SAR ship detect unprocessed range Doppler domain raw data DLR direct SAR signal detection unfocused ship WZG 2026 Doppler`、`Maya4 openSAR Insight Sentinel-1 paired dataset huggingface Raw RC RCMC azimuth pretrained OSP 960`、`range doppler image maritime vessel dataset MTDSP DAMD Net ship classification KuRALS PD STREAM 2026`。再按标题、DOI、数据卡复核。检索还回看既有[RD 项目记录](../RANGE_DOPPLER_TRANSFER_SCOPE_20261109.md)所链接的真实实测和协议。部分 IEEE/数据入口需要浏览器验证或登录，优先用机构存档、作者公开全文及官方卡核实。以论文摘要或项目页核实的条目标明证据层级。数据未重新下载。

## 方法和证据矩阵

| 级别 | 论文 | 输入、输出和证据边界 |
| --- | --- | --- |
| 基础 | ESA Sentinel-1 Processing/Products，官方文档 | SLC 幅相、GRD 检波多视、L0 包与 TOPS 模式参考。按数据实际阶段标定。[处理链](https://sentiwiki.copernicus.eu/web/s1-processing) · [产品](https://sentiwiki.copernicus.eu/web/s1-products) |
| 基础 | Doerry, *Determining the Axes of a Range-Doppler Image*, 2025，Sandia 技术报告 | 解释 RD 图坐标与平台、几何和处理条件的关系。[报告](https://www.sandia.gov/research/publications/details/determining-the-axes-of-a-range-doppler-image-2025-02-28/) |
| 直接 | Joshi、Baumgartner、da Silva、Krieger，*Range-Doppler Based CFAR Ship Detection with Automatic Training Data Selection*，2019 | 实测 F-SAR 距压短 CPI 的 RD 海上船舶候选，训练区选择 CFAR。可作传统 RD 检出 baseline。[机构原文](https://elib.dlr.de/127354/) · [DOI](https://doi.org/10.3390/rs11111270) |
| 直接 | Loran、da Silva、Joshi 等，*Ship Detection Based on Faster R-CNN Using Range-Compressed Airborne Radar Data*，GRSL 2023 卷（2022 early access） | 同一实测机载 X 波段 RC 的慢时间及 Doppler 两个检测器。短 CPI 机载协议，其结果不等同星载长孔径 RD。[原文](https://elib.dlr.de/189078/) |
| 直接 | Leng 等，2023 TGRS，原始回波统计检测 | 原始复数域直接探测的统计先例，论文记录与对照方法相关。此处不引用作者性能或数据可得性。[DOI](https://doi.org/10.1109/TGRS.2023.3271905) |
| 直接 | Zhou 等，*D-MFPN*，2023 | GF-3 SLC 的图像特征与运动相关 Doppler 中心/调频率组合，评价失焦船检测，输出框。[原文](https://doi.org/10.3390/rs15030626) |
| 直接 | Tan 等，*RCShip*，2024 GRSL | 距压重建基准。通过复杂 SLC 逆处理形成 RC，一部分训练背景和船目标经合成，作者下载须按研究许可。[论文](https://doi.org/10.1109/LGRS.2024.3366749) · [数据](https://radars.ac.cn/web/data/getData?newsColumnId=957d0380-8828-41a0-b23f-a837cf0560c4&pageType=en) |
| 直接 | De Sousa 等，2024 JSTARS 原始 SAR 船检测 | 模拟及实测 Sentinel-1 L0。复数 I/Q 深度模型和二值检测图支持定位，独立 hull 标注未核实。[论文](https://doi.org/10.1109/JSTARS.2024.3399021) · [作者 ESA 报告](https://lps25.esa.int/lps25-presentations/presentations/151/_151.pdf) |
| 直接 | *Incept-TextCNN*，2024 GRSL | 距压数据汇聚至一维距离方向并检测距离单元，可作粗支撑而非轮廓或二维 RD baseline。[论文](https://doi.org/10.1109/LGRS.2024.3351745) |
| 直接 | *Lightweight Ship Detection Network for SAR Range-Compressed Domain*，2024 | FastRCDet，距压 r×η 的轻量检测对照。[原文](https://doi.org/10.3390/rs16173284) |
| 直接 | Tian、Lv、Xue、Wu、Liu，*Multi-Domain Joint SAR Ship Detection*，2024 | Sentinel-1 SLC 方位 STFT，并用复数信息支持时频检测与定位。论文区域集中在 Santos 港，数据源为 SLC。[原文](https://doi.org/10.3390/rs16193555) |
| 直接 | Joshi、Baumgartner，*Ship Size and Heading Angle Estimation in Range-Doppler Domain and in Focused SAR/ISAR Images*，EUSAR 2024 | 同源真实机载观测中比较 RD 和聚焦图对物理量的估计。使用了附加观测，与低标注独立检出是不同评价。[原文](https://elib.dlr.de/202619/) |
| 直接 | Liu 等，2019 SAR 图中运动船 ISAR 重聚焦 | 利用 SLC 的条件式逆 RDA 和重新聚焦。SLC 逆处理有先例，输出受模型、频带和场景运动条件约束。[原文](https://www.mdpi.com/1424-8220/19/5/1154) |
| 直接 | Su 等，*ST-IIDF*，2025 | 星载回波先筛距压候选，再局部聚焦和空间检测。应纳入“先成像后判读”比较。[原文](https://doi.org/10.3390/rs17152545) |
| 直接 | Kresse 等，*Ship Detection Directly on Raw SAR Data*，2025 预印本 | Sentinel-1 SM 原始与 IW 距压输入、SLC 定位标签及近岸/模式限制。属于早期检测线，独立数据及预印本状态分开核查。[预印本](https://arxiv.org/abs/2508.10712) |
| 相邻 | Dong、Song，*SAR target augmentation and recognition via cross-domain reconstruction*，2025 Pattern Recognition 159:111117 | 复数谱随机滤波与相干重成像，少标注识别。可作模拟增广参考，不能作实测 RD 配对证据。[作者论文](https://doi.org/10.1016/j.patcog.2024.111117) |
| 直接 | Tan、Leng、Xiong、Ji、Kuang，*Self-supervised Reinforcement Learning for Ship Detection in SAR Range-compressed Domain*，2026 卷，2025 在线 | 距压复数幅相与统计奖励。建议用于“增加复数信息”与“图像教师知识”的归因分离。[原文](https://radars.ac.cn/en/article/doi/10.12000/JR25185) |
| 直接 | Qiang 等，*Physics-Driven Multi-Modal Fusion for SAR Ship Detection Under Motion Defocusing*，2026 | 图像候选用于信号窗口回溯，时频与距离瞬时 Doppler 辅助框检测。§4.2 模拟比较与 §4.3 高分三号 FAIR-CSAR SLC 实测验证分别报告。[原文](https://www.mdpi.com/2072-4292/18/8/1166) |
| 直接 | Del Prete、Daga、Leonard、Channing、Longépé，*Maya4*，EUSAR 2026 | 约 2 TB Sentinel-1 SM 公开多级复数数据，明确跨级表征应用。数据描述与处理链成立，船体标注未核实。[论文](https://elib.dlr.de/227503/) · [存储桶](https://huggingface.co/buckets/ESA-philab/Maya4) |
| 直接 | *StreamAZ: Line-by-Line SAR Focusing with State Space Models*，2026，arXiv:2605.10340v2 | Maya4 多阶段训练与师生压缩，重点输出聚焦图。下游在聚焦结果上用 CFAR 船舶检测示范。[v2 全文](https://arxiv.org/html/2605.10340v2) |
| 直接 | *FM-DETR*，2026 | RCShip 同一重建基准上用频域与形态特征做检测。测试来自独立真实 SLC 场景的反向处理。[论文 §2.1](https://www.mdpi.com/2072-4292/18/21/3669) |
| 直接补查 | Yang 等，2026 JSTARS，WORCship-1.0 | 实测星载距压筛选区域、局部聚焦和下游检测的强近邻。出版社访问验证受限，公开下载及独立评分未核，不能作为可执行 benchmark 承诺。[论文页](https://ieeexplore.ieee.org/document/11355858) |
| 相邻方法 | Gupta、Hoffman、Malik，*Cross Modal Distillation for Supervision Transfer*，CVPR 2016 | 大量有标签源输入映射到少标注配对输入，机制几乎直接对应候选级蒸馏。原应用是 RGB→深度/光流。[原文](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Gupta_Cross_Modal_Distillation_CVPR_2016_paper.html) |
| 相邻方法 | Andrew 等 ICML 2013，Deep CCA；López-Paz 等 ICLR 2016，Generalized Distillation | Paired shared space 与训练期特权信息的基础先例，用于约束方法新颖性措辞。[Deep CCA](https://proceedings.mlr.press/v28/andrew13.html) · [广义蒸馏](https://arxiv.org/abs/1511.03643) |
| 相邻方法 | Qian 等，2026 IEEE SPL，跨视图与跨模态雷达表征 | 同时考虑距离–角度、距离–多普勒、角度–多普勒及图像，共嵌入与低标签对象检测先例。道路 FMCW 不跨等到 SAR。作者全文入口有间歇超时，需复审协议。[DOI](https://doi.org/10.1109/LSP.2026.3653684) |
| 相邻方法 | Guo、Wang、Zhan、Sun、Zhang，*Physics-driven adaptive gradient reversal for cross-sensor SAR ship detection*，2026 | 用物理散射提示对齐 HRSID、SSDD、AIR-SARShip 等聚焦图数据。直接限制泛称的“物理引导域对齐”创新，不能推出未聚焦 RD 效益。[出版页](https://www.sciencedirect.com/science/article/pii/S0031320326015578) |
| 相邻方法 | Zhao 等 ICML 2019、Johansson 等 AISTATS 2019 | 条件分布不同或映射非可逆时，仅使域不可区分不足以保证迁移。支持在对齐中保留任务可观测性和良好对照。[Zhao](https://proceedings.mlr.press/v97/zhao19a.html) · [Johansson](https://proceedings.mlr.press/v89/johansson19a.html) |
| 相邻方法 | Moriakov、Adler、Teuwen，ICLR 2020，CycleGAN 不可辨识性 | 无配对循环翻译可能存在多解。与本项目的丢相位反例为不同层次的限制。[论文](https://arxiv.org/abs/2001.09061) |
| 独立海面 RD | Zhang、Wang、Wu，船载地波雷达改进 Mask R-CNN | 实测 RD 回波区域实例分割与 AIS 核验已有发表。独立 hull 标签及公开下载未核。[原文](https://www.ams-journal.org.cn/website/cn/article/doi/10.12362/j.issn.1671-6647.20231226001) |
| 独立海面 RD | Wen 等，*DAMD-Net*，2026 | 多尺度、轴向注意力，仿真加实测 RD，少标注识别，主要输出类别。[原文](https://www.mdpi.com/2072-4292/18/20/3509) |
| 独立海面 RD | Akhtar、Norheim-Næss，船长和速度估计 | 真实 RD 序列加可选视角，任务为回归。可用于讨论可观测条件，不能用单帧同轴代替。[FFI](https://www.ffi.no/en/publications-archive/ship-length-and-velocity-estimation-using-range-doppler-maps-and-neural-networks) |

## 数据入口与入场限制

| 资源 | 可核实用途 | 当前限制 |
| --- | --- | --- |
| [OpenSAR Insight](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset) | Sentinel-1 IW 15 景，发布四级同景裁片及船框/点。既有项目已读回一对正例 | 数据卡提示部分极小框、误配风险。公布的地理共域不等于逐样点配准，测试仅三景。 |
| [Maya4](https://elib.dlr.de/227503/) | 公开多级 S1 Stripmap 分块阵列及代码，先做处理链/对齐 | 不作为带 hull 真值的检测基准。S1 SM→IW 还有模式差异。 |
| [Copernicus Sentinel-1](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1) · [ASF burst 样本](https://sentinel1-burst-documentation.asf.alaska.edu/) | L0/SLC 产品和准确子波束、轨道和注释关联 | 部分档案须用正规账户下载。公开原始与可用配对标签是两个条件。 |
| [RCShip](https://doi.org/10.1109/LGRS.2024.3366749) · [FM-DETR](https://doi.org/10.3390/rs18213669) | 距压重建数据上的框对照 | RC 不等于直接测得 RD，按真实源/仿真源隔离。 |
| [FAIR-CSAR](https://doi.org/10.57760/sciencedb.radars.00019) · [SARFish](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish) | GF-3 复数 SLC 和检测标注，或 S1 同景 SLC/GRD 船位置等属性 | 没有确认提供 L0/RD 船体轮廓。SARFish 标签访问按作者卡的国家/地区约束。 |
| [HRSID](https://doi.org/10.1109/ACCESS.2020.3005861) · [SSDD](https://doi.org/10.3390/rs13183690) | 聚焦幅度船标签，训练教师与空间掩膜直接基线 | 不能还原同次采集相位，也不能把空间标签直接当 RD 掩膜。 |
| [MTDSP](https://doi.org/10.12000/JR25001) | 7 个民船类别、4 组设计，发布中频/视频回波、雷达/AIS 航迹及观测信息。独立海面数据优先核样本 | 独立点位真值、背景搜索域和全序列完整性待验，船型标签不等于完整探测参考。 |
| [KuRALS](https://doi.org/10.3390/rs18010173) | PD 分支的公开弱定位试点，海面两段共 203 帧 | 已选波束，GPS/CFAR/模板框，样本量不足以证明海域或跨传感器泛化。 |
| [STREAM](https://edata.bham.ac.uk/626/) | 76–81 GHz 海试的局部扫描/凝视数据，复数距离谱与参考视频可核 | 重建频轴需慢时间元数据。公开视频不等同经过验收的像素标签。 |
| [LSS-DAUR-1.0](https://doi.org/10.12000/JR25240) · [LSS-PR-1.0](https://doi.org/10.12000/JR24145) | 预选目标单元、序列谱与航迹，可支持条件识别的外部检查 | 不能以已锁定的距离门评价无先验的全空间检出。DAUR 为选定距离格的复数多普勒时间序列，还需与“二维 RD”结果区分。 |
| [HAXR](https://zenodo.org/records/19824555) · [IPIX](https://soma.mcmaster.ca/ipix/dartmouth/index.html) | 岸基距离–方位与 AIS 跟踪；或真实海杂波验证 | HAXR 轴是距离和方位。IPIX 固定距离门测量不是多类船舶实例分割基准。 |
| [CARRADA](https://arxiv.org/abs/2005.01456) · [PeakConv](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_PeakConv_Learning_Peak_Receptive_Field_for_Radar_Semantic_Segmentation_CVPR_2023_paper.html) | 道路 RD 真值结构、标签读入、各向异性 baseline | 车载雷达场景，稀疏点扩张标签语义不同。禁止混为同源/海面船体收益。 |

筛选剔除了通用视频、声学船舶谱、只有距离–方位强度或点云却无相关复数测量的基准，以及在普通聚焦幅度图上使用 FFT 的图像特征论文作为物理 RD 证据。后者可以作为对照，不提供成像前观测。所有数据入口仅链接发布者，访问与再分发条款按资源记录单独核准。

推断层级：同源复数配对在公开数据中可形成属于**已证资源条件**。真配对降低少量实测 RD 标签需求、固定候选边界有增益属于**待检验假设**。所筛来源没有证实这两个指标的特定组合，不能据此声明方向首次提出。
