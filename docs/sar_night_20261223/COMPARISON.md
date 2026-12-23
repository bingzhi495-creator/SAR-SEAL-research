# HRSID 舰船实例分割架构与开源方法对照

2026-12-23 · [离线交互对照表](comparison.html) · [夜间实验晨报](MORNING.md) · [逐配置验证数据](results/validation.csv) · [历史测试说明](../sar_design_20261222/README.md)

**新版本验证 AP 最高为 64.137，已测历史版本测试 AP 最高为 63.392。** 两个数值来自不同版本和不同图像。外部对照采用有公开代码的实例分割方法，框检测与近岸或离岸子集分数不进入全量表。主要指标为 COCO mask AP，IoU 从 0.50 到 0.95，间隔 0.05。本项目每图最多保留 100 条。

## 当前模型怎样生成掩膜

[HRSID](https://github.com/chaozhong2010/HRSID) 灰度 JPG（800 × 800） → 尺度选择检测 → 按框裁图 → 区域与顶点双栅格预测 → 原图边界修正 → 排序、抑制重叠、输出逐船掩膜。

| 位置 | 具体实现 | 实验依据 |
|---|---|---|
| [检测骨干与融合](../sar_design_20261222/scale_net.py) | ResNet-50 的 C2–C5 投影后对齐到步长 4，结合灰度、对数强度、轴向差分等局部纹理，自适应分配四层权重 | 保留原分割器时，较长训练的原结构检测器四个种子平均 62.361，较旧参照高 0.951。时长和种子同时改变 |
| [定位与检测头](det_experiment.py) | d_detail 在纹理旁路保留 4 × 4 子格位置，再向中心、质量、框回归头反馈局部前景占比、质心、二阶矩和不确定性。自研组合另含[局部引导](semantic.py)检测器 | 细节变体进入选中配置，四个配对种子的 mask AP 平均差为 −0.024，不能认定该变体稳定涨点 |
| [双栅格分割](ship_head.py) | 每个候选框采样到 160 × 160。另一套 ResNet-50 结合软框和位置先验，同时预测区域与整数顶点填充、是否有船以及十档 IoU 质量。m_iso 对新增线响应先做方向平均 | 四次成对训练中，分别保留各方向的方案平均低 0.149。原解码器仍保留轴向卷积 |
| [边界细化](boundary.py) | b_edge 在 128 × 128 原图窗口中配对同方向的亮度梯度和掩膜变化。沿法线重采样，最大位移 1.35 像素，再做残差修正 | 对照参数量相同，固定旧上游后三次配对均提高 AP，平均 +0.151，AP75 平均 +0.544，AP90 平均 +0.570 |
| [质量评分](../sar_design_20261222/refined.py) | main_quality 结合检测置信度、存在概率、掩膜质量与确定性，抑制重叠后保留低分备选 | main_one 只保留主轮廓，排序也不同。带备选的结果条数不适合直接计船 |
| [RF 扩展](../sar_design_20261222/det_rf.py) | 从通用 COCO RF-DETR Seg Nano 移除分割头，在 DINOv2 第 6 块后加入 SAR 子格对比特征，微调全参数。新扩展复用该检测器在验证集的框 | 只为扩展增加候选，分割由自研网络完成。与纯自研组合相比，候选阈值和分支数也变化 |

自研主线有独立的检测和分割编码器，均由通用 ImageNet 权重初始化，分阶段解冻训练。未进行跨检测与掩膜网络的端到端联合反传。未使用外部舰船权重或伪标签。PSConv、TEM、LIE、SFEM 的局部强度、方向选择、分组与通道重排思路经任务化改造，四个原模块没有逐个原样插入，缺少四者独立贡献的证据。见[设计边界](../sar_design_20261222/METHOD.md)。

## 当前验证结果

3,090 张训练图，552 张验证图、1,912 条标注。以下三项在同一验证集选出，尚未在 1,962 张官方测试图上运行。

| 配置 | 参数 M | Mask AP | 相对同组参照 | AP50 | AP75 | AP90 | AR100 | 单轮廓 AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 自研单路 | 50.728 | 63.361 | +1.951 | 88.366 | 77.135 | 14.592 | 71.124 | 62.771 |
| 自研组合 | 152.048 | 63.609 | +2.199 | 88.579 | 76.548 | 15.618 | 71.313 | 63.066 |
| RF-DETR 扩展 | 131.539 | 64.137 | +1.782 | 89.092 | 77.259 | 15.217 | 72.244 | 63.537 |

- 单路用 1 个检测器、1 个双栅格分割器、1 个原图边界头。检测使用四尺度各四旋转，分割每框四旋转。自研组合分别为 3、3、1，RF 扩展分别为 3、2、1，其中检测为两路自研与一路 RF。多模型在同一批候选框上平均分割输出。
- 自研参照 61.410，扩展参照 62.354，均使用 main_quality。扩展相对上轮原评分 main_certainty 的 62.395 提高 1.742。自研组合相对单路 +0.248，按 20 个来源前缀配对重采样 1,000 次的 95% 区间为 [−0.017, 0.517]，未校正选型和训练波动。单路的 AP75 高出 0.587，参数量约为三分之一。
- 参数按[训练分支](results/supplement.json)和[既有 RF 检测器](../sar_design_20261222/results/speed_extended.json)逐项相加。扩展计算为 2 × 24,850,938 + 30,147,944 + 2 × 25,812,231 + 64,900 = 131,539,182。新模型整套 FPS 未测。全部 64 个配置的[主评分文件已复核](results/coverage.json)。
- 训练配置为检测器 384 像素、10,500 步、batch 8，双栅格 160 像素、9,600 步、batch 20，边界头 128 像素、4,000 步、batch 24。边界第四个方向配对和最后一个新组合因磁盘预留没有运行。

## 上轮已锁定的本地测试成绩

历史官方测试集共 1,962 张图、5,922 条标注。自研用 main_quality，扩展按上轮事先锁定的 main_certainty。核对[自研测试](../sar_design_20261222/results/verify_own.json)和[扩展测试](../sar_design_20261222/results/verify_extended.json)后保留各自主评分。FPS 是 RTX 3090 Ti 上批量 1、预热 8 张后用 64 张验证图实测，排除图片解码与磁盘读写。

| 本项目版本 | Mask AP | AP50 | AP75 | AP90 | 参数 M | FPS |
|---|---:|---:|---:|---:|---:|---:|
| 上轮自研 | 62.170 | 88.707 | 75.933 | 11.152 | 50.685 | 3.33 |
| 上轮 RF-DETR 扩展 | 63.392 | 90.705 | 76.863 | 11.516 | 80.833 | 2.15 |

按外部表中显示的精度计算，上轮扩展 63.392 比 LFG-Net 星号版低约 0.51 点，与 DACF-Net 双改进版相差约 0.09 点。上轮纯自研 62.170 对应低约 1.73 和 1.13 点。上轮扩展的 AP50 与 AP75 比 LFG-Net 星号版报告值分别高约 0.61 和 0.06，综合 AP 仍较低，仅凭这两项不能推断具体差距出在哪个阈值。各方法的初始化、训练数据量、推理计算量与逐图名单未经统一复现，这些差值只能说明公开数字的位置。

## 有公开实现的 HRSID 对照

以下为论文或仓库给出的掩膜结果。破折号表示没有核实对应项。模型原作者自报与其他团队的对照按来源区分。速度的测试设备和计时方法不同，不按 FPS 排名。

| 方法 | Mask AP | AP50 | AP75 | 参数 M | FPS | 来源 |
|---|---:|---:|---:|---:|---:|---|
| LFG-Net\* | 63.9 | 90.1 | 76.8 | 174.28 | 5.0 | L |
| DACF-Net‡ · EdgeNeXt-B + Soft-NMS | 63.3 | — | 76.3 | — | — | D |
| DACF-Net† · EdgeNeXt-B | 62.6 | — | — | 75.8 | 11.4 | D |
| DACF-Net\* · Soft-NMS | 60.8 | — | — | — | — | D |
| Mask RT-DETR | 60.4 | 89.7 | 75.3 | 14.62 | 21.8 | G |
| DACF-Net · R101 | 60.2 | — | — | — | 10.5 | D |
| LFG-Net | 59.7 | 88.5 | 72.3 | 116.78 | 6.6 | L |
| RF-DETR-Seg | 56.7 | 84.5 | 62.7 | 33.60 | 15.2 | G |
| SCNet | 54.4 | 82.4 | 65.9 | 94.29 | 8.6 | L |
| PointRend | 53.8 | 81.8 | 65.3 | 55.53 | 12.3 | L |
| Hybrid Task Cascade | 53.6 | 82.3 | 64.7 | 79.73 | 9.7 | L |
| Cascade Mask R-CNN | 53.3 | 82.0 | 64.0 | 76.08 | 13.5 | L |
| Mask Scoring R-CNN | 53.0 | 80.8 | 63.8 | 60.01 | 14.7 | L |
| Mask R-CNN | 52.2 | 80.6 | 63.7 | 43.75 | 14.9 | L |
| Mask DINO | 52.2 | 83.5 | 61.2 | 43.78 | 4.3 | G |
| YOLO26-Seg | 49.2 | 89.1 | 51.2 | 10.37 | 31.2 | G |
| QueryInst | 44.2 | 69.5 | 53.2 | 172.22 | 4.5 | L |
| Mask2Former | 40.5 | 71.0 | 45.1 | 30.93 | 18.9 | G |

- **L**　[LFG-Net 作者仓库 HRSID 表](https://github.com/Evarray/LFG-Net#performance-on-hrsid)列出两种 LFG-Net 和通用模型的对照值。其[默认配置](https://raw.githubusercontent.com/Evarray/LFG-Net/master/configs/_base_/datasets/coco_instance.py)指向 train2017 和 test2017，表注为 12 轮、Quadro RTX 6000。星号版沿用作者命名，未核实完整训练配方。其余模型采用该团队的比较值，可查 [MMDetection 实现](https://github.com/open-mmlab/mmdetection)。
- **D**　[DACF-Net 论文表 1](https://www.tandfonline.com/doi/full/10.1080/17538947.2026.2696657)及[作者代码](https://github.com/yang199809/DACF-Net)。按原始 13∶7 划分，测试含 369 张近岸和 1,593 张离岸图。12 轮、800 像素，速度在 RTX 4060 Ti 上测量。默认主干 ResNet-101，星号增加 Soft-NMS，† 更换主干，‡ 同时采用两项改动。仓库提供配置，本文未复现各变体。
- **G**　[GCIE-Net 论文表 4](https://www.mdpi.com/2072-4292/18/15/2512)的第三方对照。论文采用官方 65% 训练、35% 测试划分。可查 [Mask RT-DETR](https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.9/configs/mask_rtdetr)、[RF-DETR](https://github.com/roboflow/rf-detr)、[Mask DINO](https://github.com/IDEA-Research/MaskDINO)、[YOLO26](https://github.com/ultralytics/ultralytics)、[Mask2Former](https://github.com/facebookresearch/Mask2Former)。RF-DETR-Seg 在此独立承担分割，与上面的检测扩展系统不同。

### 测试名单未核实的补充参考

[YOLO-Argus 论文表 3](https://www.aimspress.com/article/doi/10.3934/math.2026923)给出的 HRSID 列如下。属于其他团队对公开模型的报告，无法从该表核对逐图测试名单和每项完整配置，不计入前述差值比较。

| 方法 | Mask AP | AP50 | AP75 |
|---|---:|---:|---:|
| RSPrompter | 62.9 | 93.2 | 77.6 |
| SRNet | 62.3 | 92.1 | 77.5 |
| RTMDet | 62.3 | 93.1 | 75.2 |
| YOLOv8 | 59.2 | 91.2 | 75.3 |

对应实现见 [RSPrompter](https://github.com/KyanChen/RSPrompter)、[SRNet](https://github.com/XIDIAN212Lab/SRNet)、[RTMDet](https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet)、[YOLOv8 分割](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8-seg.yaml)。数据集划分、初始化、预算和评估细节全部对齐前，不据此给出跨论文优胜结论。
