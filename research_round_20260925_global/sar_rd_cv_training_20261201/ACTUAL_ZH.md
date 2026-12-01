# CV 检测器与实测 RD 训练首轮

2026-12-01 · 任务日志 · SAR–RD 独立实验。本轮分别检查成像 SAR 检测监督与实测 RD 的无标签训练。整体设计见[候选级映射与精度审核](../sar_rd_detector_20261201/MODEL_DESIGN_ZH.md)。

## 数据与预先确定的划分

成像训练使用本地独立 SSDD LabelMe 裁片归档，归档 SHA-256 `93bfa7b1dd079d30c2beba1b75e6b224103129455b593d5010070d1e8b690462`。逐项核对 JPEG 图名、尺寸、船舶多边形，并由多边形取轴对齐框。图像数字编号末位 1 或 9 分到留出测试，末位 0 为验证，其余为训练。初次审计在训练前发现 14 组跨划分的相同解码图，另有 9 组同划分重复。为排除重复及冲突标注，从 23 组删除全部 49 幅，分别为训练 34 / 验证 5 / 测试 10。最终 778 / 111 / 222 幅，分别含 1,691 / 239 / 502 个标注目标。三个划分的图像都有船舶标注。近重复、重复母景或同船跨裁片未排清，保留自然海域负样本测试和跨采集评估为后续工作。该划分是去重后的裁片级试点。 [SSDD 作者论文](https://www.mdpi.com/2072-4292/13/18/3690) · [数据入口](https://github.com/TianwenZhang0825/Official-SSDD)

## CV 训练设置

- 双阶段 Faster R-CNN R50-FPN 使用 TorchVision 的 COCO Mask R-CNN 权重，移除掩膜分支，复制背景/boat 分类权重和回归权重。载入权重 SHA-256 `bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0`。单阶段 RetinaNet R50-FPN 使用 TorchVision COCO 权重，取各锚框的 boat 分类通道，保留回归权重。权重 SHA-256 `eeacb38b7cec8cf93c57867e05eaab621047f19b0d2ec5accaa405f690da15b7`。两种架构的 COCO 权重来自各自原有训练，不隔离初始化配方差异。 [Mask R-CNN 公布权重](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth) · [RetinaNet 原生实现](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.retinanet_resnet50_fpn.html)
- 单条件 320 次更新，batch 4，初始公共种子 17，训练图随机水平翻转，固定短边参数 448 和长边上限 640，保留长宽比。SGD、动量 0.9、权重衰减 0.0001、20 步线性升温和余弦退火，最大学习率 0.004，梯度范数上限 10。可训练层为骨干 layer2–4、FPN 和检测头，冻结骨干 BN。PyTorch 2.0.1+cu118，TorchVision 0.15.2+cu118，单张 RTX 3090 Ti。
- 报告测试框 COCO AP/AP50/AP75。验证 IoU≥0.5 贪心一对一配对，取使召回达到 80% 的最高分数阈值。达不到时将分数门槛降至 0 并记录最大可得召回。测试沿用该阈值，不再搜索阈值。重复框按一对一规则计为误报。训练集、验证集、测试集分别加载。初始权重只在验证集评分。
- 结果用于选择可以继续检查的 SAR 教师和训练配方。公开成像 SAR 与真实 RD 的配对蒸馏、船舶分类和回波分割在本轮没有训练。

## 成像 SAR 的实际训练结果

两种模型分别完成种子 17、29、43 的三次短训，共 1,920 次更新。种子 29、43 是首轮完成后的固定配方复跑。训练样本、更新数与评分规则一致，重复训练用于观察种子敏感性。下表为三个种子的百分数均值，查准率和召回率用各自验证集锁定的阈值在同一批测试裁片计算。

| 模型 | 测试 AP | AP50 | AP75 | 查准率 | 召回率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 63.0 | 93.3 | 74.4 | 98.0 | 75.6 |
| RetinaNet | 60.3 | 90.9 | 69.5 | 94.6 | 73.8 |

| 模型 | 种子 | 验证 AP | 阈值 | 测试真阳性 | 误报 | 漏检 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 17 | 66.0 | 0.9557 | 373 | 5 | 129 |
| Faster R-CNN | 29 | 65.8 | 0.9496 | 387 | 12 | 115 |
| Faster R-CNN | 43 | 66.8 | 0.9579 | 378 | 6 | 124 |
| RetinaNet | 17 | 61.8 | 0.4438 | 368 | 17 | 134 |
| RetinaNet | 29 | 62.3 | 0.4714 | 371 | 27 | 131 |
| RetinaNet | 43 | 63.6 | 0.5045 | 372 | 20 | 130 |

两个初始化在验证集的 AP50 均低于 1%，训练后的验证 AP50 分别达到 93.7–94.5% 和 92.3–92.7%。Faster R-CNN 三次测试召回率在 74.3–77.1%，RetinaNet 在 73.3–74.1%，六次均未同时达到暂定的 90% 查准率和 80% 召回率。测试范围是带船裁片，不能据此估计独立海域的单位面积误报。两种现有初始化有差别，因此此次结果只比较这两份训练配方。以验证框 AP 选定 Faster R-CNN 种子 43 本地权重作下一轮 SAR 教师候选，RD 的阈值须在 RD 验证场景完成选择。训练前发现的重复图都已剔除。 [逐次聚合分数](results.json) · [训练入口](train_cv.py)

## 实测 RD 入场与训练

- [Maya4 自监督恢复](rd_ssl/ACTUAL_ZH.md)使用真实局部 RD。四个距离块来自同一次采集。遮挡恢复的 MAE 为 4.442 dB，稳健插值为 5.093 dB，频率统计对照为 4.431 dB，保留训练网络略逊于频率统计的结果。
- [OpenSAR 跨采集自监督恢复](rd_ssl/OPENSAR_SSL_ACTUAL_ZH.md)用一次采集拟合，另一次完整留出。U-Net 式网络 40 步后 MAE 为 4.445 dB，稳健插值为 5.063 dB，频率统计为 5.108 dB。仅一个留出采集，遮挡频带恢复误差不能作为船舶精度。
- [OpenSAR 真实 RD 入场](OPEN_SAR_INTAKE_ZH.md)核验两次采集的六块复数距压数据、50 张带时间索引的局部 RD。已读 XML 中发布者标注船数为零。全量公开 XML 字段扫描所得的训练候选正例 388、验证候选正例 33 仍需取得其复数数据和独立船谱关联。本轮没有把未知位置加入已确认负样本。进一步获取约 94.50 MiB 并核查 49 个 RC 成员头，仍未读取到高置信正例。 [有界获取复查](OPEN_SAR_POSITIVE_FOLLOWUP_ZH.md)
- [独立海面 FMCW 入场](MARINE_DATA_AUDIT_ZH.md)核验 STREAM 的同步文件和部分相机帧，其中一个相机帧可观察到白色船与尾迹。雷达谱峰、视频目标与同步索引的关系仍待核验。St Andrews 原始文件的试探读取被源站拒绝，船型分类训练未执行。

## 复现

本地提取同版本 SSDD 的 1,160 对 JPG 和 LabelMe JSON。用 CUDA 版 PyTorch、TorchVision、Pillow、NumPy 与 pycocotools。Faster R-CNN 可从 TorchVision 获取标准权重，RetinaNet 传本地公开官方 COCO 权重。

```text
python test_cv_metrics.py
python train_cv.py SSDD_coco OUT_FASTER --model faster --steps 320 --batch-size 4 --seed 17
python train_cv.py SSDD_coco OUT_RETINA --model retina --retina-weights RETINA_COCO.pth --steps 320 --batch-size 4 --seed 17
```

训练输出目录须为新建路径。原始影像、原始标注、模型权重和运行缓存留本机。公开记录包含源码、聚合分数与入场范围。
