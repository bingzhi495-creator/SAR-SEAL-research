# 研究范围、来源和比较规则

本项目此轮研究的是 **SAR 舰船实例分割网络**。核心输入是一张 800×800 灰度 JPEG，输出为逐舰掩膜与分数。研究问题是小目标定位、定位误差下的轮廓估计和质量排序。参数量与 FPS 单独报告，主目标为 COCO segm AP。

## 外部基准

[RSI4EO 论文](https://arxiv.org/abs/2610.18845)和[官方任务表](https://github.com/Yokoya-Lab-UTokyo/RSI4EO#results)介绍跨五类、十项对地观测任务的模型构建框架。本实验只比较它为 HRSID 全监督任务产出的实例分割系统。这里不开发智能体，不比较自主研究能力。作者[公开训练实现](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/train/hrsid-full)和[模型卡](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/README_zh.md)分别对应任务实现和评测记录，原系统 68.68，发布检查点 68.51。[LFG-Net 公开实现](https://github.com/Evarray/LFG-Net#performance-on-hrsid)列出 59.7 和星号版 63.9。以上为作者报告。只有查到源代码、使用同一任务且为全量 HRSID 的系统列入主比较。开放权重与代码的许可可能不同。

## 与既有方案的边界

- [上轮同框对照](../rfdetr_prompt_20261222/README.md)使用 RSI4EO 权重，本轮训练、推理、辅助监督、排序和集成都未使用其预测、权重、特征或伪标签。沿用的是公开划分、项目自有的图像读取与 COCO 评估代码。检测和条件分割解耦、坐标相位、提示、重排与低分备选有直接先例，详见[已核对的上游方法](../rfdetr_prompt_20261222/SOURCES.md)。
- 轻量中心热图分支从随机参数出发。另一条检测分支以 ImageNet ResNet-50 为编码器，另建局部强度旁路、四层逐点尺度竞争、前景子像素反馈及框回归头。两者不加载现成舰船检测权重。双栅格头使用单独一份 ImageNet ResNet-50，新增空间提示、轴向选择、双栅格约束、质量预测。本项目的设计来自对现有原语的具体组合和验证，未主张这些原语首次出现。
- RF-DETR 方案单独标明为通用检测器迁移。使用 [RF-DETR Seg Nano 的 COCO 初始化](https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth)，移除原分割头，另加细节分支。含该检测器的组合应与独立检测结构分开列出。没有使用旧 HRSID 微调过的 RF-DETR。
- [旧算子行为核对](../rfdetr_ops_20261222/SOURCE_MAP.md)中已经说明命名和代码并不完全对应。这里沿用 LIE 的局部强度敏感思想，加入双轴去均值、方向滤波与门控，同时使用通道重排。没有把全部 PSConv、TEM、LIE、SFEM 原件逐一移植，也不能将复合收益分配给未单独控制的模块。

## 训练、评估及限制

使用 [HRSID 的原始 JPG](https://github.com/chaozhong2010/HRSID) 和[全监督任务名单](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/tasks/hrsid-full/splits)。[上轮完整性检查](../rfdetr_prompt_20261222/SPLITS.md)显示旧开发名单与当前训练交叉 676 图，不能从旧 HRSID 权重继续训练来检验新划分。当前训练和验证没有相同前缀或精确重复。官方历史测试与训练存在两对精确重复，测试内部还有一对，且切片可能重叠。为与公开标尺一致，主口径保留所有官方实例，不能据此宣称跨场景泛化。

验证按 552 张图和 1,912 个原始标注，测试按 1,962 张图和 5,922 个原始标注。按 COCO 标准在 IoU 0.50–0.95 每隔 0.05 取一档再平均，每图至多 100 条结果，保留原有 ID、面积、空栅格记录。检测框的 AP、对真值框的条件分割诊断、完整流程的 mask AP 分列。重复验证选择存在偏差，多个读出设置共享预测，不构成独立训练。外部成绩仅作数值参照。
