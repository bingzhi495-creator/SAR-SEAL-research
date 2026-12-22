# 已核实有公开实现的对照

按用户要求，主比较只列能核到训练或推理实现的工作。这里区分代码、权重和许可。能下载实现不代表可以任意商用。复现环境只在本机保存作者权重、参考源码与图像。

## RSI4EO 全标注 HRSID

- [论文与附录](https://arxiv.org/html/2610.18845v3)表 2(c) 给出 68.7。表 9 的 65.3 是验证结果。表 8 将研发迭代中的验证增量按记录归类，半像素修正占 31%，集成和推理增强占 29%，架构占 17%。这是历史增量份额，不是 AP 点数或严格消融。
- [任务包](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/tasks/hrsid-full)将官方 JPG 训练部分的 20 个完整场景留作验证。3,090 张图供训练，552 张验证，官方测试 1,962 张。验证图像名单来自 [val.txt](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/splits/val.txt)。[模型卡](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/hrsid-full/README_zh.md)列出原系统 68.68、发布检查点 68.51。没有把离岸子集、目标框指标或其他划分成绩列入主表。
- [训练说明](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/train/hrsid-full)与 [训练脚本](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/train/hrsid-full/train.sh)显示训练从 R50 起步，利用困难框和场景子集追踪点，再扩到 R101、DINOv2 与 DINOv3-SAT。作者训练记录总计约 14.9 GB200 GPU 小时。本机使用作者公开的 EMA 权重，不声称重训全套。训练代码 MIT，权重 CC BY-NC 4.0，DINOv3 另有许可。见[作者说明](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/train/hrsid-full/README.md)及[权重目录](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full)。
- [检测与融合配置](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/hrsid-full/inference.json)在推理时禁用检测器自带的分割输出。四个模型对整图用三种尺度、四种旋转，三个模型使用带重叠的 384 或 512 小片，过滤贴切片人工边界的框。按 800 方图计算约 136 次单图或切片检测输入。用大于 0.55 的框 IoU 聚类，坐标按得分和来源权重平均，簇得分按每视角最高支持计算。框坐标与 ROIAlign 保留 FP32。[DINO 分支](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/train/hrsid-full/infer/dino_backbone.py)使用第 6、12、18、24 层视觉特征投影到 CNN 不同阶段。
- [提示分割训练](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/train/hrsid-full/code_versions/train_refiner/1541.py)用扰动框和背景框。训练端正半像素偏移与回贴负半像素偏移配套。附加原始像素域监督，8,192 点中一半集中在目标附近。参照[推理代码](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/hrsid-full/infer.py)与[裁窗代码](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/hrsid-full/refiner.py)，框长边乘 1.65 加 4，最小 96，重采样到 256。提示高斯的横纵标准差取 2 和相应边长乘 0.55 的较大者。DINOv2、R50、R101 精修概率权重 2、1、1。四旋转平均后按 −0.5 像素回贴。
- [原图像素校正](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/hrsid-full/pixel_refiner.py)在 128 窗口用原始灰度、提示和初始概率估计残差。校正概率与原概率等权。总分为框分、预测质量的平方根、确定性平方的乘积。确定性是校正前主掩膜内的概率和除以前景面积加背景概率和。按 0.55 取主掩膜，掩膜 NMS 阈值 0.6。得分至少 0.05 才允许附上校正前 0.20 和 0.85 的不同结果，分数乘 0.05 后共同截取前 100。这会改变每目标候选数，应与每簇一个掩膜分开报告。

## LFG-Net

[作者仓库](https://github.com/Evarray/LFG-Net)有 MMDetection 训练与推理入口。[HRSID 表](https://github.com/Evarray/LFG-Net#performance-on-hrsid)列标准版 59.7，星号版 63.9，其中星号版 AP50 为 90.1，AP75 为 76.8。低层细节引导实例预测与本项目有共同动机。本轮用原生像素网格和高斯框提示进行解码，不把原图细节分支当作首创。本轮未重训该模型。

## 本机实现的差别

本轮由 PyTorch 与 torchvision 直接读取公开 Cascade 权重，未运行原始 Detectron2 环境。单图计算顺序、检测器与视角数、候选阈值、保存概率的精度、数值库版本均可能带来差别。保留作者相近的分割和排序配方作同源对照。自训原图头与后续调整要与使用同一套框及公开权重的本机参照比较。使用作者模型后的系统是基于公开权重的组合，不能当作独立 RF-DETR 的增益。
