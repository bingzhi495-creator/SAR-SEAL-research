# HRSID 公开成绩与本地同图预测

[23 条公开配置](results/reported.json)　[本地复评](results/replay.json)　[历史导出](results/archive.json)　[本项目计时](SPEED.md)

公开数字仅作参照，来自 [LFG-Net 仓库](https://github.com/Evarray/LFG-Net#performance-on-hrsid)、[DACF-Net 论文表 1](https://www.tandfonline.com/doi/full/10.1080/17538947.2026.2696657)、[CATNet 作者表](https://github.com/yeliudev/CATNet)和 [GCIE-Net 论文表 4](https://www.mdpi.com/2072-4292/18/15/2512)的开源方法对照行。CATNet 两个版本按作者框和掩膜 AP 同时匹配的记录，分别引用[普通版日志](https://huggingface.co/yeliudev/CATNet/raw/main/checkpoints/cat_mask_rcnn_r50_6x_hrsid.json)和[增强版日志](https://huggingface.co/yeliudev/CATNet/raw/main/checkpoints/cat_mask_rcnn_r50_aug_6x_hrsid.json)。各方案按具体实现列出。缺失字段不以类似配置补齐。LFG-Net 星号版的完整配方和 DACF-Net 增强版权重均未在本项目同条件验证。

## 复算本地已有的 MMDetection 检查点

使用 [HRSID JPG](https://github.com/chaozhong2010/HRSID) 的 1,962 张官方测试图，先运行[预测](replay.py)并封存，再运行[评分](score.py)。保持历史检查点对应的网络、分辨率和测试流水线，按原模型实际输出形状严格加载。历史配置输出头保留 80 类结构，训练元数据唯一类别为 ship。取类别 0 并映射为官方类别 1。此次四组预测实际没有其他类别输出。参数量按实际加载的网络结构计。

首次尝试因本地旧版 SAR_coco 注册名未在当前 MMDetection 中登记而退出，未生成测试预测。适配只更改数据集的元数据注册方式，使用 CocoDataset 加单类元信息。模型按原配置构建后严格加载权重，在逐图推理前恢复检查点的单类信息。官方图像来自原 JPG 压缩包。PyTorch 2.0.1+cu118、MMCV 2.1、MMDetection 3.3.0，batch 1。原训练使用的验证集可能与官方测试重合，旧训练数据字节及完整训练选择过程未重新认证。

| 旧训练检查点 | 轮次 | 输入像素 | mask AP | AP50 | AP75 |
|---|---:|---:|---:|---:|---:|
| Mask R-CNN | 50 | 800 | 53.350 | 80.535 | 64.659 |
| PointRend | 50 | 512 | 43.190 | 69.856 | 50.906 |
| Mask R-CNN 加 DCN | 50 | 800 | 53.311 | 80.557 | 65.083 |
| Mask R-CNN 加 InstaBoost | 48 | 800 | 53.938 | 79.993 | 66.126 |

表内数字代表这些历史权重的本地表现，不替代[作者或第三方论文](results/reported.json)的同名配置。未重新训练不同方法。复评脚本内置测速使用验证集前 72 张，与等距采样的正式测速分开保存。只在本地使用可信检查点，仓库不分发权重、原图、逐图结果或注释文件。
