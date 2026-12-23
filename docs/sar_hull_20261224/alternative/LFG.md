# LFG-Net R50 在 PSeg-SSDD 上的训练与复核

[论文](https://doi.org/10.1109/TGRS.2022.3188677) · [官方代码版本](https://github.com/Evarray/LFG-Net/tree/8c6344b23a5c2a72ae7bb6a95f954645db154533) · [单尺度配置](https://github.com/Evarray/LFG-Net/blob/8c6344b23a5c2a72ae7bb6a95f954645db154533/configs/lfgnet/LFG-Net_r50_1x_coco.py) · [本项目适配入口](lfg.py)

使用官方 R50 网络的低层特征金字塔 LFCP、高分辨率交互 HR-FIM 和压缩恢复掩膜头 CRSB。CRSB 将 128 × 128 掩膜编码为 700 个 DCT 系数。本机实例化为 115,927,912 参数，仓库 HRSID 表中基础版为 116.78 M，差异未定因。结果应标为 LFG-Net R50 本地适配版，与论文星号版本分开报告。

## 协议

- 使用 [PSeg-SSDD](https://github.com/TianwenZhang0825/Official-SSDD) 的[去重划分](../../sar_domain_train_20261223/results/split_ssdd.json)，训练、验证、测试分别为 742、160、232 张。仅用 ImageNet ResNet-50 初始化主干，保留单类检测与掩膜头。既有项目模型用了 HRSID 预训练，两者初始化投入有差异。
- 继承[仓库训练日程](https://github.com/Evarray/LFG-Net/blob/8c6344b23a5c2a72ae7bb6a95f954645db154533/configs/_base_/schedules/schedule_1x.py)。批量 2，FP32，SGD 学习率 0.0025，动量 0.9，权重衰减 0.0001。线性预热 500 步，第 8、11 轮后学习率各降至十分之一。等比缩放至长边 800，按 32 的倍数补齐，水平翻转概率 0.5。按宽高比分组配对，剩余两图互配，每轮覆盖全部样本且不重复。默认种子 9201，逐轮加一以便恢复。全程 12 轮、4,452 步。
- 每轮在独立验证集按单视图 COCO Mask AP 评分，保留最高分，平分取最早轮。终评只读测试影像清单，输出原图坐标的单视图和 0°、90°、180°、270° 四旋转结果。四视图按得分降序以掩膜 IoU 大于 0.60 去重，每图最多 100 个实例。计时包含从解码后影像至 RLE 的处理，首视图复用，无文件读写。完整训练日程和充分收敛需分别核实。

## 环境与调用

适配 Windows、Python 3.8、PyTorch 1.13.1、torchvision 0.14.1、CUDA 11.7、mmcv-full 1.7.2、torch-dct 0.1.6 和作者分支 MMDetection 2.20.0。加载时仅在内存中扩展原分支的 MMCV 版本检查，并将 HR-FIM 的 [dcn 接口](https://github.com/Evarray/LFG-Net/issues/2) 映射至 MMCV 的 conv_cfg，核验 4 层 DCNv2 均为 4 个变形组。每次执行均核对原仓库提交及源码目录状态。

在项目根目录运行。环境变量依次指定解释器、固定版本的 Git 工作树、含 torch_dct 的包目录、[ImageNet 权重](https://download.pytorch.org/models/resnet50-0676ba61.pth)、含 images 及各划分清单的 SSDD 目录、两个新建输出路径。Windows 需确保对应环境的 Library/bin 位于进程的 PATH 前端。

```powershell
$entry = 'docs/sar_hull_20261224/alternative/lfg.py'
$common = @('--repo', $env:LFG_REPO, '--deps', $env:LFG_DEPS, '--init', $env:RESNET50, '--data', $env:SSDD)
& $env:LFG_PYTHON -I -B -X utf8 $entry cpu @common
& $env:LFG_PYTHON -I -B -X utf8 $entry smoke @common
& $env:LFG_PYTHON -I -B -X utf8 $entry train @common --out $env:LFG_FIT
& $env:LFG_PYTHON -I -B -X utf8 $entry test @common --fit $env:LFG_FIT --out $env:LFG_TEST
```

训练中断且已有 state.pt 时，对同一训练命令追加 `--resume` 可从最后完整轮继续。只保留一个恢复点及交替写入的两个最优权重文件。train.json 记录逐轮验证分数、训练耗时、抽样摘要和选定权重。测试输出 lfg.jsonl、lfg4.jsonl 及 receipt.json，可通过[统一评分程序](../../sar_transfer_20261223/assess.py)读取。权重和逐图结果留在本机。

## CPU 核验

2026-12-24。原分支直接构建遇到 dcn 关键字异常，处理方式见上。当前 MMCV 缺少 CPU CARAFE 核，CPU 预检用展开邻域加权求和，GPU 入口保留原编译算子。预检用 160 像素长边、两张真实训练图，单步总损失 6.25068，掩膜损失 4.92860。DCNv2 偏移、CARAFE 核生成器及 CRSB 输出层均有有限非零梯度。恢复点将浮点元数据另编码为 JSON，解决 PyTorch 1.13.1 受限读取器的浮点反序列化问题。已试验权重、SGD 动量、元数据保存与严格重载。单步后首张验证图四视图没有非空输出。此项仅验证调用路径，GPU 正式成绩以训练记录及统一评估为准。
