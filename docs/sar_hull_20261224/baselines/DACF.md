# PSeg-SSDD 上的 DACF-Net 实例分割对照

[适配入口](dacf.py)采用 [Yang 等的 DACF-Net 论文](https://doi.org/10.1080/17538947.2026.2696657)所对应的[公开实现](https://github.com/yang199809/DACF-Net/tree/23e3015ee26a4a1e885528dcceb08b216809d3e9)。两种残差骨干均调用该仓库中的 Hybrid Task Cascade、MSAGFPN 和 CAGARPNHead。二者属于同一方法的不同配置。适配器不分发第三方源码、原图、全量标注或权重。上游固定为 `23e3015ee26a4a1e885528dcceb08b216809d3e9`，需独立克隆，保留 Git 元数据及未经修改的 mmdet 和 configs 目录，避免自动将 LF 改成 CRLF。

## 配置与范围

| 项目 | 采用的规则 |
|---|---|
| 数据集 | [PSeg-SSDD](https://github.com/TianwenZhang0825/Official-SSDD) 真实单类船只掩膜。沿用[去重及划分记录](../../sar_domain_train_20261223/results/split_ssdd.json)，训练 742 图、1,611 艘，验证 160 图、351 艘，测试 232 图、546 艘 |
| 主配置 | [ResNet-50](https://github.com/yang199809/DACF-Net/blob/23e3015ee26a4a1e885528dcceb08b216809d3e9/configs/dacf_net/ssdd/dacf_resnet50.py) 共 81,813,999 个参数。另可选 [ResNet-101](https://github.com/yang199809/DACF-Net/blob/23e3015ee26a4a1e885528dcceb08b216809d3e9/configs/dacf_net/ssdd/dacf_resnet101.py)，共 100,806,127 个参数 |
| 初始化 | 与官方配置 torchvision URL 解析一致的 ImageNet [R50](https://download.pytorch.org/models/resnet50-0676ba61.pth) 或 [R101](https://download.pytorch.org/models/resnet101-63fe2227.pth)。核对完整权重和配置 SHA-256，并逐张量核对特征提取器。两份文件仅有 fc.weight 和 fc.bias 被舍弃。缺失的 BN 批计数器起始值为零 |
| 输入与更新 | 官方 512 方框内等比缩放、水平翻转概率 0.5、32 倍数补齐、按宽高比分批。单卡 FP32，全骨干可更新，保持 ResNet 的 BN 运行统计量冻结 |
| 预算与选轮 | 默认种子 42，批量 4，每轮 186 步，12 个完整轮次合计 2,232 步、8,904 图次。每轮核对实际样本覆盖。AdamW 学习率 0.0001，骨干乘 0.5，权重衰减 0.02。前 200 步线性预热，其后余弦调度至训练终点。每轮按单视图原图实例 Mask AP 验证，取最高 AP，完全相同时取较早轮。跑满 12 轮，无提前选中终止 |
| 终评 | 输入严格限定为测试图清单。保存预测后才载入测试标注，使用[项目统一评分程序](../../sar_transfer_20261223/assess.py)。保留官方检测头分数阈值 0.05、框 NMS 0.5、掩膜二值阈值 0.5，每图最多 100 个实例。单视图为官方推理配置，额外给出四旋转视图回到原图后按分数降序、掩膜 IoU 大于 0.60 去重的补充结果 |

原始配置在训练期间使用测试标注进行验证。本适配遵循作者对独立验证集的说明，仅以 160 张验证图选轮。每轮验证沿用同一模型的单视图预测。训练集、验证集及最终测试的图像身份、标注指纹与图片内容摘要均需通过校验。此前项目已经使用过公开测试名单。与采用 HRSID 初始化、原像素 800 画布和等时预算的模型应分列实际训练量、源域预训练及每图推理成本。12 轮是作者公开配方的完整预算，是否足以收敛应结合验证走势判断。

## 使用方法

在包含本项目代码的工作目录中，使用已安装完整 MMCV 算子的环境。四个环境变量分别指向独立克隆根目录、含 train.json 和 images 的数据目录、上游权重缓存目录及 Python 解释器。正式训练和预测输出需使用新的本地目录。

```powershell
$entry = "docs/sar_hull_20261224/baselines/dacf.py"
$common = @("--repo", $env:DACF_REPO, "--data", $env:SSDD_SPLIT, "--cache", $env:CHECKPOINTS, "--depth", "50", "--batch", "4")
& $env:MM_PYTHON -I -B -X utf8 $entry check @common
& $env:MM_PYTHON -I -B -X utf8 $entry gpucheck @common
& $env:MM_PYTHON -I -B -X utf8 $entry train @common --out $env:DACF_FIT
& $env:MM_PYTHON -I -B -X utf8 $entry test @common --fit $env:DACF_FIT --out $env:DACF_TEST
```

训练每轮验证结束后原子替换 latest.pt，含当前模型、验证最优模型、优化器、调度器和随机数状态。恢复时在同一训练命令末尾增加 `--resume`，需使用相同代码、配置和种子。若第一轮未保存即失败，重跑应使用新目录。保留验证历史和每轮采样顺序摘要。完成时另写 model.pt 和 train.json。测试生成 dacf.jsonl 和 dacf4.jsonl，每行含 image_id 和 coco，掩膜为原图 COCO RLE。receipt.json 绑定预测，score.json 包含单视图与四视图聚合成绩。测速从解码后的图像开始，含重缩放、模型、原图回映和掩膜编码。四视图含合并，单视图复用其首个视图，先以首图预热四次。

## 本地适配与预检

- 本地预检采用 Windows、PyTorch 2.0.1+cu118、MMCV 2.1.0、MMEngine 0.10.3、作者 MMDetection 3.3.0 分支及 pycocotools 2.0.7。上游安装示例为 Linux、PyTorch 2.1.0 和 MMEngine 0.9.0。使用 MMEngine 官方数据加载器、优化器和调度器构造逻辑。数据加载改为零个子进程，移除推理流水线中的载入标注操作。
- 首次 CPU 验证期间发现 MMCV 预编译版缺少 masked_im2col 的 CPU 实现。`check` 仅在推理阶段以稠密卷积乘相同布尔掩膜代替两个 MaskedConv2d。GPU 预检和正式执行使用原生算子。若所有层均无合格引导锚点，适配器返回零候选并记录次数，避免上游对空列表执行拼接。其他输入沿用上游候选。
- 固定 cuDNN 确定性选项。第一次 GPU 预检遇到 PyTorch 2.0.1 的确定性高级索引赋值内部断言，CAGA 的正例框权重标量赋值失败。保留 cuDNN 确定性和训练种子，取消 PyTorch 全局确定性算法强制要求，原生 CUDA 预检通过。正式 R50 训练批量 4，种子改为 9201，与本项目目标域检测分支配对。该实现不承诺跨设备或中断前后逐位一致。允许显存受限时显式指定批量 1 或 2，保持 12 轮、原始学习率，报告实际更新次数和配方差异。
- 2026-12-24 CPU 预检已完成。两种骨干均通过真实训练图一批次、三阶段框与掩膜损失、参数更新、优化器和随机状态内存回读、验证首图单视图和四视图原图掩膜评分。CPU 批量 1，首步损失 R50 为 25.9987，R101 为 25.5859。单步检查仅验证接口。正式训练轨迹和精度以完整执行凭证为准。
