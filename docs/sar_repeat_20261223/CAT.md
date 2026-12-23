# CAT 与历史 Mask R-CNN 的目标域监督对照

[实验协议](PROTOCOL.md) · [训练](cat_train.py) · [推理](cat_predict.py) · [指标实现](../sar_transfer_20261223/assess.py)

## 模型来源和可比范围

CAT 使用作者的 [CATNet 公开版本](https://github.com/yeliudev/CATNet/tree/64775d0885995f99f0547161abef6032db1b65aa)，从 `cat_mask_rcnn_r50_aug_6x_hrsid-0da9459c.pth` 初始化。通过[已核验的加载器](../sar_compare_20261223/cat_replay.py)核对三个模型模块、配置和权重，保留 DenseFPN、SCP、分层 RoI 特征提取及原生分类、框、RPN 和掩膜损失。HRSID 分类和掩膜头均为一类。单进程沿用加载器的 SyncBN 转普通批归一化。所有权重与缓冲区严格匹配。

第二条可选对照使用 MMDetection 的 Mask R-CNN R50 FPN 和项目历史 HRSID 第 50 轮权重，配置和权重按[历史复评](../sar_compare_20261223/replay.py)核对。该权重来自本地训练存档，不能称为官方发布的 HRSID 权重。旧配置保留 COCO 的 80 类输出，历史训练元数据仅有 ship。严格保留网络形状，目标域正样本标签为内部索引 0，分类损失仍包含其他输出，预测只保留索引 0，再映射至 COCO 类别 1。不存在改为单类后重新随机初始化的头。

| 模型 | 全部参数 | 更新参数 | 残差网络冻结范围 | 其余骨干批归一化统计量 |
|---|---:|---:|---|---|
| CAT Mask R-CNN 增强版 | 54,614,130 | 54,388,786 | stem 和第 1 残差阶段 | 更新 |
| 历史 Mask R-CNN | 44,396,336 | 44,170,992 | stem 和第 1 残差阶段 | 固定 |

两者采用相同的目标域采样、翻转和时间调度。各自使用原生框、掩膜和候选后处理。CAT 的[增强配置](https://github.com/yeliudev/CATNet/blob/64775d0885995f99f0547161abef6032db1b65aa/configs/hrsid/cat_mask_rcnn_r50_aug_6x_hrsid.py)原本包含多尺度训练，原生测试也有缩放。本轮为匹配项目协议，训练与测试统一使用原像素灰度图，居中补零至 800 × 800 后复制为三通道，交给各自预处理器归一化。CAT 预处理器对齐 64 的倍数，实际张量为 832 × 832，超出画布部分仅为末端填充，坐标尺度始终为 1。此前采用原生缩放的 HRSID 直接推理不能单独作为本轮受控的微调前基线。

## 监督和计时

仅用各自 `train.json` 与对应 JPG，`ssdd`、`rsdd`、`scene` 分别含 742、2736 和 2121 张。按随机排列遍历，耗尽后重新排列。使用 COCO 多边形栅格化真值，框和掩膜同步平移与翻转。原图、水平、垂直、同时水平和垂直翻转等概率。单卡 FP32 SGD，动量 0.9，权重衰减 0.0001，全局梯度范数上限 35，默认 batch 为 2。按[作者配置](https://github.com/yeliudev/CATNet/blob/64775d0885995f99f0547161abef6032db1b65aa/configs/_base_/schedules/schedule_3x.py)的基准学习率 0.01 与基准 batch 8 做线性缩放，默认得到 0.0025。`--lr 0.01` 可显式使用未经缩放的学习率。缩放、梯度裁剪和余弦调度均为本轮设定。

单卡时间预算以项目两个阶段各自的等价优化秒数之和给出。设第 n 步 GPU 同步完成时刻为 tₙ。n ≥ 2 时，等价优化秒数为 (tₙ − t₁) × n / (n − 1)。启动、数据预载与第 1 步的实际开销不计入预算，在余下各步保留取样、预处理、计算、反传及同步开销。前两步学习率均从峰值的 0.1% 起步，按等价优化时间进度在前 5% 线性预热，随后余弦下降至峰值的 1%。按最近至多 20 个非首步用时的最大值乘 1.30、至少 0.25 秒预留下次更新的时间。预计会触及上限时提前结束。若系统抖动使实际等价时间仍超限，程序报错并拒绝导出合格权重。成功时保存最后一次更新，无 EMA，无测试集选轮。

`train.json` 中 `elapsed` 是含准备与首步的总秒数，`first_seconds` 记录到首步结束的累计秒数，`equivalent_seconds` 是与预算 `max_seconds` 对照的计量值。另存实际步数、样本抽取次数、种子、学习率序列、抽样与翻转顺序摘要、训练集及来源指纹、显存峰值和权重指纹。仅给 `--steps` 时按步数进度，两个上限同时给出时按时间进度且先达到者停止。使用 `--replay-schedule` 指向既有训练记录可按相同步数和逐步学习率重新训练，不同时给时间或步数上限，并核查实际抽样顺序。硬件负载改变时，固定时间重新训练的步数可以不同。回放不保证 CUDA 逐位相同。

## 调用

在项目根目录通过已核验的 Python 环境运行。示例中的环境变量由调用者指向本机数据根、CAT 源码目录、公开权重目录、此次预算及两个全新输出目录。

```powershell
$common = @('--local', $env:SAR_REPEAT, '--domain', 'scene', '--repo', $env:CAT_REPO, '--weights', $env:CAT_WEIGHTS)
& $env:MM_PYTHON -I -B -X utf8 docs/sar_repeat_20261223/cat_train.py @common --check --batch 2
& $env:MM_PYTHON -I -B -X utf8 docs/sar_repeat_20261223/cat_predict.py @common --check
& $env:MM_PYTHON -I -B -X utf8 docs/sar_repeat_20261223/cat_train.py @common --batch 2 --seed 9201 --max-seconds $env:BUDGET_S --out $env:CAT_FIT
& $env:MM_PYTHON -I -B -X utf8 docs/sar_repeat_20261223/cat_predict.py @common --fit $env:CAT_FIT --out $env:CAT_TEST
```

替换域名即可用于另外两组划分。历史模型把公共参数中的 `--repo` 和 `--weights` 换为 `--model maskrcnn --mm` 加含 `SAR_maskrcnn` 的目录。显存不足会直接失败，若改用 batch 1，需独立新目录、从初始权重重训并披露更改，默认学习率也随之减半。

## 预测、验证和限制

推理只读 `test_images.json` 指定的测试图与模型记录，不读取测试真值。每图依次旋转 0°、90°、180°、270°，各视图使用原模型候选和后处理，反向旋转后裁去零填充并丢弃空掩膜。0° 结果按分数取至多 100 个。四视图按分数降序稳定排序，原图坐标下以掩膜 IoU 大于 0.60 贪心去重，再取至多 100 个。四次预热后，从解码好的灰度图到原图 RLE 计时，含补边、后处理与回映，扣除文件读取和写出。单视图在第一个视图结束时同步截时，四视图以同一起点到融合结束再次同步。单视图复用第一次推理，不能将两项耗时相加估计实际运行时间。

训练目录含 `model.pt` 与 `train.json`。测试目录含 `cat.jsonl`、`cat4.jsonl` 和 `receipt.json`，历史模型对应 `maskrcnn`、`maskrcnn4`。每个键的吞吐和延迟在 `timings` 中，预测摘要在 `outputs` 中，可由 `assess.predictions` 读取。逐图预测、原图、真值和权重保留本地。

脚本交付时，CPU 预检环境为 PyTorch 2.0.1+cu118、MMCV 2.1.0、MMEngine 0.10.3 和 MMDetection 3.3.0。MMCV 编译 CUDA 与 PyTorch 均报告 11.8。CAT 在 SSDD 和按景隔离 RSDD、历史模型在公开 RSDD 的真实样本上通过了单步反传。两模型分别以按景隔离 RSDD 和 SSDD 的首张测试图验证四旋转回映。CPU 预检没有输出权重和预测。此项检查仅证明数据及模型接口可用，GPU 运行情况与精度以正式执行的记录为准。墙钟预算不能控制预训练投入、收敛程度或 FLOPs。
