# 联合训练配方与复验入口

[首轮对照](FIRST.md) · [九格位置实验](SUBPATCH.md) · [冻结双头起点](../rfdetr_main_20261222/HEADS.md)

## 具体更新范围

从项目保存的 RF-DETR Seg Nano 1.12.0、COCO 初始化的中心对齐 E24 EMA 5202 和 5203 加载各自的检测器。每份原模型训练过 17,640 步，另加载上一轮 FIT2937 各 735 步训练得到的 lie 和 Q-plain 双头。原模型的第四个空间块和先前复制、微调的第四块在不同分支。联合训练时这两个块都在计算图上。

| 设置 | 解冻范围 | 训练参数 |
|---|---|---:|
| head | 仅微调过的第四块副本、LIE 细节读出和质量头 | 110,623 |
| late | 上一行加投影、解码、分类、回归、原分割头、DINO 最后三块和输出归一化 | 14,587,510 |
| full | 将 DINO 解冻范围扩展到图像嵌入和全部 12 块 | 31,616,758 |
| 带算子版本 | full 加相应的零初始化残差分支 | 逐组统计见 trained.json |

参数量按加入优化器的参数计算。原模型采用 eval 路径保持单组查询和稠密掩膜。eval 不关闭自动求导。新增分支在训练时为 train，其余归一化层保留运行统计。离散 Top-k 和分离的提案框不通过最终损失反传，两阶段提案头没有加入额外监督。没有将全部 13 组训练查询及原版所有辅助损失恢复。适配脚本不改安装文件。

## 训练目标与匹配

- FIT 按 20261221 固定排列取前 384 张，每次 1 张，累积 4 张更新。两个基座各自使用相同图像顺序和初始化 5221。新增模块独立初始化。原 800 方形输入经验证预处理到 576，FP32。未用 DEV 标签更新参数。
- 每次使用当前 164 个查询的原始分类、框和 144 网格掩膜重新匈牙利匹配。分类、L1、GIoU、掩膜 BCE、Dice 的代价权重是 2、5、2、5、5。使用 SciPy 分配。匹配后按原始真值次序整理索引。监督掩膜在 800 原图上最近邻取点。
- 432 网格细节掩膜的损失为 5 倍 BCE 与 Dice 之和。每目标 1,296 个采样点，其中 75% 按当前原始掩膜的不确定度选择。为保留原预测能力，还加 0.5 倍[原网格和检测损失](../rfdetr_main_20261222/experiment.py)，后者为 5 倍原网格 BCE 与 Dice 加 0.25 倍检测项。检测项为 5 倍 L1、2 倍 GIoU 和 2 倍船类 focal 之和。
- 质量损失权重 0.5。匹配查询的目标是当前细节掩膜放大到 800 网格后，命中 IoU 0.50 至 0.95 十个阈值的比例。匹配权重为 1，未匹配查询为负，权重为 0.01 加 0.99 倍当前船类概率。目标构造停止梯度。质量头接收的框、原掩膜和分类预测也停止梯度，解码查询和空间特征允许反传。推理时先在船类混入 65% 质量概率，再与另一个槽位联合排序取前 100，保留船类。
- 单次反传后逐参数组以 0.1 裁剪，非有限值触发失败。AdamW，权重衰减 0.0001，96 步中前 19 步预热，随后余弦降至 5%。峰值学习率为 DINO 8e-7、投影和解码分别为 4e-6、原分割头 6e-6、细节 5e-5、质量 1e-4、新分支 4e-4。首两次更新记录梯度，第一步检查参数差，第二步记录活跃张量。

## 私有工作目录中的调用

GPU 解释器用项目 Python 3.10、PyTorch 2.10.0+cu130，CPU 评分解释器为 seal_gpu Python 3.8.17、pycocotools 2.0.7。以下示例从本目录运行。$Root 是项目私有输入根，$Archive 是 HRSID 归档，$Source 是原 UNet++ 源码根，$Prior 是上一轮 rf_main 工作目录，$Work 是新目录。所需数据、权重、逐图输出、绝对路径和完整第三方源文件都不随本报告发布。

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:RFDETR_TELEMETRY_ENABLED = "false"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$shared = @("--root",$Root,"--work",$Work,"--source",$Source,"--prior",$Prior,"--archive",$Archive)
& $Gpu -I -B -X utf8 ./fit_joint.py @shared --seed 5202 --name full
& $Gpu -I -B -X utf8 ./fit_joint.py @shared --seed 5202 --name sar6 --sites 6-sar
& $Gpu -I -B -X utf8 ./subpatch.py @shared --seed 5202 --name cells6 --sites 6-cells
& $Gpu -I -B -X utf8 ./subpatch.py @shared --seed 5202 --name bridge6 --sites 6-bridge
foreach ($name in @("full","sar6","cells6","bridge6")) {
    $case = Join-Path $Work "5202/$name"
    & $Cpu -B -X utf8 ./../rfdetr_main_20261222/score.py --root $Root --directory $case --names dev --workers 1 --out "$case/scores.json"
}
& $Cpu -B -X utf8 ./collect.py --root $Root --work $Work --prior $Prior --out ./results/new --cases full sar6 cells6 bridge6 --compare bridge6 cells6
& $Cpu -B -X utf8 ./overlap.py --root $Root --manifest "$Work/input_new.json" --results ./results/new
```

训练文件 updates.pt 仅包含本轮训练的参数和新增模块缓冲区。复验时保留相同相对路径的 train.json、updates.pt 并在空输出目录使用对应脚本的 --replay 开关。完整模型还依赖相同的基座与双头。脚本拒绝覆盖已有评估目录。训练与评估脚本读取图像，COCO 评分和成对复算另行读取标注。

## 额外配置

- head 使用 --depth -1，late 使用 --depth 3。其余默认 --depth 12。
- plain6、lie6、sar3、sar9 分别使用 6-plain、6-lie、3-sar、9-sar。multi 传入 --sites 3-sar 6-shuffle 9-tem 11-ps。第 3 块侧重局部对比，第 6 块使用学生 ShuffleUnitV1，第 9 块使用教师 CBAM 与空间序列注意力，第 11 块使用两路 DSConv。所有新分支只写图像 token。属于[旧组件的组合适配](../rfdetr_ops_20261222/SOURCE_MAP.md)。
- 第 6 块子格系列使用 subpatch.py，站点为 6-pooled、6-cells、6-bridge、6-misaligned、6-graybridge。逐组评估的种子数以结果表为准。
