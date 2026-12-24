# 执行记录与复核入口

本目录只提供研发代码和汇总记录。公开复核无需权重。重训学生、在线推理与重新评分还需要原项目训练产物及数据，下文用参数名区分，不在仓库分发私有样本、逐图预测或模型权重。原始 HRSID 入口见 [HRSID 仓库](https://github.com/chaozhong2010/HRSID)。

## 已有汇总的复核

在本目录运行 `python -I -B -X utf8 summary.py --csv OUTPUT`。使用 Python 标准库校验锁定配置、文件摘要、分支配对、评分口径和前两轮计时，再按三个大船分支分别聚合。保留仓库中文件的 LF 换行。已有的 [汇总](results/summary.json) 必须逐字节一致。speed.csv 同列两个轮次，runs.csv 逐次给出所有检查到的指标。共享掩膜头只用第 0 组，不参与其他档位的三组均值。两轮原始测速表保留补齐、展开两行的空白精度。再执行 `python -I -B -X utf8 report.py --out OUTPUT`，生成带完整验证评分的 convolutions.csv、第三轮 deployment.csv 和可离线打开的 report.html。两次命令请指定同一输出目录。

## 在具备原产物的工作区推理

```text
python -I -B -X utf8 deployment.py --night NIGHT --model TRAIN1 --bank BANK --cache HULL --image IMAGE --variant half_trim --out PRED_JSON
```

输入为 800 × 800 的 HRSID 灰度影像。NIGHT 提供主路径检测与通用掩膜，TRAIN1 提供查询评分组件，BANK 为已有网络依赖的工件库，HULL 含第一组大船检测和掩膜权重。上述目录应与[主模型计划](../sar_efficiency_20261223/results/plan.json)和[大船训练记录](../sar_hull_20261224/results/training.json)对应。图像输出沿用项目的 COCO 压缩 RLE 结构，单图编号固定为 0。该命令会按需加载和捕获图，单次调用时间不能代表持续运行的 FPS。

推荐运行 `graph`、`half_trim`、`adaptive`、`quick`。长期运行可在一个进程初始化 `net = Deploy(a, [variant])`，预热 `net.prime()` 后重复 `net.predict(gray, image_id, variant)`。一次只允许一个调用者，内存池和部分后处理函数在进程内共享。多路并发未测。实验学生还需 `--private PRIVATE`，其中包含各学生目录下的 ema.pt。即使只比较一个学生，初始化也依赖教师工件。表格列的是该推理路径用到的参数，不能据此推断进程显存。

## 复现实验的依赖顺序

1. [分段计时](timing_base.py) 基于 [前一轮](../sar_priority_20261224/balance/) 的在线路径。训练执行 `distill.py --night NIGHT --private PRIVATE`。三套模型各自从头优化，教师冻结。训练产生的三个 train.json 按模型名组成 [training.json](results/training.json)。[微基准](kernel_test.py) 单独计时训练窗口。所有原始缓存应保留，重跑用独立工作副本和空输出目录。
2. [bench.py](bench.py) 的参数为 `--root`（HRSID JPG）、`--work`（原划分目录）、`--manifest`（原名单）、`--prior`（附加尺度结果）、`--private` 以及上述四个权重目录和 `--out`。用 [produce.py](produce.py) 添加 `--split val`，由 [assess_runs.py](assess_runs.py) 按 [evaluate_hull](../sar_hull_20261224/evaluate_hull.py) 的参数加 `--run PRIOR --private PRIVATE --data hrs --rep 0 --split val` 进行验证，然后执行 `assess_runs.py --decide`。纹理规则在 [routing_score.py](routing_score.py) 的验证阶段确定。
3. 测试预测运行 produce.py，使用 `--split test --pin` 加 decision.json 的 SHA-256。主路径和路由评分分别走 `score_replay.py main` 与 `score_replay.py routing`，同一组评分参数逐次指定 `--split test --rep 0`、1、2，路由另给 gate.json 的 SHA-256。大船分支的两组尺度预测来自核验过的归档，按相同图号逐张合并。计时与评分分开，计时每次完整前向。
4. [share.py](share.py) 从已核验的 half_trim 主路径开始，重新运行两组大船尺度，用通用掩膜替换大船掩膜。使用 `score_replay.py share` 分别评价 val 和 test，固定第一组。deployment.py 去掉图像参数并提供 root、work 和 private 可运行第二组耗时对照。[stream.py](stream.py) 的参数同 bench.py，按测试图纹理分层，在第三轮计时结束后才加载归档输出核对。
5. [kernel_val.py](kernel_val.py) 复用相同的主检测与候选查询，重算补齐批量和对角展开两套掩膜。生成阶段参数同 bench.py，评分阶段使用 kernel_val.py score 加 val 的评分参数。输出 [验证评分](results/kernel_val.json)。
6. 上述代码是针对本次冻结实验的复核入口，部分摘要、路径结构和图数有严格校验，无法用任意训练权重直接替换。若重新采集速度、改变种子或数据，应另建版本并保留新的选择记录，避免覆盖本轮冻结结果。

## 两次中断与处理

- 原始 [produce.py](produce.py) 在构造网络前验证了实验选择文件，随后 [timing_base.setup](timing_base.py) 把相同的参数字段用于主模型计划，导致原始预测回执的 decision 字段保存了模型计划摘要。首次测试评分在读取标签前因摘要不符而中止。保留原文件和失败事实。[复核入口](score_replay.py) 要求模型计划与实验选择两个摘要都符合本轮记录，同时核对验证来源、实际分支顺序、图数、引擎和预测内容，再执行原评分逻辑。新评分回执分别保存 decision_lock 与 model_plan。未依据测试分数重新选参。
- 第二轮首次启动在把逐通道权重放入密集卷积时遇到自动求导原地修改限制，尚未开始计时。只在构造推理权重时关闭梯度，重新从头运行这一整轮。原训练权重未被修改。
