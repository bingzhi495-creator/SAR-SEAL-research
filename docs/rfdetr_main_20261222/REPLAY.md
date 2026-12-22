# 复现与推理

[主结果](README.md) · [接线图解](HEADS.md) · [评分核查](refine-logs/EXPERIMENT_AUDIT.md)

## 本轮保存内容

使用 RF-DETR 1.12.0 对应的项目 GPU 环境运行检测器，Python 3.10，单卡 FP32。指标复算使用项目 CPU 评分环境，Python 3.8.17 和 pycocotools 2.0.7。父目录中还依赖 [E24 加载和数据入口](../rfdetr_geofield_20261221/real/engine.py)、[监督与旧算子适配](../rfdetr_ops_20261222/heads.py)、[核对旧源码](../rfdetr_ops_20261222/source_heads.py)及[配对评分](../rfdetr_ops_20261222/paired.py)。源码仓库不含原始图像、标注、模型权重、运行环境或逐图预测。本入口供持有相同项目输入的环境使用。

原始训练和复算均分阶段执行。下列 PowerShell 示例沿用项目变量，并假定当前目录是本实验目录。GPU 与 CPU 解释器分别记为 `$Gpu` 和 `$Cpu`。项目私有数据根、影像归档、UNet++ 源目录分别记为 `$Root`、`$Archive`、`$Source`。新实验使用空目录 `$Fresh`，已有训练结果根记为 `$Work`。

## 用已经训练的权重做单次前向

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:RFDETR_TELEMETRY_ENABLED = "false"
$common = @("--root",$Root,"--archive",$Archive,"--source",$Source,"--work",$Work)
& $Gpu -I -B -X utf8 ./integrate.py @common --seed 5202 --name new_lie65 --detail lie --quality plain --alpha 0.65 --expect cross/dev/direct_plain65
& $Gpu -I -B -X utf8 ./integrate.py @common --seed 5202 --name new_plain65 --detail lie --quality plain --alpha 0.65 --upstream offset/a2-plainO --expect cross/dev/plain_plain65
& $Cpu -B -X utf8 ./score.py --root $Root --directory "$Work/5202/replay/dev" --names new_lie65 new_plain65 --out "$Work/new_checks_5202.json" --workers 2
```

切换到 5203 时同时更换参数和路径中的编号。每次推理使用新名称，避免覆盖已有输出。直接方案用每份基座自己的 fine/lie.pt、fine/Q-plain.pt 和 fine/train.json。增加第二层偏移时还需要 offset/a2-plainO.pt 或 offset/a2-psO.pt 和相应训练记录。完整模型仍需要原始 E24 EMA。加载时严格核验摘要。单次接口返回 probabilities、pred_boxes 和 pred_masks。已实测只支持单张输入，模型预处理后为 576 方形。权重比例在模型内应用，不能对 probabilities 再做 sigmoid。

## 从原始 E24 权重训练和评分

```powershell
& $Gpu -I -B -X utf8 ./replay.py --root $Root --source $Source --archive $Archive --work $Fresh --cpu $Cpu --workers 4 --old $Original --prior $Previous --extra $PreviousExtra
```

`$Original` 为已完成的原模型逐图回放根，供原始摘要核对。`$Previous` 和 `$PreviousExtra` 为[上一轮](../rfdetr_ops_20261222/REPLAY.md)主结果及补充导出。去掉这两项可以只训练和评估当前主网络，跳过有历史依赖的候选重排。历史回放要求旧摘要、原始查询映射和得分一致。若环境差异导致不一致应先定位差异。需要相同的 Instance-RSDD 子集完成外部检查。独立的 [timing.py](timing.py) 使用与 integrate 相同的 common 参数，另传 --seed 和 --out。

[replay.py](replay.py)把分别执行过的命令整理为串行入口，检查过参数和语法，未在第三个新目录再整套训练。正式计分来自各阶段原始预测和评分复算。单项入口见 [experiment.py](experiment.py)、[deform.py](deform.py)、[heads_inside.py](heads_inside.py)、[stack.py](stack.py) 和 [cross.py](cross.py)。[validate.py](validate.py)逐项对照训练参数文件、原分数、汇总表、区间和完整前向输出。对开发集评分使用 [score.py](score.py)，外部检查使用 [reserve.py](reserve.py)。

## 已核验的 COCO 格式输出

[deliver.py](deliver.py)接收原始 JSONL 路径与预期摘要，导出标准 COCO 分割预测并重读，校验顺序、八项分数和 IoU 0.50 匹配。原预测只保留在本地。以下摘要包含文件长度、预测数量、SHA-256 和复算结果。

| 配置 | 结果摘要 |
|---|---|
| 推荐网络，保留原采样 | [5202](results/delivered_direct_5202.json) · [5203](results/delivered_direct_5203.json) |
| 单次原图最高，普通偏移 | [5202](results/delivered_top_5202.json) · [5203](results/delivered_top_5203.json) |
| 单模型精修加重排 | [5202](results/delivered_refined_5202.json) · [5203](results/delivered_refined_5203.json) |
| 双模型与翻转精修后再排序 | [合并结果](results/delivered_fusion.json) |
