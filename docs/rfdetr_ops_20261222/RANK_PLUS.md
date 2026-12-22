# 单视角重排的特征组合与权重选择

2026-12-22 · [基础排序试验](RANK.md) · [四模型拟合与比较](rank_joint.py) · [保存与迁移](rank_frozen.py) · [逐候选核验及独立复算](rank_export.py)

**只按 FIT109 选权重时，两个检测器种子的 AP 一降一升。** 在 HRSID DEV705 上，四个回归器均分、混合权重 0.80 相对原 `context` 方案的 AP 变化为 −0.018、+0.104 点。另用 DEV705 自身选择 0.50 时，两次增量为 +0.075 和 +0.103 点。后一项反映开发集探索结果，不能作为独立复验。所有比较都固定同一条单视角链路的候选、查询、框和最终掩膜。

## 固定输入和监督

两种子均使用中心对齐、共同监督的 E24 EMA，接原分割头末块微调 `last`，再以 [NORA 的 mean8](nora_grid.py) 处理边界。mean8 使用三个小点头的平均占据率，按独立增删的正收益决定次数。以下比较只改变随后用于评分的置信度。原检测分数低于 0.03 的候选保留原分，全程保留 5202 的 67,386 个和 5203 的 64,859 个映射候选。计分采用 DEV705 全部 1,782 条原标注、COCO 掩膜 AP 和每图 100 个候选上限。

四个回归器均用原检测器 5202 的 FIT109 输出学习。109 幅图来自 109 个来源前缀，共 496 条标注，10,488 个候选中有 2,088 个进入拟合。每条候选以原排序下 10 个 COCO 阈值的一对一命中比例为目标。FIT 是检测器训练集的一部分。按来源五折交叉拟合仅隔离评分器的监督。分折、树模型的随机种子固定为 5217。

| 模型 | 输入 | 回归器 |
|---|---|---|
| context | 原分数、形状及同图候选关系共 19 维 | 直方图梯度提升树 |
| posterior | context 加 6 项掩膜 logit 和概率统计 | 同上 |
| query | posterior 再加 10 项框与类别统计 | 同上 |
| extra | 与 query 相同，缺失特征填 −1 | 160 棵极端随机树，每叶至少 12 个样本，每次分裂取 70% 的特征 |

直方图梯度提升树的超参数沿用[基础重排](rank.py)。评估时，19 维特征来自 NORA 写回后的实际掩膜，框相对位置和概率特征来自写回前的捕获。原掩膜面积在 32 至 1,023 像素时才有保存的掩膜 logit。缺失概率由提升树本身处理。附加的两种组合为 `blend` 和 `ensemble`，前者平均 context 与 query，后者平均全部四组预测。各模型输出先限制在 0 至 1，再求均值。

## 训练侧的选择

对原检测分数 $s$ 和预测命中比例 $q$ 使用 $s'=(1-\alpha)s+\alpha q$。六种回归或组合方式各比较十个权重，依次为 0.15、0.25、0.30、0.35、0.40、0.50、0.60、0.70、0.80、0.90。**按合并后的 FIT109 折外 AP 选择**，四模型均值配 0.80 得 55.406 AP 和 59.449 AP75。原 context 配 0.30 得 55.314 AP 和 59.186 AP75。四模型配 0.60 时为 55.404 AP，接近最佳值。这组样本不足以确认精确最优权重。

| 方案 | 5202 AP | 5202 AP75 | 5203 AP | 5203 AP75 |
|---|---:|---:|---:|---:|
| last + mean8，原分 | 57.1673 | 67.7402 | 56.6788 | 66.1234 |
| 基础 context，0.30 | 57.7197 | 68.0462 | 57.2448 | 66.6585 |
| FIT 选择的四模型，0.80 | 57.7017 | 68.0016 | 57.3490 | 66.8888 |

## 单列的 DEV705 选型

在同一批 DEV705 图像上再比较全部 60 项，先算各自相对基础 context 的两个 AP 差，再选两个差值中较小者最高的配置。该规则选到四模型 0.50。5202 的单次最高 AP 为 57.7945，5203 的单次最高 AP 为另一个权重 0.60 的 57.3831。下表统一用 0.50，避免逐个检测器挑选权重。

| 相同权重 0.50 | 5202 AP | 5202 AP75 | 5203 AP | 5203 AP75 |
|---|---:|---:|---:|---:|
| context | 57.7728 | 68.0039 | 57.3589 | 66.7255 |
| posterior | 57.7396 | 68.1543 | 57.2478 | 66.7465 |
| query | 57.7422 | 68.1258 | 57.3125 | 66.8805 |
| extra | 57.7008 | 68.0760 | 57.2702 | 66.7520 |
| 两模型均值 | 57.7883 | 68.0860 | 57.3555 | 66.8485 |
| 四模型均值 | 57.7945 | 68.1433 | 57.3474 | 66.8894 |

相同权重下，四模型相对 context 的 AP 变化仅 +0.022、−0.012，AP75 变化为 +0.139、+0.164。不能将调权后的全部增量归因于附加特征。在原分数不变时，额外检查了只对原掩膜水平外接框短边不超过 16 像素的候选采用 mean8。两次 AP 为 56.796、56.481，低于对全部符合原面积条件的候选应用 mean8。

## 保存与独立复算

两个方案共用四个拟合完成的回归器，区别仅为混合权重。以下均相对于本轮私有输出目录下的 `rank/joint/`。回归器、逐候选缓存和预测仅本机保留。公开材料只需汇总结果及代码。

| 内容 | 相对路径 |
|---|---|
| 共用模型与参数摘要 | `models/estimators_PRIVATE.joblib`、`models/models.json` |
| 拟合及扫描汇总 | `fit.json`、`sweep.json`、`models/model_parity.json` |
| FIT 选型配置及预测 | `fit_selected/selection.json`、`fit_selected/{5202,5203}/RERANKED_PREDICTIONS_PRIVATE.jsonl` |
| DEV 选型配置及预测 | `dev_selected/selection.json`、`dev_selected/{5202,5203}/RERANKED_PREDICTIONS_PRIVATE.jsonl` |
| 两种选择的独立复算 | `fit_selected/verification.json`、`dev_selected/verification.json` |

重载保存的模型后，两个种子各自的 60 个配置都逐分数精确复现。重排后的 JSONL 按新分数稳定降序，保存原查询身份、原始名次和对应检测框。两个配置均逐条核对框和掩膜。5202、5203 的分数分别改变 8,995、7,840 个。图内名次变化数在 0.80 时为 14,634、11,924，在 0.50 时为 8,993、7,569。一个分数变化可同时影响多个候选的图内名次。

扫描阶段依据单类、无忽略项、每图不超过 100 个候选的条件加速重匹配。两组选型均由 pycocotools 2.0.7 正式计分，再用 2.0.11 从保存的文件独立复算，原分和重排的 AP、AP50、AP75、APs、APm、APl、AP90、AR100 最大绝对差均为 0。

## 复现命令

路径变量见 [RANK.md](RANK.md)。`$Py` 为原 scikit-learn 环境，`$VerifyPy` 为装有 pycocotools 2.0.11 的检测器环境。先准备两种子的 last、mean8 预测、原查询捕获及基础重排对照 `$Work/rank/nora_last.json`，使用一个新的目标目录。只加载自己保存的模型文件。

```powershell
$Code = "docs/rfdetr_ops_20261222"
$J = "$Work/rank/joint"
foreach ($Phase in "fit","eval","export") {
    & $Py "$Code/rank_joint.py" $Phase --root $Root --work $Work --fit $Fit --out $J
    if ($LASTEXITCODE -ne 0) { throw $Phase }
}
& $Py "$Code/rank_frozen.py" save --root $Root --work $Work --fit $Fit --joint $J --models "$J/models"
foreach ($Mode in "fit_selected","dev_selected") {
    $Dest = "$J/$Mode"
    & $VerifyPy "$Code/rank_export.py" verify --root $Root --reference "$Dest/reference.json" --selection "$Dest/selection.json" --out $Dest --runs "5202=$Work/nora/5202_last/mean8" "5203=$Work/nora/5203_last/mean8" --queries "5202=$Work/5202/dev/last" "5203=$Work/5203/dev/last"
    if ($LASTEXITCODE -ne 0) { throw $Mode }
}
```
