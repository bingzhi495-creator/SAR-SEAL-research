# 如何重放高分配置

从[训练与评估条件](PROTOCOL.md)中的闭合输入开始。需要本地原图、相同划分、E24 EMA、原配方微调的 last、原 ROH 权重以及相同的项目代码。完整标注、模型权重、缓存与逐图预测均留在本地。下列命令针对当前实验的输入结构。历史校准之外未额外使用 DEV 标注训练。比较不同组合和选取权重使用了 DEV 的指标。

## 从四个前向得到两套预测

1. 对 5202 和 5203 各取原图与水平翻转。使用原不确定点配方微调第四块的 `last`，输入 576。主干、分类、框和查询冻结。先恢复每个检测器在原图上的完整预测，再将翻转的框和掩膜逆变换。两模型各需要两次 RF-DETR 前向。
2. [mirror.py](mirror.py) 按两个原图的查询列表分别做匹配。每列表保留全部映射候选和原分数，仅允许前 24 条向其他三个来源借用掩膜。最低框 IoU、144 格掩膜 IoU、相对分数分别为 0.65、0.60、0.50。每个来源内一对一。d4equal 给原平面 50% 权重，其余 50% 按对方分数乘两种 IoU 的比例分配。没有匹配的候选保持原样。两个输出共用四次前向，无法当作独立重复。
3. 在 800 原图上，以 [NORA](NORA.md) 的 meanF 规则做边界写回。随后按[四回归器](RANK_PLUS.md)预测的质量均值和原打分各占一半的方式重排。精修和评分分开，框、查询、原身份随分数一起重排。
4. [union_share.py](union_share.py) 调用 [union.py](union.py) 的 agree75。原图二值掩膜 IoU 至少为 0.50 时，按置信度从高到低，在另一列表尚未配对的候选中选择 IoU 与对方分数乘积最大者。保留配对中高分一方的掩膜。设两分数为 $h\ge l$，掩膜交并比为 $u$。配对分数为 $(0.75h+0.25l)(0.65+0.35u)$，落单分数为 $0.75h$。再排序取前 100。最终配方不额外执行 NMS。

## 实验重放

使用新的输出目录。模型环境为 $Py，CPU 评分环境为 $Cpu，两者版本见[质量评分说明](RANK.md)。$Extra 存放追加的跨模型分支。先按[协议](PROTOCOL.md)完成 views、anchor 和 anchor_more，再按[重排迁移](RANK_TRANSFER.md)生成 $Models。完整实验预存了八视角并检查上游的两视角文件，获胜路径的实际输入只有 id 和 h。四次前向没有计入缓存生成的其他对照、NORA、CPU 重排及合并用时。

```powershell
$C = "docs/rfdetr_ops_20261222"
foreach ($S in 5202,5203) {
    & $Py -I -B -X utf8 "$C/mirror.py" --work $Work --output $Extra --seed $S
    $Q = "$Extra/mirror/$S/d4equal"
    $N = "$Extra/nora/${S}_d4equal"
    $Dest = "$Extra/rank/${S}_d4equal"
    & $Py -I -B -X utf8 "$C/nora_native_cuda.py" --root $Root --old $Old --archive $Archive --capture $Q --out $N --workers 6 --cuda-repair
    & $Py -I -B -X utf8 "$C/nora_grid.py" --old $Old --folder $N --workers 6 --names raw su5217 su5218 su5219 mean8 meanF free45
    & $Py -I -B -X utf8 "$C/nora_score.py" --root $Root --folder $N --workers 6
    $Opts = @("--root",$Root,"--out",$Dest,"--runs","mean8=$N/mean8","meanF=$N/meanF","--queries","mean8=$Q","meanF=$Q")
    & $Cpu -B -X utf8 "$C/rank_frozen.py" transfer --workers 2 --models $Models @Opts
    & $Py -I -B -X utf8 "$C/rank_export.py" verify --reference "$Dest/reference.json" --selection "$Dest/selection.json" @Opts
}
& $Py -I -B -X utf8 "$C/union_share.py" --root $Root --extra $Extra
& $Cpu -B -X utf8 "$C/export_best.py" --root $Root --extra $Extra --out $Work
```

[export_best.py](export_best.py) 要求本轮配置被正确识别并检查导出内容。它会在本地生成标准 COCO 预测和可公开的[复算摘要](best.json)。checkpoint 和原始数据没有打包为独立部署程序。

## 对照与汇总

- [union.py](union.py) 使用 `--root $Root --work $Work --extra $Extra --mode two`。single 读取两份单视角 last 的 mean8，two 和 eight 分别读取 a2tight 和 a8tight 的 meanF。直接连接、NMS、配对和一致性评分均在相同输入下比较。single 与 two 同时改变了精修规则，不能将全部差值归于翻转。
- [stack.py](stack.py) 从 `--work $Work` 读取冻结分类头与质量头分数，`--runs "5202_a2tight_meanF=$Extra/rank/5202_a2tight/meanF"` 这样的参数指定已经复核的四模型输出，`--out "$Extra/stack/5202_a2tight"` 为新目录，另传 `--root $Root`。5203、a8tight、d4equal 同理。两模型都完成后用 [union_heads.py](union_heads.py) 的 two、eight、share 模式接入 both25。对 5202 和 5203 分别训练的检测头始终使用原 576 原图上的查询，匹配原查询编号，不再做额外检测。
- [reserve.py](reserve.py) 使用 `--root $Root --work $Work --old $Old --out "$Work/rank/reserve.json"`。先对 heads 和 ops 两组运行 [heads.py](heads.py) 的 eval 并指定 `--split rsdd`。该组沿用前轮历史 74 图的默认图像处理和允许矩阵乘法 TF32 的设置。没有给主组合做跨域校准。
- [collect.py](collect.py) 接受 `--old $Old --work $Work --extra $Extra --out $Out`，仅在完成全部分支并按原实验名保存后汇总。scores.csv 的 family 标识分组，scoring 中 native 是本组重排前的分数。joint 组的权重扫描仅存四项，其他留空。seed 列对 d4、a16、share 等混合组表示锚来源。用 [browse.py](browse.py) 加汇总目录路径可生成交互表。
