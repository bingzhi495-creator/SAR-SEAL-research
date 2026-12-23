# 历史评分复算与重新训练

[主结果](README.md) · [冻结配方](LOCK.md) · [原研究的数据和上游模型](../sar_design_20261222/README.md) · [夜间分支](../sar_night_20261223/README.md)

## 只看或复核公开记录

直接打开 [comparison.html](comparison.html) 可离线查看。入口脚本 [inspect_results.py](inspect_results.py) 仅依赖 Python 标准库，读取本目录 results 下的聚合文件。它在全新输出位置独占创建 comparison.html，已存在的文件不会被覆盖。可在单独副本中只放脚本和 results 后重新生成。对应原始运行的脚本、输入指纹和结果见[终检](refine-logs/FINAL_AUDIT.md)。Git 换行转换会改变指纹，原始比特复算需保留发布文件的原始换行。

## 本地重复训练与验证

使用[官方 HRSID JPG 数据](https://github.com/chaozhong2010/HRSID)。训练数据与记录按[先前研究](../sar_design_20261222/README.md)准备。先生成训练窗口、旧检测器、RF 检测器与[夜间分支](../sar_night_20261223/README.md)。发布库不含数据、训练缓存、权重、逐图预测与私有索引。不同环境重训可能得到不同权重和分数。重新训练的运行应使用全新的记录目录和实际摘要。

以下 PowerShell 示例在本目录执行。$cpu 和 $gpu 分别为原 CPU 评估与 GPU 训练解释器，原环境对应 Python 3.8.17 和 3.10.13。$root 为数据集根目录，$work 为旧研究目录，$night 为已结束的夜间运行，$bank 为独立新建的空白运行根，$init101 为校验过的通用 ImageNet ResNet-101 权重。所有路径均由复算方在本地提供。

```powershell
$base = @("--root", $root, "--work", $work)
$val = @("--root", $root, "--work", $work, "--night", $night, "--bank", $bank, "--gpu", $gpu)
& $cpu -I -B -X utf8 factor.py @base --night $night --gpu $gpu --out "$bank/cross"
foreach ($v in @("native", "resize")) {
    & $gpu -I -B -X utf8 project.py --work $work --night $night --variant $v --out "$bank/$($v)8501"
}
foreach ($v in @("profile", "mean")) {
    & $gpu -I -B -X utf8 shore.py fit @base --variant $v --out "$bank/$($v)8401"
}
& $gpu -I -B -X utf8 scale101.py @base --init $init101 --out "$bank/deep8201"
foreach ($m in @("pilot", "edge_matrix", "controls", "deep_matrix")) {
    & $cpu -I -B -X utf8 multi.py @val --matrix "$m.json"
}
```

切块诊断由 [dense_views.py](dense_views.py) 用 d_base_8201 和 both 档生成 tiles，再分别执行 multi.py 配 windows.json，retain.py 配 retain.json。其他验证诊断包括 [risk.py](risk.py)、[corroborate.py](corroborate.py) 和 [polyprobe.py](polyprobe.py)。[verify.py](verify.py) 以两个或多个完成目录和成对比较项为输入。全套私有输出齐备后可在空白目录用 [inventory.py](inventory.py) 检查各自评分摘要。训练实现细节见[监督和轮廓](INTERIM.md)、[提案来源](SOURCES.md)及[切块](DENSITY.md)。

## 以同一份原始权重重放官方输入

只有同一份完整本地运行资料可以复核 [locked_plan.json](results/locked_plan.json) 的全部指纹。重新训练时应按训练实际重新生成验证报告和 [lock_recipe.py](lock_recipe.py) 清单，不应把现有摘要作为新实验结果。$manifest 为无标注的测试图像 ID 对照，$out 为独立全新目录，放在输入目录之外。保留旧系统的私有 official_own、official_extended 与已冻结 RF 框。下面只在上一步成功退出、控制台给出的摘要与独立保存记录相符时执行下一步。

```powershell
$plan = "results/locked_plan.json"
$pin = "3391da2062bd564d816d20343cb9bc8275c80a6423048493e7a263a898fc0a15"
& $cpu -I -B -X utf8 locked_gain.py @val --manifest $manifest --out $out --plan $plan --pin $pin
```

封存成功后，$seal 取上一步 SEALED 后的摘要。主评估 VERIFIED 输出为 $sha，二级比较 COMPLETED 输出为 $secondSha。分层使用修正后的 COCO 匹配检查。只有 score/summary.json、paired.json、thresholds.json 三份结果可以作为候选聚合文件复核发布。

```powershell
$score = @("--root", $root, "--work", $work, "--pred-root", $out, "--plan", $plan, "--pin", $pin, "--sealed", "$out/sealed.json", "--seal", $seal)
& $cpu -I -B -X utf8 score_locked.py @score --out "$out/score"
& $cpu -I -B -X utf8 paired_systems.py @score --primary "$out/score/summary.json" --sha $sha --out "$out/paired.json"
& $cpu -I -B -X utf8 thresholds_coco.py @score --primary "$out/score/summary.json" --sha $sha --secondary "$out/paired.json" --second-sha $secondSha --out "$out/thresholds.json"
```
