# 复算与重跑

[权重与目录](WEIGHTS.md) · [方法和训练预算](METHOD.md) · [历史方案摘要](results/plan.json) · [测试前锁定说明](refine-logs/PROTOCOL.md)

所有命令都在本目录运行，使用 PowerShell。变量 `$gpu` 与 `$cpu` 为 Python 可执行文件的完整路径，`$root` 指 HRSID JPG 目录，`$png` 指原始 PNG ZIP，`$work` 指新建的私有工作目录。数据获取见 [HRSID 官方仓库](https://github.com/chaozhong2010/HRSID)。不随代码提供图像、全量标注、权重和预测。

- 本次 GPU 端为 RTX 3090 Ti，Python 3.10、PyTorch 2.10、torchvision 0.25、Transformers 5.1、OpenCV 4.11。还需 NumPy、PyYAML、pycocotools。CPU 端为 Python 3.8.17、NumPy 1.23.5、pycocotools 2.0.7、OpenCV 4.8。先准备 [WEIGHTS](WEIGHTS.md) 中同名权重、配置、仓库树 JSON 与拆分名单。当前推理路径只需两份 R101、一份 R50 micro、三份框精修器及一份像素校正器。
- 禁止 Python 优化开关关闭断言。脚本多采用新建模式，重跑需使用全新的输出目录。缓存按输入摘要和组合核对，复用前确认没有换代码、权重、数据或精度。验证与测试的目录分开。每条命令成功退出后再运行下一条。
- [freeze.py](freeze.py) 用于核验这一次执行绑定的原文件。有些散列包含计时信息，另一次训练或重跑不能沿用此次签名。重跑用独立目录和新摘要，不能覆盖当前记录或声称预测逐字节相同。即使固定种子，GPU、算子和精度差异仍可能改变结果。

## 输入与训练

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
$manifest = "$work/image_only.json"
& $cpu -I -B -X utf8 make_manifest.py --png $png --split "$work/rs_test.txt" --out $manifest
& $cpu -I -B -X utf8 split_audit.py --root $root --work $work --published . --out "$work/split_audit.json"
& $cpu -I -B -X utf8 data.py --root $root --work $work
& $gpu -I -B -X utf8 native_head.py --work $work
```

PNG 仅用于复建原有图像 ID 清单，脚本没有读取测试标注。重建得到与原清单相同的 SHA256，末尾为 `eda3ee1b`。训练与推理的像素实际取自 JPEGImages1.zip 和 JPEGImages2.zip。训练记录中的 ID 总数、有效窗口数、梯度及 EMA 检查见 [native_train.json](results/native_train.json)。

## 先验证，再复算固定方案

脚本的检测输入为单图或单片。主流程中多份独立检测器允许并发，必须等九份缓存全部完成才合框。下例展示串行命令。先用 val。切换到 test 前先单独冻结代码、选择、验证摘要和权重。下例不会自动跑两次。

```powershell
$split = 'val'
$folder = "$work/${split}_rr"
$out = if ($split -eq 'val') { "$work/lock_val" } else { "$work/official" }
$labels = if ($split -eq 'val') { "$root/annotations/train2017.json" } else { "$root/annotations/test2017.json" }
$plan = Get-Content -LiteralPath results/plan.json -Raw -Encoding utf8 | ConvertFrom-Json
$arms = $plan.arms
& $gpu -I -B -X utf8 boxes.py --root $root --work $work --manifest $manifest --split $split --models grown_r101_full r101_full --views 1024_0 1280_1 1024_2 1280_3
& $gpu -I -B -X utf8 boxes.py --root $root --work $work --manifest $manifest --split $split --models r50_micro_full --views 1024_0
& $cpu -I -B -X utf8 proposals.py --work $work --split $split --recipe rr --floor 0.015 --out $folder
& $gpu -I -B -X utf8 refine.py --root $root --work $work --folder $folder --manifest $manifest --batch 32 --tta 4 --nets 0 1 2 pixel local
& $cpu -I -B -X utf8 joint.py --folder $folder --out $out --workers 5 --names @arms
```

确认输出目录中 receipt.json 的摘要与预测一致、名单全覆盖、与计划一致之后才评分。

```powershell
$report = "$work/${split}_score.json"
& $cpu -I -B -X utf8 evaluate.py --gt $labels --split $split --directory $out --base ref --draws 1000 --workers 3 --out $report
& $cpu -I -B -X utf8 paired.py --gt $labels --directory $out --report $report --out "$work/${split}_pairs.json"
& $cpu -I -B -X utf8 independent.py --gt $labels --split $split --directory $out --name weak_q --out "$work/${split}_check.json" --export "$work/${split}_private.coco.json"
```

独立读入器先把逐图 JSONL 还原成标准 COCO 实例列表，再从该列表文件调用 COCO.loadRes 和 COCOeval。它与主评分共用 pycocotools，能查格式、顺序、ID 和汇总差异，不能检测该库共通的错误。原标注 ID 和原图面积规则保持不变。按前缀整组重采样，固定每图匹配结果后重复加权，使用所有原图等权时核对每个 IoU 阈值的 AP。

## 探索、等参数对照和敏感性

- 验证检测对照使用 `--recipe r`、`--recipe hybrid`、`--recipe rr`，为每一组使用新文件夹。hybrid 在 r 的基础上另跑 `--models dinov2_detector_full sat_detector_fixed --views 1024_0 1024_2`。对应各轮 results 文件中的 results 键是参数名。文件名以 joint 结尾的轮次使用 joint.py，其余探索轮次用 decode.py。图像覆盖与评估器不变。部分代码路径要求全部五份概率缓存。
- [repeat.py](repeat.py) 仅用已结束的 val_rr 和训练缓存。每组在新进程中以 `--root $root --work $work --kind point --seed 5281 --out "$work/fit_point_5281.json"` 运行，另跑 spatial 5282、point 5282。spatial 5281 用主模型。以 `$work/replicas/point_5281/val` 等作 joint.py 的输入。若存在未写完训练报告的首次目录，首次重试进入该目录下的 `retry`，本次 point_5281 的有效输入为 `$work/replicas/point_5281/retry/val`。固定 `--names ref weak_q no_native weak_one polygon one`，验证评分以 no_native 为基线。
- [profile_val.py](profile_val.py) 仅分析验证集每个真值实例的最高候选 IoU。参数为 `--gt`、`--directory`、`--report`、`--out`，对应验证标注、逐图预测目录、验证分数、新报告路径。
- [sensitivity.py](sensitivity.py) 用 select 子命令和 `--root --work --published --private --out` 在评分前准备私有去重名单和汇总。score 子命令用 `--gt --directory --report --selection --private --out`，分别是官方标注、冻结预测目录、全量分数、筛选摘要、私有名单、新报告路径。只用于额外敏感性分析。

## 此次锁定的原始顺序

先将探索记录和 lock_val.json 写入 results，运行 `freeze.py --work $work --manifest $manifest --plan results/plan.json` 创建计划。发布 [5181938](https://github.com/bingzhi495-creator/SAR-SEAL-research/commit/51819388049d8f122a88fd03839804af463f7472) 后以 `--pin 07fc9b28111be58c4e3238fcb0509a16c8d609c0e2465528ce5db1c6b9a173c1` 校验。官方预测生成后再加 `--receipt results/predictions.json`，核对配置和内容散列，成功后再运行评分器。复核历史结果需要对应私有资产。第三方可以重跑同一配方，不能仅凭公开的聚合数值复验每个实例。
