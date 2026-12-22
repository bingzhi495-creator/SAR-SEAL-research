# 冻结、历史测试与核对

## 公开记录核对

在本目录使用 CPU Python 执行 `python -I -B -X utf8 verify_own.py`。公开程序只检查冻结表、源码、汇总之间的关联和指标一致性。逐图 COCO 评分还需对应标注与私有预测。摘要对原文件字节敏感，建议按 Git 原始字节导出，避免自动换行转换。以本地同轮私有产物运行可增加 `--work <本地工作目录>`，核验 22 份逐图输出、两份独立导出和模型摘要。

## 独立重跑方法

先按 [REPLAY.md](REPLAY.md) 准备独立代码副本、解释器与工作目录，完成训练及验证。原始评估与重跑记录分别保留。以下使用前述变量。命令在**新目录**内执行，原件只读。复现实验使用同一批规则，本机冻结表和选择清单见[锁定提交](https://github.com/bingzhi495-creator/SAR-SEAL-research/commit/9d589023aa04c2fb76e11ea734eeb19a9090e3e0)。

1. 在新建的空代码目录内只放本目录的 Python 文件和 `results/selection.json`，保留其兄弟目录 `../rfdetr_prompt_20261222` 下的 [data.py](../rfdetr_prompt_20261222/data.py)、[evaluate.py](../rfdetr_prompt_20261222/evaluate.py)、[independent.py](../rfdetr_prompt_20261222/independent.py) 与 [make_manifest.py](../rfdetr_prompt_20261222/make_manifest.py)。训练、验证与测试须使用相同版本的源码。
2. 将本轮重跑生成的 scale_detail.json、hybrid_detail.json 从 `$reports` 复制到新代码目录的 results 文件夹。锁定脚本相对源码定位这两个汇总。新训练的验证排序可能不同。复用本次主输出规则时需明确为固定配置重跑，避免借用本次研究的最优性核验。
3. 在 `$assets` 准备公开的 [test.txt](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/splits/test.txt)，`$png` 指 [HRSID 官方 PNG 归档](https://github.com/chaozhong2010/HRSID)，归档内路径为 images/*.png。PNG 仅复建带有图像摘要、文件名和 ID 的历史名单。实际网络使用原 JPG。保留 JPG 的 annotations/test2017.json 到最后评分。

```powershell
Copy-Item -LiteralPath "$assets/test.txt" -Destination "$work/rs_test.txt"
$manifest = "$work/image_only.json"
& $cpu -I -B -X utf8 ../rfdetr_prompt_20261222/make_manifest.py --png $png --split "$work/rs_test.txt" --out $manifest
$plan = 'results/plan.json'
& $cpu -I -B -X utf8 freeze_own.py --work $work --manifest $manifest --choice results/selection.json --out $plan
$pin = (Get-FileHash -LiteralPath $plan -Algorithm SHA256).Hash.ToLowerInvariant()
$runArgs = @('--gpu',$gpu,'--cpu',$cpu,'--root',$root,'--work',$work,'--manifest',$manifest,'--plan',$plan,'--pin',$pin)
& $cpu -I -B -X utf8 locked.py detect @runArgs
& $cpu -I -B -X utf8 locked.py infer @runArgs --system own
& $cpu -I -B -X utf8 locked.py infer @runArgs --system extended
& $cpu -I -B -X utf8 locked.py seal @runArgs
$sealed = (Get-FileHash -LiteralPath results/test_predictions.json -Algorithm SHA256).Hash.ToLowerInvariant()
& $cpu -I -B -X utf8 locked.py score @runArgs --prediction-pin $sealed
```

上述各步要求上一步成功。测试前把本地 `$pin` 独立存档，评分前单独存档 `$sealed`。训练或推理结果不同将得到新的摘要。独立复算使用第二份 COCO 文件，按相同 GT 与 pycocotools 重新加载。它能核对序列化、实例顺序、读回和五个 AP 指标，不能排除整套评价库的共同偏差。

## 测时

每次使用独立 Python 进程，整图 batch 为 1。按验证顺序等间隔取 72 图，预热 8 图，计时 64 图。开始前与结束后均同步 CUDA。排除 JPG 解码、参数加载、写盘和其他消融读出，包含从检测到 RLE 的实际计算。测试时跨图成批处理局部窗口，单图延迟测量则在图内组批。由此得到本设备上的完整推理速度。

```powershell
foreach ($system in @('own','extended')) {
    & $gpu -I -B -X utf8 deploy.py bench @common --config $plan --name $system --out "results/speed_$system.json"
}
```

[verify_own.py](verify_own.py) 对应本轮完整归档，包括历史版本、训练步数、全部探索项、额外评分实验。仅重跑主线时可用 [dashboard.py](dashboard.py) 在含有匹配的本地 plan、两组验证与测试汇总、封存摘要和计时记录的新代码目录中生成页面。不要将原始实验的摘要和重新训练结果混合。
