# 在项目环境内复验

本目录继承[上一轮脚本和私有输入](../rfdetr_dino_20261222/RECIPE.md)的项目环境。解释器 GPU 为 Python 3.10、PyTorch 2.10、RF-DETR 1.12，CPU 为 Python 3.8、pycocotools 2.0.7。以下在本目录用 PowerShell 运行。Root 是已核验的项目输入，Source 是原 UNet++ 代码，Archive 为 HRSID PNG 归档，Main 为上一轮双头工作目录，Joint 为上一轮联合训练目录，Dest 是本轮新的工作目录。ImageList 是[历史核验的图像清单](../../research_round_20260925_global/HRSID_OFFICIAL_PNG_TEST_INPUT_ACTUAL_20261121.md)。原图、标签、训练缓存、权重和逐图预测留在本机。

## 训练和开发集评估

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:RFDETR_TELEMETRY_ENABLED = "false"
$shared = @("--root",$Root,"--archive",$Archive,"--source",$Source,"--work",$Joint,"--prior",$Main,"--dest",$Dest)
foreach ($s in @(5202,5203)) {
    & $GPU -I -B -X utf8 ./native_cache.py @shared --seed $s
    & $GPU -I -B -X utf8 ./boundary.py --source $Source --dest $Dest --seed $s
    & $GPU -I -B -X utf8 ./export.py --source $Source --dest $Dest --seed $s --name patch
    & $GPU -I -B -X utf8 ./export.py --source $Source --dest $Dest --seed $s --name spin --mode augment --kinds shuffle image
    foreach ($name in @("patch","spin")) {
        $folder = "$Dest/$s/$name/id"
        & $CPU -B -X utf8 ../rfdetr_main_20261222/score.py --root $Root --directory "$folder/dev" --out "$folder/scores.json" --workers 2
    }
    & $GPU -I -B -X utf8 ./native_cache.py @shared --seed $s --views h v r t u l a --splits dev
    & $GPU -I -B -X utf8 ./export.py --source $Source --dest $Dest --seed $s --name views --views id h v r t u l a --splits dev --mode augment --kinds shuffle
}
& $CPU -B -X utf8 ./compare.py --root $Root --dest $Dest --previous $Joint --groups patch --compare shuffle image --out "$Dest/screen_check"
& $CPU -B -X utf8 ./train_checks.py --dest $Dest --previous $Joint --out "$Dest/train_checks.json"
```

- [历史六次前向](agree.py)用 --work 指向 Joint、--prior 指向 Main、--out 指向新目录，得到原 60.073 对照与五种边界对照。
- [直接多视角融合](combine.py)使用 --dest、--out、--stage views、--arm shuffle 和 --sets two four six eight --full。按开关切换 stock、shuffle_dihedral、shuffle_wider。各视角不截断低分候选。
- [距离场校正](register.py)指定相同的 --dest、--out 和 --arm，使用 --scheme four、six、eight 之一。a4、a6、a8 为 shuffle 分支。a8 增加 --diagnose 输出质心统计。d8 使用 shuffle_dihedral 和 --short。sq 与 sd 使用 --scheme square --extend，all 与 dall 使用 --scheme all --extend。sd、dall 采用 shuffle_dihedral。其余用 shuffle。
- 这些组用 score.py 对输出目录打分后，在该目录写 scores.json。compare.py 的 --groups 列出组名，--ref 列出组名与分支名以下划线连接的参照名称。例为 --groups agree a6 --ref agree_base a6_none。

## 已完成权重的独立推理和历史划分核验

不必重训即可在原项目环境加载已有权重。按 [plan.json](results/plan.json) 记录选取 5202、5203 的 sarfit 和本轮 heads 下的 shuffle、image 两个修正头。各自 net.pt 只是局部头。原检测器、先前双头、sarfit 的更新与元数据都要保留。历史公开文件使用 Git 中的原始换行，改变换行会影响文件摘要。

```powershell
$Plan = "./results/plan.json"
$Pin = (Get-FileHash -LiteralPath $Plan -Algorithm SHA256).Hash.ToLowerInvariant()
foreach ($s in @(5202,5203)) {
    & $GPU -I -B -X utf8 ./locked_run.py @shared --manifest $ImageList --seed $s --plan $Plan --pin $Pin --out $Replay --split dev
}
& $CPU -I -B -X utf8 ./locked_merge.py --plan $Plan --pin $Pin --predictions $Replay --split dev
```

开发集逐视角、逐种子输出和融合必须与预先记录的摘要完全相同。官方历史复评在核对上述输出后，将 --split 改为 test，并给 locked_run.py 增加 --dev-lock 和 --dev-pin，分别指定开发集 lock.json 及其 SHA256。使用全新输出目录。预测入口只读取图像清单和图像成员。locked_merge.py 写出本次预测清单。official_score.py 的 --archive、--manifest、--predictions、--plan、--pin、--lock-pin、--out 分别为归档、图像清单、预测目录、计划、计划摘要、预测清单摘要及新报告文件。该程序按原始口径与两种敏感性口径分别交叉核对。正式评测仅用于报告，不能以此为同轮挑选参数的依据。
