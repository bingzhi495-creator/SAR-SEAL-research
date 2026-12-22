# HRSID JPG 训练与验证复现

[研究范围](SCOPE.md) · [训练划分与图像读取](../rfdetr_prompt_20261222/data.py) · [框评估](box_eval.py) · [掩膜评估](../rfdetr_prompt_20261222/evaluate.py)

本页从公开初始化开始，止于 552 张验证图的逐图预测与 COCO 评分。训练集有 3,090 图、9,135 个实例，验证集有 552 图、1,912 个实例、20 个场景前缀。两份名单都从同一个 JPG 版 `annotations/train2017.json` 选图。训练、辅助监督与模型选择均不需要历史测试数据。只沿用 RSI4EO 的公开划分，不读其权重、预测或特征，也不加载项目旧 HRSID 微调权重。

## 1. 准备输入和解释器

从本文件所在目录运行 PowerShell 7.4 或更高版本的命令。保留相邻 `../rfdetr_prompt_20261222/` 包含的数据和评估脚本。脚本用断言检查样本、代码与缓存摘要，请保留断言。以下用两个隔离的解释器，分别记为 `$gpu` 和 `$cpu`。

- GPU 训练与推理使用 Python 3.10.13、PyTorch 2.10.0+cu130、torchvision 0.25、NumPy 1.26.4、OpenCV 4.11、pycocotools 2.0.11。RF 分支另需 rfdetr 1.12.0、Transformers 5.1、SciPy 及相应依赖。RF 框评估直接在此环境完成。
- CPU 缓存、合框与其余评分使用 Python 3.8.17、NumPy 1.23.5、pycocotools 2.0.7、OpenCV 4.8。不同环境重算时请记录版本。
- 从 [HRSID](https://github.com/chaozhong2010/HRSID) 准备原始 JPG 版。`$root` 下保留 `JPEGImages1.zip`、`JPEGImages2.zip` 和 `annotations/train2017.json`。读取器按文件名从两个归档取 800×800 灰度图。不要改写 JSON 的换行或重新序列化。
- 将 [train.txt](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/splits/train.txt) 和 [val.txt](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/splits/val.txt) 存入 `$assets`，保留这两个文件名。读取器对首列文件名排序后验证摘要。
- 在 `$assets` 放 [ImageNet ResNet-50](https://download.pytorch.org/models/resnet50-0676ba61.pth)，文件名 `resnet50-0676ba61.pth`。Scale 和双栅格分别加载一份初值。包含 RF 的实验另需 [COCO RF-DETR Seg Nano](https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth)，存为 `rf-detr-seg-nano.pt`。两项 SHA256 分别为 `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a` 和 `a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b`。

替换路径占位符。`$work` 使用尚不存在的新目录。重跑报告写到 `$work/reports`，仓库内 `results/` 只作本轮对照。缓存、权重、逐图输出均留在本地。多处脚本按新建模式写入，重复跑同一步前先换输出位置。按下列顺序串行执行，每一步成功后再继续。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$gpu = '<GPU 环境的 python.exe>'
$cpu = '<CPU 环境的 python.exe>'
$root = '<HRSID JPG 目录>'
$assets = '<公开名单与通用权重目录>'
$work = '<新的工作目录>'
$reports = "$work/reports"
$gt = "$root/annotations/train2017.json"
$init = "$assets/resnet50-0676ba61.pth"
$score = '../rfdetr_prompt_20261222/evaluate.py'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
$env:RFDETR_TELEMETRY_ENABLED = 'false'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
New-Item -ItemType Directory -Path $work | Out-Null
New-Item -ItemType Directory -Path $reports | Out-Null
Copy-Item -LiteralPath "$assets/train.txt" -Destination "$work/rs_train.txt"
Copy-Item -LiteralPath "$assets/val.txt" -Destination "$work/rs_val.txt"
$common = @('--root', $root, '--work', $work)
$cnn = @('--root', $root, '--lists', $work, '--work', "$work/cnn")
```

## 2. 检测器与框评估

主线 `own` 只需下方的共享缓存、Scale 和第 3 节两个分割头。`extended` 在此基础上增加 RF。CNN 模型只用于独立对照和双检测器筛选。下列完整命令覆盖全部分支。

### 共享训练缓存与随机初始化 CNN

[det_cnn_data.py](det_cnn_data.py) 在 `cnn/train` 缓存 3,090 张原图、400×400 联合前景和 COCO 栅格紧框。8 个空栅格跳过，剩 9,127 个框。**即使只跑 Scale，也要先执行缓存命令。** 无须预建 `cnn/train`。

```powershell
& $cpu -I -B -X utf8 det_cnn_data.py @cnn
& $gpu -I -B -X utf8 det_cnn.py @cnn --steps 8000 --batch 12 --lr 0.002
& $gpu -I -B -X utf8 det_cnn_predict.py @cnn --tag final --profile all
& $cpu -I -B -X utf8 det_cnn_audit.py --work "$work/cnn" --gt $gt --out $reports
& $gpu -I -B -X utf8 det_cnn_bench.py @cnn --skip-export
Copy-Item -LiteralPath "$work/cnn/bench.json" -Destination "$reports/det_cnn_speed.json"
```

`cnn/final.pt` 为 EMA 权重。`val_single.json`、`val_r4.json` 和 `val.json` 分别保存单视图、四向和多尺度框。最后两行只用于单视图计时，复用已导出的预测，8 图预热后测 64 图，排除 JPEG 读取与解码。

### Scale

[scale_net.py](scale_net.py) 直接读 `cnn/train`，单独训练四尺度融合、强度旁路和前景反馈。务必指定 `--init`，保持本轮 ImageNet 初始化。CNN 和 Scale 多尺度推理都在边长 800、1024、1280、640 各做四向旋转，共 16 个视图。单视图与四向对照复用 800 尺度输出。

```powershell
& $gpu -I -B -X utf8 scale_net.py fit @common --init $init --steps 5600 --batch 8
& $gpu -I -B -X utf8 scale_net.py val @common
foreach ($arm in @('single','r4','multi')) {
    & $cpu -I -B -X utf8 box_eval.py --gt $gt --boxes "$work/scale/$arm.json" --out "$reports/scale_box_$arm.json"
}
Copy-Item -LiteralPath "$work/scale/train.json" -Destination "$reports/scale_train.json"
Copy-Item -LiteralPath "$work/scale/infer.json" -Destination "$reports/scale_infer.json"
```

### RF-DETR 通用检测器迁移

[det_rf.py](det_rf.py) 先构造空网络，随后严格载入已核验的 COCO 权重。移除分割头，使用 COCO boat 行初始化船类，解冻全部 DINOv2 骨干，在第 6 块后加入 3×3 子格残差。每组 164 查询，训练 3 组。监督取原始 JSON 框，保留 9,135 个实例。

```powershell
New-Item -ItemType Directory -Path "$work/rf" | Out-Null
Copy-Item -LiteralPath "$assets/rf-detr-seg-nano.pt" -Destination "$work/rf/rf-detr-seg-nano.pt"
$rf = @('--root', $root, '--names', $work, '--work', "$work/rf")
& $gpu -I -B -X utf8 det_rf.py @rf --seed 7231 --batch 8 --groups 3 --sizes 432 480 528 --epochs 32 --minutes 42
& $gpu -I -B -X utf8 det_rf_eval.py @rf --out $reports
```

计时策略在第 50 步和前四轮末按耗时估算总轮数，后续若下一轮可能超过预算则提前结束。本轮实际 **21 轮、8,127 步**。不同机器或串行执行可能改变轮数及学习率轨迹。要优先匹配更新数，可在独立重跑中设 `--epochs 21` 并给足 `--minutes`，这属于固定轮数复验。保留 `rf/training.json` 核对实际过程。

[det_rf_eval.py](det_rf_eval.py) 比较 576 单视图、576 四向、四向加四个 480×480 重叠切块。切块起点横纵各取 0、320，缩放至 528。按验证框 AP 选最高者写 `rf/val.json` 和 `rf/selection.json`，本轮选中 `rot4_tile4`。单图接口为 `det_rf_eval.RFDetector(work / "rf")`，其中 `work` 是 Python 的 `Path` 对象，调用时传入 800×800 的 uint8 灰度数组。每张图按分数降序保留至多 100 个连续像素边界框，最低分 0.005。

## 3. 双栅格与原图残差头

这两条训练链只用训练图及标注。`crops.py` 生成 192×192 图块，包含 9,127 个正样本、3,090 个亮杂波负样本。`phase.py` 以扰动框为提示，联合监督 COCO 面积栅格、整数顶点填充、目标存在及十档质量。**本轮指定 `--tag dual1 --steps 4800`**，后续脚本按 `dual1` 查找 EMA。

[detail_data.py](detail_data.py) 另建原图训练块，跳过空掩膜及框长边大于 108 的实例，保留 8,901 个。`native.py prepare` 将已训练的双栅格头在训练块上的两向预测投影到 128×128 原始像素网格。`native.py train` 只训练独立残差头。原图修正依赖这份训练集内预测，未做折外预测。

```powershell
& $cpu -I -B -X utf8 crops.py @common
& $gpu -I -B -X utf8 phase.py --work $work --init $init --tag dual1 --steps 4800 --size 160 --batch 20 --seed 6143
& $cpu -I -B -X utf8 detail_data.py @common
& $gpu -I -B -X utf8 native.py prepare @common
& $gpu -I -B -X utf8 native.py train @common --steps 2200 --batch 24
Copy-Item -LiteralPath "$work/dual1/done.json" -Destination "$reports/dual1.json"
Copy-Item -LiteralPath "$work/polish/train.json" -Destination "$reports/detail_train.json"
```

保留 `dual1/ema.pt` 与 `polish/ema.pt`，以及同目录下的元数据。训练和推理之间改动脚本或换权重可能触发摘要校验。

## 4. 验证主线

[assemble.py](assemble.py) 统一读入 `[x1, y1, x2, y2, score]`。CNN 与 Scale 训练时用栅格紧框，合框时传 `mask`，右、下边界各加 1 后裁到 800。RF 传 `box`，沿用其原始框坐标。直接评估单检测器框 AP 时没有这次补偿。多分支输入、坐标类型和权重的排列顺序一一对应。

```powershell
& $cpu -I -B -X utf8 assemble.py @common --split val --inputs "$work/scale/multi.json" --grid mask --weights 1 --cut 0.02 --out "$work/val_scale"
& $cpu -I -B -X utf8 assemble.py @common --split val --inputs "$work/scale/multi.json" "$work/rf/val.json" --grid mask box --weights 1 1 --cut 0.065 --out "$work/val_hybrid"
& $gpu -I -B -X utf8 replay_det.py @common --out "$reports/replay_det.json"
```

第三行对 10 张等距选取的验证图复核独图检测与已保存结果，要求框数一致、坐标和分数的最大绝对误差小于 0.0001。只跑 `own` 时执行第一行即可，后面循环仅保留 `scale`。

以下函数串联双栅格推理、原图残差推理、逐图掩膜生成及 COCO 评分。双栅格批量 32、四向预测，面积与顶点投影相位分别为 −0.5 和 0 像素。`refined.py` 仅对长边处于 4 至 108 像素的框使用原图修正。21 组读出共用每条分支的框与预测缓存。

```powershell
$readouts = @('afix','coarse','coarse_one','coarse_trust','grid','high','integer','light','main','main_a3','main_a4','main_certainty','main_one','main_quality','main_raw','main_t1','main_t2','main_trust','mean','vfix','wide')
function Invoke-ShipFields {
    param([string]$Name, [int]$Side = 160, [string]$Zoom = '0.93', [int]$Views = 4)
    & $gpu -I -B -X utf8 fields.py @common --folder "$work/val_$Name" --tag dual1 --out main --size $Side --zoom $Zoom --tta $Views --batch 32
}
function Invoke-ShipMaskScore {
    param([string]$Name, [string]$Base = 'coarse')
    & $cpu -I -B -X utf8 $score --gt $gt --split val --directory "$work/$Name" --base $Base --workers 3 --draws 0 --out "$reports/$Name.json"
}
function Invoke-ShipDetail {
    param([string]$Name)
    $folder = "$work/val_$Name"
    & $gpu -I -B -X utf8 native.py eval @common --folder $folder --input main --batch 24
    & $cpu -I -B -X utf8 refined.py --folder $folder --source main --out "$work/${Name}_detail" --workers 3 --names @readouts
    Invoke-ShipMaskScore -Name "${Name}_detail"
}
foreach ($variant in @('scale','hybrid')) {
    Invoke-ShipFields -Name $variant
    Invoke-ShipDetail -Name $variant
}
```

每个 `val_*` 目录依次产生 `boxes.json`、`main/fields.json` 和 `main_native/native.json` 及对应数组。每个 `*_detail` 目录保存 `receipt.json` 和逐配置 JSONL。`--draws 0` 只复算点估计，`--base` 标记参照，不产生置信区间。

## 5. 局部对照与额外筛选

完整复算以下公开记录需要第 2 节三个检测器的输出及第 4 节函数。先按原始框 AP 对候选比例作筛选，比例字符串需保留引号，避免逗号被 PowerShell 拆分。

```powershell
& $cpu -I -B -X utf8 box_mix.py @common --name own_mix --sources scale cnn --ratios '1,1' '2,1' '4,1' '8,1' --cut 0.028 --report "$reports/own_ratios.json"
& $cpu -I -B -X utf8 box_mix.py @common --name hybrid_mix --sources scale rf --ratios '1,1' '2,1' '1,2' '1,4' --cut 0.065 --report "$reports/hybrid_ratios.json"
```

本轮 Scale 与 CNN 的最佳框权重为 4 比 1，Scale 与 RF 为 1 比 1。以上比例筛选和下列读出都使用验证集，验证集上的最优框 AP 不保证掩膜 AP 最优。

```powershell
& $cpu -I -B -X utf8 assemble.py @common --inputs "$work/scale/multi.json" "$work/cnn/val.json" --grid mask mask --weights 4 1 --cut 0.028 --out "$work/val_duo"
& $cpu -I -B -X utf8 assemble.py @common --inputs "$work/rf/val.json" --grid box --weights 1 --cut 0.085 --out "$work/val_rf"
foreach ($variant in @('scalezoom','tight')) {
    & $cpu -I -B -X utf8 assemble.py @common --inputs "$work/scale/multi.json" --grid mask --weights 1 --cut 0.02 --out "$work/val_$variant"
}
Invoke-ShipFields -Name duo
Invoke-ShipFields -Name rf
Invoke-ShipFields -Name scalezoom -Side 224 -Zoom '1.05'
Invoke-ShipFields -Name tight -Zoom '0.84' -Views 8
foreach ($variant in @('duo','rf','scalezoom','tight')) {
    Invoke-ShipDetail -Name $variant
}
```

CNN 单独评估包括双栅格的 51 组、原图修正的 12 组基础对照及 71 组完整筛选。三次读出共享同一套框和双栅格缓存。

```powershell
& $cpu -I -B -X utf8 assemble.py @common --inputs "$work/cnn/val.json" --grid mask --weights 1 --cut 0.035 --out "$work/val_cnn"
Invoke-ShipFields -Name cnn
& $cpu -I -B -X utf8 decide.py --folder "$work/val_cnn" --all --out "$work/cnn_sweep" --workers 3
Invoke-ShipMaskScore -Name cnn_sweep -Base base
& $gpu -I -B -X utf8 native.py eval @common --folder "$work/val_cnn" --input main --batch 24
& $cpu -I -B -X utf8 refined.py --folder "$work/val_cnn" --out "$work/cnn_refine" --workers 3
Invoke-ShipMaskScore -Name cnn_refine
& $cpu -I -B -X utf8 refined.py --folder "$work/val_cnn" --all --out "$work/cnn_detail_grid" --workers 3
Invoke-ShipMaskScore -Name cnn_detail_grid
```

**真值框诊断单独运行。** 下列命令使用验证集全部 1,912 个标注框，分数置为 1，只衡量给定框条件下的掩膜处理。该值不能列入端到端检测分割排名，也不能回流训练或生成其余方案的候选框。

```powershell
& $cpu -I -B -X utf8 assemble.py @common --split val --oracle --grid box --weights 1 --cut 0.045 --out "$work/val_oracle"
Invoke-ShipFields -Name oracle
& $cpu -I -B -X utf8 decide.py --folder "$work/val_oracle" --out "$work/oracle_diagnostic" --workers 3
Invoke-ShipMaskScore -Name oracle_diagnostic -Base base
```

## 6. 资源记录与核对点

下表取各脚本训练记录末项，时长计入范围随脚本不同。实测机器为 RTX 3090 Ti 24 GB，存在并发用卡。训练采用 BF16 自动混合精度、AdamW 和 EMA。峰值是各进程的 PyTorch 预留显存，不含所有驱动与库开销。部分脚本按显卡总容量限制分配比例，小显卡即使空闲显存超过表值也可能触发限额。

| 训练记录 | 种子 | 输入边长 | 批量 | 更新 | 参数 | 秒 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CNN](results/det_cnn_summary.json) | 5482 | 320 | 12 | 8,000 | 1,311,082 | 592.23 | 576 |
| [Scale](results/scale_train.json) | 6277 | 384 | 8 | 5,600 | 24,831,154 | 916.44 | 2,402 |
| [RF](results/det_rf.json) | 7231 | 432 / 480 / 528 | 8 | 8,127 | 30,147,944 | 2,372.29 | 4,832 |
| [双栅格](results/dual1.json) | 6143 | 160 | 20 | 4,800 | 25,781,781 | 668.35 | 3,560 |
| [原图残差](results/detail_train.json) | 7315 | 128 | 24 | 2,200 | 72,162 | 167.43 | 1,780 |

共享 CNN 缓存的两个原始数组约 2.47 GB。RF 训练另将约 1.98 GB 灰度图存入主存。缓存空间随候选数变化，以 160 网格为例，每一万个候选的双栅格与原图残差概率数组合计约 1.68 GB，另需逐图 JSONL、初始化文件及检查点空间。

- 框 AP 使用原始标注框及面积。单视图、四向、多尺度的本轮 CNN 依次为 53.978、55.600、55.935，Scale 为 54.383、56.226、58.812。RF 的单视图、四向、四向加切块为 58.765、61.038、63.567。
- 掩膜 AP 按 COCO segm 口径计算，以百分数展示，每图最多 100 条。复核 [Scale](results/scale_detail.json) 的 `main_quality` 为 61.410，[Scale 加 RF](results/hybrid_detail.json) 的 `main_certainty` 为 62.395。各项均是经过筛选的验证结果，模型组成、推理次数和排序规则有差异。
- 复验先核对图数、实例数、坐标类型、阈值和视角，再核对逐图文件摘要与本次生成的收据。训练计时、软件版本、混合精度以及执行顺序都可能改变摘要，重新训练不能保证重现逐字节相同的权重。保留新目录和新报告，避免把同一预测缓存的多次读出当作独立训练重复。
