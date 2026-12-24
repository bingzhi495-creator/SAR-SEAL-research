# 复现与计量

[实验协议](PROTOCOL.md) · [HRSID 权重准备](../sar_efficiency_20261223/REPRODUCE.md) · [SSDD 前期训练](../sar_domain_train_20261223/README.md) · [DACF-Net 复训](baselines/DACF.md) · [LFG-Net 复训](alternative/LFG.md)

- [HRSID JPG](https://github.com/chaozhong2010/HRSID) 使用两个 JPEG 压缩包和 annotations 目录，work 指向前期固定名单。输入见 [input.json](results/input.json)。只提取训练与验证图。测试推理读取独立影像名单，评分时才读测试标注。
- [PSeg-SSDD](https://github.com/TianwenZhang0825/Official-SSDD) 沿用[去重划分](../sar_domain_train_20261223/results/split_ssdd.json)，训练 742、验证 160、测试 232 张。近岸及离岸按官方测试元数据归类。
- 自研训练使用 PyTorch 2.10 及 CUDA 13，评分使用 Python 3.8、pycocotools 2.0.7。开启 Python 断言，保持与前期工程的相对路径关系。私有目录由调用者配置，发布库不包含数据、整套标注、模型或逐图预测。在线部署需取得前期权重和新增权重。重训时应建立新的结果目录和本次训练的权重指纹，不得沿用历史产物身份。

## 执行顺序

1. 在独立副本中运行 `prepare.py --root ROOT --work WORK --cache CACHE --out INPUT_JSON`，数据使用新增私有目录。将研究副本的 results 目录与封存记录分开。
2. `detector.py --dataset DATA --night NIGHT --mode MODE --seed 9201 --steps N --out FIT`。HRSID 设 1600 步，目录 reg、view、wide 对应 regular、view、large。SSDD 设 2200 步，weak、clutter、both 直接对应目录名。NIGHT 提供 d_base_8201 与 m_iso_8113 的 HRSID 初始化。
3. `completion.py --dataset DATA --night NIGHT --seed 9513 --steps N --out FIT`。HRSID 设 1000 步，normalmask 加 `--hull --standard`，longmask 加 `--hull`。SSDD 设 1800 步，fill 不追加开关。两分支独立全量更新，末步 EMA。SSDD 原检测器和掩膜头沿用对应种子目标域权重。
4. HRSID 验证用 [vessels.py](vessels.py) 和 [fusion.py](fusion.py)，SSDD 用 [ssdd.py](ssdd.py) 和 [evaluate_hull.py](evaluate_hull.py)。对照[验证网格](results/grid.json) 和 [SSDD 验证汇总](results/ssdd_val.json) 复核决策。[lock.py](lock.py) 以 `--train` 汇总训练，再去掉该开关锁定选型。缓存目录为 vval、vtest、sval、stest 和 fused。锁定后再用 test 运行，向融合入口和 SSDD 入口传入锁文件及 SHA-256。
5. HRSID 主配置使用既有双路加 wide、longmask。消融复用固定输入，不把其余候选分支计入部署。首次在线测速因旧工程有同名 fusion 模块而中止，没有产出速度。现入口核验加载当前目录的 fusion.py。已锁定的首组测试由独立 fusion.py 直接执行。
6. 后两组的检测与掩膜种子每次分别增加 101，超参数不变。训练结果置于缓存子目录 r1 和 r2。HRSID 只更新 wide、longmask，SSDD 更新 weak、clutter、both、fill。[repeat.py](repeat.py) 用同一名单推理。[repeat_score.py](repeat_score.py) 复算首组和两次重复。大目标区间用 [large_repeats.py](large_repeats.py)。
7. 外部模型见各自的运行说明。[external.py](external.py) 核对每轮验证、选轮与固定测试名单，报告单视图及四旋转成绩。
8. [panels.py](panels.py) 采用第一组预测，SSDD 相同案例分别展示外部单视图和四旋转。[build_report.py](build_report.py) 合并带图报告，校验图示来源和渲染像素。包含逐图内容的成品只在本机保存。

## 单图推理

```powershell
$io = @('--root',$env:HRSID_JPG,'--work',$env:HRSID_WORK,'--night',$env:HRSID_NIGHT,
        '--model',$env:QUERY_HEADS,'--bank',$env:DETECTOR_BANK,'--cache',$env:HULL_CACHE,
        '--dataset',$env:SSDD_DATA,'--previous',$env:SSDD_FIRST)
& $env:SAR_PYTHON -I -B -X utf8 docs/sar_hull_20261224/deployment.py @io --data hrs --image $env:INPUT_GRAY --out $env:NEW_RLE
```

HRSID 输入须为 800×800。SSDD 用 `--data ssdd`，原图居中补齐再还原。省略 `--image` 时执行原方案与锁定方案的交替在线计时，输出用新文件。
