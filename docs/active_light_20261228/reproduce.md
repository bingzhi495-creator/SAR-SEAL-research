# 复现实验

所有相对路径以下面命令的执行目录为准。数据、逐件分数、模型和预测图放在私有运行目录，不上传。公共仓库提供源码、训练曲线记录和匿名汇总。不要把此项目与同仓库的合成线段冒烟测试混合统计。

## 1　环境

实跑为 Windows、Python 3.8.17、RTX 3090 Ti、PyTorch 2.0.1+cu118、cuDNN 8.7、NumPy 1.23.5、OpenCV 4.8.0、scikit-learn 1.3.0、SciPy 1.10.1。使用本机已有 CUDA 环境。没有连接 DGX Spark，未在 ARM64 验证。安装 CPU 或不同架构版本时使用与机器匹配的 PyTorch，避免复制 x86 二进制。脚本不依赖预训练权重或在线模型。

同一随机种子控制参数初始化和采样。没有启用跨平台严格确定性。混合精度、cuDNN 和程序库版本可能改变最后几位乃至灯位排序，因此以多种子对照为准。固化的结果目录与重跑目录分开保存。代码操作的是本研究专用目录。

## 2　取得数据与训练

从 [CSEM-MISD v0.2.0](https://zenodo.org/records/7410513)取得 [washer.tar.gz](https://zenodo.org/api/records/7410513/files/washer.tar.gz/content) 和 [screw.tar.gz](https://zenodo.org/api/records/7410513/files/screw.tar.gz/content)，按数据页许可使用。将两文件放进私有目录 archives。先保存脚本的独立工作副本，在副本下按顺序执行，避免覆盖已交付的汇总。请用全新目录，对同名旧数据不要直接复用缓存。下例为 PowerShell；类 Unix 环境逐项执行对应命令。首次数据准备只解码 Train 并核对源包摘要，不将 tar 内容解到文件系统。

~~~powershell
$ErrorActionPreference = "Stop"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "3"
foreach ($k in "washer","screw") {
    python -B prepare.py "archives/$k.tar.gz" "private/$k"
    if ($LASTEXITCODE) { throw "Train data" }
    python -B segment.py "private/$k"
    if ($LASTEXITCODE) { throw "segmentation" }
    python -B audit_dev.py "private/$k" --out "${k}_train.json"
    if ($LASTEXITCODE) { throw "development audit" }
    python -B controls.py "private/$k"
    if ($LASTEXITCODE) { throw "input control" }
}
~~~

每种子四折模型只存折外概率，另外训练一个全量模型保留 final.pt；输入消融模型另存 plain.pt。每个训练目录的 history.json、oof.npy、final.pt 由 audit_dev.py 与预期形状、预算和折分情况核对，Train.npz 与这些文件的摘要写进 train_lock.json，盲测前重新比对。此锁仅防止审计后误换文件，不能自行证明训练来历。主脚本遇到已有 history.json 会按种子和步数跳过，故新试验必须使用新的运行目录。

## 3　冻结、盲测与复核

按 [protocol.md](protocol.md)、[methods.md](methods.md) 冻结规则。提取 Test 后不得用测试结果调参再称其为新验证。以下步骤中，最后一项预算试验是在垫圈首轮结果后提出，单独报告。

~~~powershell
foreach ($k in "washer","screw") {
    python -B prepare.py "archives/$k.tar.gz" "private/$k" --stage Test
    if ($LASTEXITCODE) { throw "Test data" }
    python -B evaluate.py "private/$k" --out "${k}_result.json"
    if ($LASTEXITCODE) { throw "main evaluation" }
    python -B controls.py "private/$k" --compare "${k}_controls.json"
    if ($LASTEXITCODE) { throw "input evaluation" }
    python -B recheck.py "private/$k" $k
    if ($LASTEXITCODE) { throw "metric verification" }
    python -B budget.py "private/$k" --out "${k}_budget.json"
    if ($LASTEXITCODE) { throw "exploratory scheduling" }
}
python -B tables.py
~~~

- evaluate.py 用折外结果拟合方向决策，离线把所有候选先算好是为了同件配对。策略接口 decide 只接受首图、同首图推理结果、已拟合策略。审计可检查打乱、删除候选和更改标签后首帧动作是否一致。所有时间均为离线计算，不能当作拍照到判定时延。
- recheck.py 独立从预测图和标签重算每种子的逐件 Dice 与报警，验证选择与固定灯、上限、差值区间及部分 AP。它不再次训练。审核范围限代码和本次保存的数组，没有复核原始人工标注的准确性。
- tables.py 只需要随包的十个汇总 JSON，可在没有 GPU 和图像的环境运行。多次运行会重新生成 tables.md。完整定义和限制见 [methods.md](methods.md)。
- 若在 Spark 环境复跑，可使用 NVIDIA 的 [PyTorch 容器示例](https://build.nvidia.com/spark/unsloth/instructions)建立 ARM64 GPU 环境，再核对四个 Python 库是否兼容，记录镜像版本、架构和训练日志。硬件采购、制造、刷固件和实物部署均未进入本轮。
