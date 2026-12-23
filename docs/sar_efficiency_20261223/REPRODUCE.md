# 重跑流程与数据边界

本目录与同仓库的 [sar_rebuild_20261223](../sar_rebuild_20261223/README.md)、[sar_gain_20261223](../sar_gain_20261223/REPRODUCE.md) 共用前期模型、数据读取与评估程序。使用 [HRSID 官方 JPG 版](https://github.com/chaozhong2010/HRSID)，上游脚本核对原始图像名、标注及权重指纹。与旧版一致，保留原标注 ID 和面积。发布库只含源码、模型选择系数、指纹和汇总结果。原始影像、完整预测、训练缓存、模型权重、逐图记录均在本地。无对应权重和中间数据时可以检查结果及重建交互表。重新训练后应建立新的实验记录和指纹，不能用重训输出冒充原实验。

## 已有结果复核

在本目录从聚合结果生成独立 HTML 可用 `python report.py --out comparison_local.html`。逐配置的 COCO AP 与配对差异见 [test.json](results/test.json)。[speed.json](results/speed.json) 含两次原图在线推理的毫秒记录和返回数量。FPS 定义为 128 次推理数除以两轮总耗时，P95 是全部计时样本的百分位数。同一验证图像被计时两次。

## 研究复现

以下参数是逻辑路径，需要与本地原实验对应。全程保持 Python 断言开启，使用尚不存在的新输出文件。推理使用 PyTorch 2.10.0+cu130。评分使用项目原来的 CPU 环境及 pycocotools 2.0.7。限制 OMP、MKL 与 OpenBLAS 线程为 1。模型输入是 800 × 800 uint8 灰度影像。除单图模式外，数据读取需要两个原始 JPEG 压缩包和既有划分名单。

1. 在 [前期实验](../sar_gain_20261223/REPRODUCE.md) 完成后准备上轮双路 deep_pair、单路 base_edge 的已结束检测记录，以及三个已训练的候选评分头 11_9101、11_9102、11_9103。单路验证从同一 R50 候选重新运行 raster.py，单头 m_iso_8113，边界 b_edge_8302，旋转 4，zoom 0.93。不要使用任何 oracle 候选。
2. 运行 `evidence.py`，传 `--root ROOT --work WORK --model MODEL --folder FOLDER --arm ARM --split val --out LOCAL/ARM_val.npy`，ARM 为 pair 或 mono。测试时换用已结束的测试候选，改为 test，提供 `--manifest MANIFEST` 影像名单。此脚本核验掩膜场与候选，仅输出无标签的候选查询分数及其摘要。
3. 验证运行 `extract.py`。共用参数为 `--root ROOT --work WORK --bank BANK --night NIGHT --model MODEL`，指向数据、划分、第二检测器、主检测与分割权重、查询权重。另传 `--split val --name NAME --arm ARM --profile PROFILE --out LOCAL/fields_NAME_val.bin`。pair 和 mono 用 all，并给出 `--folder FOLDER --query LOCAL/ARM_val.npy`。dual2 与 native 用 mono，PROFILE 与 NAME 相同，从原图重跑全流程。中间文件仅供同机程序使用，不加载外来 pickle 文件。
4. 每档运行 `fit.py --root ROOT --input LOCAL/fields_NAME_val.bin --out LOCAL/grid_NAME`。另对 pair、mono 调用 `refine.py`，提供共用参数及 `--folder FOLDER --query LOCAL/ARM_val.npy --input LOCAL/fields_ARM_val.bin --arm ARM --out LOCAL/outline_ARM`。对输出目录用 [evaluate.py](../rfdetr_prompt_20261222/evaluate.py) 的 `--split val` 和原始 train2017.json 复评，分别生成 results/val_NAME.json 和 results/outline_ARM.json。每条预测摘要须与训练记录一致。详见[验证消融](VALIDATION.md)。
5. 运行 `select.py --local LOCAL --det DET --out results/plan.json`，DET 指向已完结的前期测试检测库。记录输出摘要 PIN。模型锁定后用 `deploy.py` 的共用参数及 `--plan results/plan.json --pin PIN --manifest MANIFEST --name NAME --out LOCAL/test_NAME`。全视角加上对应测试的 folder、query 参数，减视角直接推理。全视角重算所有分割、边缘和轮廓，复用检测框及查询分数，并在等距选中的 64 幅测试影像上核对实时框及查询差。测试成绩与全在线计时的数值路径有细微差异。完整在线重跑可省略 folder、query，换新输出目录。单图推理给出 `--image IMAGE`，需要尺度校准时加 `--calibrate`，out 改为 JSON 路径。
6. 所有配置结束后运行 `benchmark.py`，传共用参数及 `--plan results/plan.json --pin PIN --disco DISCO --out results/speed.json`，其中 DISCO 为上轮第三路检测器目录。默认按正序和倒序走完十个配置。使用单进程，避免占用同一块 GPU。测速时没有读取预计算的框、查询、分割结果。
7. 使用 `audit.py --root ROOT --local LOCAL --prior PRIOR --plan results/plan.json --pin PIN --shore SHORE --out results`。PRIOR 需含上轮 query、query_size、joint_size 三份 JSONL。SHORE 为[官方近岸和离岸分类元数据](../sar_rebuild_20261223/shore_sources.py)。预期产出成对 AP、低分敏感度、固定阈值诊断、配对区间、分尺度复核和场景分组。逐图明细保留在 LOCAL。
