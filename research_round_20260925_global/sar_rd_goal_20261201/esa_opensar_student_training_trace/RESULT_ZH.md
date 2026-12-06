# ESA OpenSAR Insight 学生的实际训练长度

公开发布的 YOLO26n-Pose 学生把 **300 轮**设为上限。发布权重自带的训练记录从第 **1** 轮连续到第 **103** 轮。权重内八项验证指标只有第 **73** 轮逐项匹配，框与关键点的 mAP50–95 之和也在该轮最高。相隔 30 轮，与作者设置的早停耐心及框架的停训规则吻合。第 103 轮的累计训练记录为 732.205 秒，约 **12 分 12 秒**，包含逐轮验证。 [固定公开权重](https://huggingface.co/opensar-insight/vessel-detection-model/tree/d585f64625f03d7240f554a78eaec1f462139e65) · [作者配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/config.yaml#L33-L95) · [计时和保存](https://github.com/ultralytics/ultralytics/blob/v8.4.41/ultralytics/engine/trainer.py#L749-L781) · [早停规则](https://github.com/ultralytics/ultralytics/blob/v8.4.41/ultralytics/utils/torch_utils.py#L817-L859)

## 配方、实际训练与选点

| 项目 | 已核实读数 |
| --- | --- |
| 观测坐标 | Sentinel-1 斜距 × 方位慢时间，教师和学生使用同一距压输入。 |
| 学生训练配置 | 预训练 YOLO26n-Pose，640 像素，有效批量 16，AdamW，余弦衰减，初始学习率 0.0001，末端乘数 0.01，混合精度。 |
| 两种预热 | 权重记录的优化器学习率预热为 3 轮。作者配置中的前 30 轮调整蒸馏损失权重。 |
| 配置上限／末轮／选中轮 | 300／103／73。框架发布权重内的 `epoch` 字段为 −1。 |
| 名义优化器调用 | 公开清单的 405 条训练记录若全部装载，单设备、保留尾批，则每轮 26 次调用，选中轮累计约 1,898 次，末轮约 2,678 次。公开权重清空了优化器、EMA 更新和混合精度状态，实际成功执行的参数更新数待核。 |
| 300 轮的旧估计 | 7,800 次是上述假设下跑满 300 轮的排程上限。已有的本项目 7,800 次实际更新结果继续用作延长诊断。 |

原训练将每轮指标存入 `results.csv`。结束时把最后检查点保存的完整训练曲线复制进 `best.pt`，同时保留该权重的验证指标。发布时清空训练态，解释了其公开文件为何可恢复训练长度和选点，却缺实际步数。自定义蒸馏训练器沿用单设备批次和标准优化器路径。按运行记录匹配八项验证指标均以框架日志使用的六位有效数字比较。论文里将 ESA 的慢时间结果和项目的方位多普勒结果分别评分。 [模型卡](https://huggingface.co/opensar-insight/vessel-detection-model/blob/d585f64625f03d7240f554a78eaec1f462139e65/README.md) · [训练器](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/utilities/kd_utilities.py#L556-L744) · [装载批次](https://github.com/ultralytics/ultralytics/blob/v8.4.41/ultralytics/models/yolo/detect/train.py#L80-L94) · [权重导出](https://github.com/ultralytics/ultralytics/blob/v8.4.41/ultralytics/utils/torch_utils.py#L674-L692)

## 项目比较口径

依据实跑长度增加 **103 等效轮**的原生 RD 小模型档，同一次对照共享拟合母采集、可见对象、有效批量、初始化、抽样顺序及开发锁点规则。不同采样规模下，等效轮为样本槽位数除以不同训练对象数。同步报告本项目实际优化器步数。完整的 **300 等效轮**用于主论文对照，与 ESA 上限和近期聚焦强基线同一标称长度。**500 等效轮**用于长度敏感性并按同一标准分别报告。作者配方复现按其各自数据、阶段与停止条件执行。 [项目训练对照](../TRAINING_LENGTH_ALIGNMENT_20261206_ZH.md) · [FIHL-Net 原文实验设置](https://www.mdpi.com/1424-8220/26/23/7529#sec3dot2-sensors-26-07529) · [DSSA-RT-DETR 原文及表 1](https://www.mdpi.com/2073-8994/18/10/1731)

运行 `python -B check_trace.py` 从固定发布件复算。检查声明的字节数及 SHA-256，只在内存中解读训练统计，不加载模型对象。发布材料只保留复算脚本和聚合回执。四项既有预算与斜距顺序测试均通过。 [聚合回执](trace.json) · [核验脚本](check_trace.py)
