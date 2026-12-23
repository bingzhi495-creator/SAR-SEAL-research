# SAR 舰船实例分割对照与外域选择

## HRSID 的差距是否只剩大目标和 FPS

还有近岸中型船、部分判决条件下的漏警和全图分割缺失。以此前自研双路加尺度校准版本为对象。下表均为 HRSID JPG 官方 1,962 图 COCO 原标注复评。GCBANet 为作者按图序存档，CAT 增强版为遥感通用实例网络上公开的 HRSID 专用权重。未将未开源网络列为主要竞争模型。

| 方法 | AP | AP50 | AP75 | 小目标 | 中目标 | 大目标 | 近岸中目标 | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 自研双路校准 | 64.981 | 91.223 | 79.420 | 65.523 | 65.519 | 18.755 | 51.027 | 73.158 |
| GCBANet | 57.334 | 88.566 | 68.849 | 56.970 | 64.343 | 25.926 | 53.773 | 61.901 |
| CAT Mask R-CNN 增强 | 59.326 | 89.430 | 71.690 | 58.459 | 67.967 | 42.043 | 58.388 | 64.149 |

原始记录为[双路 AP](../sar_efficiency_20261223/results/test.json)、[双路分场景](../sar_efficiency_20261223/results/shore.json)、[GCBANet](../sar_rebuild_20261223/results/gcba.json)、[CAT](../sar_compare_20261223/results/cat.json)及[公开模型分场景](../sar_rebuild_20261223/results/shore.json)。[LFG-Net* 作者](https://github.com/Evarray/LFG-Net#performance-on-hrsid)另报 AP 63.9、小中大 63.6、69.5、42.5，5 FPS 在 Quadro RTX 6000 计量，未取得逐图存档，不能混入同机排名。2026 年 [DACF-Net](https://github.com/yang199809/DACF-Net) 有 HRSID、PSeg-SSDD 公开配置，未取得相应模型权重。

| 方法 | 虚警 | 漏警 | 全图缺失 % | 检出船只局部缺失 % | 每图虚警不超过 0.25、0.5、1 时的检出率 % |
|---|---:|---:|---:|---:|---|
| 自研双路校准 | 521 | 866 | 43.98 | 8.30 | 84.95 / 89.19 / 92.08 |
| GCBANet | 1,177 | 722 | 22.63 | 11.74 | 83.57 / 87.18 / 89.80 |
| CAT 增强 | 942 | 630 | 15.09 | 11.10 | 86.83 / 89.45 / 90.63 |

分数 0.30、IoU 至少 0.50。全图缺失按整幅标注前景并集计算，包含漏检大船。局部缺失只统计各自检出的目标，三行分母不同。与 CAT 相比多出的 236 次漏警按小、中、大分解为 132、53、51，不能只靠大船分支解决。不同网络分数标定不同，相同虚警预算下排序会变化。对应[双路错误统计](../sar_efficiency_20261223/results/errors.json)、[GCBANet 诊断](../sar_rebuild_20261223/results/errors_remote.json)、[CAT 诊断](../sar_rebuild_20261223/results/errors.json)。同一 RTX 3090 Ti 实测，双路 120.47 M、1.815 FPS，CAT 增强 54.61 M、6.276 FPS。单路原尺度校准 50.83 M、10.872 FPS，牺牲了 AP。计时的软件环境、轮次、输入缩放及增强策略不同。对照条件和历史测试集开发限制见[项目评估记录](../sar_efficiency_20261223/README.md)。

## 为什么选这两个外域

按 6 篇明确注明数据集的代表性论文逐一核对。此处只统计选择数据集的习惯，不据此认定论文全部开源或用来排名。

| 论文 | SSDD 实例标注 | HRSID | 其他 |
|---|---|---|---|
| [GCBANet](https://www.mdpi.com/2072-4292/14/9/2165) | 有 | 有 | — |
| [LFG-Net](https://github.com/Evarray/LFG-Net) | 有 | 有 | AirSARShip |
| [SISNet](https://www.mdpi.com/2072-4292/15/3/629) | 有 | 有 | — |
| [SRNet](https://www.mdpi.com/2072-4292/15/5/1324) | 有 | — | Instance-RSDD |
| [DACF-Net](https://doi.org/10.1080/17538947.2026.2696657) | 有 | 有 | — |
| [GCIE-Net](https://www.mdpi.com/2072-4292/18/15/2512) | 有 | 有 | — |

此样本中 SSDD 6/6，HRSID 5/6，Instance-RSDD 与 AirSARShip 各 1/6。选用 [PSeg-SSDD](https://github.com/TianwenZhang0825/Official-SSDD) 是为了与常见论文复用同类实例任务，采用[官方尾号 1 与 9 划分](https://www.mdpi.com/2072-4292/13/18/3690)。另选 [Instance-RSDD](https://github.com/XIDIAN212Lab/SRNet#the-instance-rsdd-dataset) 是因为有真实掩膜、采集组和双传感器信息。作者文件与论文划分数字不同，见[版本核验](RSDD.md)。没有获取与 LFG-Net 一致的 AirSARShip 实例掩膜和测试划分，不能用框或旋转矩形近似船体真值。按统一 COCO 面积分箱报告 AP，区别于 SSDD 专属尺度分段。

HRSID 权重未用外域训练。项目自研模型和 [CAT](https://github.com/yeliudev/CATNet) 均为 HRSID 权重直接推理，初始化、训练及推理预算未统一。外域开发集选出的变体另外标记。[GCBANet 在 SSDD 报告的 63.1 AP](https://www.mdpi.com/2072-4292/14/9/2165)来自该数据集训练。单个外域零样本 AP 不能与这样的域内训练 AP 直接排名。
