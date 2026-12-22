# HRSID 比较口径与外部目标

2026-12-22 · 掩膜 AP 以百分点计。下表区分本地同划分记录与论文报告的测试成绩。不能用开发集和不同测试集之间的差值判断方法高低。

## 同一开发集

使用 HRSID PNG 的 FIT2937 与 DEV705，开发集含 1,782 个原始实例。历史结果取已复核的项目记录。本轮未对其他模型重新训练。

| 模型 | 掩膜 AP | AP50 | AP75 | 条件 |
|---|---:|---:|---:|---|
| [D-FINE-seg-S](../../research_round_20260925_global/DFINE_E24_HRSID_DEV705_ACTUAL_20261112.md) | 48.160 | 87.934 | 51.507 | 640，E24 |
| [Mask RT-DETR-S](../../research_round_20260925_global/MASK_RTDETR_HRSID_DEV705_AUTHOR_PAIR_ACTUAL_20261112.md) | 50.304 | 88.530 | 55.373 | 原生，640，E24 |
| 同上，像素中心对齐 | 56.043 | 89.536 | 65.717 | 一份模型 |
| [RF-DETR Seg Nano](../rfdetr_dino_20261222/README.md) | 55.993 | 89.424 | 65.498 | 像素中心对齐，576，E24，两基座平均 |
| 同上，624 联合续训和增强读出 | 58.854 | 90.017 | 70.386 | 两基座分别单次前向，再平均 |
| 同上，六次前向重排 | 60.073 | 91.224 | 71.924 | 一份多视角融合结果 |

最接近的 E24 对照中，中心对齐 Mask RT-DETR-S 的三项成绩都略高于原始 RF-DETR 双基座均值。额外训练和读出调整后，RF-DETR 三项开发集分数均有提高。不同架构、初始权重、训练步数、分辨率和种子数没有统一，不据此断言哪种架构更强。

## 外部结果

| 来源 | 掩膜 AP | AP50 | AP75 | 范围 |
|---|---:|---:|---:|---|
| [LFG-Net 作者代码库](https://github.com/Evarray/LFG-Net#performance-on-hrsid) | 59.7 | 88.5 | 72.3 | 普通版 |
| 同一来源的 LFG-Net* | 63.9 | 90.1 | 76.8 | 更大的版本 |
| [GCIE-Net 表 4](https://www.mdpi.com/2072-4292/18/15/2512) | 63.9 | 91.1 | 79.2 | 官方 65/35，300 轮，多尺度训练 |
| [RSI4EO 预印本表 2(c)](https://arxiv.org/html/2610.18845v3) | 68.7 | — | — | 官方测试，完整标注赛道，多模型和测试时增强 |

[RSI4EO 权重表](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO)给出的原始成绩为 68.68，另列发布检查点 68.51。其[任务说明](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/README.md)使用 JPG 版，3,090 张训练图、552 张验证图、1,962 张官方测试图。[训练说明](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/train/hrsid-full/README.md)包含七个检测器、三个框提示分割器和一个像素修正器。[评分程序](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/tests/common/ship_metric.py)使用单类 COCO 分割 AP。该成绩是本轮查到的高位参照。没有独立复现这一整套系统或穷尽所有方法。

## 测试记录的范围

项目[历史使用说明](../../research_round_20260925_global/HRSID_CROSSSET_EVIDENCE_BOUNDARY_20261108.md)与[原图清单核查](../../research_round_20260925_global/HRSID_OFFICIAL_PNG_TEST_INPUT_ACTUAL_20261121.md)应与成绩一起阅读。官方测试划分曾参与项目历史开发，且存在图像重复。本轮仅在开发集上选方法，锁定后单独复评官方历史划分。保留全部原标注的主结果，另按既有规则去空栅格或过滤图像重复。测试结果不用于本轮再选配置。
