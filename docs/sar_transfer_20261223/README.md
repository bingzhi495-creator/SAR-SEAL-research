# HRSID 直接迁移与开发集校正对照

**在新域使用标注训练后的结果请看[分数据集独立训练](../sar_domain_train_20261223/README.md)。** 本目录保留未更新网络权重的对照。不能用本目录的成绩回答目标数据集充分训练后的精度问题。

[开源基线与数据集选择](BACKGROUND.md)列出了 HRSID 的分尺寸和近岸差异。历史分割掩膜、训练划分、软件与分数校准口径存在差异。主指标为原图 COCO Mask AP，表中数字为百分制。[PSeg-SSDD](https://github.com/TianwenZhang0825/Official-SSDD) 保留 232 张测试图、546 艘船。[Instance-RSDD 来源及版本](RSDD.md)采用作者测试名单 740 张、872 艘。

| 数据集 | HRSID 权重 | 直接 AP | 输入/评分开发选择 AP | 追加轮廓校正 AP | 校正后虚警 / 漏警 |
|---|---|---:|---:|---:|---:|
| PSeg-SSDD | CAT 增强 | 25.27 | — | — | — |
| PSeg-SSDD | 单路原尺度 | 36.68 | 39.04 | 45.57 | 62 / 198 |
| PSeg-SSDD | 双路 | 39.71 | 44.71 | 49.69 | 64 / 158 |
| Instance-RSDD | CAT 增强 | 56.17 | — | — | — |
| Instance-RSDD | 单路原尺度 | 56.22 | 56.35 | 59.83 | 78 / 101 |
| Instance-RSDD | 双路 | 58.14 | 58.10 | 61.58 | 64 / 90 |

输入/评分试验使用目标域开发集选配置。SSDD 双路 AP 提升伴随漏警由 167 增至 221，RSDD 双路 AP 略降。后续在已查看部分 SSDD 测试结果后，增加[轮廓偏差试验](REFINEMENT.md)。开发集的面积偏差方向不同，SSDD 选择十字核向外扩一像素，RSDD 选择软收缩。轮廓候选的起点亦由开发集选择，三列不能逐列当作累积收益。每项统计有相同测试图上的成对差异区间，未覆盖开发选择和训练不确定性。虚警和漏警采用分数 0.30、掩膜 IoU 0.50。以实际项目的不同训练、推理预算比较，不能推断同训优势。

## 复核顺序

1. [数据重合](OVERLAP.md)和[清理后的 SSDD 审核](results/ssdd.json)。历史文件 [ssdd_input.json](results/ssdd_input.json) 是发现重复前的初次导入记录，仅保留给 overlap.py 核验原始文件指纹。弃用其中开发名单。清除重复后的 160 张 SSDD 开发样本与独立训练中的验证名单相同。
2. [原实验协议](refine-logs/EXPERIMENT_PLAN.md)、[SSDD 选择](results/lock_ssdd.json)、[Instance-RSDD 选择](results/lock_rsdd.json)。[原尺度映射](transfer.py)在 800 方形画布上运行网络，再还原到原图。测试推理仅使用图像名单。
3. [测试评分](external_test.py)及 [SSDD 汇总](results/test_ssdd.json)、[Instance-RSDD 汇总](results/test_rsdd.json)。对各图预测做配对重采样。SSDD 按图像，RSDD 按 112 个采集组，均为 1500 次。
4. [追加校正](boundary_transfer.py)及 [SSDD 结果](results/offset_ssdd_test.json)、[Instance-RSDD 结果](results/offset_rsdd_test.json)。未发布原图、逐图掩膜或权重。
