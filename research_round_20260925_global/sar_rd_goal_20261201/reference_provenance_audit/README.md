# xView3 的非船标签，哪些证据可以复核

2020 年 7 月 19 日、24 日两个开发航过的既有主海域内共有 **300 个中高置信船舶参考、280 个中高置信非船参考**。若只取 HIGH，这两个数分别变为 **132 和 135**。非船的变化高度集中于 7 月 19 日。这里的“非船”指发布基准对一个已标物体的类别判断。研究者可据此核对模型错把参考非船报作船的次数。发布表不能为每个对象提供独立设施身份，也不能证明所有实际船舶都被标出。

## 作者如何获得类别

xView3 先在聚焦 SAR 上由 Global Fishing Watch（GFW）生成候选，结合 CFAR 和卷积网络过滤噪声、估计尺度，并以概率方法关联过境前后的 AIS。专业标注员在 437 景影像中另行寻找目标并作类别判断。554 景训练集仅使用 GFW 自动流程。50 景验证、150 景竞赛公共榜和 237 景最终保留集接受了人工与自动结果融合。SARFish 将既有标签投影到 GRD 和 SLC，OpenSAR 再传入裁片。继承的标签可对照传递过程，但各副本共享判读来源。[xView3 原论文 §3](https://papers.nips.cc/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf#page=6) · [SARFish §3.2](https://openaccess.thecvf.com/content/WACV2024W/CDL/papers/Luckett_The_SARFish_Dataset_and_Challenge_WACVW_2024_paper.pdf#page=5)

- 原论文附录 A 明确写出两条非船赋级规则。GFW 判断为非船且距岸超过 2 km，赋 HIGH。专业判读员高度确信为非船、GFW 没有作出该非船判断，融合结果赋 MEDIUM。作者统计中没有 LOW 非船。[原论文附录 A、D](https://proceedings.neurips.cc/paper_files/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Supplemental-Datasets_and_Benchmarks.pdf#page=1)
- 人工说明要求框出船及类似船的海上物体，高度确信目标不是船才标为非船。示例要求逐一框出风机，明确跳过桥梁等结构，并提醒阵列中的强散射也可能是船。因而已标非船与任意空海格、所有基础设施或背景杂波之间不能画等号。[专业标注员说明，附录 G](https://proceedings.neurips.cc/paper_files/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Supplemental-Datasets_and_Benchmarks.pdf#page=10)
- 发行字段 `source` 表示目标的发现来源，取值包括 `ais`、`manual`、`ais/manual`。最终类别及置信度另存于 `is_vessel`、`confidence`。所查字典和两套实表均没有逐标注员票、GFW 原始类别、设施登记号或设施清单逐行关联键。论文说明自动端使用源自 Sentinel-1 的船舶及设施检测库，另有船籍记录辅助船型判定；仅凭 `ais` 标记不能断言非船物体自己发过广播，或某座设施曾被独立登记核实。两条赋级规则描述特定条件下的结果，逐行重建全部裁决还需要未公开的原始判断。[xView3 发行字典，附录 A](https://iuu.xview.us/xview3_dataset_whitepaper.pdf#page=5) · [SARFish 作者数据卡](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/blob/aa7bb6c451baa2da5d282e224d9ee4f5e95631f5/README.md)

## 相同开发海域的独立复算

采用原有主海域 `water_ne`，按检测 ID 合并同一对象跨 SLC 波束的重复行。逐对象核对 ESA-PhiLab 提供的上游 SLC 表与固定版本的 SARFish GRD 标签公开副本。这里的中、高置信指最终发行字段。仅 HIGH 一栏将其他标签移出分母，未把它们重判为错误。

| 开发航过 | 有效海域 km² | 中高置信船 | 仅 HIGH 船 | 中高置信非船 | 仅 HIGH 非船 | MEDIUM 非船来源（仅人工 / 联合） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-07-19 | 1,553.63 | 146 | 41 | 152 | 8 | 137 / 7 |
| 2020-07-24 | 3,256.20 | 154 | 91 | 128 | 127 | 1 / 0 |

主海域合计 672 个唯一参考对象，含 LOW 及类别未知，两种产品表的区域内 ID 集合完全相同。船舶类别、置信度、发现来源三项逐对象均为 **0/672** 差异。这是标签传递的一致率。用于推断人工和 GFW 原始投票冲突比例的数据没有发布。

280 个已标非船中有 138 个仅人工、141 个联合、1 个仅自动来源，有 279 个带齐四项框坐标。联合来源的 7 个 MEDIUM 非船显示目标发现可以来自两端，最终类别仍为 MEDIUM。135 个 HIGH 非船中，有 11 个落在发行表给出的 xView3 距岸不超过 2 km 范围内，两张产品表复算结果相同。两产品上的投影距离在大量行有细小数值差异，但这些场景的主海域中没有对象因此跨越 2 km 阈值。因而不能直接将“距岸大于 2 km”倒用为所有 HIGH 非船的必要条件，更不能把这 11 个对象改记为船。发行过程中的原始岸线与逐步裁决未逐对象提供。[原始 SLC 上游表](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv) · [用于对读的 GRD 格式副本](https://github.com/John-J-Tanner/Extract-SARFish-Data/blob/9a06750051ab61ff0f8f86cf4317788295c8a909/Labels/GRD_validation.csv)

## 另有三景可供聚焦域开发

在原始 xView3 验证表的 50 景中，按日期先取 2020 年 4 月以前，再排除所有既有 OpenSAR 采集日期以及此前 13 个外部聚焦源产品日期。本次只解析余下三景和上述两次七月开发航过的标签。三景各自的官方 GRD、SLC 资产都匿名读到了 ZIP 实际字节头。此处没有下载六个整景影像。

| 2020 年日期 | SLC 全景唯一对象 | 中高置信船 / 非船 | 现有单模型 R34 教师是否用该景拟合 |
| --- | ---: | ---: | --- |
| 2 月 21 日 | 206 | 118 / 49 | 是 |
| 2 月 26 日 | 344 | 118 / 166 | 是 |
| **3 月 21 日** | **376** | **170 / 174** | **否，作者分组 77** |

3 月 21 日另有 GRD 范围独有的 18 条标签。五个已核场景合计 2,215 个两种产品共有的检测 ID，其类别、置信度与来源均一致。3 月 21 日可作聚焦 SAR 上的开发复核，用同一海域统一 SLC 与 GRD 的分母。它已经有过专业逐景判读，人工普查的真实漏标率仍未知。现有可匿名使用的 145 个实测 RFInject 数组与这些 xView3 开发母产品没有同次交集；OpenSAR 的既有 15 次原生距压发布也不含这三日。聚焦 SLC 本身仍有相位，其直接变换不能充作独立实测的原始脉冲 RD 验收。[SARFish 官方产品目录](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/tree/aa7bb6c451baa2da5d282e224d9ee4f5e95631f5) · [相位历史与标签母产品清单复核](../independent_truth_overlap/RESULT_ZH.md)

xView3 论文称保留集以外的数据公开。SARFish 的表 3 另行区分了镜像可用性和标签可用性，50 景验证的标签有提供，150 景公共榜在其挑战期间未提供标签。因而“曾人工审阅”“能检索完整聚焦产品”“当前能得到作者标准答案”和“有同次原生 RD”须分别核实。[xView3 的数据划分](https://papers.nips.cc/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf#page=7) · [SARFish 的三分区与标签发布状态](https://openaccess.thecvf.com/content/WACV2024W/CDL/papers/Luckett_The_SARFish_Dataset_and_Challenge_WACVW_2024_paper.pdf#page=6)

先前项目检查了 OpenSAR 转入裁片时的目标覆盖和未知标签退化。本次补充的是人工规则、原始投票的可追溯边界、固定海域内的置信分层、跨两种产品的标签一致性，以及早期聚焦域开发资料的可读性。仅发布汇总和普通程序，图像、标签原表、个体信息和第三方文献全文不在本目录中。[既有参考传递检查](../OPEN_SAR_REFERENCE_ZH.md) · [匿名复算结果](results.json)

```text
python audit.py --study STUDY --cache CACHE --output OUTPUT
```
