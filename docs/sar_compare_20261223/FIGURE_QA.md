# 同图定性分析与核验记录

## 范围与选图

[工作簿](results/HRSID_Model_Comparison.xlsx)中 11 套本机配置均有逐图预测。[选图程序](cases.py)检查官方 JPG 数据、测试名单、标注与各配置 COCO 导出的 SHA-256。[渲染程序](render.mjs)核对[全量统计](results/pairs.json)中的预测摘要和入图数据。每个模型使用同一原图和相同窗口。所有像素来自原始灰度图、真值多边形栅格和预测 RLE。放大窗使用最近邻显示。

候选池为 917 张标注有非空掩膜、目标分布集中且未触及设定图像边缘的图。A–D 仅按标注筛选微小、狭长、邻船与密集场景。E–H 在多船图中按两组模型的窗口 IoU 正差与负差各选一例。按文件名前缀尽量避开重复来源。E–H 是极端差异案例，不能用出现次数估计胜率。

## 观察与局限

默认只显示分数不低于 0.30 且在裁剪范围有像素的前 100 条预测。蓝色为标注，青色表示正确覆盖，黄色表示漏分像素，红色表示多分像素。窗口 IoU 先分别合并掩膜再计算前景交并比。局部图不显示窗外误报。条数可包含重复掩膜。

- C 有两艘船，自研组合的一条预测同时覆盖两个标注，窗口 IoU 达 0.891。单看前景重合会掩盖相邻目标合并。
- E 中 CAT 增强版在中央亮块多分，窗口 IoU 为 0.089，自研组合为 0.706。F 中自研组合只覆盖四个标注中的一个，IoU 为 0.168，CAT 增强版为 0.516。
- G 和 H 中，自研组合与含 RF 的扩展分别为 0.507 对 0.773、0.668 对 0.552。扩展同时改变了多项配置，无法单独归因于 RF。

## 全量邻船核验

[统计程序](pairs.py)覆盖含一张无标注图在内的全部 1,962 张。将真值掩膜的水平外接矩形最小间距不超过 8 像素的两个实例定义为邻船。共 182 张、834 个无序对，一艘船可参与多对。间距和分数阈值用于探索诊断。每张图按得分稳定排序，先取前 100 条，再按得分过滤。降序一对一匹配，空预测掩膜保留。两艘船都匹配到不同预测时计成一对。用 [COCOeval 的 gtMatches 独立复算](check_pairs.py)，保留原始标注 ID，另用逐对循环核实距离。11 个模型、6 档分数阈值、两档 IoU 的匹配数和成对数全部吻合。

| 固定分数阈值 | 方法 | 预测条数 | 成对数 IoU ≥ 0.50 | 成对数 IoU ≥ 0.75 |
|---:|---|---:|---:|---:|
| 0.30 | CAT 增强版 | 6,234 | 443 | 188 |
| 0.30 | 自研组合 | 5,539 | 330 | 262 |
| 0.30 | 含 RF 扩展 | 5,668 | 313 | 245 |
| 0.10 | CAT 增强版 | 8,310 | 470 | 198 |
| 0.10 | 自研组合 | 8,691 | 487 | 336 |
| 0.10 | 含 RF 扩展 | 10,327 | 521 | 335 |

在 0.30 下，自研组合相邻船的宽松匹配少于 CAT 增强版，严格匹配更多。0.10 下宽松匹配顺序变化，预测数量同步增加。模型分数未经统一校准，不能直接将该差距归因于结构。切换可视化阈值不改变完整 COCO AP。

## 交付与检查

本地交付包含七页工作簿、离线交互页、七页 PDF 及三张 PNG。公开仓库只提供聚合表格和复核程序。仓库不包含图像、标注、逐图导出或生成后的同图页面。LFG-Net 和 DACF-Net 未取得可核对预测，仅链接[作者图](https://github.com/Evarray/LFG-Net/blob/master/demo/HRSID_results.png)和[论文图 8](https://www.tandfonline.com/doi/full/10.1080/17538947.2026.2696657#F0008)。

- 浏览器测试覆盖三组预设、手动换列、六档分数、三种叠加方式及放大窗口。前六页各有 28 个图块，逐页检查标签溢出、画布尺寸与默认阈值 IoU，未报告脚本错误。末页汇总全量匹配。
- 重新打开 Excel 并核对 11 个配置、23 项公开成绩、36 个跨页差值公式、330 个诊断公式、5 个可筛选表。3 个差值因参照缺 AP50 返回空。修改输入、置零和缺失值的测试仅在内存进行。检查压缩包完整性、公式错误与图像排版。

```yaml
contract_version: "1.0"
expert_skill: sci-skills-scientific-figures
project_id: null
paper_family: null
stage_id: null
task_id: null
task_status: COMPLETE
inputs_reviewed: [HRSID_JPG, frozen_predictions, reported_results]
outputs: [HRSID_Model_Comparison.xlsx, HRSID_Qualitative.html, HRSID_Qualitative.pdf, HRSID_Scenes.png, HRSID_Contrasts.png, HRSID_Neighbors.png]
evidence_status: [EXECUTED_LOCAL, VERIFIED_SOURCE]
assumptions: [exploratory_thresholds, nonuniform_training_budgets]
author_input_needed: []
manual_actions: []
quality_checks: [prediction_sha256, all_pair_counts, viewer_controls, pdf_layout, workbook_roundtrip]
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "对照图 C 的实例着色与全量邻船成对率。"
stage_acceptance_recommendation: NOT_ASSESSED
```
