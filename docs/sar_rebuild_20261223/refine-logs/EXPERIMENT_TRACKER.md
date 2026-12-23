# 实验执行与交付核对

2026-12-23。以下记录均已执行。实验设计见[主计划](EXPERIMENT_PLAN.md)和[追加设计](ADDITIONAL.md)，结论及其限制见[研究总结](../README.md)。

| 对照 | 训练或推理 | 核对结果 |
|---|---|---|
| 既有实例模型 | 11 套预测按原始文件摘要读取 | 6 个阈值重评，另用 COCOeval 逐图核实 |
| 专用方法 | GCBANet 存档、DFSS 与 OS-CFAR 公开程序 | 作者存档做循环错位负对照。OS-CFAR 两次全量与独立 8 图读取核对通过 |
| 语义转实例 | 6 组本地 400 像素历史权重 | 每组复算 1,962 图。额外 3 种子为历史记录分析 |
| 查询重评分 | 4 个等参数头 × 3 种子，每次 1,200 步 | 全部训练结束并读回权重。验证 60 项中有 24 项单种子、32 项三头组合与原方案 4 项。原预测逐条相同 |
| 新候选 | 2×2 续训，每组 1,800 步、种子 9211，另有不续训视角对照 | 5 路各复评原评分和查询评分。按未加查询的验证 AP 选出同时开启两项的路径 |
| 校准 | 4 个系统各试原始、仅置信度、置信度加尺度 | 5 折验证和 12 组历史测试。每次只拟合验证集，原始校准输入和输出摘要保留 |
| 虚警和漏警 | 0.10 至 0.60 六档与 5 个虚警预算 | 全部统一以原始测试标注计分。新增 11 项与旧 11 项再次按图核验 |
| 工作点 | 3 路 × 2 种验证预算 × 4 档面积系数 | 依据验证集确定系数及门槛，测试保留所有超预算项 |
| 实际执行 | 两套无 RF 模型逐图执行 | 各 8 张预热和 64 张计时。所有计时图输出数量与档案相同，显存、延迟及最高分掩膜核对见记录 |

## 程序与数据流

- [训练候选](../training_candidates.py)只使用训练 JPG 缓存与冻结的本地 R50 检测器。[提取窗口](../query_data.py)按候选摘要检查输入，仅训练集读取框标签。[查询训练](../query_net.py)使用私有目录中的训练、验证数组。训练结束后[解码](../query_masks.py)，调用项目内 evaluate.py 复评，[锁定选型](../lock_query.py)。另见[训练记录](../results/training.json)。
- [检测器训练](../discovery.py)、[重算掩膜](../discovery_masks.py)及[选型](../discovery_lock.py)依次运行，数据来自[上轮冻结检测器与分割器](../../sar_gain_20261223/LOCK.md)。提案抽取与评分均经过封存。未改写冻结模型。独立推理见[在线入口](../online.py)，其 Online 实例可直接接收 uint8 的 800×800 灰度数组，输出原图坐标的 COCO mask RLE。该入口仍需要本地训练的模型文件，公开仓库没有打包检查点。
- [组装并核验预测](../package_predictions.py)后通过[既有 COCO 评估器](../../rfdetr_prompt_20261222/evaluate.py)评分。[工作点程序](../operating.py)的 --root 指向 annotations 目录。初次运行路径缺一级，另一次遇到验证集中空掩膜参与近邻建图的断言。修正后保留空真值计入总数，仅在构造几何近邻图时排除。诊断程序的独立导入测试曾因隔离解释器找不到同级模块退出，使用显式脚本目录后完整重跑。失败试跑不计为结果。
- [工作簿](../tables.mjs)使用 Node 与 @oai/artifact-tool，从 results 和前期公开记录生成。参数依次为本目录、输出目录、临时预览目录和 complete。已重新导入，核对 12 个工作表、12 个筛选表与 12 条差值公式，并在内存测试改值和置零。Excel 中只有聚合结果，不含逐图数据。
- [定性数据程序](../figure_data.py)按预测摘要核验 17 个配置。[渲染程序](../render.mjs)依次接收本目录、私有选图文件、输出目录与 Chrome 路径。需要 Playwright。点击原图或标注时放大对照当前最后一列。默认 0.30，支持 0.10、0.50、0.76。四种视图分别查看像素、检出与虚漏警、实例和边界。图像、逐图记录与全部渲染成品按发布范围仅保留本地。

## 图形与定性证据

主图册 9 页，三组模型列各复用 12 个场景。每页 4 行，按行包含灰度原图、真值和 5 个模型。所有像素来自同一原图或实际掩膜。虚警、漏警和粘连在整图计数，像素着色只在局部显示。放大图可查看全图位置。未将按差异选择的案例当作总体胜率。

- A 至 D 按标注选微小、狭长、邻接和密集场景。C 的两艘邻船被合为单条预测，按 0.50 掩膜匹配得到零个正确检出、一次定位虚警和两次漏警。D 中自研完整组合为 9 个检出、零次虚警、5 次漏警。
- E 至 H 沿用旧版正反例。F 有四条标注，完整组合在 0.30 下全漏，含 RF 的扩展检出三艘但有一次虚警。
- I 和 J 按大船真值及同图数量选取。K 与 L 在含大船的近岸图中依全图缺失率变化的两个方向选取。K 中，原自研组合全图缺失率为 100%，完整组合为 4.45%，虚警由两次变成三次。L 中两版均完全遗漏。额外一页本地语义消融单列。
- 浏览器逐组切换模型、分数和配色并核验弹窗与自选列，无脚本报错。PDF 重新解析，每页 28 个影像图块，共 252 个，首图和近岸案例目视复核。单独的语义消融页有 24 个图块。局部视图不涵盖窗外虚警。

```yaml
contract_version: "1.0"
expert_skill: sci-skills-scientific-figures
project_id: null
paper_family: null
stage_id: null
task_id: null
task_status: COMPLETE
inputs_reviewed: [HRSID_JPG, frozen_predictions, new_predictions, checkpoints, aggregate_metrics]
outputs: [SAR_Ablations.xlsx, SAR_Comparison.html, SAR_Comparison.pdf, SAR_Models.png, SAR_Alarms.png, SAR_Inshore.png, SAR_Ablation.png, HRSID_Local_Ablation.pdf]
evidence_status: [EXECUTED_LOCAL, VERIFIED_SOURCE]
assumptions: [historical_test_set, heterogeneous_training, image_order_for_archived_outputs]
author_input_needed: []
manual_actions: []
quality_checks: [source_digests, coco_replay, native_predictions, grouped_intervals, browser_controls, pdf_images, workbook_roundtrip]
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "复核 19 个没有合格掩膜的大目标的候选覆盖和边界，并标识近岸场景。"
stage_acceptance_recommendation: NOT_ASSESSED
```
