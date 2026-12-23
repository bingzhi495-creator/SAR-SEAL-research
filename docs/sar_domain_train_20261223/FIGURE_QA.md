# 定量与定性报告复核

研究用途，2026-12-23。真实预测用于分析。带有原图、目标掩膜、文件名的文件保留在本机。发布目录只提供 [汇总表与图](report.py) 和 [同图对照](qualitative.py) 的生成代码以及汇总实验记录。

- 主报告共四页。前两页为矢量文字和数值图表，后两页为每域一张 3180 × 2380 像素的同图比较。检查了渲染后的四页内容、标注、单位、配色图例、折行、行列对齐、印刷分辨率和 50 条 CSV 数据。两张定性页在合并前后渲染内容一致。源图和单页 PDF 的摘要均通过复核。
- 两套正式定性图均核对布局预览标志关闭，预测文件摘要与原尺度微调结果一致。每个场景取一个增益案例和一个困难案例。先按前景 IoU、实例 F1 变化和残余错误分层，再取层内靠近中位数的样本。CAT 不参与选择。局部窗口对所有方法保持一致，完整保留标注与预测，未做去噪或生成式内容补全。个例不可替代全测试集结果。
- 计算采用 0.30 分数阈值，掩膜 IoU 至少 0.50 后逐实例一对一匹配。像素颜色来自全图掩膜并集，包含错检和漏检的影响。共同检出统计另按同一标注实例求交集。因虚警和漏警可在同一目标附近同时出现，两种统计不可互换。
- 聚合页只对已记录的测试指标取舍入显示。误差区间为单次训练下对固定预测配对重采样的百分位区间。没有将多尺度探索、分支试验或个例表现混入主增益。

```yaml
contract_version: "1.0"
expert_skill: sci-skills-scientific-figures
project_id: null
paper_family: null
stage_id: null
task_id: null
task_status: COMPLETED
inputs_reviewed: [test_ssdd_multi.json, test_rsdd_multi.json, val_ssdd_multi.json, val_rsdd_multi.json, cohort_ssdd.json, cohort_rsdd.json, "verified local per-image predictions"]
outputs: [SAR_training.pdf, metrics.csv, ssdd.png, rsdd.png]
evidence_status: ["measured", "single run per domain"]
assumptions: ["Qualitative cases illustrate errors only"]
author_input_needed: []
manual_actions: []
quality_checks: ["prediction and figure hashes", "rendered pages and captions", "no preview data", "four retained views per case"]
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: "Repeat training before making seed-robust claims."
stage_acceptance_recommendation: NOT_ASSESSED
```
