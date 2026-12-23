# 同图定性对照的生成与核验

[制图脚本](examples.py) · [训练及评估协议](PROTOCOL.md) · [整景隔离方案](SCENES.md) · [沿用的单图计数与窗口算法](../sar_domain_train_20261223/qualitative.py)

## 目标与输入

每个协议生成一页四行四列的 SAR 舰船实例分割对照。四列依次为原始灰度影像、人工标注、目标域微调的 CAT Mask R-CNN 和目标域微调的我方模型。PSeg-SSDD 分近岸与离岸，Instance-RSDD 的两版名单均分 GF-3 与 TerraSAR-X。传感器分组不能直接说明差异由传感器引起。

仅展示预先规定的首组训练结果。我方检测和掩膜种子分别为 9201 和 9513，CAT 使用对应第一组四旋转视图预测。脚本每次只接收一对已结束的预测，不搜索其他种子。正式运行示例使用以下参数，其中路径均为示意。

```text
python -I -B -X utf8 examples.py --domain ssdd --data DATA/ssdd --method FIRST/ssdd_test_both/cal.jsonl --external REPEAT/cat_ssdd_test/cat4.jsonl --out PRIVATE
python -I -B -X utf8 examples.py --domain rsdd --data DATA/rsdd --method FIRST/rsdd_test_both/cal.jsonl --external REPEAT/cat_rsdd_test/cat4.jsonl --out PRIVATE
python -I -B -X utf8 examples.py --domain scene --data REPEAT/scene --method REPEAT/scene_test_both/cal.jsonl --external REPEAT/cat_scene_test/cat4.jsonl --out PRIVATE
```

- 数据根目录须含 `test.json`、`test_images.json`、`images`。若 SSDD 的 `test_inshore.json` 和 `test_offshore.json` 不在其内，可用 `--groups` 单独指定两份原始分组文件所在目录，缺省回查本机前一轮数据准备目录。按前期清单摘要核对分组文件。
- 输入采用[统一 COCO JSONL 规范](../sar_transfer_20261223/assess.py)，每张图一行，含 `image_id` 与 `coco`，无报出实例也须保留空列表。程序核验测试标注、图像清单和 JPEG 序列指纹，检查两份预测的图像 ID、类别、分数排序、RLE 尺寸及每图最多 100 个实例。
- 原协议两套我方首组预测按已完成的记录逐文件核验。新整景协议我方预测及三组 CAT 新预测通过约定的首组目录和文件名限定，全部输入分别保存 SHA-256。目录名本身无法证明训练身份，正式汇总时仍需将生成日志内的 `predictions` 与已完成的首组评估记录核对。
- 每次输出同名的 PNG、单页 PDF 与 JSON 日志，不覆盖已有同名文件。日志含所选图像、掩膜统计、窗口、候选数、输入和图件指纹。原始图像、图件与逐图日志均留在本地。

## 定性图注与选择方法

每行采用同一块原始像素窗口，窗口容纳全部标注及分数至少 0.30 的预测掩膜，保留远处虚警。灰度以双线性插值显示，掩膜采用最近邻，等比例缩放并留边，无去噪或补绘。浅蓝表示标注轮廓，绿色表示前景交集，红色表示分割缺失，橙色表示掩膜外溢。各图下列明实例匹配及像素覆盖统计。

- **实例错误**按分数降序，以掩膜 IoU 至少 0.50 做一对一匹配。TP 为正确检出，FP 为虚警，FN 为漏警。一个偏移较大的预测可能同时引起虚警和漏警。固定阈值下的差异可能受分数校准影响。
- **像素错误**先合并整图所有标注掩膜为 G、所有报出掩膜为 P。分割缺失率为 G 中未被 P 覆盖的比例，外溢率为 P 中落在 G 以外的比例。P 面积为零时外溢率记为横线。前景 IoU 为两者交集与并集面积之比。彩色区域按像素判定，无法据此识别重复报出的实例。
- **分层抽样**仅纳入非空标注图。分别取我方前景 IoU 更高和 CAT 前景 IoU 更高的图，先取实例 F1 同方向提高的候选层，其次 F1 不变，再其次只满足前景 IoU 方向。每个方向均取最靠近其候选层 IoU 差值中位数的图，平局取较小图像 ID。若某一方向不存在，从其余图中优先取有虚警或漏警的困难案例，再退到一般对照，按两模型前景 IoU 平均值接近层内中位数选取。
- **证据边界**单图差值是我方减 CAT 的前景 IoU 百分点。正负各取一例用于检视误差模式，不能估算优势发生频率。单图前景 IoU、实例 F1 与全测试集的 Mask AP 含义各异。正式效果以全量测试和多次训练结果为准。

## 预览检查

仅在 PSeg-SSDD 的旧冻结 CAT 预测和已完成的我方首组微调预测上进行了排版预览。程序识别冻结 CAT 指纹，未显式传入 `--preview` 时会拒绝输出。预览文件单独添加 `preview_` 前缀，页眉、列题、行号及 PDF 元数据提示仅供检查，日志中 `layout_preview=true` 和 `first_training_pair=false`。该预览不能作为两模型均已微调的证据。

已核对 232 张图的近岸及离岸分组、四个选中案例共八组单图预测。把每组重新交由统一 COCO 评估程序单图复评，TP、FP、FN、前景 IoU、分割缺失率与外溢率均逐项相符。检查了 3,180 × 2,380 像素 PNG 和单页 PDF 的渲染，确认文字、图例、同窗四列、比例和预览标识。另核实 RSDD 公开名单的两传感器各 583 和 157 张，整景名单各 634 和 147 张。此处记录制图脚本及预览核验的状态，正式图需按首组微调预测重新生成并核验。

```yaml
contract_version: "1.0"
expert_skill: sci-skills-scientific-figures
project_id: null
paper_family: null
stage_id: null
task_id: null
task_status: COMPLETE
inputs_reviewed: [PSeg-SSDD split and group manifests, first native fine-tune predictions, frozen CAT transfer predictions, Instance-RSDD split manifests]
outputs: [examples.py, EXAMPLES.md, private preview_ssdd.png, private preview_ssdd.pdf, private preview_ssdd.json]
evidence_status: [EXECUTED_LOCAL layout preview only, NOT_EXECUTED formal panels at preview stage]
assumptions: [First training pair is fixed by the protocol]
author_input_needed: []
manual_actions: []
quality_checks: [Image and label hashes, prediction coverage, eight independent single-image metric checks, PDF render, preview guard]
conflicts: []
conflict_resolution_status: NOT_REQUIRED
merge_permission: orchestrator_only
recommended_next_action: Generate the three formal panels from completed first-pair predictions and verify the input hashes.
stage_acceptance_recommendation: NOT_ASSESSED
```

