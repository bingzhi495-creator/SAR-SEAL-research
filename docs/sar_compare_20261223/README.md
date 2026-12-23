# HRSID 舰船实例分割模型对比

2026-12-23　[下载七页 Excel](results/HRSID_Model_Comparison.xlsx)　[开源方法与复评条件](BASELINES.md)　[速度](SPEED.md)　[同图分析与核验](FIGURE_QA.md)　[自研模型与训练记录](../sar_gain_20261223/README.md)

工作簿将 11 个本机配置和 23 项公开结果分开列示。同名方法的本机权重和论文版本可以不同。先看本机复评，再按来源和版本查公开成绩。差值页保留负值与缺项。参数以百万计，AP 用百分制，差值为 AP 点。整套多视角推理的运算量未实测，表中 GFLOPs 只保留已核实的外部报告。

## 实测

[HRSID JPG](https://github.com/chaozhong2010/HRSID) 官方测试集 1,962 张图、5,922 条标注。COCO segm 使用原始标注 ID，每图上限 100 条，IoU 取 0.50 至 0.95，步长 0.05。本项目 3,090 张训练、552 张验证。复用已冻结预测与历史官方测试集。本轮没有重训，也没有按本次选图改模型。

| 配置 | AP | AP50 | AP75 | APs | APm | APl | 参数 M | 本机 FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 自研单路 | 64.287 | 90.303 | 78.609 | 64.970 | 65.189 | 12.758 | 50.708 | 3.327 |
| 自研组合 | 64.483 | 90.762 | 78.963 | 65.096 | 65.372 | 16.302 | 120.344 | 1.630 |
| 含 RF-DETR 扩展 | 65.189 | 91.512 | 79.370 | 65.450 | 66.371 | 39.632 | 175.362 | 1.026 |
| CAT Mask R-CNN 增强版 | 59.326 | 89.430 | 71.690 | 58.459 | 67.967 | 42.043 | 54.614 | 6.276 |
| CAT Mask R-CNN 普通版 | 55.928 | 86.646 | 67.139 | 54.873 | 65.690 | 39.122 | 54.614 | 6.791 |

三套项目配置的掩膜和原图边界修正都使用本地训练模块。组合使用 R50 和 R101 检测器及两个分割器。最高 AP 的扩展更换两路带细节反馈的 R50，并加入 R101 与 RF-DETR，调整检测权重和候选门槛。[同图配对复算](../sar_gain_20261223/results/paired_systems.json)显示扩展比自研组合高 0.705 点，属于系统差异。单路比自研组合低 0.196 点，用于速度受限场景时值得优先评估。

[CATNet 原仓库](https://github.com/yeliudev/CATNet)报告增强版与普通版 59.6 和 57.6。本机严格加载两套公开 6× 权重，各重新推理 1,962 张并独立评分，得到 59.326 和 55.928。见[完整记录](results/cat.json)、[绘表字段](results/cat_index.json)与[复评代码](cat_replay.py)。MMDetection 3.3.0，单尺度 1000，补齐到 1024，使用发布版 Soft-NMS。分差来源未分解。另有四个[本地历史权重复算](results/replay.json)及两份[旧预测重评](results/archive.json)，训练名单与导出来源的局限见[对照条件](BASELINES.md)。

计时使用 RTX 3090 Ti，batch 1，从固定验证名单等距选 72 张，前 8 张预热，后 64 张在线计时。项目系统含测试增强与后处理，测速与离线评分的拼批方式不同。MMDetection 与自研系统使用不同 PyTorch 版本。见[自研计时](results/speed.json)、[四个历史检查点同名单计时](results/matched_speed.json)和[程序](matched_speed.py)。两套 CAT 权重的计时也使用同一名单。未计模型加载、JPEG 解码、存盘和评分。缺失值留空。

## 公开参照

[23 项记录](results/reported.json)只纳入有公开实现的方法。公开实现与具体预训练权重分别核实。[LFG-Net 星号版](https://github.com/Evarray/LFG-Net#performance-on-hrsid)报告 63.9 AP、174.28 M、5 FPS，硬件为 Quadro RTX 6000。[DACF-Net 双剑号版](https://www.tandfonline.com/doi/full/10.1080/17538947.2026.2696657)报告 63.3 AP。相对前者，自研组合和扩展的 AP 数值分别高约 0.58 和 1.29 点。扩展的 APs 高约 1.85 点，APm 和 APl 低约 3.13 和 2.87 点。外部数字经过舍入，训练、初始化、推理预算与评估环境未统一，不能推出同条件领先或 SOTA。两者均未取得可核对的逐图结果。

## 怎样复核

- [工作簿程序](compare.mjs)读取本目录聚合记录和上级目录的 [historical.json](../sar_gain_20261223/results/historical.json) 与 [selected.json](../sar_gain_20261223/results/selected.json)。使用 Node 和 @oai/artifact-tool，依次传入本目录、输出目录和预览缓存目录。
- [选图程序](cases.py)需要官方 JPG 包、已封存的外部预测目录、本项目评分目录和新的私有输出路径。按预测摘要校验。将结果和[模板](gallery.html)交给[渲染程序](render.mjs)，依次传入本目录、私有选图文件、输出目录、Chrome 可执行文件和检查缓存目录。需安装 Playwright。交互页、PDF、PNG 及逐图文件只保留在本地。
- [邻船统计](pairs.py)使用与选图相同的四个参数。[独立复核](check_pairs.py)用 --report 指向统计结果，替换 --out。首次诊断程序的检查错误地要求每图有标注，已修正并重跑，保留了唯一没有标注的图及其预测。详见[聚合结果](results/pairs.json)。
