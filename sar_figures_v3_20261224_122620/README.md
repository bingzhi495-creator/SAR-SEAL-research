# SAR 舰船实例分割结构图 · V3

[论文版 16 页](out/atlas_paper.pdf) · [组会版 16 页](out/atlas_deck.pdf) · [缩略总览](out/checks/contact_sheet.png) · [中英图注](out/captions_zh_en.md) · [代码索引](out/code_table.md) · [术语](out/label_map_zh.md) · [逐页检查](out/checks/report.md)

另有[实景图解与模块配色说明](ILLUSTRATED.md)。实景版的图注和构建脚本可独立阅读。下文说明纯矢量技术版。

## 建议阅读顺序

把 [speed](out/paper/fig01.svg) 与 [extra](out/paper/fig02.svg) 切换查看，再对照 [七档推理配置](out/paper/fig04.svg)。两个版本共用画布。主路和大船分支各自读取原图，各有独立的检测与掩膜权重。单个模型在不同视图重复调用时只计一次参数。图中叠放的查询卡片表示独立模型。主路与整图大船候选只在掩膜去重处汇合。

|配置|主路|独立大船分支|总参数|后处理|
|---|---|---|---:|---|
|speed|mono · 50,830,736|50,643,385|101,474,121|combined → large_rim|
|extra|pair · 120,466,249|50,643,385|171,109,634|全部关闭|

主路新增 D₂ 及 M₂ 共 69,635,513 个参数。extra 是推理默认入口。full 与 extra 参数相同，full 开启两项后处理。native 与 speed 参数相同，native 检测只用 800 的四旋转视图，采用 plain 解码。PSeg-SSDD 是独立微调与评估入口。图中没有真实影像或性能结果。

|图号|内容|
|---|---|
|[01](out/paper/fig01.svg) · [02](out/paper/fig02.svg)|speed 与 extra 整图、局部放大及权重复用|
|[03](out/paper/fig03.svg) · [04](out/paper/fig04.svg)|mono、PSeg-SSDD、精确参数和七档开关|
|[05](out/paper/fig05.svg) · [06](out/paper/fig06.svg)|ScaleNet 四尺度竞争、前景回接、单网格检测头与三级投票|
|[07](out/paper/fig07.svg)|候选框查询、邻框关系与三个模型的概率均值|
|[08](out/paper/fig08.svg) · [09](out/paper/fig09.svg) · [10](out/paper/fig10.svg)|DualGrid 五条跳连、Support(iso) 残差与原生窗口校正|
|[11](out/paper/fig11.svg)|长边分段、阈值、评分、备选与七项校准|
|[12](out/paper/fig12.svg) · [13](out/paper/fig13.svg) · [14](out/paper/fig14.svg)|大船整图分支、跨分支非对称去重、可选分数与轮廓调整|
|[15](out/paper/fig15.svg) · [16](out/paper/fig16.svg)|训练监督与独立 balance 配置|

## 图形约定与核查结论

- 纸图采用英文标签和 178 mm 宽度。组会版采用 16∶9 画布、中文标题和侧栏。插入论文时建议直接使用单图 PDF，编辑时选用相应 SVG。SVG 以 node-、edge-、group- 前缀分组，文字与行内上下标可编辑。图 01/02 原始 JSON 保留不变，实际位置和长标注适配见 src/overview.py 及图注附表。
- 图 05 同名 T · 1×1→4 端口表示同一条偏置路径的两端。图 05、10 交叉处无实心点，表示两线互不连接。图 09 的采样格与图 14 的 12×12 局部像素均为算子示意。
- 图 11 的 † 对应任务书提出的阈值疑问。实际 plain 分派依次经过 deploy.assemble、ranking.generate 和 refined.build，在区间内外均取 0.50。adapt_diagonal 在 4 ≤ L < 20 取 0.42，20 ≤ L ≤ 108 取 0.52，区间外取 0.50。原始摘录及核验位置保留在双语图注和源码表。
- 85 mm 样张只用于观察缩印效果。任务书未指定 narrow 页面，等比缩小会使正文低于 7 pt。未制作单栏成品或实体打样。SVG 的数学符号和中文分别需要 Segoe UI Symbol 和 Microsoft YaHei，主字体为 Arial。PDF 内嵌字体子集。

## 本地重建

本次环境为 Windows、Python 3.10.13、CairoSVG 与 Cairo 1.18.6。确切版本见 [环境记录](out/env.txt)。在已激活的虚拟环境中从本目录运行 `python src/build.py`。首次在新目录准备环境时可用下列 PowerShell 命令。系统若已有 Cairo 动态库并可由 PATH 找到，可跳过 conda 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
conda create --yes --prefix "$PWD/tmp/cairo" --override-channels -c defaults cairo=1.18.6
.\.venv\Scripts\python.exe src/build.py
```

常规构建读取 spec/figNN.json，保留手工调整。src/mono_spec.py、early_spec.py、feature_spec.py、field_spec.py、late_spec.py 记录图 03–16 的初始构图。只有显式使用 `--reseed` 时才从这些脚本重新生成图 03–16 的 JSON。构建覆盖当前目录的同名派生输出，不访问训练数据或历史图册。

T1–T9 在构建中自动运行。T10 保留实际目检记录并比对两种 SVG 的摘要，修改后会提示重新目检。验收报告列出各图碰撞、交叉、字号以及纸图和组会版在 300 dpi 下的逐通道平均差。Git 发布版保留代码、规格、SVG、合订本和核验摘要。单张 PDF、PNG 与全套校样可在本地交付包中直接使用，也可通过构建命令生成。

## 交付目录

```text
sar_figures_v3_20261224_122620/
├─ README.md · requirements.txt · review.yaml
├─ spec/  facts.json · style.json · index.json · fig01.json … fig16.json
│         captions.json · code_anchors.json · labels_zh.json · review.json
├─ src/   build.py · model.py · layout.py · glyphs.py · render_svg.py · export.py
│         checks.py · runtime.py · typekit_svg.py · roles.py · legends.py · preview.py
│         overview.py · mono_spec.py · early_spec.py · feature_spec.py · field_spec.py · late_spec.py
└─ out/
   ├─ paper/  fig01.svg … fig16.svg · fig01.pdf … fig16.pdf
   ├─ deck/   fig01_16x9.svg … fig16_16x9.svg · 16 × 3200×1800 PNG
   ├─ atlas_paper.pdf · atlas_deck.pdf · env.txt
   ├─ captions_zh_en.md · code_table.md · label_map_zh.md
   └─ checks/ report.md · measurements.json · build.log · contact_sheet.png
              overlay_NN.png · gray_NN.png · print178_NN.png · print85_NN.png
```
