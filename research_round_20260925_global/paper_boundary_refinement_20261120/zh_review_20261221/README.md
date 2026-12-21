# NORA 中文审阅稿

[中文稿 PDF](NORA_ZH.pdf) · [LaTeX](NORA_ZH.tex) · [配套实验记录 PDF](NORA_ZH_Evidence.pdf) · [记录源文件](NORA_ZH_Evidence.tex) · [完整英文实验资料](../boundary_refinement_supplement.pdf) · [数据、配置和复现说明](../design/NORA_REPRODUCIBILITY.md)

本版供通读研究思路与核对实验。全文 15 页，含 7 图、7 表、13 个编号公式与 22 条参考文献。配套记录另列 2 页、5 表。本文基于[既有实测材料](../design/NORA_OBSERVED_FIGURES_20261127.md)，沿用原有检测器、划分与评价协议。本次未增加训练、提交期刊或改变原有英文版。Umbra U12 与 U24 的独立盲判评分仍待完成。

## 论文结构与结果范围

引言从船舷横移和掩膜宽度变化引出占据率评分、内外独立排序及固定总数分配。第 3 至 8 页给出监督对象、掩膜更新与数据划分。第 9 至 13 页按对照条件分别报告整船、局部、重复拟合和消融结果。第 14 页讨论位置与面积的关系并给出结论。各项增量以各自的参照方法为基准。

|位置|评价与对照|主要观测|
|---|---|---|
|表 2|HRSID DEV705，D-FINE E24，自定次数相对原始掩膜|AP 从 48.160 增至 50.715。AP75 增加 6.253 个百分点|
|表 3、4|固定候选、占据率评分和交换次数，比较 F、L、I|DEV705 上 I 相对 F 的三项 AP 增量为 0.811、0.906、0.838。预留集上 I 相对 L 的两项 AP 增量为 0.479、0.344|
|图 6|预留集 D-FINE 及高分三号 RF-DETR B 的两个实测改善实例|两组中分别有 25/44 和 268/425 个匹配改善。两例均按已核验的组内规则选择，逐组计数与其他实例见配套记录表 3|
|表 5 与图 7|同一组 183 幅 SSDD 开发图像，固定修改总数，比较自适应分配与等量增删|PSeg-SSDD 与 SPSD 的三次拟合平均 AP 增量分别为 2.299、1.751。图 7 展示首次拟合|
|表 6、7|增删分侧消融和等次数 PointRend 评分对照|两侧分别替换与同时替换使用同一次检测。完整感兴趣区域回填另列于配套记录|
|配套记录表 2、4、5|窄边界、冻结迁移与不同更新条件|在 SAR-SSP 上固定总数分配的 AP 变化为 −0.139，栅格 IoU 为 −0.212 个点。扩展记录同时保留两套边界度量、其他基线与历史划分|

原始实验总体与各子集沿用[英文正文](../boundary_refinement_concise.pdf)和[独立补充材料](../boundary_refinement_supplement.pdf)中的定义。DEV705 有开发使用记录。PSeg-SSDD 和 SPSD 是同一批图像的两套标注。配套表和正文采用各自列出的匹配与分组方式，重复拟合共享评价样本。

## 编译与公开图源

在此目录使用 XeLaTeX，需安装 ctex 及常用数学、图形、超链接和表格宏包。

```sh
xelatex -no-shell-escape -halt-on-error NORA_ZH.tex
xelatex -no-shell-escape -halt-on-error NORA_ZH.tex
xelatex -no-shell-escape -halt-on-error NORA_ZH_Evidence.tex
xelatex -no-shell-escape -halt-on-error NORA_ZH_Evidence.tex
```

公开稿图 1 的输入是 2021 年 3 月 25 日的 Sentinel-1A VV 观测，采用 32 行 × 28 列的块均值显示。Contains modified Copernicus Sentinel data (2021), terrain-corrected by Catalyst via Microsoft Planetary Computer ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). [观测与显示参数](../figures/revision_20261126_02/README.md) · [观测方法图](../figures/observed_methods_20261127/README.md) · [实测案例与聚合定义](../figures/observed_cases_20261127/README.md)

公开图 2、4、6 使用既有案例的聚合几何。论文的精度指标来自原始评价坐标。作者本地审阅所用的原生裁片和对应文件不随公开稿分发。

七图均附 PDF。图 1、3、6 另附含文字层的 SVG。下列命令使用同一仓库中的既有公开图源复建七图。运行环境使用 Python、NumPy、Matplotlib、PyMuPDF、Pillow、fontTools 和系统中文字体。输出到独立的 rebuilt/public 目录。

```sh
python scripts/draw_diagram_zh.py --figures ../figures --output rebuilt
python scripts/localize_panels.py --baseline .. --output rebuilt
python scripts/build_qualitative.py --source ../figures/observed_cases_20261127 --out rebuilt/public
```

正文与配套记录均检查了 LaTeX 和编译页面。公开稿及七幅 PDF 图中嵌入的栅格图像数为零。对七幅公开图逐一复建，在两倍渲染比例下核对页面像素，结果与随稿图一致。
