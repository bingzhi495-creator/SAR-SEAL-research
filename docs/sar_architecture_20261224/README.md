# SAR 舰船实例分割结构图册

[合订 PDF](SAR-architecture.pdf) · [离线矢量浏览器](viewer.html) · [图注与源码索引](CODE_MAP.md) · [原尺寸 SVG](svg/) · [无页眉页脚 SVG](paper_svg/) · [核验记录](QA.md)

[给 Claude 的完整制图提示词](CLAUDE_PROMPT.md) · [离线复制页](CLAUDE_PROMPT.html)。包含五篇会议与期刊图例的借鉴范围、16 图设计要求和项目源码摘录。用于生成 Gemini 与 Codex 两套渲染指令，尚未交由外部模型执行。

本版按 2026-12-24 的项目实现绘制。先读图 01、02 比较速度版和精度版，再看图 03、04 定位参数来源和启用路径。所有船形、网格、框和特征块均为结构示意，未展示实测预测或激活。图册独立交付，未插入稿件。

| 网络组合 | 组成 | 参数量 |
|---|---|---:|
| 基础主路 | R50 检测、3 个查询器、1 个 Support、1 个 Boundary | 50,830,736 |
| 双检测器主路 | 基础主路另加 R101 检测、1 个 Support | 120,466,249 |
| 独立大船分支 | wide 检测器与 longmask 分割头 | 50,643,385 |
| speed、native | 基础主路 + 独立大船分支 | 101,474,121 |
| extra、full、ref、overlap、filtered | 双检测器主路 + 独立大船分支 | 171,109,634 |

主路和大船分支分别加载权重。同一检测器在自己的尺度和旋转之间复用，同一分割头在各框和旋转之间复用。双检测器主路先合并候选框，两个掩膜网络对相同候选预测，概率平均后调用一个边界头。没有统一共享骨干。PSeg-SSDD 采用本域微调的 50.83 M 单主路，未加载 HRSID 大船分支。

## 按图查阅

| 图号 | 组会版 | 独立插图 |
|---|---|---|
| 01 | [速度版  speed    /    101.47 M](svg/01_speed.svg) | [编辑 SVG](paper_svg/01_speed.svg) |
| 02 | [精度版  extra    /    171.11 M](svg/02_extra.svg) | [编辑 SVG](paper_svg/02_extra.svg) |
| 03 | [基础模型    /    50.83 M](svg/03_base.svg) | [编辑 SVG](paper_svg/03_base.svg) |
| 04 | [参数构成与推理配置](svg/04_recipes.svg) | [编辑 SVG](paper_svg/04_recipes.svg) |
| 05 | [ScaleNet    /    四尺度特征与纹理门控](svg/05_scalenet.svg) | [编辑 SVG](paper_svg/05_scalenet.svg) |
| 06 | [前景回接、检测头与多视图框投票](svg/06_detection.svg) | [编辑 SVG](paper_svg/06_detection.svg) |
| 07 | [CandidateQuery    /    局部图像与邻框注意力](svg/07_query.svg) | [编辑 SVG](paper_svg/07_query.svg) |
| 08 | [DualGrid    /    框提示编码与五级跳连](svg/08_dualgrid.svg) | [编辑 SVG](paper_svg/08_dualgrid.svg) |
| 09 | [双网格读出与各向同性残差](svg/09_support.svg) | [编辑 SVG](paper_svg/09_support.svg) |
| 10 | [Boundary    /    原图像素级边界校正](svg/10_boundary.svg) | [编辑 SVG](paper_svg/10_boundary.svg) |
| 11 | [主路解码、实例评分与尺寸校准](svg/11_decode.svg) | [编辑 SVG](paper_svg/11_decode.svg) |
| 12 | [大船分支    /    整图检测与长框分割](svg/12_large.svg) | [编辑 SVG](paper_svg/12_large.svg) |
| 13 | [跨分支融合    /    掩膜级去重](svg/13_fusion.svg) | [编辑 SVG](paper_svg/13_fusion.svg) |
| 14 | [近岸抑制与轮廓补全](svg/14_shore.svg) | [编辑 SVG](paper_svg/14_shore.svg) |
| 15 | [分阶段训练与监督信号](svg/15_training.svg) | [编辑 SVG](paper_svg/15_training.svg) |
| 16 | [同名配置的入口差异](svg/16_balance.svg) | [编辑 SVG](paper_svg/16_balance.svg) |

## 阅读与编辑

- 下载后打开 `viewer.html`，用左右键或菜单翻页。它内嵌完整矢量图，离线可用。PDF 设有逐图书签。
- 可用 Inkscape 等软件直接编辑 SVG 的文字、线条、形状和分组。图中使用 Arial、微软雅黑，提供 Noto Sans CJK SC 回退。字体替换可能改变字宽，嵌入字体的 PDF 保留本版排布。
- 组会版为 1600 × 900 画布。独立插图版保留图内结构与图例，去掉图题、页脚和文件索引。说明与适用边界见对应图注。密集图建议跨双栏使用，按实际版面复核字号。未做期刊排版验收。
- 本地交付包另含每图 3200 × 1800 PNG 与无页眉页脚的单页矢量 PDF。仓库保存两套 SVG、合订本、浏览器、代码和核验记录。单独解压查看无需模型数据。源码相对链接和复核脚本依赖仓库中相邻的研究目录。

## 从仓库复建

在本目录依次运行下列命令。第一行复核模型张量，独立于后续绘图。脚本仅对受信任的本项目源代码执行定义提取。

```text
python -B probe.py
python atlas.py
node render.cjs
python export.py
```

模型核验使用 PyTorch 与 torchvision。制图使用 Python 标准库、Node.js、Playwright、Chrome、PyMuPDF、Pillow 与 Poppler 的 pdftoppm。可通过环境变量 SAR_CHROME 指定浏览器可执行文件。复建会更新本目录同名产物，手工修改的 SVG 请单独另存。
