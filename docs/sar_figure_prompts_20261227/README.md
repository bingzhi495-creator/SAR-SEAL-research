# SAR 舰船实例分割 · 16 张逐图绘制提示词

面向 Codex 与本地 MiniMax。每节可单独取用，依次提供中文分区画法、落版核对项、静态画面提示与 H3 双参考文本。前者给排版和矢量重绘，后两段按工作流二选一。每次只提交对应图号的一段英文。中文描述包括真实模型的运算与数值，便于逐项校正。

本页是绘图设计。图像生成器的输出只能用于视觉候选，不能证明模型结果或科学事实。使用原图时必须确保来源和授权，原始像素、标注与运算示意要分别说明。仅使用本地 HRSID JPG 及其授权裁片。未获图片时保留影像窗口并标明缺少素材。实际生成采用 MiniMax H3 双参考、4 步，每组 5 帧，共 16 组。固定镜头，直接保存解码后的 PNG，每组保留 1 帧作构图候选。校订图仅在部分色块内使用 H3 着色，原始影像、连线、文字和几何结构分别排版。没有进行舰船预测、训练或精度评估。公开文档仅含绘制方案与核验说明，双参考图片及含影像的成图均留在本地。

## 双参考输入

第一张是去文字的结构与色彩参考，固定布局、分支与层次。第二张是原始灰度实景取景参考，用来匹配相同船只和窗口。英文字母、公式、上下标、阈值和几何箭头应在矢量层重新排版、复核。最终 SVG 保留真实 JPEG 层并区分 GT、示意轮廓和预测结果。参照 CVPR、ICCV、ECCV 的结构布局与 TGRS、GRSL 常见的整图和局部实景对照，仅借鉴画法。

## 模块配色

| 模块 | 主色 | 对应图 |
|---|---|---|
|检测|深蓝 #2364A2|05–06|
|查询|紫 #7751A7|07|
|双网格|青绿 #087F75|08–09|
|边界|酒红 #A03962|10|
|评分|靛蓝 #43558F|11|
|大船|琥珀 #B45A20|12|
|融合|深棕 #73513B|13|
|近岸|橄榄 #526932|14a–b|
|补全|砖红 #9E4636|14c|

图 01 与 02 保持相同背景、构图坐标、分支颜色与同一幅实景。图 03、04、15 和 16 复用上述颜色。两套主路和大船分支没有统一共享骨干。箭头只表示数据流，点划线表示训练监督，成组叠片表示重复视图。图 11 的 plain 阈值按实际调用链全段取 0.50。

## 图号目录

- [图 01　speed 完整网络 · 101.47 M](#fig01)
- [图 02　extra 完整网络 · 171.11 M](#fig02)
- [图 03　基础主路与 PSeg-SSDD 复用](#fig03)
- [图 04　参数构成与七档推理配置](#fig04)
- [图 05　ScaleNet 编码与四尺度竞争](#fig05)
- [图 06　前景回接、检测头与三级框投票](#fig06)
- [图 07　候选框查询与三模型平均](#fig07)
- [图 08　双网格提示与 U 形编解码](#fig08)
- [图 09　面积格、顶点格与质量向量](#fig09)
- [图 10　原生窗口与法线方向边界校正](#fig10)
- [图 11　主路轮廓解码、评分与校准](#fig11)
- [图 12　独立大船整图分支](#fig12)
- [图 13　掩膜级跨分支非对称去重](#fig13)
- [图 14　近岸分数调整与轮廓补全](#fig14)
- [图 15　仅训练阶段的分模块监督](#fig15)
- [图 16　独立 balance 入口与四种主路配方](#fig16)

<a id="fig01"></a>

## 图 01　speed 完整网络 · 101.47 M

**从同一幅海面影像追踪两条独立路径，最后看清分数和掩膜各在哪一步改变。**

图 1 为构图参考 fig01_1.png，图 2 为 SAR 取景 fig01_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

构图　横向白纸，左侧 16% 留给唯一原图和图例。右侧以高度 63% 为分界，上方是主路，下方是大船整图分支。左上将 speed、101.47 M、2 detectors / 2 masks 分三行，左中嵌入一幅真实 800×800 HRSID 灰度图，大船从左上斜向右下，旁边保留几艘小船。原图右边一个深色分叉点，蓝线向右，琥珀线先向下，再在底部一分为二。左下用细小图形配颜色与分图号。

检测　上路从 x≈20% 的四张错位叠片开始，露出相同海面的旋转差别。标 ALL × R4，尺度 800、1024、1280、640，旋转 0°、90°、180°、270°。让 16 次调用进入同一座深蓝阶梯 D₁ / R50。四级薄片由高到矮，末端三只略有偏差的线框聚向一个中心点，再落在候选列表 B[N,5]。标题写 mono 50.83 M。保留 D₁ 上下的留白，方便与双检测版切换。

按框回原图取样　在画面 x≈47% 竖置 B 的分配线，三只小窗的影像都来自同一艘小船。顶部紫色 32² 窗平行分给 Q₁、Q₂、Q₃，画三排独立的四层递减窄片，各自出概率，三箭头进入一个 μ。紫线 p 沿上沿直达右侧评分条。中部青绿色 5×160² 提示片进入一个 U 形 M₁，四旋转逆变换后取均值。用两个细网格和一条 11 格分段条表达 σ(A)、σ(V)、q。底部原生 128² 窗与 A、V 一起进入酒红色 E，船体两侧画短法线，输出 Â、V̂。原场及 q 保持直达解码和评分的旁路，B、d 也保留到右侧。

主路末端　靛蓝实心船形表示按 L 解码，三条长短不同的水平条表示排序。顺次标 adapt_diagonal、Mask NMS、alternates、calibration，用三枚错开的细船形表示 base，连线从右侧折向下方唯一的跨分支去重点。

大船与输出　下路写 Independent large branch 50.64 M。上下两行分别摆 OLD 384/512 和 LOW 256/320 的整图叠片。两行通过同一个琥珀阶梯 Dᴸ，各自投票后回原图截取长船，穿过同一个琥珀 U 形 Mᴸ，再输出两列主掩膜与备选。用叠页表示列表拼接。右下两枚异色半透明船体交叠，标 mask IoU > 0.60，接橄榄绿分数条 combined，再接砖红色有细窄新增边带的船形 large_rim，最后用按列分段的深色条表示 COCO RLE。角注 50,830,736 + 50,643,385 = 101,474,121。

### 落版核对

只有 D₁、Dᴸ 两个检测器和 M₁、Mᴸ 两套掩膜网络。p 不进掩膜，q 不进 E。大船分支单独读取原图。末端调分、补边均开启。

### 源码定位

- [docs/sar_priority_20261224/infer.py L7-L27](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/infer.py#L7-L27)
- [docs/sar_priority_20261224/predictor.py L19-L34](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/predictor.py#L19-L34)
- [docs/sar_priority_20261224/views.py L19-L37](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/views.py#L19-L37)
- [docs/sar_priority_20261224/route.py L13-L19](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/route.py#L13-L19)
- [docs/sar_priority_20261224/results/followup.json L475-L480](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/results/followup.json#L475-L480)
- [docs/sar_efficiency_20261223/network.py L12-L42](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/network.py#L12-L42)
- [docs/sar_efficiency_20261223/deploy.py L17-L35](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/deploy.py#L17-L35)
- [docs/sar_priority_20261224/shore.py L62-L79](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/shore.py#L62-L79)
- [docs/sar_priority_20261224/complete.py L42-L69](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/complete.py#L42-L69)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of a single-main-model ship segmentation system with an independent large-vessel path. Reference one fixes the layout and connector positions. Reference two provides the full scene with a large diagonal return, a small neighboring vessel and the long-ship crop.

Use a left rail one sixth of the width, a main lane across the upper two thirds, and a separate amber lane below. Place a single square radar scene at mid-left. A long diagonal ship and tiny neighbors give scale. Split the image once. In the upper lane show a fan of rotated views, one descending blue four-stage feature stack, offset voting rectangles converging at a dot, and a short stack of proposals. A vertical distribution line feeds three different crops of the same small ship. The upper crop fans into three parallel violet miniature encoders converging at one circle. Route its violet output along the top edge only to the ranking bars. The middle crop enters one teal U-shaped encoder and decoder, then twin grids and a narrow quality strip. The lower crop and the two fields feed a burgundy boundary stack. Draw short normal arrows on a diagonal hull. Keep a direct field bypass above it. Meet at indigo contour decoding and ranked horizontal bars. Below, two amber rows of differently sized full scenes pass through one reused amber detector and one reused amber U-shaped mask network. Stack the two lists, overlap an amber and indigo hull at a single late junction, then show olive score bars, a thin brick-red repaired rim, and vertical run-length marks. Keep the two lanes isolated until that hull overlap.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing the full scene with a large diagonal return, a small neighboring vessel and the long-ship crop. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of a single-main-model ship segmentation system with an independent large-vessel path. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Use a left rail one sixth of the width, a main lane across the upper two thirds, and a separate amber lane below. Place a single square radar scene at mid-left. A long diagonal ship and tiny neighbors give scale. Split the image once. In the upper lane show a fan of rotated views, one descending blue four-stage feature stack, offset voting rectangles converging at a dot, and a short stack of proposals. A vertical distribution line feeds three different crops of the same small ship. The upper crop fans into three parallel violet miniature encoders converging at one circle. Route its violet output along the top edge only to the ranking bars. The middle crop enters one teal U-shaped encoder and decoder, then twin grids and a narrow quality strip. The lower crop and the two fields feed a burgundy boundary stack. Draw short normal arrows on a diagonal hull. Keep a direct field bypass above it. Meet at indigo contour decoding and ranked horizontal bars. Below, two amber rows of differently sized full scenes pass through one reused amber detector and one reused amber U-shaped mask network. Stack the two lists, overlap an amber and indigo hull at a single late junction, then show olive score bars, a thin brick-red repaired rim, and vertical run-length marks. Keep the two lanes isolated until that hull overlap. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig02"></a>

## 图 02　extra 完整网络 · 171.11 M

**让新增的 D₂ 与 M₂ 在原位显现，同时保留共用候选列表和不变的大船分支。**

图 1 为构图参考 fig02_1.png，图 2 为 SAR 取景 fig02_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

构图　横向白底，左侧 16% 放参数与单幅 HRSID 海面原图，右侧高度 63% 以上是主路，其下是琥珀色大船分支。左上写 extra / 171.11 M，配 3 detectors、3 masks、3 queries、1 boundary。沿用 speed 的原图、水平基线、三处裁片窗口和唯一汇合点。额外容量通过两处平行展开表达。

双检测　在 x≈23% 放同一组 ALL × R4 视图。尺度依次为 800、1024、1280、640，每种逆时针四旋转。视图右侧一个蓝色分叉点，分别进入上方 D₁ / R50 与下方 D₂ / R101。两座蓝色阶梯各有四级，第二座只在深层增加薄片厚度。两条路径各自画票框聚拢，随后才折向一个框列表。写 box merge / IoU ≥ 0.53，最终只有一个 B[N,5]。主路小计 pair 120.47 M。

同框双掩膜　从 B 引出一根竖干。上方从 I 取 32² 窗，三条紫色查询支路平行后只平均一次，p 沿最上层到评分。中间从 I 取同一批 5×160² 提示片，单一输入点分成上下两个青绿色 U 形 M₁、M₂。每套网络先逆四旋转并平均，再跨网络平均。两条青绿线在圆形 μ 汇合，右方只留一组概率场与 11 维 q。禁止把 D₁ 与 M₁、D₂ 与 M₂ 直接配对。

边界与解码　下方用同一小船的原图 128² 窗配 A、V 回投，送进全图唯一的酒红色 E。校正后 Â、V̂ 由下方入解码。原场旁路、B、d 和 q 按各自用途保留。靛蓝船形后画三根排序条和 base 实例列表。标 adapt_diagonal、Mask NMS、alternates、calibration。

大船与输出　用一根直接来自 I 的琥珀线分出 OLD 384/512 和 LOW 256/320 两行。每组四旋转，复用独立的 Dᴸ 与 Mᴸ，按长框从原图重新取样。下路小计 50.64 M。两份列表拼接后才与 base 在右下的双船重叠处去重。从重叠处直接画一条横向箭头到 RLE。左下图例将 shore、complete 灰显为 off。底注 120,466,249 + 50,643,385 = 171,109,634，Δ = D₂ + M₂ = 69,635,513。

### 落版核对

D₂ 和 M₂ 各加一套，Q 仍为三个，E 仍为一个。主路和大船独立。extra 的实际末端直接输出，开启两项后处理的是 full。

### 源码定位

- [docs/sar_priority_20261224/infer.py L7-L27](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/infer.py#L7-L27)
- [docs/sar_priority_20261224/predictor.py L19-L34](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/predictor.py#L19-L34)
- [docs/sar_priority_20261224/views.py L19-L37](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/views.py#L19-L37)
- [docs/sar_priority_20261224/route.py L13-L19](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/route.py#L13-L19)
- [docs/sar_priority_20261224/results/followup.json L457-L462](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/results/followup.json#L457-L462)
- [docs/sar_efficiency_20261223/network.py L12-L42](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/network.py#L12-L42)
- [docs/sar_efficiency_20261223/deploy.py L17-L35](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/deploy.py#L17-L35)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of a two-detector, two-mask main path with one independent large-vessel path. Reference one fixes the layout and connector positions. Reference two provides the same full scene and two crops of its small and large vessels.

Keep the input, the vertical crop spine, the amber lane and the right-hand fusion point fixed. Reserve the left sixth for a single grayscale radar scene and a narrow legend. Place a fan of rotated whole scenes above the lower dividing rule. Fork it into exactly two parallel descending blue encoders. Each has four stages and its own little cluster of voting rectangles. Converge both clusters into ONE stack of proposals at center-left. From that shared stack distribute three original-image crops vertically. Above, three parallel violet query miniatures average once and run straight to ranking. In the middle, one shared teal crop forks into two vertically aligned U-shaped networks with identical silhouettes. Rejoin them at a single probability-mean circle before the paired grids. Never connect an individual detector directly to a mask network. Below, one burgundy boundary network receives the native crop and two fields. A corrected contour rises into indigo decoding alongside the direct bypass. The main instance list descends to the lower right. In the bottom third retain two amber view rows, a single reused amber detector, two long-ship crops, a single reused amber mask network, and stacked results. The only cross-lane merge is a pair of overlapping hulls. Draw a clear straight arrow from that merge to vertical run-length marks. Leave the two postprocessing positions empty.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing the same full scene and two crops of its small and large vessels. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of a two-detector, two-mask main path with one independent large-vessel path. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Keep the input, the vertical crop spine, the amber lane and the right-hand fusion point fixed. Reserve the left sixth for a single grayscale radar scene and a narrow legend. Place a fan of rotated whole scenes above the lower dividing rule. Fork it into exactly two parallel descending blue encoders. Each has four stages and its own little cluster of voting rectangles. Converge both clusters into ONE stack of proposals at center-left. From that shared stack distribute three original-image crops vertically. Above, three parallel violet query miniatures average once and run straight to ranking. In the middle, one shared teal crop forks into two vertically aligned U-shaped networks with identical silhouettes. Rejoin them at a single probability-mean circle before the paired grids. Never connect an individual detector directly to a mask network. Below, one burgundy boundary network receives the native crop and two fields. A corrected contour rises into indigo decoding alongside the direct bypass. The main instance list descends to the lower right. In the bottom third retain two amber view rows, a single reused amber detector, two long-ship crops, a single reused amber mask network, and stacked results. The only cross-lane merge is a pair of overlapping hulls. Draw a clear straight arrow from that merge to vertical run-length marks. Leave the two postprocessing positions empty. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig03"></a>

## 图 03　基础主路与 PSeg-SSDD 复用

**用同一候选的三种取样和独立的数据集分栏解释 50.83 M 的含义。**

图 1 为构图参考 fig03_1.png，图 2 为 SAR 取景 fig03_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

左侧约 66% 画 HRSID 主路。上角大字 50,830,736，其下是一幅 800² 实景。在长船外用金色细框，在相邻小船处用青色细框，统一标 GT boxes。场景右方画一座蓝色四层 D₁ 和聚拢候选框，再接 B[N,5] 竖干。把同一小船在三条支路里画成相同屏幕宽度的裁片，尺寸标签分别为 32²、5×160²、128²，说明它们在网络中的用途。

上排三套紫色短编码器的输出汇成 p[N]。中排青绿色 U 形 M₁ 的右侧画双层概率网格 N×2×160² 与独立的 N×11 条带，原场转折向下送给 E。下排酒红色 E 后放一枚带法线的校正船形和 N×2×128² 标注。末行写 decode · score · calibrate。HRSID 只在本栏标 train 3090 / val 552 / test 1962。

右侧约 32% 画独立 PSeg-SSDD 入口。三幅小图从左到右为 H×W 长方网格、居中放在 800² 正方形中的同一长方网格、恢复原比例的结果网格。补零带涂淡灰，仅超限时等比缩小。不要在这里嵌入 HRSID 照片。标 HRSID init、SSDD fine-tune、weak_base、742 / 160 / 232、D₁ 2200 steps、M₁ 1800 steps，检测 800×R4，plain，复用 Q₁–Q₃ 与 E，画布内校准后还原。两栏之间无推理箭头。

底部 22% 做精确参数条。D₁ 蓝段 24,831,154，M₁ 青段 25,812,231。末端极细余量用两条虚线引出局部放大，分成三段等长紫条 3×40,817 和酒红条 64,900。放大区标 magnified，禁止把放大宽度并入总长。

### 落版核对

底部四项和为 50,830,736。SSDD 独立评估，未接大船分支。图中未借用 HRSID 样本代替 SSDD。

### 源码定位

- [docs/sar_efficiency_20261223/network.py L12-L42](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/network.py#L12-L42)
- [docs/sar_efficiency_20261223/deploy.py L26-L35](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/deploy.py#L26-L35)
- [docs/sar_hull_20261224/deployment.py L44-L62](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_hull_20261224/deployment.py#L44-L62)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of the single main model, a separate padded evaluation canvas, and a proportionate model-size strip. Reference one fixes the layout and connector positions. Reference two provides the HRSID scene and its two vessel crops for the left-hand panel only.

Divide a white landscape plate into two separate upper fields and one long lower strip. Give two thirds of the upper width to a real square radar scene with one gold long-ship box and small mint boxes. Follow with one descending blue encoder, converging outlines, and a vertical proposal spine. Arrange three equally sized crops of the same vessel in a column. From the top crop draw three small violet feature towers, a mean circle and probability bars. From the middle crop draw a teal U-shaped tower, two field planes and an eleven-cell strip. Route the planes down to the native-window branch, ending in a burgundy stack and a contour with tiny normal arrows. Across a fine vertical divider draw an entirely separate resizing illustration. Show a landscape grid, then that grid centered in a square with light gray padding, then the restored landscape grid. Preserve the aspect ratio. No photograph or incoming arrow belongs in this right-hand field. Along the bottom draw one very long near-half blue and half teal bar, ending in a hairline remainder. Connect it with two dashed leaders to a clearly separate enlargement consisting of three equal violet slivers and one wider burgundy segment.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing the HRSID scene and its two vessel crops for the left-hand panel only. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of the single main model, a separate padded evaluation canvas, and a proportionate model-size strip. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Divide a white landscape plate into two separate upper fields and one long lower strip. Give two thirds of the upper width to a real square radar scene with one gold long-ship box and small mint boxes. Follow with one descending blue encoder, converging outlines, and a vertical proposal spine. Arrange three equally sized crops of the same vessel in a column. From the top crop draw three small violet feature towers, a mean circle and probability bars. From the middle crop draw a teal U-shaped tower, two field planes and an eleven-cell strip. Route the planes down to the native-window branch, ending in a burgundy stack and a contour with tiny normal arrows. Across a fine vertical divider draw an entirely separate resizing illustration. Show a landscape grid, then that grid centered in a square with light gray padding, then the restored landscape grid. Preserve the aspect ratio. No photograph or incoming arrow belongs in this right-hand field. Along the bottom draw one very long near-half blue and half teal bar, ending in a hairline remainder. Connect it with two dashed leaders to a clearly separate enlargement consisting of three equal violet slivers and one wider burgundy segment. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig04"></a>

## 图 04　参数构成与七档推理配置

**区分参数增长、重复调用以及七档部署开关。**

图 1 为构图参考 fig04_1.png，图 2 为 SAR 取景 fig04_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

左上占 67% 宽、40% 高。画三条等高、左端对齐、长度严格按 50,830,736∶101,474,121∶171,109,634 缩放的水平条。第一行 mono 是 D₁ 蓝段和 M₁ 青段，Q₁–Q₃ 与 E 的极小余量另加细引注。第二行 speed 原位保留第一段并续接琥珀色 Dᴸ+Mᴸ。第三行 extra 保留前两部分，右侧继续加 D₂ 蓝段 43,823,282 和 M₂ 青段 25,812,231。以细括号标记新增 69,635,513 参数全部位于主路。

右上四张等大的长船实景，从左至右按 0°、90°、180°、270° 逆时针旋转，保持同一船体和采样中心。四条短竖线并成一个下指箭头，只接一座蓝色编码器。文字 4 views / 1 detector。

下半部用无外框、细横线的八列表格，依次为 Entry / Main / Detector / Decode / Large / Shore / Complete / Params。主路用一对或两对蓝青细块表示 mono 或 pair，大船用 OLD 和 LOW 两个琥珀色短下划线，近岸与补全分别画绿色分数条和砖红船沿。关闭项写灰色 off。仅 speed、extra 行使用浅色底。

七行自上而下固定如下
~~~text
speed     | mono | ALL×R4 | adapt_diagonal | OLD+LOW | combined | large_rim | 101.47 M
native    | mono | 800×R4 | plain          | OLD+LOW | combined | large_rim | 101.47 M
extra     | pair | ALL×R4 | adapt_diagonal | OLD+LOW | off      | off       | 171.11 M
full      | pair | ALL×R4 | adapt_diagonal | OLD+LOW | combined | large_rim | 171.11 M
ref       | pair | ALL×R4 | adapt_diagonal | OLD     | off      | off       | 171.11 M
overlap   | pair | ALL×R4 | adapt_diagonal | OLD+LOW | overlap  | off       | 171.11 M
filtered  | pair | ALL×R4 | adapt_diagonal | OLD+LOW | combined | off       | 171.11 M
~~~

页脚说明 ALL 为 800、1024、1280、640。主掩膜均用四旋转，校准开启，level=1、boost=0。ref 的内部 route 为 ref，其余六项为 extra。

### 落版核对

七行只属于 infer.py。native 与 speed 重点对照检测和解码，extra 与 full 重点对照后处理。表格所有字与数值由 Codex 排版。

### 源码定位

- [docs/sar_priority_20261224/predictor.py L19-L34](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/predictor.py#L19-L34)
- [docs/sar_priority_20261224/route.py L13-L19](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/route.py#L13-L19)
- [docs/sar_efficiency_20261223/network.py L12-L29](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/network.py#L12-L29)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of three additive parameter bars, four rotations of a single real vessel, and a seven-row deployment matrix. Reference one fixes the layout and connector positions. Reference two provides four registered quarter turns of the same long vessel.

Create an analytical figure with a four-tenths-height top band and a spacious lower matrix. At upper left align three horizontal stacked bars against the same origin. Their total lengths are approximately thirty, fifty-nine and one hundred percent of the longest. Preserve identical segment boundaries up the rows. Start with a blue and teal pair, append amber in the middle row, then add another blue and teal pair only in the longest row. Put a fine bracket over the final increment. At upper right show four equal square views of one bright diagonal radar ship separated by even white gutters. Turn the same crop counterclockwise through four quarter-turn positions. Join all four with a thin comb-shaped connector to exactly one blue feature stack. Below the divider reserve exactly seven evenly spaced rows and eight aligned columns. Keep the first and third rows very lightly tinted. Use tiny pairs of blue and teal bars for model count, amber double strokes for view groups, olive descending bars for score adjustment, brick-red hull outlines for contour completion. Leave typesetting space and preserve exact row alignment from the composition reference. The matrix is a configuration key, with no performance axes or data curves.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing four registered quarter turns of the same long vessel. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of three additive parameter bars, four rotations of a single real vessel, and a seven-row deployment matrix. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Create an analytical figure with a four-tenths-height top band and a spacious lower matrix. At upper left align three horizontal stacked bars against the same origin. Their total lengths are approximately thirty, fifty-nine and one hundred percent of the longest. Preserve identical segment boundaries up the rows. Start with a blue and teal pair, append amber in the middle row, then add another blue and teal pair only in the longest row. Put a fine bracket over the final increment. At upper right show four equal square views of one bright diagonal radar ship separated by even white gutters. Turn the same crop counterclockwise through four quarter-turn positions. Join all four with a thin comb-shaped connector to exactly one blue feature stack. Below the divider reserve exactly seven evenly spaced rows and eight aligned columns. Keep the first and third rows very lightly tinted. Use tiny pairs of blue and teal bars for model count, amber double strokes for view groups, olive descending bars for score adjustment, brick-red hull outlines for contour completion. Leave typesetting space and preserve exact row alignment from the composition reference. The matrix is a configuration key, with no performance axes or data curves. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig05"></a>

## 图 05　ScaleNet 编码与四尺度竞争

**用四条水平路径分清每一级特征如何同时参与门控计算与最终加权。**

图 1 为构图参考 fig05_1.png，图 2 为 SAR 取景 fig05_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

画面分配　左侧 32% 画编码阶梯，中间 25% 画尺度对齐，右侧 43% 画门控与求和。四行特征中心依次在画面高度约 16%、29%、42%、55%。底部 60%–82% 画纹理路径，最下方另用一条细线隔出 Mix 细节。各级采用海军蓝、钴蓝、蓝青、蓝靛的相邻色阶。

左上输入一张真实灰度 SAR 图，旁写 x=I/255、1×S²，S=800。上行先按三组 ImageNet 均值与标准差处理，经 7×7/s2、BN、ReLU、maxpool/s2。四组有细网格的斜叠平面沿右下方逐级减小，C₂=256×200²、C₃=512×100²、C₄=1024×50²、C₅=2048×25²。标 R50 [3,4,6,3] / R101 [3,4,23,3]。相邻级只有编码方向连线。

中部四行各接一小片 1×1 核和九宫格 3×3 核，输出 96 通道。第一行保持尺寸，另外三行双线性上采样。对齐后将 Z₁、Z₂、Z₃、Z₄ 画成四组等大、同列的 96×200² 斜面。每行出口都画一个实心分叉点，粗线原样前往右侧 Σ，细线折下接独立的 1×1→1。四支门控结果并排成为四色窄条。交线处留白桥，避免假连接。

下方从归一化灰度另分一支，画六片错落薄层 [x,l,l−a,l−b,bright,|a−b|]，其中 l=ln(1+8x)，a、b 为横纵 1×9 与 9×1 均值，bright=Avg₃(σ(2(l−1)))。经 3×3/s2→32、3×3→32、3×3/s2→48、Mix 得 T=48×200²。T 的一路经 1×1→4 与门控窄条逐点相加，沿四尺度 softmax 产生 α。另一路从下沿绕行，保留到末端通道拼接。

右侧让四条 Z 直连和一条 α 权重线清楚进入 Σ，标 F=Σⱼ(0.8αⱼ+0.05)Zⱼ。F 的 96 通道与 T 的 48 通道在圈 C 拼为 144，再经 3×3→112、Mix、3×3→96 得 Y。最下边画 Mix(c) 横截面，输入一条旁路跨过两层 Conv+BN+SiLU、1×1 恢复、BN 和 Shuffle₂，在加号处汇合后接 SiLU。前两层用 1×1→c/2、3×3，Shuffle₂ 画成交错的通道细线。

### 落版核对

逐一数出四条 Z 直达求和、四条 Z 进门控和两条 T 支路。不能画成自顶向下逐级相加。

### 源码定位

- [docs/sar_design_20261222/scale_net.py L17-L60](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/scale_net.py#L17-L60)
- [docs/sar_design_20261222/scale_net.py L47-L56](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/scale_net.py#L47-L56)
- [docs/sar_gain_20261223/scale101.py L17-L27](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_gain_20261223/scale101.py#L17-L27)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of a four-level blue encoder, four aligned feature lanes and a parallel texture pathway. Reference one fixes the layout and connector positions. Reference two provides a complete speckled sea scene with small and large ship details.

Position a radar tile on the left. Above its lower edge, arrange four stacks of translucent blue gridded planes in a staircase descending to the right. Their faces shrink progressively. Each stage sends a horizontal path through a single square kernel and a three-by-three lattice into a second column of four equal-sized planes. Use adjacent navy, cobalt, marine and indigo shades. Each aligned plane has one solid branching dot. One uninterrupted route from every dot enters a common summation circle at upper right. A second thinner route turns down through one small gate and bends toward a row of four thin strips. Keep white wire bridges where lines pass without joining. Below the main staircase split the original image into six offset texture sheets. Pass these through three small stacks to one wider blue texture stack. One texture line rises to bias the four gate strips. Show a normalized set of weight planes feeding the summation circle from below. The other texture line travels along the bottom to a separate channel join beside the weighted feature output. In a narrow lower inset draw a split, two compact kernels, interlaced channel strips and a bypass arch returning at an add circle. No adjacent-level top-down feature links.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing a complete speckled sea scene with small and large ship details. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of a four-level blue encoder, four aligned feature lanes and a parallel texture pathway. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Position a radar tile on the left. Above its lower edge, arrange four stacks of translucent blue gridded planes in a staircase descending to the right. Their faces shrink progressively. Each stage sends a horizontal path through a single square kernel and a three-by-three lattice into a second column of four equal-sized planes. Use adjacent navy, cobalt, marine and indigo shades. Each aligned plane has one solid branching dot. One uninterrupted route from every dot enters a common summation circle at upper right. A second thinner route turns down through one small gate and bends toward a row of four thin strips. Keep white wire bridges where lines pass without joining. Below the main staircase split the original image into six offset texture sheets. Pass these through three small stacks to one wider blue texture stack. One texture line rises to bias the four gate strips. Show a normalized set of weight planes feeding the summation circle from below. The other texture line travels along the bottom to a separate channel join beside the weighted feature output. In a narrow lower inset draw a split, two compact kernels, interlaced channel strips and a bypass arch returning at an add circle. No adjacent-level top-down feature links. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig06"></a>

## 图 06　前景回接、检测头与三级框投票

**让读者看见前景如何回接，以及同一船体的多个框怎样逐级收拢。**

图 1 为构图参考 fig06_1.png，图 2 为 SAR 取景 fig06_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

以细十字分成左宽 56%、右宽 44% 的四区。检测组件均为深蓝系列。图中实图全取同一艘斜向小船，候选线框用金色细虚线，合成框用亮青实线。除右下区的双模型对照，目标的船首、船尾和对角方向须可追踪。

左上画前景回接。Y 的 96 通道斜叠平面处分两路，直通线越过中间卷积。另一支经 3×3→64、1×1→4 得四片 F₄ logits，过 σ 后与 Y 在圈 C 重合为 100 通道，3×3→96→80 再分两头。两个头分别以 3×3→64、1×1 输出 o、q_det 两片与 δx、δy、t_w、t_h 四片。底下把 F₄ 的四种小格交错搬进一张 1×(S/2)² 大格，标 PixelShuffle₂ / auxiliary logits / training only，不把这条线接给候选框。

右上并排两张同船裁片。第一张覆盖唯一的 stride 4 网格，在船心用一圈亮边强调 3×3 邻域，白点是邻点，实心金点为 o 的局部峰。按 σ(2o)σ(q_det) 取 top 192。第二张在船周围画三四个轻微错位框，保留 IoU≥0.45 的邻域票，按 σ(o)³σ(q_det)²IoU² 归一化加权。细注中心为 4(格点+0.5+δ)，框边长为 28 exp(clip(t,−3,3.5))。

左下顺次排 0°、90°、180°、270° 逆时针视图，每图只标一个对应框。右侧还原成原图方向，叠上淡虚框和一个实框。单图候选分数≥0.005，逆变换后每视图 NMS 0.52、前 100。跨视图 NMS 0.48 定锚，每簇每视图至多一票，坐标权为 s^1.5。区分 fuse ≥0.005 与 merge 输入 ≥0.02。

右下只画 pair。D₁ 与 D₂ 的投票结果上下放置，两张图各有一个略不同的框，在中点以 IoU≥0.53 合并到右边一张更大的同船图，分数取 0.8 均值+0.2 峰值，输出再筛 ≥0.02，终点 B[N,5]、N≤100。

### 落版核对

前景回接从 σ(F₄) 出发，局部峰取自 o。分别画出单视图投票、单检测器跨视图投票、仅 pair 的双检测器合并。

### 源码定位

- [docs/sar_design_20261222/scale_net.py L57-L60](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/scale_net.py#L57-L60)
- [docs/sar_efficiency_20261223/fast_detector.py L87-L109](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/fast_detector.py#L87-L109)
- [docs/sar_design_20261222/det_cnn_predict.py L97-L113](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/det_cnn_predict.py#L97-L113)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of one stride-four detection grid and three levels of progressive rectangle voting. Reference one fixes the layout and connector positions. Reference two provides four quarter turns of a single small ship, for consistent voting examples.

Arrange four connected ideas in a clean two-by-two editorial grid, slightly wider on the left. Top left, split a blue tensor into a long upper bypass and a foreground head with four thin planes. Send a sigmoid gate from those planes back into the bypass at one channel-concatenation ring. Split the combined stack into two output planes above and four below. Under the four foreground planes show four small colored lattices interleaving into a single larger grid, with no link to the box stream. Top right, put a transparent square grid on a diagonal radar ship. Mark one central peak in gold and its eight neighbors in white. In an identical crop next to it draw slightly offset dashed gold boxes converging to one solid mint rectangle. Lower left, place four copies of that exact crop rotated by successive counterclockwise quarter turns, each with its corresponding box. Restore the upright crop at their right and superpose all voted boxes in the same coordinates. Lower right, feed two vertically aligned crops with slightly different voted boxes into one larger crop with a single consensus rectangle. Keep rectangles axis aligned. No extra pyramid heads, perspective distortions, invented targets or accuracy plots.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing four quarter turns of a single small ship, for consistent voting examples. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of one stride-four detection grid and three levels of progressive rectangle voting. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Arrange four connected ideas in a clean two-by-two editorial grid, slightly wider on the left. Top left, split a blue tensor into a long upper bypass and a foreground head with four thin planes. Send a sigmoid gate from those planes back into the bypass at one channel-concatenation ring. Split the combined stack into two output planes above and four below. Under the four foreground planes show four small colored lattices interleaving into a single larger grid, with no link to the box stream. Top right, put a transparent square grid on a diagonal radar ship. Mark one central peak in gold and its eight neighbors in white. In an identical crop next to it draw slightly offset dashed gold boxes converging to one solid mint rectangle. Lower left, place four copies of that exact crop rotated by successive counterclockwise quarter turns, each with its corresponding box. Restore the upright crop at their right and superpose all voted boxes in the same coordinates. Lower right, feed two vertically aligned crops with slightly different voted boxes into one larger crop with a single consensus rectangle. Keep rectangles axis aligned. No extra pyramid heads, perspective distortions, invented targets or accuracy plots. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig07"></a>

## 图 07　候选框查询与三模型平均

**把一艘候选船、周围邻船及其在查询矩阵里的对应关系画出来。**

图 1 为构图参考 fig07_1.png，图 2 为 SAR 取景 fig07_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

版面分成上方图像证据、下方近邻关系、右侧约 15% 的独立三模型平均。紫罗兰为主色，浅紫平面表达特征，圈 C 表示拼接，乘法和求和各用独立圆形符号。实图选有多艘近邻的港区，同一中心船在两幅实景中的身份保持一致。

左上在场景中央的横向船体外画青色候选框，再画宽高各为 2.8 倍的金色取样窗。旁边正视放大为方格，留出中心空白，突出 0.76≤r∞≤1.30 的方形环带。裁片双线性到 32²，三层分别为灰度、ln(1+8x)、环带标准化对数强度，分母 √(var+0.04)。四个紫色特征堆逐步变小，标 16×16²、24×8²、32×4²、40×2²，算子为 3×3/s2、GN4、SiLU。展平 160 后拼几何向量 g=[ln(w/28),ln(h/28),logit(d)/3] 得 163，经 Linear、LN、SiLU 得 h 的 64 格示意条。

左下在多船实图中为自身和最多六个归一化中心距离小于 4 的近邻配置圆、方、菱形等小标记，右邻 7 行×9 列矩阵逐行用相同标记。前 3 列为几何，后 6 列为两轴归一化中心差绝对值、宽高对数比、框 IoU 与分数差。自身关系置零，空邻居行灰显屏蔽。用 GT 位置演示时标 GT proxy，推理实际用 B。

中下部从 MLP 9→32→48 分出上方 K[7,16] 与下方 V[7,32]。从 h 下引一条投影到 16 维的线，和 K 做点积后除 4，走 masked softmax。七个细权重条再向下与 V 相乘，对行求和形成 32 维上下文。h 的另一条长旁路绕到右上，和上下文拼为 96，再 Linear→48、SiLU、Linear→1、σ。右缘独立绘三枚紫色查询单元，写 Q₁ 9101、Q₂ 9102、Q₃ 9103，各自输出概率后汇入 μ，得到 p[N]，只送评分。

### 落版核对

每个邻船标记均能在矩阵中找到对应行。K 参与点积，V 只在 softmax 之后加权。三模型平均发生在 sigmoid 之后。

### 源码定位

- [docs/sar_rebuild_20261223/query_data.py L21-L41](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_rebuild_20261223/query_data.py#L21-L41)
- [docs/sar_rebuild_20261223/query_net.py L15-L56](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_rebuild_20261223/query_net.py#L15-L56)
- [docs/sar_efficiency_20261223/network.py L33-L37](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/network.py#L33-L37)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of a candidate image encoder connected to a seven-row neighborhood attention diagram and three query models. Reference one fixes the layout and connector positions. Reference two provides a harbor overview and a closer group of nearby vessels.

Use a violet visual hierarchy. Reserve a narrow independent strip at the far right for the final three-model average. At upper left use the harbor radar scene, outline one horizontal ship in mint and surround it with a much wider amber sampling window. Beside it show a front-facing square lattice with a shaded rectangular ring and clear center. Three input sheets shrink through four successively smaller violet tensor stacks. A short geometry strip joins the flattened features at a circle and produces one horizontal embedding bar. At lower left show the busy harbor again, marking one selected vessel and up to six neighbors with distinct small shapes. Repeat the markers in exactly the same order beside a seven-row, nine-column matrix. Visually separate the first three columns from the final six. Split the transformed matrix into an upper key stack and a lower value stack. Drop a projected line from the embedding to the keys, normalize the resulting seven weights, then multiply them with the waiting values below. A long bypass carries the original embedding to the context join. At far right show three distinct violet query units fanning into one mean circle and a single output strip. Keep values away from the normalization gate.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing a harbor overview and a closer group of nearby vessels. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of a candidate image encoder connected to a seven-row neighborhood attention diagram and three query models. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Use a violet visual hierarchy. Reserve a narrow independent strip at the far right for the final three-model average. At upper left use the harbor radar scene, outline one horizontal ship in mint and surround it with a much wider amber sampling window. Beside it show a front-facing square lattice with a shaded rectangular ring and clear center. Three input sheets shrink through four successively smaller violet tensor stacks. A short geometry strip joins the flattened features at a circle and produces one horizontal embedding bar. At lower left show the busy harbor again, marking one selected vessel and up to six neighbors with distinct small shapes. Repeat the markers in exactly the same order beside a seven-row, nine-column matrix. Visually separate the first three columns from the final six. Split the transformed matrix into an upper key stack and a lower value stack. Drop a projected line from the embedding to the keys, normalize the resulting seven weights, then multiply them with the waiting values below. A long bypass carries the original embedding to the context join. At far right show three distinct violet query units fanning into one mean circle and a single output strip. Keep values away from the normalization gate. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig08"></a>

## 图 08　双网格提示与 U 形编解码

**从一张真实船体裁片看清灰度和框提示如何进入两条输入路径，以及五处跳连如何还原分辨率。**

图 1 为构图参考 fig08_1.png，图 2 为 SAR 取景 fig08_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

横向三栏。左侧 22% 放实景和输入通道，中间 50% 放纵向对称 U 形网络，右侧 28% 上下分别放 Merge、Axial。青绿色贯穿主链，灰色只用于尺寸和输入基线。平面面积表示相对空间分辨率，边缘叠层仅提示通道厚度。

左栏以单船为中心，在真实灰度裁片外描金色提示框，沿船缘叠细青色 GT。依据 L 取边长 0.93 max(80,1.75L+8) 的方窗，双线性至 160²。其下横排五个等大方片，分别画灰度 g、软框 P、左右渐变 dx、上下渐变 dy、中心高斯亮斑。再排同一裁片四旋转缩略图，写 odd turns swap dx ↔ dy。

中栏上部将 g 单独送入 R50 stem。另一条在五通道上加 0.5 ln(1+7x)、高通和 P·g 形成 8 通道，经两次 3×3 得 raw 24×160²。raw 一路经 3×3/s2→32、1×1→64，在圆加号与 stem 64×80² 相加，另一路横跨全顶端送往 U₅。左列逐层向下为 C₂ 256×40²、C₃ 512×20²、C₄ 1024×10²、C₅ 2048×5²，底部 1×1 得 seed 256×5²。右列从底向上逐级放大。

五条等高横向跳连必须落到各自接点。从下往上按 C₄→U₁ 160×10²，C₃→U₂ 112×20²，C₂→U₃ 80×40²，1×1(stem)→U₄ 48×80²，raw→U₅ 32×160² 排列。U₃ 旁标 mid，U₅ 旁标 Ymask。只给 U₂、U₃ 画长条核标记。

右上把深层和跳连各自投影 1×1，深层双线性放大后通道拼接，再 3×3、可选 Axial、3×3。右下将 1×1 降半通道后的流拆成水平 1×7、竖直 7×1 分组卷积，groups=2，在 sigmoid 门控下逐点插值，接 BN、SiLU、1×1、Shuffle₂，与外绕输入残差相加。

### 落版核对

五条跳连来源为 C₄、C₃、C₂、stem 投影、raw。C₅ 只在底部产生 seed。M₁、M₂、Mᴸ 结构相同且权重独立。

### 源码定位

- [docs/sar_design_20261222/phase.py L18-L100](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/phase.py#L18-L100)
- [docs/sar_design_20261222/phase.py L18-L30](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/phase.py#L18-L30)
- [docs/sar_design_20261222/phase.py L31-L37](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/phase.py#L31-L37)
- [docs/sar_design_20261222/phase.py L57-L83](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/phase.py#L57-L83)
- [docs/sar_design_20261222/phase.py L85-L100](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/phase.py#L85-L100)
- [docs/sar_efficiency_20261223/fast_masks.py L65-L74](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/fast_masks.py#L65-L74)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of a teal five-skip U-shaped mask encoder and decoder with a separate directional-kernel detail. Reference one fixes the layout and connector positions. Reference two provides the same isolated vessel through three square fields of view.

Build a prominent teal U occupying the middle half of the page. On the left show an actual diagonal grayscale radar vessel with a fine rectangular prompt and a thin contour. Under it line up five equal small squares: grayscale, soft box, horizontal distance ramp, vertical distance ramp and a centered radial spot. Below them show four quarter-turn crops. Split the grayscale stem from an expanded prompt path. Merge a downsampled prompt into the stem with a small add ring. Keep the high-resolution prompt path across the top to the final decoder. Descend the left side through four increasingly small slanted lattices into a tiny bottom seed. Rise on the right through five progressively larger lattices. Draw precisely five straight lateral bridges at matching heights, ordered from the deepest intermediate feature through the shallower features, the stem and the raw prompt. Mark only decoder steps two and three with tiny crossed elongated kernels. At upper right enlarge one merge, with independently projected inputs and an enlarged deep lattice meeting at a channel join. At lower right show a one-by-seven horizontal kernel and seven-by-one vertical kernel converging at a circular interpolation gate. Loop a residual wire around the outside to its final addition. Use ivory-white space between the two enlarged details.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing the same isolated vessel through three square fields of view. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of a teal five-skip U-shaped mask encoder and decoder with a separate directional-kernel detail. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Build a prominent teal U occupying the middle half of the page. On the left show an actual diagonal grayscale radar vessel with a fine rectangular prompt and a thin contour. Under it line up five equal small squares: grayscale, soft box, horizontal distance ramp, vertical distance ramp and a centered radial spot. Below them show four quarter-turn crops. Split the grayscale stem from an expanded prompt path. Merge a downsampled prompt into the stem with a small add ring. Keep the high-resolution prompt path across the top to the final decoder. Descend the left side through four increasingly small slanted lattices into a tiny bottom seed. Rise on the right through five progressively larger lattices. Draw precisely five straight lateral bridges at matching heights, ordered from the deepest intermediate feature through the shallower features, the stem and the raw prompt. Mark only decoder steps two and three with tiny crossed elongated kernels. At upper right enlarge one merge, with independently projected inputs and an enlarged deep lattice meeting at a channel join. At lower right show a one-by-seven horizontal kernel and seven-by-one vertical kernel converging at a circular interpolation gate. Loop a residual wire around the outside to its final addition. Use ivory-white space between the two enlarged details. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig09"></a>

## 图 09　面积格、顶点格与质量向量

**用同一艘船上的半格错位说明面积与顶点采样，再把残差和质量支路区分开。**

图 1 为构图参考 fig09_1.png，图 2 为 SAR 取景 fig09_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

版式　主区上 82%，底部留一条横贯整页的质量支路。主区分左 36%、中 38%、右 26%。以青绿表现双网格，黑白实景保持原始明暗。只在采样点周围加极细反差边，不给原图染色。

左上把同一艘斜船复制到两个严格同尺寸的方窗，目标位置、缩放、GT 轮廓完全重合。两张都覆盖同一稀疏正方网格。左图在格子正中放白色实点，右图只在网线交叉位置放青绿色亮点。用一个半格长度的辅助标记提示相位差，格点相对格心在两轴各错半格。写 A · cell centres 与 V · vertices。示意只放大少量格子，实际输出是同分辨率的两张 160² 场。

左下从 Ymask 的 32 通道画一条先到 1×1 得 V 的支线。v=σ(V) 后分出原 v 和 3×3 的 Avg、Min、Max 三个九宫格。将这四片与 Ymask 旁路拼成 36 通道，再 3×3→24、1×1→1 得 A。V 另留一条长旁路，与 A 按 [A,V] 顺序合在一起。

中间放大 Support(iso)。Z=AvgPool₂([0.5 ln(1+8x),σ(A),σ(V)])，为 3×80²。画上下两个方格局部，四根取样线穿过同一中心，横、纵、主对角和副对角各五点。上图间距 1，下图间距 2。分别按方向求线均值，再平均方向、展开并减 Z，各得 12 通道。两组差分与 Z、池化后的 P、dx、dy 拼成 30。经 1×1→40、3×3→32、Shuffle₂、3×3→32、双线性放大两倍。再拼灰度、高通、两张概率图、两张 4σ(1−σ) 不确定度图，得 38 通道。经 3×3→24、1×1→2，残差与原始 [A,V] logits 在加号汇合。

右侧画四张同船旋转图，分别用一根箭头指向方向统一的四个轮廓。sigmoid 后先逆旋转，再沿旋转平均，pair 时才跨掩膜网络平均。底部长线由 seed、mid、Ymask 的三种池化得到 256+80+32=368，后接 128→11。11 格中第一格为 q₀，后十格为 IoU 0.50 到 0.95 档位。q 直接做 sigmoid、旋转均值、网络均值，整条线绕开残差加号。

### 落版核对

格心与顶点相位不同，V 先生成。两组方向采样各四方向五点，q 有 11 项且不经过 iso 残差。

### 源码定位

- [docs/sar_design_20261222/phase.py L73-L83](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/phase.py#L73-L83)
- [docs/sar_night_20261223/ship_head.py L15-L50](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_night_20261223/ship_head.py#L15-L50)
- [docs/sar_efficiency_20261223/fast_masks.py L77-L93](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/fast_masks.py#L77-L93)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of two registered ship crops with cell-center and vertex samples, directional stencils and rotation averaging. Reference one fixes the layout and connector positions. Reference two provides two pixel-aligned views of a single vessel with the very same heading.

Set two identical square radar crops side by side in the upper left. Show exactly the same diagonal vessel at identical scale and registration with a delicate mint outline. Lay the same square lattice over both. On the first, place one white dot in each cell center. On the second, move all dots to grid intersections and make them bright teal. The half-cell shift is the focal visual distinction. Under these crops, draw a first vertex field branching into three small pooling mosaics before an area field is constructed. In the center column show two magnified stencil diagrams, each with four straight five-point sampling lines crossing at one center: horizontal, vertical and both diagonals. Double the point spacing in the second stencil. Merge the derived differences through a short residual stack. Wrap the original pair of grids around it to an addition ring. On the right, put four different quarter-turn thumbnails above four identically oriented outlines. Four downward arrows indicate inverse alignment, followed by two separate averaging rings. Across the entire lower edge run a detached quality path with three incoming feature streams and eleven narrow cells, the first distinctly darker. It must bypass the residual addition. Keep thin teal strokes, luminous sample points and generous spacing.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing two pixel-aligned views of a single vessel with the very same heading. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of two registered ship crops with cell-center and vertex samples, directional stencils and rotation averaging. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Set two identical square radar crops side by side in the upper left. Show exactly the same diagonal vessel at identical scale and registration with a delicate mint outline. Lay the same square lattice over both. On the first, place one white dot in each cell center. On the second, move all dots to grid intersections and make them bright teal. The half-cell shift is the focal visual distinction. Under these crops, draw a first vertex field branching into three small pooling mosaics before an area field is constructed. In the center column show two magnified stencil diagrams, each with four straight five-point sampling lines crossing at one center: horizontal, vertical and both diagonals. Double the point spacing in the second stencil. Merge the derived differences through a short residual stack. Wrap the original pair of grids around it to an addition ring. On the right, put four different quarter-turn thumbnails above four identically oriented outlines. Four downward arrows indicate inverse alignment, followed by two separate averaging rings. Across the entire lower edge run a detached quality path with three incoming feature streams and eleven narrow cells, the first distinctly darker. It must bypass the residual addition. Keep thin teal strokes, luminous sample points and generous spacing. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig10"></a>

## 图 10　原生窗口与法线方向边界校正

**通过原图尺度下的轮廓放大，解释边界头究竟沿哪条方向、对哪些场作校正。**

图 1 为构图参考 fig10_1.png，图 2 为 SAR 取景 fig10_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

左 31% 画两个上下排列的方形实景，上面为 160² 提示片，下面为以同一候选框中心截取的原图 128² 窗口，越界补零。两幅船体方向相同，显示范围不同。右邻竖排三张浅青方格，小图中采用同一条斜船轮廓与局部采样点，标 P₁=A(−½,−½)、P₂=A(0,0)、P₃=V(0,0)。用两条青绿色长线分别从第一张向上、第三张向下绕行，去往右侧校正区。P₂ 只进入特征构建。

中间约 35% 用酒红色薄层。把灰度和先验相关量 12、两半径均值 4、同向差分乘积 8 汇成 24×128²。entry 经 3×3→32 和 CrossScale 后一分为二。一路 32×128² 直接走上沿，另一路向下通过 PixelUnshuffle₂ 成 128×64²，接 1×1→64、CrossScale×2、1×1→128、PixelShuffle₂ 回到 32×128²。两路圈 C 拼 64，经 3×3→32、CrossScale、1×1→4，输出两路 shift 和两路 residual。

右边给轮廓特写最大的视觉权重。真实船体从左上斜向右下，青色细线描 GT 轮廓。在船首、两侧长边和船尾选择若干分散点，放带白描边的酒红小点。每个点伸出一枚垂直于该处切线的短箭头，朝向随曲率改变，不能全部同向。法线长度为放大示意，旁标 |shift|≤1.35 px。由 shift 控制 P₁ 和 P₃ 两个锚的 logit 双线性采样，另把 residual 从网络出口单独绕到底部，在圆加号相会，再 σ 输出 Â、V̂。

底部左侧细节窗画 CrossScale。半数通道走 groups=4 的 3×3、dilation 1，另一半走相同分组、dilation 2 的空洞格，拼接后 Shuffle₂、1×1，外绕输入残差相加。右下标 all candidates / used for 4≤L≤108，只有窗口交集区域参与融合。

### 落版核对

三张投影中只有 P₁、P₃ 是锚点。128² 从原图取窗。区分所有候选都计算与只在规定长边区间使用。

### 源码定位

- [docs/sar_design_20261222/native.py L47-L49](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/native.py#L47-L49)
- [docs/sar_night_20261223/boundary.py L49-L79](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_night_20261223/boundary.py#L49-L79)
- [docs/sar_night_20261223/boundary.py L100-L126](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_night_20261223/boundary.py#L100-L126)
- [docs/sar_efficiency_20261223/fast_masks.py L114-L128](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/fast_masks.py#L114-L128)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of a native-resolution boundary-correction module with two anchors, thin local normals and a residual branch. Reference one fixes the layout and connector positions. Reference two provides the same ship through a box-prompt crop and native-resolution window.

Emphasize the right-hand close-up of a real bright diagonal hull on grainy black SAR. Trace its contour with one hairline mint boundary. Place a few small white-outlined burgundy points along the bow, port and starboard sides, and stern. At each point draw a short burgundy arrow perpendicular to the local tangent. The orientation must vary around the hull, with opposing normals on opposite sides. At left show two square crops of the same vessel, one resampled and one at native pixel scale. Beside them stack three pale teal projection lattices. Only the top and bottom lattices send long perimeter wires to the close-up. In the middle, a burgundy tensor divides into a direct high-resolution bypass and a lower path of smaller thicker feature planes. Recombine them at a channel ring and split into separate shift and residual outputs. The shift reaches the contour samples. The residual bends down to an addition ring below the close-up, followed by a pair of corrected fields. Along the lower left edge enlarge a small two-branch block with a compact three-by-three kernel, a dilated kernel, interleaved channels and a residual return. Keep the real ship sharply registered, with no glow or motion trails.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing the same ship through a box-prompt crop and native-resolution window. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of a native-resolution boundary-correction module with two anchors, thin local normals and a residual branch. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Emphasize the right-hand close-up of a real bright diagonal hull on grainy black SAR. Trace its contour with one hairline mint boundary. Place a few small white-outlined burgundy points along the bow, port and starboard sides, and stern. At each point draw a short burgundy arrow perpendicular to the local tangent. The orientation must vary around the hull, with opposing normals on opposite sides. At left show two square crops of the same vessel, one resampled and one at native pixel scale. Beside them stack three pale teal projection lattices. Only the top and bottom lattices send long perimeter wires to the close-up. In the middle, a burgundy tensor divides into a direct high-resolution bypass and a lower path of smaller thicker feature planes. Recombine them at a channel ring and split into separate shift and residual outputs. The shift reaches the contour samples. The residual bends down to an addition ring below the close-up, followed by a pair of corrected fields. Along the lower left edge enlarge a small two-branch block with a compact three-by-three kernel, a dilated kernel, interleaved channels and a residual return. Keep the real ship sharply registered, with no glow or motion trails. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig11"></a>

## 图 11　主路轮廓解码、评分与校准

**把轮廓重建、分段阈值、候选打分和最终排序分开画，避免把解码与校准混成一个黑箱。**

图 1 为构图参考 fig11_1.png，图 2 为 SAR 取景 fig11_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

左半幅为轮廓解码。横排三张等大方窗，同船同位置。第一幅黑白 SAR 加真实 GT 细线，第二幅白底只留外轮廓和少量空心控制点，第三幅同位细网格内用青色填充覆盖像素。两枚短箭头连接，标 Cₜ(X) 为 X>t 后提外轮廓、转多边形、重新栅格化。

其下横画长边 L 分段轴。4≤L≤108 时 A′=0.35A+0.65Â，V′=0.30V+0.70V̂，M=0.55A′+0.45[C₀.₅₀(V′)+2C₀.₄₂(V′)]/3。用 4、20、108 三个刻度，adapt_diagonal 在 [4,20) 取 M>0.42，在 [20,108] 取 M>0.52。plain 在全段均为 M>0.50。区间外另起一行，A′=A，M=0.4A+0.2C₀.₅₀(V)+0.4C₀.₄₂(V)，阈值 0.50。原场青绿，校正量酒红。

右上给评分因子四个不同形状。蓝色实图框对应 d，11 格青绿色条对应存在性 q₀ 和后十项均值 Q，同位网格对应从原始回投面积场计算的 U，三枚紫色查询片对应 p。先 s₀=min(1,d^0.72 q₀^0.5 Q^0.15 U²)，再 s=min(1,s₀(max(0.001,p)/d)^0.432)。p 的紫线只进第二行公式。

右下画轻微错位的同船实心掩膜，重合处加深，标主掩膜 IoU>0.60 时丢弃低分项。d·U≥0.035 才加至多六个非空且不同的备选。用两套小图比较 adapt_diagonal 的 A′ 阈值 0.15/0.85 与四角半像素偏移，以及 plain 的 A 阈值 0.20/0.82 与十字轴向半像素偏移。阈值备选乘 0.05，平移备选乘 0.014。

底部贯穿整幅的靛蓝路径写 top 100 main + alternatives。七段向量 [1,z,a,max(a,0),r,az,rz] 接配方系数、S 形曲线和降序分数条。z=logit(s)，a=ln(√area/24)，r=|ln(w_box/h_box)|。

### 落版核对

plain 阈值全段为 0.50，20 属于 0.52 那一段的 adapt_diagonal。先做主掩膜去重，再构造备选、合排、校准。

### 源码定位

- [docs/sar_efficiency_20261223/outline.py L31-L53](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/outline.py#L31-L53)
- [docs/sar_efficiency_20261223/ranking.py L60-L78](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/ranking.py#L60-L78)
- [docs/sar_rebuild_20261223/online.py L21-L33](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_rebuild_20261223/online.py#L21-L33)
- [docs/sar_efficiency_20261223/deploy.py L26-L35](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/deploy.py#L26-L35)
- [docs/sar_efficiency_20261223/deploy.py L17-L21](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/deploy.py#L17-L21)
- [docs/sar_efficiency_20261223/ranking.py L48-L59](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/ranking.py#L48-L59)
- [docs/sar_design_20261222/refined.py L21-L24](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/refined.py#L21-L24)
- [docs/sar_design_20261222/refined.py L76-L84](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/refined.py#L76-L84)
- [docs/sar_design_20261222/refined.py L99-L105](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/refined.py#L99-L105)
- [docs/sar_efficiency_20261223/outline.py L55-L67](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_efficiency_20261223/outline.py#L55-L67)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of polygon rasterization, length-based thresholds, source-colored score factors and duplicate removal. Reference one fixes the layout and connector positions. Reference two provides two matching views of the ship underlying the contour and scoring examples.

Split the plate into two balanced columns with a continuous bottom calibration strip. Upper left, create three perfectly registered square views of a ship: real monochrome radar with a thin mint outline, the isolated outer contour with hollow polygon vertices on white, then the rasterized silhouette on a fine lattice. Use short arrows between the views. Under them reserve equation space above a horizontal length ruler with three exact breakpoint dots and two differently shaded segments. Put a separate unbroken threshold row below. Upper right, show four visually distinct evidence symbols in a row: a blue box on radar, an eleven-cell teal quality strip, a teal filled certainty grid and three violet query leaves. Keep a violet elbow pointing only at the second of two blank formula lines. Lower right, superpose two offset contours with a narrow red disagreement rim. Place two tiny offset diagrams beside them: one center with four diagonal neighbors and one center with four axial neighbors. Along the bottom lead seven feature cells through a sigmoid-shaped curve to three descending indigo score bars. Use the same teal for original masks, burgundy for corrections and violet for query evidence. No made-up score values or plotted experimental curves.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing two matching views of the ship underlying the contour and scoring examples. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of polygon rasterization, length-based thresholds, source-colored score factors and duplicate removal. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Split the plate into two balanced columns with a continuous bottom calibration strip. Upper left, create three perfectly registered square views of a ship: real monochrome radar with a thin mint outline, the isolated outer contour with hollow polygon vertices on white, then the rasterized silhouette on a fine lattice. Use short arrows between the views. Under them reserve equation space above a horizontal length ruler with three exact breakpoint dots and two differently shaded segments. Put a separate unbroken threshold row below. Upper right, show four visually distinct evidence symbols in a row: a blue box on radar, an eleven-cell teal quality strip, a teal filled certainty grid and three violet query leaves. Keep a violet elbow pointing only at the second of two blank formula lines. Lower right, superpose two offset contours with a narrow red disagreement rim. Place two tiny offset diagrams beside them: one center with four diagonal neighbors and one center with four axial neighbors. Along the bottom lead seven feature cells through a sigmoid-shaped curve to three descending indigo score bars. Use the same teal for original masks, burgundy for corrections and violet for query evidence. No made-up score values or plotted experimental curves. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig12"></a>

## 图 12　独立大船整图分支

**用两个独立缩放组穿过同一组琥珀色网络，展示长船来自整图检测和原图再裁片。**

图 1 为构图参考 fig12_1.png，图 2 为 SAR 取景 fig12_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

上方近三分之二高度画完整大船路径。左端一张真实 800×800 原图，必须看见整艘斜向大船和周围的小船。让单个分叉点引出两条平行轨道。上行 OLD 使用 384、512 两种边长，下行 LOW 使用 256、320。各尺度画四张轻错位的整图，边缘露出相同场景的旋转。不同缩放组保持相同视野，避免将低分辨率画成放大的船体局部。

中左用一座贯穿上下两行的琥珀色收缩梯形表示 Dᴸ / wide / 24,831,154。内部每行各有同型递减特征片，外轮廓只有一个，强调复用。每组 2×4=8 次调用，各自投票，框坐标回到 800²。两行各画一幅同船投票框和一幅来自原图的新裁片，裁片上沿加 I 的短端口，标 5×160²。

中右使用一座上下共用的琥珀色沙漏形 Mᴸ / longmask / 25,812,231，内部画先减小再恢复的层片。每组掩膜四旋转，输出 σ(A)、q₀、Q。只用面积场按 (−½,−½) 回投。OLD 和 LOW 各自输出一列船体实例。大船路径小计 50,643,385，和主路模型结构相近而权重独立，不接查询器和 E。

下方三个局部放大。左边给实景加 GT 细轮廓与长框，写 L≥110 px、框面积≥5500 px²、每组前 16。中间是两个同位网格，分别呈现同一面积场上的 A>0.28 主掩膜和 A>0.50 备选，后者严格包含在前者范围内，U≥0.12，两层各自至少 2800 像素才有效。右侧把两叠实例页前后排到一个列表，标 old + low / list concat，不使用圈 C。

### 落版核对

整图压缩时保留完整视野。两组各自投票，共用一套 Dᴸ 与 Mᴸ。0.28 是主掩膜，0.50 是备选；列表拼接与后续跨分支去重分开。

### 源码定位

- [docs/sar_priority_20261224/views.py L19-L37](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/views.py#L19-L37)
- [docs/sar_hull_20261224/vessels.py L21-L42](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_hull_20261224/vessels.py#L21-L42)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of two groups of full-scene views passing through a reused large-vessel detector and mask network. Reference one fixes the layout and connector positions. Reference two provides a whole maritime scene and matched close-ups of its long vessel.

Use warm amber and burnt orange on paper white. Place one complete square SAR scene at far left, with a long diagonal vessel and tiny neighboring targets. Fork into two horizontal lanes. On the upper lane place two slightly different sizes of whole-scene stacks. Below place two smaller stacks with exactly the same field of view. A single tall amber tapered envelope spans both lanes and contains two rows of matching descending feature planes. Both rows emerge as voted boxes on the original scene, then separate long-ship crops showing the same vessel. Enclose both rows in one second tall amber hourglass with a narrow waist and expanding decoder planes. End each row with an area lattice and a long filled silhouette. In the lower third create three aligned enlargements: the original long ship with a tight box, two equal lattices with a broad main silhouette and a narrower interior alternative, then two little lists sliding into a single staggered stack of pages. The smaller thresholded shape must stay entirely within the larger footprint when aligned. Keep these two rows completely free of purple query paths, burgundy correction branches or links from a main detector.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing a whole maritime scene and matched close-ups of its long vessel. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of two groups of full-scene views passing through a reused large-vessel detector and mask network. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Use warm amber and burnt orange on paper white. Place one complete square SAR scene at far left, with a long diagonal vessel and tiny neighboring targets. Fork into two horizontal lanes. On the upper lane place two slightly different sizes of whole-scene stacks. Below place two smaller stacks with exactly the same field of view. A single tall amber tapered envelope spans both lanes and contains two rows of matching descending feature planes. Both rows emerge as voted boxes on the original scene, then separate long-ship crops showing the same vessel. Enclose both rows in one second tall amber hourglass with a narrow waist and expanding decoder planes. End each row with an area lattice and a long filled silhouette. In the lower third create three aligned enlargements: the original long ship with a tight box, two equal lattices with a broad main silhouette and a narrower interior alternative, then two little lists sliding into a single staggered stack of pages. The smaller thresholded shape must stay entirely within the larger footprint when aligned. Keep these two rows completely free of purple query paths, burgundy correction branches or links from a main detector. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig13"></a>

## 图 13　掩膜级跨分支非对称去重

**在同一张图里并排展示两种候选加入时不同的比较对象，解释去重为何不对称。**

图 1 为构图参考 fig13_1.png，图 2 为 SAR 取景 fig13_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

上半部左侧放两幅严格对齐的长船 SAR 局部。第一幅只加真实 GT 轮廓，第二幅用实线琥珀框表示掩膜外接框，再叠轻微错位的青色虚提示框，二者只计算 J。旁列主掩膜来自 A>0.28，掩膜面积≥4200、掩膜外接框长边≥110、J=IoU(mask bbox,prompt box)≥0.25。区别这里的掩膜面积与整图检测时的框面积。

上半部右侧画两组叠页。靛蓝 base 从左上进入，琥珀 old+low 从左下进入。每张候选页都有一枚船形。两源在排序栏交错排列为四行示意，旁置一根垂直下指箭头表示分数由高到低。中间横向留白精排 sᴸ=min(0.999,d^0.58 q₀^0.34 U^1.25 (0.35+0.65Q)(0.5+0.5J))。

下半部左右各画一个“当前行与已保留行”小对照。左例上一枚新琥珀大船，下面是一列已保留的琥珀、靛蓝混合船形，指向一张双掩膜重叠网格，含义是和全部已保留行比。右例上一枚新靛蓝主路船，下面只放已保留的琥珀大船主候选，指向另一张网格，含义是主路内部不再相互抑制。重叠用半透明叠色，轮廓给细实线。示例若标丢弃，必须计算并保证最大普通 mask IoU>0.60。

最右下画一枚保留的琥珀大船主掩膜及一个更浅、更窄的 0.50 备选，按相同比例展示。非空且形状有差异的备选按 0.07sᴸ 追加。最后写 sort / top 100。深棕只作融合步骤主色，不把两路特征画成相加。

### 落版核对

上部 J 比较两个框，下部比较两个掩膜。两种行对应不同保留集合，阈值严格大于 0.60，未对主路重做一次内部 NMS。

### 源码定位

- [docs/sar_hull_20261224/fusion.py L24-L53](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_hull_20261224/fusion.py#L24-L53)
- [docs/sar_priority_20261224/route.py L15-L19](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/route.py#L15-L19)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of a two-source sorted instance list with asymmetric comparisons of overlapping ship silhouettes. Reference one fixes the layout and connector positions. Reference two provides two identically aligned long-ship views for prompt and overlap geometry.

Make the contrast between two comparison sets visually unmistakable. Top left, use two identical crops of the same diagonal radar ship. Trace the hull in mint on the first. On the second overlay a solid amber bounding rectangle and a slightly shifted dashed teal prompt rectangle. Top right, place a stack of indigo instance sheets above an amber stack. Lead both into a single vertically sorted list of alternating source colors, each row carrying one tiny vessel shape. Reserve a narrow central band for score typesetting. In the lower half build two mirrored comparisons. In the first, place one new amber hull above a mixed collection of previously kept amber and indigo hulls. Beside them show two nearly coincident silhouettes on a square grid with a dark shared area. In the second, a new indigo hull faces amber hulls only, beside an equally scaled overlap grid. Keep the outlines thin enough to reveal a narrow offset. At far right show the kept large silhouette and a distinct lighter, narrower interior alternative. Use brown junction marks and just one small red rejection accent. Keep the two examples separate rather than averaging their shapes.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing two identically aligned long-ship views for prompt and overlap geometry. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of a two-source sorted instance list with asymmetric comparisons of overlapping ship silhouettes. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Make the contrast between two comparison sets visually unmistakable. Top left, use two identical crops of the same diagonal radar ship. Trace the hull in mint on the first. On the second overlay a solid amber bounding rectangle and a slightly shifted dashed teal prompt rectangle. Top right, place a stack of indigo instance sheets above an amber stack. Lead both into a single vertically sorted list of alternating source colors, each row carrying one tiny vessel shape. Reserve a narrow central band for score typesetting. In the lower half build two mirrored comparisons. In the first, place one new amber hull above a mixed collection of previously kept amber and indigo hulls. Beside them show two nearly coincident silhouettes on a square grid with a dark shared area. In the second, a new indigo hull faces amber hulls only, beside an equally scaled overlap grid. Keep the outlines thin enough to reveal a narrow offset. At far right show the kept large silhouette and a distinct lighter, narrower interior alternative. Use brown junction marks and just one small red rejection accent. Keep the two examples separate rather than averaging their shapes. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig14"></a>

## 图 14　近岸分数调整与轮廓补全

**让左侧的分数变化和右侧的像素增量在视觉上彻底分开。**

图 1 为构图参考 fig14_1.png，图 2 为 SAR 取景 fig14_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

版面左右近乎等宽，用细灰竖线隔开。左半分上下两区，橄榄绿表达只改分数。右半使用两行两列等大的同位网格，砖红表示原船与薄边、青绿表示备选支持。左侧任何船形都保持轮廓不变，右侧任何分数都保持数值和顺序不变。

左上选有明显岸线、码头、高亮散射的真实 HRSID 长船。旁边一张放大格网中叠加当前 M 与已保留 Mₖ，突出交集，标 r=maxₖ |M∩Mₖ|/|M|。在降序遍历中 s≥0.20 且 r>1/3 时令 s←s·max(0.15,1−r)。用两根前后长短不同的分数条说明削弱，掩膜不切掉。overlap 与 combined 都执行这一步。

左下只在 combined 下示意局部灰度检查。实景上标短框内船体及周边背景，当前分数满足 0.20≤s<0.50 且框长边<110。像素足够时，若 σ_bg>60 且 (μ_fg−μ_bg)/(σ_bg+8)<0.90，分数乘 0.85。否则在面积<256、σ_fg<40 且最小外接矩形长边+1<2(短边+1) 时乘 0.80。下沿另用两模式共用说明，调整后 s≥0.30 的掩膜进入比较集，结束时重排，低分行保留。

右上左格画 M，设 s≥0.30、面积 a≥4200。右上右格 W 从 s<0.30 的候选中选取，满足 IoU≥0.68、0.76a≤|W|≤1.45a，取面积最大且严格大于 a 的掩膜。保持 M 主体，局部青绿色额外像素中可有一小段远离边缘。左下是 3×3 膨胀结果，沿 M 扩一格浅砖红边。右下是 M∪(W∩Dilate₃×₃(M))，仅对 W 支持且在薄边以内的新增像素加斜线，原 M 不动。四个 12×12 局部窗完全同位，用 M 向下、膨胀向右、W 从外侧折向下三条箭头。格数仅演示算子，不代表整船面积。

### 落版核对

把 s≥0.30 画成比较集准入条件。W 不必与 M 同源。最后一格既不能填满整个膨胀带，也不能直接吞并整个 W。

### 源码定位

- [docs/sar_priority_20261224/shore.py L62-L79](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/shore.py#L62-L79)
- [docs/sar_priority_20261224/complete.py L42-L69](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/complete.py#L42-L69)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of two optional postprocessing operations, showing score suppression and a four-grid mask repair. Reference one fixes the layout and connector positions. Reference two provides a dockside scene and an isolated short vessel, for the left column alone.

Divide the page into two independent halves. Left upper: place a grainy radar crop of a moored ship near bright harbor clutter. Beside it overlay two almost coincident diagonal hulls in muted olive and violet, exposing their shared area. A pair of decreasing olive score bars conveys suppression without changing the hull. Left lower: place a small crop with a short rectangular ship prompt and a narrow surrounding background region. Reserve clear space for decision rules. Right half: build four perfectly registered twelve-by-twelve square lattices in a two-by-two arrangement. Use an identical diagonal stepped hull in each. The upper-left lattice contains the original brick-red mask. The upper-right includes a slightly larger support mask with additional teal cells near the rim and a small extension farther out. The bottom-left lattice shows a pale brick one-cell dilation ring surrounding the original. The bottom-right keeps every original cell and hatches only the added cells supported by both the teal candidate and the one-cell ring. Omit the remote extension. Draw a downward arrow from the original, a rightward arrow from the dilation, and an outer elbow from support to result. Preserve cell registration and the boundary-only change.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing a dockside scene and an isolated short vessel, for the left column alone. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of two optional postprocessing operations, showing score suppression and a four-grid mask repair. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Divide the page into two independent halves. Left upper: place a grainy radar crop of a moored ship near bright harbor clutter. Beside it overlay two almost coincident diagonal hulls in muted olive and violet, exposing their shared area. A pair of decreasing olive score bars conveys suppression without changing the hull. Left lower: place a small crop with a short rectangular ship prompt and a narrow surrounding background region. Reserve clear space for decision rules. Right half: build four perfectly registered twelve-by-twelve square lattices in a two-by-two arrangement. Use an identical diagonal stepped hull in each. The upper-left lattice contains the original brick-red mask. The upper-right includes a slightly larger support mask with additional teal cells near the rim and a small extension farther out. The bottom-left lattice shows a pale brick one-cell dilation ring surrounding the original. The bottom-right keeps every original cell and hatches only the added cells supported by both the teal candidate and the one-cell ring. Omit the remote extension. Draw a downward arrow from the original, a rightward arrow from the dilation, and an outer elbow from support to result. Preserve cell registration and the boundary-only change. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig15"></a>

## 图 15　仅训练阶段的分模块监督

**用监督目标本身的形状区分五类训练损失，独立说明大船续训来源。**

图 1 为构图参考 fig15_1.png，图 2 为 SAR 取景 fig15_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

白底横版。上方一条细灰线中间嵌暗红色 Training only。上排三块等宽，下排左三分之一加右三分之二。各块只用极细分隔线。监督关系用点划箭头，模块之间不引连线。按蓝、紫、青绿、酒红、琥珀色排列。每块上半画目标是怎样形成的，下半由 Codex 排一至两行公式，长式放图注。

左上 ScaleNet。真实单船 GT 旁画蓝色方格，紧致矩形框、半透明船体、红色中心点及小十字。L=center focal+loc+0.5·quality BCE+0.5·(Dice+5·BCE)_fg。loc=2(1−IoU)+0.7·SmoothL1(offset)+0.8·SmoothL1(log size)，质量目标为 stopgrad(IoU)。

上中 CandidateQuery。多船真实场景的局部框指向两只偏移矩形，一实一虚，交集涂深紫。将最大 GT IoU 映射到连续软标签 clip((max GT IoU−0.40)/0.50,0,1)，用 BCE。右上 Support。同一斜向船体覆盖两套局部采样格，第一套格心点，第二套格点，附权重 0.58 和 0.42。每格损失 4·BCE+Dice(正例)+0.42·boundary-band BCE，另加 0.12·quality BCE 与 0.12·presence BCE。十个质量档位从 0.50 到 0.95。

左下 Boundary。实景细 GT 边线连接到白底同一船形的放大轮廓，酒红窄带覆盖内外边缘，中心浅色。损失 Dice+5·BCE+0.60·band BCE+0.32·squared Hellinger，最后一项针对边缘分布。

右下大船分支。左端嵌长船实景，中间上下排两行续训。wide 从 D₁ 续训 1600 步、batch 8，采样为大目标 23%、长框 17%、整图 20%、常规 40%。longmask 从 M₁ 续训 1000 步、batch 16，重复长框正样本。右端正交网格内放琥珀长船，用两组虚线垂足将船体投影至外侧横、纵条带。longmask 正例额外损失为 0.64·asymmetric Tversky+0.075·two-axis max-projection，漏失/外溢 0.72/0.28，投影欠/过 1/0.42。

### 落版核对

五区独立。Dice 的正例限定用于 Support，长船 Tversky 和投影是 longmask 正例附加项。没有推理回路或分支联合训练箭头。

### 源码定位

- [docs/sar_design_20261222/phase.py L155-L171](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_design_20261222/phase.py#L155-L171)
- [docs/sar_hull_20261224/completion.py L10-L26](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_hull_20261224/completion.py#L10-L26)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of five independent supervision illustrations for detection, querying, mask fields, edge correction and long vessels. Reference one fixes the layout and connector positions. Reference two provides three examples of single, clustered and elongated vessels.

Create five independent teaching illustrations separated by fine rules, three across the upper row and two below. Leave a thin red training-only title gap above. Top left: a monochrome ship crop points by a dash-dot arrow to a blue lattice containing one filled hull, one tight rectangle and a tiny red center crosshair. Top center: a harbor crop points to two offset proposal rectangles, one solid and one dashed, with just the intersection shaded violet. Top right: identical diagonal hulls occupy matching teal grids, one sampled at cell centers and the other at grid intersections. Lower left: take the same hull from a real radar crop and enlarge its thin contour into a narrow translucent burgundy band around both sides of the boundary. Lower right, twice as wide: show a large diagonal vessel on dark radar, leave two clean horizontal rows for continuation-training details, then draw the amber silhouette on a pale grid. Drop fine orthogonal guides from its extreme points onto horizontal and vertical projection strips outside the grid. Use no links between the five regions. Each target pair should read independently, with clear white space for loss terms directly underneath. Exclude graphs, evaluation plots and online output arrows.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing three examples of single, clustered and elongated vessels. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of five independent supervision illustrations for detection, querying, mask fields, edge correction and long vessels. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Create five independent teaching illustrations separated by fine rules, three across the upper row and two below. Leave a thin red training-only title gap above. Top left: a monochrome ship crop points by a dash-dot arrow to a blue lattice containing one filled hull, one tight rectangle and a tiny red center crosshair. Top center: a harbor crop points to two offset proposal rectangles, one solid and one dashed, with just the intersection shaded violet. Top right: identical diagonal hulls occupy matching teal grids, one sampled at cell centers and the other at grid intersections. Lower left: take the same hull from a real radar crop and enlarge its thin contour into a narrow translucent burgundy band around both sides of the boundary. Lower right, twice as wide: show a large diagonal vessel on dark radar, leave two clean horizontal rows for continuation-training details, then draw the amber silhouette on a pale grid. Drop fine orthogonal guides from its extreme points onto horizontal and vertical projection strips outside the grid. Use no links between the five regions. Each target pair should read independently, with clear white space for loss terms directly underneath. Exclude graphs, evaluation plots and online output arrows. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~

---

<a id="fig16"></a>

## 图 16　独立 balance 入口与四种主路配方

**固定大船分支和后处理，只对照四种主路检测视图、权重数量与解码几何。**

图 1 为构图参考 fig16_1.png，图 2 为 SAR 取景 fig16_2.png。主体沿用白底、轻透视薄层和同色连线。真实照片保持灰度，算法示意与 GT 分层。具体标签和参数由 Codex 在图形层上精排。

### 中文分区绘制描述

左约 65% 宽放四个水平小倍图，右约 35% 放共用规则。左栏列标题 Recipe / Detection views / Detector / Mask / Decode。四行严格垂直对齐。每种旋转使用相同斜向实景裁片，方向体现角度，左上露出的叠层代表多个尺度。小型蓝色递减特征组表达检测器，青绿 U 形表达掩膜网络，斜向虚线或正交外框表示解码配方。数字写的是含大船分支的整套参数。

第一行 pair / 171.11 M。四个方向各一叠，尺度 ALL=[800,1024,1280,640]，四角 0°、90°、180°、270°。并排两座蓝色检测器 D₁、D₂，两座青色掩膜 M₁、M₂，解码标 adapt_diagonal。第二行 mono / 101.47 M。视图与第一行位置不动，检测和掩膜各留一座 D₁、M₁，同样 adapt_diagonal。

第三行 dual2 / 101.47 M。保留全部四尺度，只展示 0° 与 90° 两叠。D₁、M₁ 各一个，plain。第四行 native / 101.47 M。仅 800，画四个单张方向，不露尺度叠层。D₁、M₁ 各一个，plain。下沿标每个检测器调用数依次 16 / 16 / 8 / 4。所有行都用 Q₁–Q₃、E 与四旋转主掩膜。强调左侧四选一，不给行与行之间画串联箭头。

右侧放一张完整 HRSID 实景，由实心点分叉。左支为所选的一条主路，画靛蓝主路实例。右支为琥珀 OLD+LOW，画 Dᴸ 和 Mᴸ。两臂只在下方两枚交叠船体处相会，内部 route='extra'，level=1、boost=0，末端直接输出 RLE，旁边灰字 shore off / complete off。图注点明 balance/mono 与 speed、balance/native 与 infer.py 的 native 分别同参数，后两种 infer.py 配置还启用 combined 和 large_rim。

### 落版核对

dual2 只出现在 balance。第三行检测两个角度、掩膜四个角度。四个配方都关闭 shore 和 complete，右侧两臂分别读取同一张原图。

### 源码定位

- [docs/sar_priority_20261224/balance/settings.py L7-L9](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/balance/settings.py#L7-L9)
- [docs/sar_priority_20261224/route.py L13-L19](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/de7d953e5bf68e346028a63c20158b13a5b219a6/docs/sar_priority_20261224/route.py#L13-L19)

### 静态生图英文提示词

~~~text
Design one wide, landscape, two-dimensional scientific illustration of four mutually exclusive main-path recipes beside one fixed large-vessel fusion diagram. Reference one fixes the layout and connector positions. Reference two provides the same long-ship crop in four counterclockwise orientations.

Build a four-row, five-column visual comparison across the left two thirds. Keep all columns perfectly registered. Small grayscale ship thumbnails display rotation, and a few offset sheet edges indicate repeated scales. Row one has four stacks of quarter-turn views, two blue descending encoder glyphs, two teal U-shaped mask glyphs and a fine diagonal through a tiny hull. Row two has the same four view stacks but just one blue encoder and one teal U, with the same diagonal glyph. Row three has only two rotated stacks, one encoder, one U and a hull inside a simple upright rectangle. Row four has four individual single-scale images with no sheet edges, one encoder, one U and the same rectangular outline. Separate rows with thin horizontal rules and never connect them to one another. On the right show a single whole radar scene branching into two arms. The left arm displays three indigo instance silhouettes from one chosen recipe. The other contains an independent amber detector and hourglass. Meet the two arms at exactly one overlap of amber and indigo ships, then descend straight to a striped vertical run-length mark. Leave two blank positions for disabled postprocessing notes. Keep the compact diagram distinct from the four selectable rows.

Use a white page, fine precise vector-like edges, restrained color tints and uncluttered label space. Keep the radar inserts monochrome. Exclude lettering, digits, watermarks, gradients on the background, heavy shadows, decorative icons, extra paths and fabricated heatmaps.
~~~

### MiniMax H3 双参考文本

~~~text
subject_definitions:
<Subject 1> is the complete scientific plate in <Picture 1>. Preserve its crop positions, relative panel sizes, colored geometry and branch arrangement.
<Subject 2> is the grayscale radar material in <Picture 2>, showing the same long-ship crop in four counterclockwise orientations. Use it only inside the radar windows of <Subject 1>.

summary:
[diagram reference + SAR reference] One motionless full-page illustration of four mutually exclusive main-path recipes beside one fixed large-vessel fusion diagram. All elements are already visible on the first frame and stay registered.

detailed_description:
[Shot 1] Fixed frontal view, pure white paper filling the frame. Build a four-row, five-column visual comparison across the left two thirds. Keep all columns perfectly registered. Small grayscale ship thumbnails display rotation, and a few offset sheet edges indicate repeated scales. Row one has four stacks of quarter-turn views, two blue descending encoder glyphs, two teal U-shaped mask glyphs and a fine diagonal through a tiny hull. Row two has the same four view stacks but just one blue encoder and one teal U, with the same diagonal glyph. Row three has only two rotated stacks, one encoder, one U and a hull inside a simple upright rectangle. Row four has four individual single-scale images with no sheet edges, one encoder, one U and the same rectangular outline. Separate rows with thin horizontal rules and never connect them to one another. On the right show a single whole radar scene branching into two arms. The left arm displays three indigo instance silhouettes from one chosen recipe. The other contains an independent amber detector and hourglass. Meet the two arms at exactly one overlap of amber and indigo ships, then descend straight to a striped vertical run-length mark. Leave two blank positions for disabled postprocessing notes. Keep the compact diagram distinct from the four selectable rows. Keep the entire plate perfectly still. No camera motion, zoom, drawing animation, cuts, moving vessels, morphing, flicker, text, numerals, new arrows or watermarks. Preserve the empty spaces for later typesetting.

overall_soundscape:
Silence.

non_diegetic_music:
None.
~~~
