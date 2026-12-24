# 实景图解 · 中英文图注
[实景图解说明](ILLUSTRATED.md) · [按图号查源码](out/code_table.md) · [技术版详注](out/captions_zh_en.md)

## 01　speed 完整网络 · 101.47 M

图 01　speed 版本完整网络（101,474,121 参数，101.47 M）。同一张 800×800 SAR 灰度图分别进入主路（mono：D₁、M₁、Q₁–Q₃、E，50.83 M）与独立大船分支（Dᴸ、Mᴸ，50.64 M），两路不共享特征或骨干；各候选裁片、提示片与原生窗口均按框从原图重采样。主路 A、V、q 绕开 E 直达解码，p 仅用于评分。大船 OLD 与 LOW 两组复用同一 Dᴸ、Mᴸ 权重，结果以列表拼接后在唯一的跨分支掩膜去重处与主路合并，再依次经 combined 近岸分数调整与 large_rim 轮廓补全输出 COCO RLE。 同一场景中的小船与长船用于演示两路取景。两组检测从原图分别开始。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 01. Complete speed configuration (101,474,121 parameters, 101.47 M). The same 800×800 grayscale SAR image enters the mono main path (D₁, M₁, Q₁–Q₃, E, 50.83 M) and the independent large-ship branch (Dᴸ, Mᴸ, 50.64 M). Each path has its own backbone and features. Candidate crops, prompt chips and native windows are resampled from the original image using the box coordinates. On the main path, A, V and q bypass E and reach the decoder directly. Only scoring uses p. OLD and LOW reuse the same Dᴸ and Mᴸ weights. Their concatenated lists meet the main path at a single cross-branch mask deduplication step. The combined shore score adjustment and large_rim contour completion then precede COCO RLE output. A small vessel and a long vessel from the same scene illustrate the two paths. Both detectors start from the original image. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 02　extra 完整网络 · 171.11 M

图 02　extra 版本（默认入口）完整网络（171,109,634 参数，171.11 M）。与图 01 采用相同画布、相同主路与大船基线及同一合并点。主路为 pair：D₁（R50）与 D₂（R101）各自完成 16 视图投票后经框合并得到同一候选列表 B，M₁ 与 M₂ 读取同一批提示片，概率按旋转与网络平均；仍只有一组 Q₁–Q₃ 与一个 E（主路 120.47 M）。大船分支与图 01 相同（50.64 M）。相对 speed 增加的 69,635,513 参数全部来自 D₂ 与 M₂。extra 关闭 shore 与 complete，合并结果直接写出 COCO RLE。示意图，不含实验结果。 主路双检测先合框。两套掩膜网络都读同一个候选列表。灰色项目表示关闭。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 02. Complete extra configuration, the default entry (171,109,634 parameters, 171.11 M). The canvas, main and large-ship lane positions and merge point match Fig. 01. In the pair main path, D₁ (R50) and D₂ (R101) vote separately over 16 views. Box merging produces one candidate list B. M₁ and M₂ read the same prompt chips, and their probabilities are averaged across rotations and networks. The main path still has one set of Q₁–Q₃ and one E (120.47 M). The large-ship branch is unchanged from Fig. 01 (50.64 M). D₂ and M₂ account for all 69,635,513 additional parameters relative to speed. With shore and complete disabled, extra writes the merged instances directly as COCO RLE. This schematic contains no experimental results. Both mask networks use the same merged box list. Grey entries in the left legend are disabled. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 03　基础主路与 PSeg-SSDD 复用

图 03　mono 基础主路（50,830,736 参数）与 PSeg-SSDD 复用。(a) HRSID：D₁ 输出候选框 B[N,5]；三个查询器、M₁ 与 E 均按框从原图重采样，输出 p、面积/顶点场与校正场。(b) PSeg-SSDD：由 HRSID 初始化并在 SSDD 内微调的独立评估入口（742/160/232 图，验证选定 weak_base），原尺度四旋转检测、plain 解码、沿用查询器与边界头，不接大船分支；两数据集不构成连续推理。(c) 精确参数构成，非实验结果。 左为 HRSID 原图及 GT 框示意。右侧网格只说明 SSDD 的等比缩放、居中补零和还原。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 03. The mono main path (50,830,736 parameters) and its reuse for PSeg-SSDD. (a) On HRSID, D₁ produces candidate boxes B[N,5]. The three query models, M₁ and E resample the original image by box to produce p, the area and vertex fields, and their corrected fields, respectively. (b) PSeg-SSDD is a separate evaluation entry initialised from HRSID and fine-tuned on SSDD (742/160/232 images, weak_base selected on validation). It uses native-scale detection at four rotations, plain decoding and the existing query and boundary models, with no large-ship branch. The two datasets are evaluated independently. (c) Exact parameter counts. These counts are architectural quantities. HRSID imagery and annotation boxes appear on the left. The grid shows resizing, centred zero padding and restoration for SSDD. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 04　参数构成与七档推理配置

图 04　参数构成与 infer.py 七档开关。参数只随独立权重增加，不随尺度与旋转调用增加；extra 相对 speed 多出的 69,635,513 参数全部来自主路 D₂ 与 M₂。七档均启用主路校准，大船合并 level=1、boost=0；除 ref 外内部 route 均为 'extra'。 同一张船体裁片旋转四次，仍使用同一检测器。条长对应参数量。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 04. Parameter composition and the seven infer.py configurations. Only independent weights increase the parameter count. Repeated calls at other scales and rotations add none. The entire difference of 69,635,513 parameters between extra and speed comes from D₂ and M₂ on the main path. All seven use main-path calibration and large-ship fusion with level=1 and boost=0. The internal route is 'extra' in all configurations except ref. Four views of a vessel reuse one detector. Bar lengths encode parameter counts. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 05　ScaleNet 编码与四尺度竞争

图 05　ScaleNet 单视图编码与四尺度竞争（尺寸按 S=800 标注）。四级编码特征各自投影为 96 通道并对齐到 S/4；每个 Zⱼ 同时进入门控和加权求和，下限 0.05 使四路均参与；纹理流 T 同时用于门控偏置和与 F 拼接。非逐级自顶向下融合。 四路连线分别追踪对齐后的特征。投影和门控张量使用几何符号。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 05. Single-view ScaleNet encoding and competition across four scales. Sizes correspond to S=800. Each of the four encoder stages is projected to 96 channels and aligned at S/4. Every Zⱼ feeds both the gate and the weighted sum. The weight floor of 0.05 keeps all four scales active. The texture stream T supplies the gate bias and is concatenated with F. There is no stage-by-stage top-down fusion. The four paths trace aligned features. Geometric symbols represent projections and gates. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 06　前景回接、检测头与三级框投票

图 06　前景回接、检测头与三级框投票。仅一张步长 4 的检测网格；σ(F₄) 与 Y 拼接后再进入中心与框回归头；PixelShuffle 输出只作训练监督。框投票依次在单视图、单检测器跨视图和双检测器（仅 pair）三层完成。 旋转图来自同一裁片，箭头表示逆变换和框投票。彩框位置仅演示合并机制。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 06. Foreground feedback, detection heads and three levels of box voting. A single stride-4 grid serves detection. The centre and box regression heads receive the concatenation of σ(F₄) and Y. The PixelShuffle output provides training supervision only. Box voting proceeds within each view, across views for each detector, and across the two detectors in pair only. Rotations use one crop. Coloured boxes illustrate voting after inverting the view transforms. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 07　候选框查询与三模型平均

图 07　CandidateQuery('11') 单模型计算与三模型平均。图块与邻框关系均来自原图坐标中的主路框；K 只用于与 h 投影点积并做掩码 softmax，V 在 softmax 之后加权；h 经跳连与 32 维上下文拼接。三个独立模型的概率取均值得 p，p 只参与评分。 邻船的符号与向量逐行对应。GT 框代表示例位置，推理使用主路候选 B。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 07. Computation in one CandidateQuery('11') model and averaging across three models. Image crops and neighbourhood relations come from main-path boxes in original-image coordinates. K enters the dot product with the projection of h, followed by a masked softmax. Its output weights V. A skip connection concatenates h with the 32-dimensional context. Averaging probabilities from three independent models gives p, used only for scoring. Vessel symbols identify rows of the relation matrix. GT boxes illustrate positions. Inference uses proposals B. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 08　双网格提示与 U 形编解码

图 08　DualGrid 的框提示输入与 U 形编解码（M₁、M₂、Mᴸ 同构，权重独立）。灰度进入 R50 stem，8 通道提示经 raw 分支下采样后加回 stem。五条跳连按解码次序为 C₄、C₃、C₂、1×1(stem)、raw；U₂、U₃ 含 Axial 长轴选择。 示例灰度裁片和方框展示采样位置，提示通道为解析示意。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 08. Box prompts and the U-shaped DualGrid encoder and decoder. M₁, M₂ and Mᴸ have identical architectures and independent weights. Grayscale intensity enters the R50 stem. The raw branch downsamples the eight-channel prompt and adds its features back to the stem. The five skips enter the decoder in the order C₄, C₃, C₂, 1×1(stem) and raw. U₂ and U₃ use Axial for long-axis selection. The grayscale crop and box indicate sampling locations. Prompt channels are schematic. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 09　面积格、顶点格与质量向量

图 09　面积格 A、顶点格 V、质量向量 q 与 Support(iso) 残差。V 先由 Ymask 输出，A 再结合 V 的概率及其局部池化得到；iso 残差只修正 [A,V] logits，q 绕行不变。sigmoid 后先逆旋转并在四个旋转间平均，再在掩膜网络间平均。 面积格和顶点格覆盖同一船体。点阵间距为示意，辅助读者区分采样位置。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 09. Area grid A, vertex grid V, quality vector q and the Support(iso) residual. Ymask first produces V. The area grid A then uses vertex probabilities and their local pooling outputs. The iso residual corrects only the [A,V] logits, leaving q unchanged on a separate path. After sigmoid, the fields are rotated back and averaged over four rotations, then across mask networks. Both grids cover the same hull. Exaggerated spacing distinguishes sample locations. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 10　原生窗口与法线方向边界校正

图 10　Boundary(edge)。以框中心截取原图 128² 窗口（越界补零），并把 160² 面积场与顶点场回投为三张 128² 投影；第 1、3 张投影作锚点，沿局部法线重采样 logits（最大 1.35 原图像素）后加残差。所有候选均计算，仅 4≤L≤108 时用于解码。 放大图的方向箭头沿 GT 示意轮廓绘制，长度仅供辨认。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 10. Boundary(edge). A 128² native window is centred on the box and zero-padded outside the image. Back-projecting the 160² area and vertex fields yields three 128² projections. The first and third serve as anchors. Logits are resampled along local normals by at most 1.35 original-image pixels before adding residuals. Corrections are computed for every candidate and used for decoding only when 4≤L≤108. Arrows follow a GT contour and are enlarged for visibility. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 11　主路轮廓解码、评分与校准

图 11　主路轮廓解码、评分与校准。按候选框长边 L 选择是否融合边界校正场，再以多边形重栅格化得到主掩膜；分数 s₀ 由检测分、存在性、质量均值与面积确定性组成，再用查询概率 p 调整。主掩膜间 IoU>0.60 去重，满足 d·U≥0.035 时追加至多 6 个备选，主备合排取前 100，最后做七项校准。 plain 在所有长边区间均用 0.50。备选框、轮廓和排序图形只说明规则。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 11. Main-path contour decoding, scoring and calibration. The box long side L determines whether the decoder incorporates the boundary-corrected fields. Polygon rasterisation produces the main mask. The initial score s₀ combines detection score, presence, mean quality and area certainty. The query probability p then adjusts the score. Main masks are deduplicated at IoU>0.60. When d·U≥0.035, up to six alternatives are added per retained main mask. The top 100 rows from the combined ranking undergo seven-term calibration. The plain recipe uses 0.50 throughout. Outlines, alternatives and bars illustrate the rules. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 12　独立大船整图分支

图 12　独立的大船整图分支。OLD（384、512）与 LOW（256、320）两组各在四旋转下调用同一 Dᴸ，投票回到 800² 后保留长边≥110 且框面积≥5500 的前 16 个框，再从原图重新裁取 5×160² 提示片送入同一 Mᴸ。只用面积场按 (−½,−½) 回投，U≥0.12，以 0.28 阈值为主掩膜、0.50 为备选。Dᴸ、Mᴸ 与 D₁、M₁ 同构但权重独立，不使用查询器和边界头。 同一大船在两组图中重复出现。图中高阈值备选掩膜位于低阈值主掩膜以内。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 12. Independent whole-image large-ship branch. OLD (384, 512) and LOW (256, 320) each use the same Dᴸ at four rotations. After voting in 800² coordinates, each group keeps the top 16 boxes with long side ≥110 and area ≥5500. The same Mᴸ processes 5×160² prompt chips resampled from the original image. Only the area field is projected at (−½,−½). For U≥0.12, the main mask uses a threshold of 0.28 and its alternative uses 0.50. Dᴸ and Mᴸ match the architectures of D₁ and M₁ but have independent weights. This branch uses neither the query models nor the boundary head. The same large vessel appears in both groups. The high-threshold alternative lies inside the low-threshold mask. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 13　掩膜级跨分支非对称去重

图 13　掩膜级跨分支非对称去重。大船主掩膜需满足面积≥4200、外接框长边≥110 且与提示框 IoU J≥0.25，并按 sᴸ 重新评分。全部行按分数降序：新增大船主掩膜与全部已保留掩膜比较，主路行只与已保留的大船主掩膜比较，最大 IoU>0.60 即丢弃；主路内部不再互删。保留的大船行可按 0.07sᴸ 追加 0.50 备选，最后取前 100。 偏移的示意轮廓用来展示交集，几何重叠只解释去重条件。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 13. Asymmetric cross-branch mask deduplication. A large-ship main mask must have area ≥4200, bounding-box long side ≥110 and box IoU J≥0.25 with the prompt box. Its score is recomputed as sᴸ. Rows are processed in descending score order. Each new large-ship main mask is compared with all retained masks. A main-path row is compared only with retained large-ship main masks. A maximum mask IoU>0.60 discards the row. Main-path rows do not suppress each other again. A retained large-ship row can add a 0.50 alternative at 0.07sᴸ before the final top 100 are selected. Offset contours illustrate overlap for the suppression rule. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 14　近岸分数调整与轮廓补全

图 14　可选近岸分数调整与 large_rim 轮廓补全。(a–b) combined 只改分数。按分数降序，用当前掩膜面积归一的覆盖率 r 抑制碎片，再对中低分短框做局部灰度检验，低分行不删除；overlap 只做覆盖率一步。(c) large_rim 只改掩膜。在低分行中找面积相近、IoU≥0.68 的更大掩膜 W，仅把 W 与 M 的 3×3 膨胀之交并入 M。方格为局部算子示意，不代表整船面积。 四张局部网格同位对齐，斜线表示可补入的像素。薄边以外的候选部分舍弃。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 14. Optional shore score adjustment and large_rim contour completion. (a–b) combined changes scores only. In descending score order, coverage r normalised by the current mask area suppresses fragments. A local grayscale test then applies to short boxes with low to intermediate scores. Low-scoring rows are retained. The overlap mode uses the coverage step alone. (c) large_rim changes masks only. Among low-scoring rows, it finds a larger mask W with comparable area and IoU≥0.68. Only the intersection of W with the 3×3 dilation of M is added to M. The grids illustrate a local operation. Cell counts do not represent whole-ship areas. The four grids use matching coordinates. Hatching marks added pixels. Support beyond the narrow rim is discarded. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 15　仅训练阶段的分模块监督

图 15　仅训练阶段的监督（逐模块分列，不参与在线推理，也非两路联合训练）。大船 wide 与 longmask 分别从 D₁、M₁ 续训，步数取实际记录。 示意框与 GT 构成查询软标签示例，投影和轮廓带标明监督位置。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 15. Training supervision by module. The losses are absent from online inference. The two branches are trained separately. The large-ship models wide and longmask continue training from D₁ and M₁, respectively. The step counts come from the training records. A schematic proposal and a GT box illustrate the query target. Projections and edge bands locate supervision. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.

## 16　独立 balance 入口与四种主路配方

图 16　独立的 balance 对照入口（balance/settings.py）。四档仅主路配方不同，均接独立 OLD+LOW 大船分支与同一融合规则，并全部关闭 shore 与 complete；dual2 不属于 infer.py 七档。 dual2 只对检测采用两个旋转角，所有主路掩膜仍用四旋转。 影像取自 HRSID，运算图形仅作示意，未展示模型预测。

Fig. 16. Separate balance entry (balance/settings.py). The four configurations differ only in the main-path recipe. They use the same independent OLD+LOW large-ship branch and fusion rule, with shore and complete disabled throughout. The seven infer.py configurations exclude dual2. Only detection reduces to two angles for dual2. All main mask networks still use four rotations. SAR imagery is from HRSID. Operations are schematic. No predictions are shown.
