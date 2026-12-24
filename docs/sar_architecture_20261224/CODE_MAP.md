# SAR 舰船实例分割图册 · 逐图图注与源码索引

图 01–04 说明部署组合，图 05–14 追踪单图推理，图 15 汇总分阶段训练，图 16 区分独立的 balance 对照入口。张量默认省略批次维，`C × n²` 表示通道数 C、空间尺寸 n × n。N 是每图主路候选框数，L 是候选框在原图上的长边，单位为像素。图中舰船图标只示意输入与输出。链接指向本版源码的对应行。

## 01　速度版 speed · 101.47 M

同一张 800 × 800 灰度图分别进入单检测器主路和独立大船分支。主路在 800、1024、1280、640 四个边长各做四次直角旋转推理。大船分支分两组处理缩小的整图。两路在原图掩膜层面融合，随后依次执行联合抑制和轮廓补全。每图最多保存 100 条实例，分数 0.30 仅用于入口打印计数和部分后处理判断，输出文件仍保留低分备选。

[单图入口 infer.py 7–27](../sar_priority_20261224/infer.py#L7-L27) · [执行顺序 predictor.py 16–34](../sar_priority_20261224/predictor.py#L16-L34) · [主路 network.py 12–42](../sar_efficiency_20261223/network.py#L12-L42) · [speed 开关 followup.json 475–480](../sar_priority_20261224/results/followup.json#L475-L480)

## 02　精度版 extra · 171.11 M

主路的 ResNet-50 和 ResNet-101 检测器分别完成多视图投票，再合成一组候选框。两个独立的 ResNet-50 掩膜网络均读取这组框，平均概率后共用一次边界校正。大船分支在独立模型副本上加载 `wide` 和 `longmask` 的权重。各模型在自己的尺度和旋转视图间复用权重。现有实现没有跨分支共享骨干。融合后直接输出，`full` 才在同一模型组合上同时开启联合抑制与补全。

[权重组装 network.py 13–29](../sar_efficiency_20261223/network.py#L13-L29) · [深复制与加载 vessels.py 15–23](../sar_hull_20261224/vessels.py#L15-L23) · [大船模型 views.py 19–37](../sar_priority_20261224/views.py#L19-L37) · [extra 与 full 开关 followup.json 457–474](../sar_priority_20261224/results/followup.json#L457-L474)

## 03　基础主路 · 50.83 M 与 PSeg-SSDD

基础主路由一个检测器、三个查询器、一个掩膜网络和一个边界头组成，共 50,830,736 个参数。HRSID 的 `mono` 和主路配方 `native` 使用同样的网络结构。PSeg-SSDD 另行使用 HRSID 初始化进行本域训练，验证选定的 `weak_base` 组合采用弱对比采样检测器和常规分割头，沿用查询器与边界头。图像按 `unit` 规则居中补零到 800²，超限时先等比缩小。掩膜映射回输入图尺寸，分数按画布上的实例进行校准。此路径未加载 HRSID 大船分支。

[单路参数 plan.json 71–115](../sar_efficiency_20261223/results/plan.json#L71-L115) · [SSDD 权重与训练步数 ssdd.py 13–28](../sar_hull_20261224/ssdd.py#L13-L28) · [Domain 部署 deployment.py 44–62](../sar_hull_20261224/deployment.py#L44-L62) · [画布与逆映射 transfer.py 12–40](../sar_transfer_20261223/transfer.py#L12-L40)

## 04　七档配置与参数核算

先在 `followup.json → runs` 取配置名对应的 `arm`，再按该键查 `plan.json → models`。其中 `native` 对应的底层网络仍是 `mono`。完整 HRSID 的 `native` 只把主路检测缩至 800 单尺度四旋转，并换用 `plain` 轮廓解码和相应校准系数。独立大船分支及两项后处理与 `speed` 相同。

| 完整配置 | 主路配方 | 大船检测尺度组 | 分数调整 | 补全 | 网络参数 |
|---|---|---|---|---|---:|
| speed | mono | OLD + LOW | combined | large_rim | 101,474,121 |
| native | native | OLD + LOW | combined | large_rim | 101,474,121 |
| extra | pair | OLD + LOW | 关 | 关 | 171,109,634 |
| full | pair | OLD + LOW | combined | large_rim | 171,109,634 |
| ref | pair | OLD | 关 | 关 | 171,109,634 |
| overlap | pair | OLD + LOW | overlap | 关 | 171,109,634 |
| filtered | pair | OLD + LOW | combined | 关 | 171,109,634 |

独立大船分支为 24,831,154 + 25,812,231 = 50,643,385。双检测器主路在基础主路上增加 43,823,282 + 25,812,231，得到 120,466,249。每个网络仅计一次，七个固定校准系数、规则阈值和重复视图均不计入网络参数。OLD 指 384、512，LOW 指 256、320。

[七档开关 followup.json 450–493](../sar_priority_20261224/results/followup.json#L450-L493) · [主路配方 plan.json 18–218](../sar_efficiency_20261223/results/plan.json#L18-L218) · [参数核对 speed.json 12–40](../sar_priority_20261224/results/speed.json#L12-L40) · [extra 独立记录 extra_speed.json 12–26](../sar_priority_20261224/results/extra_speed.json#L12-L26)

## 05　ScaleNet 编码与逐位置尺度门控

灰度图经三组均值和标准差归一化后输入残差骨干。C2–C5 通道数分别为 256、512、1024、2048，均投影到 96 通道并对齐至步长 4。并行纹理流用原灰度、对数强度、两向局部残差、亮度响应及方向均值差构成 6 通道输入，输出 48 通道。四张尺度响应图加上纹理流的局部响应后沿尺度维做 softmax。实际权重为 `0.8 × softmax + 0.05`，四项和为 1。加权和与纹理流拼成 144 通道。深版仅替换编码器。

[基版来源 discovery.py 67–69](../sar_rebuild_20261223/discovery.py#L67-L69) · [模型构造 det_experiment.py 100–120](../sar_night_20261223/det_experiment.py#L100-L120) · [主干与门控 scale_net.py 17–57](../sar_design_20261222/scale_net.py#L17-L57) · [Mix 残差块 det_cnn.py 26–38](../sar_design_20261222/det_cnn.py#L26-L38) · [深版 scale101.py 17–27](../sar_gain_20261223/scale101.py#L17-L27)

## 06　检测头、邻域回归与多视图投票

融合后只在步长 4 的一张网格上预测中心、质量和四个框参数。四通道前景 logits 经 sigmoid 后回接检测头。原 logits 另经 PixelShuffle 得到步长 2 的前景监督输出。在线提框忽略该监督输出。每视图按中心局部峰值和联合分数取前 192 个位置，3 × 3 邻域仅纳入与峰值框 IoU ≥ 0.45 的回归框。逆映射后按 0.52 做视图内框 NMS，再按 0.48 做跨视图投票。各检测器分别将右下角坐标加 1 并截到 800，按 0.02 过滤。双检测器按 0.53 的框 IoU 聚类，最终 N ≤ 100。

[前景回接 scale_net.py 57–60](../sar_design_20261222/scale_net.py#L57-L60) · [尺度与解码 fast_detector.py 23–65](../sar_efficiency_20261223/fast_detector.py#L23-L65) · [执行与坐标修正 fast_detector.py 82–109](../sar_efficiency_20261223/fast_detector.py#L82-L109) · [单模型投票 det_cnn_predict.py 64–113](../sar_design_20261222/det_cnn_predict.py#L64-L113) · [模型间合框 assemble.py 43–75](../sar_design_20261222/assemble.py#L43-L75)

## 07　候选查询与邻框评分

以候选中心为基准，在 2.8 倍框宽与框高范围内采样 32² 灰度图。灰度、对数强度和参照方形环带标准化的对数强度进入四层卷积，展平的 160 维特征与 3 维框特征合成 64 维查询。自身及最多 6 个有效近邻各形成 9 维向量，投影为 16 维键和 32 维值。带有效位掩码的注意力汇集上下文，96 → 48 → 1 输出经 sigmoid 得概率。三个 `11` 查询器的概率均值只参与图 11 的评分，掩膜网络读取全部已保留的候选框。

[候选与邻域 query_data.py 21–41](../sar_rebuild_20261223/query_data.py#L21-L41) · [查询器 query_net.py 10–56](../sar_rebuild_20261223/query_net.py#L10-L56) · [三模型平均 network.py 23–42](../sar_efficiency_20261223/network.py#L23-L42)

## 08　DualGrid 编解码与五级跳连

以候选框中心为中心，截取原图方窗，边长为 `0.93 × max(80, 1.75L + 8)`，双线性采样至 160²。灰度、软框、两向有符号距离和中心高斯组成 5 通道提示。浅层细节流将其扩展到 8 通道，生成 24 × 160² 特征并向灰度 ResNet-50 的 stem 相加注入上下文。最深层压到 256 × 5²。五个 Merge 依次接收 C4、C3、C2、投影后的 stem 和浅层细节，输出通道为 160、112、80、48、32，边长逐级翻倍。仅 20² 与 40² 两级引入 Axial，在 1 × 7 与 7 × 1 分组卷积之间逐点选择。

[裁片 crops.py 12–25](../sar_design_20261222/crops.py#L12-L25) · [缩放 fields.py 13–20](../sar_design_20261222/fields.py#L13-L20) · [提示 phase.py 89–100](../sar_design_20261222/phase.py#L89-L100) · [Axial、Merge 与跳连 phase.py 15–76](../sar_design_20261222/phase.py#L15-L76)

## 09　双网格读出、质量向量与 Support(iso)

32 通道末级特征先生成顶点格。将其概率及 3 × 3 均值、最小值和最大值与末级特征拼接，得到面积格的 36 通道输入。质量支路拼接深层、中层全局均值和末级加权均值，经 368 → 128 → 11 输出存在性及十个 IoU 阈值的质量预测。

`iso` 在 80² 上计算两种间距的四向五点线均值，先沿方向取平均再展开。30 通道结构特征经投影和上采样，与灰度、高通、双格概率及其不确定性拼成 38 通道。两通道残差加回面积格与顶点格的 logits，质量向量保持不变。推理时奇数次 90° 旋转交换两向距离通道。各头先将概率图逆旋转对齐后取均值，再跨头平均。

[双格与质量 phase.py 77–87](../sar_design_20261222/phase.py#L77-L87) · [等向支持残差 ship_head.py 15–50](../sar_night_20261223/ship_head.py#L15-L50) · [旋转和平均 fast_masks.py 65–93](../sar_efficiency_20261223/fast_masks.py#L65-L93)

## 10　Boundary 原生网格边界校正

以框中心截取 128² 原生灰度窗，边界外补零。面积格按双轴 −0.5 和 0 两种偏移、顶点格按零偏移投影，合成三张先验。灰度、先验及四方向两半径的响应构成 24 通道。入口保留 32 通道跳连，上下文支路用 PixelUnshuffle 和 PixelShuffle 往返于 128² 与 64²。CrossScale 将通道对半分开，分别用膨胀率 1 和 2 的分组卷积，再拼接、通道洗牌、投影并残差相加。解码器给出两张位移图和两张残差图。沿各自法线移动至多 1.35 像素，重采样 logits 后加残差并取 sigmoid。

[原图窗 detail_data.py 11–17](../sar_design_20261222/detail_data.py#L11-L17) · [三平面 native.py 47–49](../sar_design_20261222/native.py#L47-L49) · [输入衔接 fast_masks.py 105–128](../sar_efficiency_20261223/fast_masks.py#L105-L128) · [结构与重采样 boundary.py 31–126](../sar_night_20261223/boundary.py#L31-L126) · [概率输出 boundary.py 252–263](../sar_night_20261223/boundary.py#L252-L263)

## 11　主路轮廓、实例评分、备选与校准

主路对每个候选都计算边界头，仅在 4 ≤ L ≤ 108 时采用校正结果。面积场与顶点场的校正权重分别为 0.65、0.70。融合场由 55% 面积场和 45% 顶点外轮廓投票组成，后者在 0.50、0.42 两个阈值下按 1∶2 加权。`adapt_diagonal` 在 L < 20 时用 0.42，否则用 0.52。`plain` 固定用 0.50。区间外均回到原始双格融合与 0.50 阈值。

设 d 为框分，p 为查询概率，q₀ 为存在概率，Q 为其余十项的均值。U 由原面积场 A 计算，分子是 A > 0.5 的概率和，分母是该区域像素数加其余位置概率和，最小取 1。主分为 `min(1, d^0.288 × max(0.001,p)^0.432 × q₀^0.5 × Q^0.15 × U²)`。主掩膜按分降序，IoU > 0.60 时抑制。dU ≥ 0.035 时每个保留实例最多附加 2 个阈值备选和 4 个平移备选，分数分别乘 0.05 和 0.014。主备合排取前 100，再按分数、面积尺度、长宽比及交互项做七项逻辑校准。当前 HRSID 入口统一启用此校准。

[自适应轮廓 outline.py 12–53](../sar_efficiency_20261223/outline.py#L12-L53) · [plain 路径 refined.py 39–106](../sar_design_20261222/refined.py#L39-L106) · [外轮廓与投影 decide.py 40–49](../sar_design_20261222/decide.py#L40-L49) · [查询合分与去重 ranking.py 48–78](../sar_efficiency_20261223/ranking.py#L48-L78) · [组装 deploy.py 17–35](../sar_efficiency_20261223/deploy.py#L17-L35) · [校准 online.py 21–33](../sar_rebuild_20261223/online.py#L21-L33)

## 12　大船整图检测与长框分割

OLD、LOW 两组各自执行同一个 `wide` 检测器，每组两尺度、每尺度四旋转。每组选取 L ≥ 110 且框面积 ≥ 5,500 的前 16 个框。按原图框重新裁片后进入同一个 `longmask`，用四旋转平均得到双格和质量向量。解码只取面积场，确定性低于 0.12 的候选丢弃。按 0.50 和 0.28 分别二值化，各自至少 2,800 像素才保留。该分支不经过查询器或 Boundary。

[两组调用 predictor.py 25–34](../sar_priority_20261224/predictor.py#L25-L34) · [尺度、长框筛选与分割 views.py 10–37](../sar_priority_20261224/views.py#L10-L37) · [原图解码 vessels.py 25–42](../sar_hull_20261224/vessels.py#L25-L42)

## 13　跨尺度、跨分支的掩膜融合

`ref` 只合入 OLD，其他六档将 OLD 和 LOW 的候选列表拼接后合入主路。七档均调用 `combine(level=1, boost=0)`。大船主掩膜取 0.28 阈值，面积至少 4,200，外接框长边至少 110，与提示框的框 IoU 至少 0.25。令 B 为该框 IoU，沿用图 11 的 d、q₀、Q、U，大船分数为 `min(0.999, d^0.58 × q₀^0.34 × U^1.25 × (0.35 + 0.65Q) × (0.5 + 0.5B))`。

各候选按分降序竞争。大船候选与全部已保留掩膜比较，主路候选只与已选大船主掩膜比较。掩膜 IoU > 0.60 时抑制。通过筛选的大船若另有不同的 0.50 掩膜，将其按主分 × 0.07 附加，最后合排取前 100。

[分派 route.py 12–19](../sar_priority_20261224/route.py#L12-L19) · [筛选与评分 fusion.py 14–38](../sar_hull_20261224/fusion.py#L14-L38) · [非对称去重与备选 fusion.py 39–53](../sar_hull_20261224/fusion.py#L39-L53)

## 14　近岸杂波抑制与大轮廓补全

两项均为可选推理规则，无需岸线标签。`overlap` 对分数 ≥ 0.20 的候选计算被已接纳掩膜覆盖的最大比例，分母取当前掩膜面积。覆盖率超过 1/3 时乘 `max(0.15, 1 − 覆盖率)`。`combined` 还检查调整后分数在 [0.20, 0.50) 的短框，根据局部杂波与形态乘 0.85 或 0.80，符合保留条件则保持原分。局部灰度判别至少需要 3 个前景和 16 个背景像素。若第一条纹理规则未触发，前景像素数 < 256、前景灰度标准差 < 40、最小外接矩形的长边加一小于短边加一的两倍时，分数乘 0.80。调整后达到 0.30 的实例进入后续比较集合。

`large_rim` 对分数 ≥ 0.30 且面积 ≥ 4,200 的实例，寻找分数 < 0.30、IoU ≥ 0.68、面积比在 [0.76, 1.45] 的最大备选。仅当备选更大时，把原掩膜 3 × 3 膨胀后与备选的交集并回原掩膜。该操作仅扩展一像素邻域，保持原分和顺序。候选没有父实例标识，重叠只能作为支持依据。

[局部判断 shore.py 14–38](../sar_priority_20261224/shore.py#L14-L38) · [软抑制 shore.py 62–79](../sar_priority_20261224/shore.py#L62-L79) · [补全 complete.py 17–73](../sar_priority_20261224/complete.py#L17-L73)

## 15　训练监督与推理的分界

各组件分阶段训练。下表中的损失各自用于对应训练过程，部署时没有贯穿两条分支的联合损失。

| 组件 | 训练监督与关键系数 | 源码 |
|---|---|---|
| ScaleNet | 中心焦点损失 + 框定位 + 0.5 倍质量 BCE + 0.5 倍前景损失。框定位为 2 倍 IoU 损失、0.7 倍偏移及 0.8 倍对数宽高 Smooth L1 的加权和。前景损失为 Dice 损失 + 5 倍 BCE。 | [det_cnn.py 153–181](../sar_design_20261222/det_cnn.py#L153-L181) |
| CandidateQuery | 以候选对真值框的最大 IoU 构造软目标 `clip((IoU − 0.40) / 0.50, 0, 1)`，用 BCE 训练。 | [query_data.py 49–73](../sar_rebuild_20261223/query_data.py#L49-L73) · [query_net.py 73–98](../sar_rebuild_20261223/query_net.py#L73-L98) |
| Support | 面积格与顶点格损失按 0.58、0.42 加权。各格含 4 倍 BCE、正样本 Dice 损失和 0.42 倍边界带 BCE。存在性、十档质量 BCE 各加权 0.12。质量标签由面积格 IoU 相对 0.50–0.95 的十个阈值生成。 | [phase.py 155–171](../sar_design_20261222/phase.py#L155-L171) · [ship_head.py 71–75](../sar_night_20261223/ship_head.py#L71-L75) |
| Boundary | 两个原生栅格用 Dice 损失、5 倍 BCE、0.60 倍边界带 BCE 与 0.32 倍边缘质量分布的平方 Hellinger 距离监督。 | [boundary.py 129–148](../sar_night_20261223/boundary.py#L129-L148) |
| wide 与 longmask | 检测侧增加大目标、长框及整图采样。分割侧增加长框正例采样，并在标准双格损失上对正例加入 0.64 倍非对称 Tversky 损失及 0.075 倍双轴投影损失，遗漏与外溢权重为 0.72、0.28。 | [detector.py 65–101](../sar_hull_20261224/detector.py#L65-L101) · [completion.py 10–48](../sar_hull_20261224/completion.py#L10-L48) |

## 16　独立的 balance 对照入口

四种主路配方都走 `route=extra`，关闭 `shore` 和 `complete`。这里的 `pair` 与图 02 完全对应，`mono` 和 `native` 与图 04 的同参数量配置相比少了两步后处理。另有 `dual2` 以单检测器跑四个尺度和两个旋转角，几何解码为 `plain`。它只减少主路整图检测的旋转数。大船检测和两条分支的框提示分割仍做四旋转。

[对照设置 settings.py 5–9](../sar_priority_20261224/balance/settings.py#L5-L9) · [入口 online_cost.py 11–24](../sar_priority_20261224/balance/online_cost.py#L11-L24) · [主路检测视图 fast_detector.py 23–28](../sar_efficiency_20261223/fast_detector.py#L23-L28) · [参数记录 time.json 1–27](../sar_priority_20261224/balance/results/time.json#L1-L27)

## 解释边界

**证据范围**　HRSID JPG 训练、验证、历史测试分别为 3,090、552、1,962 图。PSeg-SSDD 去重后分别为 742、160、232 图。前者的大目标评估按标注面积 ≥ 9,216 像素划分，与图 12–14 的预测筛选阈值用途不同。HRSID 的追加探索使用既有权重，三组大船权重分别评估，没有在一次前向中跨组集成。图册描述已实现的数据流，无法单凭结构图确认改进归因或外部领先性。

[两套数据与训练预算](../sar_hull_20261224/README.md#L5-L10) · [HRSID 追加探索与历史测试使用情况](../sar_priority_20261224/README.md#L11-L33)
