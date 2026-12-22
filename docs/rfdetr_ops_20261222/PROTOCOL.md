# RF-DETR 旧算子扩展实验的复现条件

本轮属于 HRSID 开发集筛选。以[上一轮的实证结果](../rfdetr_geofield_20261221/real/README.md)为起点，比较在相同的两份中心对齐 E24 EMA 上如何提高掩膜 AP。明确固定的配方与分批追加的试验，避免将同一批数据上的筛选解释为泛化证据。

## 数据和评价

- 两个检测器种子为 5202、5203。沿用 [engine.py](../rfdetr_geofield_20261221/real/engine.py) 的检查点摘要、模型配置和严格回载。两者共享初始化来源，分别平均 17,640 次更新。使用 RTX 3090 Ti，PyTorch 2.10.0+cu130，RF-DETR 1.12.0，前向使用 FP32。各视角缓存为节省空间另存 FP16，精修需要的原生捕获保存 FP32。
- FIT2937 有 9,260 条标注，其中 9,256 个目标在两种 576 缩放后均非空，用于掩膜头训练。排列种子为 20261221。FIT109 是其中的校准子集，原检测器训练已见过这些图片。重排、ROH 共用 5202 的既有校准来源。DEV705 包含 1,782 条原标注，未剔除 4 个空栅格。开发集反复使用。未运行正式 TEST。
- 默认 576 输入，164 个查询，两个分类槽联合取前 100，保留船类槽及其原名次。5202、5203 分别有 67,386 和 64,859 条映射。原图双线性插值至 800，align_corners=False，严格大于零得到掩膜。除多视角聚类和分辨率实验，训练分支均沿用单视角原生候选。分类或质量重排可改变顺序。所有方案按当前分数重新进行 pycocotools 的 COCO segm 匹配，报告百分数，AP 为 IoU 0.50 到 0.95 步长 0.05 的均值。每图上限为 100，AP90 直接读精度张量。
- [paired.py](paired.py) 使用文件名前缀划分 28 个来源组。每轮有放回抽取 28 组，候选沿用图内固定匹配，按来源抽中次数同时加权 TP、FP 和 GT，保留原同分排序。每轮对两个方法、两个种子共用相同权重，先按 COCO 101 个召回点重算 AP，再计算配对差和跨种子均值。全一权重须与直接 COCO 结果一致。固定种子 20261222，1,000 次，取 2.5% 和 97.5% 分位。区间未覆盖重新训练、跨数据集变化与筛选偏差，文件名前缀仅作来源代理。

## 空间算子、监督和掩膜头

[heads.py](heads.py) 冻结原检测器。每张图片只做一次主干和解码，使用原模型匈牙利匹配与不确定点，组内分支分别反向传播和更新。类别、框 L1、GIoU、掩膜 BCE、Dice 匹配代价系数依次为 2、5、2、5、5。最终掩膜 BCE 和 Dice 均乘 5。AdamW 峰值学习率 0.0003，权重衰减 0.0001，30 步预热，余弦衰减至 5%，梯度范数上限 0.1，每四图更新一次，尾组按实际大小平均。训练结束校验摘要并严格回载。共享特征重算只取匹配查询，初始微小浮点差异保留在汇总中。

| 后缀 | 每目标 1,296 个监督点 |
|---|---|
| std | 冻结掩膜三倍过采样，75% 不确定点，其余随机，576 像素中心对齐标签 |
| native | 相同坐标，取原生 800 栅格的最近邻标签 |
| roi | 648 个扩展真值框内随机原图像素中心和前 648 个全图不确定点。框宽高各乘 1.3 再加 8 个原图像素 |
| edge | 2,592 个框内提案里最不确定的 648 个，另取末 324 个框内提案与前 324 个全图不确定点，可能重复 |
| soft | roi 坐标，改用原图双线性标签 |
| band | roi 坐标，5×5 形态梯度区域的 BCE 权重为 3，按总权重归一，Dice 不变 |

`heads` 组完整一轮 735 步。last、two、proj、query 分别更新第四块、第三和第四块、空间投影、掩膜查询投影。lastproj 和 lastquery 联合更新相应两部分。掩膜查询投影与检测分类层分开考察。

`ops` 组使用前 1,200 图、3,575 个共同非空目标、300 步，固定 roi。十个分支来源见[算子说明](OPERATORS.md)。op 通常接在第四块之后，pre 接第四块之前，post 接空间投影之后。GeoKernel 对点积后的掩膜 logit 施加几何增量。joint 表示同时更新第四块。与同组 last_roi 可比训练预算，不能从参数量和计算量不同的对照断言增益只由几何先验导致。

`std` 组是看到 5202 的 roi 初筛后追加的标准采样试验，训练 735 步。纳入两种原投影或空间块改动、OAEM、CAA、六种联合分支及 native 重复对照。[follow.py](follow.py) 另将分别训练的 last_native 和 op-oaem_roi 在推理时以等权平均掩膜 logit 或先更新末块再过 OAEM 串联，两个单分支都应精确复现原导出。该串联没有端到端联合训练。

## 检测分类和质量分支

[detector.py](detector.py) 捕获末层 class_embed 的 256 维输入。在全部 FIT 图上从原生映射中取前 32 个查询，用原模型 800 掩膜和原始 FIT 标注训练六个打分头。每头对缓存做 6 遍训练，批量 512，AdamW 学习率 0.0005，权重衰减 0.0001。按原分数次序独立匹配十个阈值，重复预测不能重复占用同一目标。与掩膜头训练预算及 FIT109 树模型的样本量不同。

- cls50、clsAP 从原分类层复制并训练船类输出，分别拟合 IoU 0.50 命中和十阈值命中比例。
- maskiou、maskap 参考项目的 [MaskIoU 头](../../carrier/maskiou_head.py)，用查询、掩膜平均概率和峰值，以两个 128 维 ReLU 隐层分别拟合最佳 IoU 和十阈值命中比例。rich 额外加入面积、前景置信度、概率总和、边缘变化、概率标准差、框宽高和分类 logit。stats 只用以上十项统计。
- 在原生前 32 个且分数至少 0.03 的候选中混入 30% 或 60% 新分数。候选集不变，框回归和候选生成均冻结。另有独立的 [FIT109 质量重排](RANK.md)，该分支可叠加在 [NORA 精修](NORA.md) 后面。

## 多视角和分辨率

[views.py](views.py) 以恒等、水平翻转、垂直翻转、双翻转及转置后上述四种操作得到八个变换。框和掩膜均逆变换。每个种子的原视角 last 完整预测须与前次逐字节一致。

1. [fusion.py](fusion.py) 每视角取前 24 条映射，各以高分框为中心聚合框 IoU 至少 0.42 的成员，每视角至多取一票。优先保留分数至少为峰值 15% 且至少为 0.0001 的成员。按分数加权，聚合分数再乘视角支持率的平方根，每图最多 40 条。seed 用峰值掩膜，max 用峰值分数，prob 在特征格点平均概率，clip 在 ±4 截断，blend 在多成员组中混合 base 与 last。单视角对照仅截断和半精度存储。融合增加候选合并和截断等因素。
2. [anchor.py](anchor.py) 固定所有原候选和检测分数，只有前 24 条中匹配成功者可改掩膜。按框 IoU、掩膜 IoU 和分数进行逐视角一对一匹配。常规、严格、宽松三组的最低框 IoU、最低掩膜 IoU、最低相对分数和原掩膜保留权重分别为 (0.45, 0.40, 0.25, 0.45)、(0.65, 0.60, 0.50, 0.65)、(0.35, 0.25, 0.10, 0.35)。其余权重按供体分数和两种 IoU 的乘积分配。两视角使用水平翻转。十六视角包含两个检测器各八次前向。
3. [scale.py](scale.py) 从原 PNG 重新缩放，保留相同权重和查询数，改变特征分辨率。576 对照要求与原预测字节相同。额外前向数可以直接比较，本轮多任务共享 GPU，未用并发用时推断独占延迟。

聚类时，同视角内所有符合中心框条件的候选都退出后续分组，只有一条可投票。分数相同的中心框按原序的逆序处理。锚定时使用 144×144 格点上严格为正的二值掩膜计算 IoU。按框 IoU × 掩膜 IoU × 两者置信度乘积的平方根，从高到低完成一对一分配。原生面积在 [32,1024) 的锚使用原 FP32 平面，其余可编辑锚和供体使用 FP16 缓存并转回 FP32 运算。严格组同时改变准入条件和原掩膜权重，无法将差别单独归给其中一项。

在看过 DEV 结果后，[anchor_more.py](anchor_more.py) 重新导出了五组高分分支的全候选精修输入，逐字节复核预测，追加两种子严格匹配的水平翻转 a2tight。对精修结果使用[四模型重排](RANK_PLUS.md)。[stack.py](stack.py) 在四模型权重 0.50 的基础上再混入检测头质量分数。rich25、maskap25、clsAP25 各混入对应未掺原分的预测值 25%，both25 和 both50 混入 rich 与 maskap 的等权均值 25% 和 50%。仅作用于原始映射前 32 且原始分数至少 0.03 的候选。按图像和原名次对齐。复读输出并检查框、编号、掩膜保持一致。

## 运行方式

在研究仓库根目录执行。变量 $Root、$Archive、$Old、$Work 依次指向项目闭合输入、HRSID PNG 包、前轮闭合输出和本轮新输出，$Py 为模型运行环境。历史输入的本地路径与权重不随源码公开。使用相同项目资源时，先完成上一轮的基准与 last，接着按以下顺序执行。所有命令写入新目录。

```powershell
$C = "docs/rfdetr_ops_20261222"
$A = @("--root",$Root,"--archive",$Archive,"--old",$Old,"--work",$Work)
$Ops = "op-psconv_roi op-tem_roi op-lie_roi op-sfem_roi op-geokernel_roi op-strip_roi op-oaem_roi op-caa_roi op-ndm_roi op-geostack_roi pre-psconv_roi pre-tem_roi post-sfem_roi joint-geokernel_roi joint-psconv_roi joint-tem_roi last_roi".Split(" ")
$Std = "op-oaem_std op-caa_std joint-oaem_std joint-caa_std joint-psconv_std joint-tem_std joint-sfem_std joint-strip_std last_native lastquery_std two_std".Split(" ")
foreach ($S in 5202,5203) {
    & $Py -I -B -X utf8 "$C/views.py" @A --seed $S
    & $Py -I -B -X utf8 "$C/heads.py" @A --seed $S --group heads --task train
    & $Py -I -B -X utf8 "$C/heads.py" @A --seed $S --group heads --task eval --capture last_roi two_roi lastquery_roi
    & $Py -I -B -X utf8 "$C/heads.py" @A --seed $S --group ops --task train --limit 1200 --arms @Ops
    & $Py -I -B -X utf8 "$C/heads.py" @A --seed $S --group ops --task eval
    & $Py -I -B -X utf8 "$C/heads.py" @A --seed $S --group std --task train --arms @Std
    & $Py -I -B -X utf8 "$C/heads.py" @A --seed $S --group std --task eval --capture op-oaem_std joint-oaem_std joint-caa_std lastquery_std two_std
    & $Py -I -B -X utf8 "$C/follow.py" @A --seed $S --mix
    & $Py -I -B -X utf8 "$C/detector.py" @A --seed $S
}
& $Py -I -B -X utf8 "$C/scale.py" @A --seed 5202 --sizes 576 480 672 768 864
& $Py -I -B -X utf8 "$C/fusion.py" @A --seed 5202 --tag main --arms base1 last1 last2 last4 base8 last8 last8seed last8max last8prob last8clip last8blend base16 last16 last16prob last16clip last16blend last16seed last16max --capture last8 last16 last16clip
& $Py -I -B -X utf8 "$C/fusion.py" @A --seed 5203 --tag repeat --arms base1 last1 last2 last4 base8 last8 last8prob last8clip last8blend --capture last8
foreach ($S in 5202,5203) {
    & $Py -I -B -X utf8 "$C/anchor.py" --work $Work --seed $S
    & $Py -I -B -X utf8 "$C/anchor_more.py" --work $Work --output $Extra --seed $S
}
```

单视角、锚定融合的完整候选按 [NORA](NORA.md) 的捕获接口处理。聚类融合的可变候选使用 [nora_tta.py](nora_tta.py)，其查询编号仅表示融合列表位置。5202 八视角首次在第 476 图出现一个像素的插值差异。保留失败记录后用 [nora_tta_cuda.py](nora_tta_cuda.py) 恢复原 CUDA 插值模式，逐像素核验后从头运行。重排与完整 COCO 评分命令见 [RANK.md](RANK.md)。
