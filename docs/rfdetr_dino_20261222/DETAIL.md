# 第 9 块接入、边界监督和多尺度验证

[联合训练基础配方](RECIPE.md) · [算子原版与变体](../rfdetr_ops_20261222/SOURCE_MAP.md) · [旧头结构](../rfdetr_main_20261222/HEADS.md) · [成绩与限制](README.md)

## 为什么改分辨率和边界

HRSID DEV705 的 1,782 个实例中有 1,573 个面积小于 1,024 像素。上一次纯网络 AP50 为 89.501，AP75 为 67.692，AP90 仅为 5.569。由此提出两个可分开验证的问题。提高细节分支的采样密度能否改善中高 IoU 命中？再用同一图像上的邻域对比干预语义特征，能否带来额外收益？

[冻结读出实验](results/readout/summary.csv)保持训练好的检测器和双头固定。原采样的输入为 576，细节输出 432。只把细节读出调到 576，AP 从 57.787 到 57.921。直接把未经过网络预处理的原图强度送到 800 网格，得到 57.471。把检测器改为 672 而细节仍用 432 得到 57.611。改为 624 输入和 624 读出得到 58.325。改变检测器分辨率会同时改变 token 数、原掩膜网格和候选，无法将这一结果分解成单独的上采样作用。

## 实际计算图

1. [DINO 接入](dino.py)仅使用一份图像，保留 12×12 的 patch。624 侧长生成 52×52 个图像 token、1 个分类 token。第 9 个块按从 1 开始的顺序计数，对应代码 layer[8]。支路在此块的输出处写回，同时影响第 9 层导出和第 10 至 12 块。第 3、6 层导出没有改接线。
2. 先把输入图平均池化到 312。取灰度的 log(1+8x)，以 13×13 邻域去均值，除以局部方差加 0.04 后的平方根，再用 tanh 限幅。横纵连续性来自 3×3 平滑后的 1×7 和 7×1 均值。用旧版 guess.py 高斯核 LIE 处理归一化对比图，两个方向的结果分别乘以 1 加该方向的连续性。
3. 将归一化对比、横纵均值差的绝对值、两路加权 LIE 拼成四通道。6×6 均值与最大池化各占一半，对齐到 52×52。与降至 16 通道的 DINO 特征相加并经过卷积，零初始化写回。每个残差分量限制在相应 token 通道标准差的 20% 内，分类 token 原样返回。新增 15,470 个可训练参数，全模型本轮共更新 31,632,228 个。plain 直接用语义特征的前四个通道，shift 将图像条件循环平移 13 行和 19 列。plain 与 SAR 支路宽度相同，参数数目不同。
4. [检测、分割和质量监督](fit_joint.py)沿用基础配方。624 输入的原分割输出为 156×156。仅在旧匹配和采样监督处临时缩到 144×144，质量头原有的尺度常数保留。细节读出把 156 网格粗掩膜和空间上下文双线性放大，与 624 网格灰度、局部对比、LIE 双向响应融合。解码器输出每个查询的系数，作用于细节基底。分割仍按实例计算。
5. [边界监督](detail_tune.py)把匹配掩膜 logit 双线性还原到 800。在真值前景与预测 logit 大于 −4 的并集内，取 sigmoid(1.5z)。3×3 真值邻域同时出现内外像素时，权重为 3，其余为 1。逐实例计算加权 soft Dice 损失，分子分母都加 1，取实例平均后乘 0.8 加到原有采样损失。离散支持集停止梯度。推理不使用标注、边界图或真值框。
6. 保持单组 164 查询，训练新增参数和整个 DINO、投影、解码器、分类及回归、分割和双头。与[基础配方](RECIPE.md)相比，384 图的改版将全部峰值学习率乘以 0.35。默认 DINO 2.8e−7，支路 1.4e−4，分割 2.1e−6，细节 1.75e−5，质量 3.5e−5，投影和解码 1.4e−6。默认质量占 65%。预热 19 步，共 96 步。完整 FIT2937 另从相同的 E24 和双头起点开始，学习率倍率为 0.15，预热 30 步，共 735 步。预算和学习率同时改变。
7. [残差与阈值](gain.py)比较细节残差倍率 0.75、1、1.25、1.5，原始阈值 0、−0.25 和 +0.25，以及与 432 网格的等权混合。lower 表示将 logit 加 0.25 后按零切分。[质量系数实验](calibrate.py)在两个类别槽位联合取前 100 之前修改船类分数。q45、q80、q100 表示质量分分别占 45%、80%、100%，未注明时为 65%。wide 阈值为 −0.5。boost 使用 1.5 倍 LIE 细节残差。只改变阈值时，排名与候选数量固定。

## 无效框处理和负结果

首次 624 训练在宽高均为正的断言处退出，两个 fit624 目录均无可报告模型。RF-DETR 的提案合法范围为 (0.01,0.99)。宽度为 52 的最外侧格点中心 0.5/52 约为 0.009615，部分提案会产生全零框。修正后，只有四项都为零的槽位允许从匈牙利正匹配中排除。索引映回原始查询，分类、质量负样本和评估排序照常保留。没有给框手工补宽度或过滤评估预测。对 sar624 两个基座，训练中分别有 197 和 206 张图含此类槽位，计 16,563 和 22,029 个。对 dense624 分别为 197 和 205 张，计 16,447 和 22,000 个。两组每份均匹配 1,134 个实例。保留 144 的辅助网格和查询统计以及外缘提案处理，都是解释分辨率效果时的限制。

[边界对照](results/boundary/summary.csv)中，576 联合基础配方为 57.696，改学习率、监督和细节网格后 57.992，再接第 9 块 57.993。没有单独隔离学习率、采样密度和损失的贡献。改到 624 后，同预算无支路 58.588，有支路 58.659。在相同 0.50 匹配下，sar624 相对最初双头，两个基座多找回 44、40 个实例，同时丢失 29、36 个，共同命中的平均 IoU 各增加 0.426、0.650 个百分点。[按实例复查](results/boundary/overlap.json)仅描述命中变化。无支路的共同命中 IoU 也增加了 0.457、0.613 点，不能将整体改善归给支路。

## 六次前向的排序复核

[重排](multiscale.py)读取[上轮四次前向](../rfdetr_main_20261222/README.md)的 59.753 结果。其包含两个基座的原图和翻转、NORA 及先前的质量和采样一致性处理。再分别使用两个 624 单次前向，只取预测掩膜和分数。每张图按旧分数降序遍历，分别在每个新来源找 IoU 至少 0.5、IoU×分数最大的未用掩膜。每个新掩膜至多匹配一次。未匹配证据为零。两个来源证据取均值 q，用 (1−w)p+wq 替换原分数 p，稳定排序。所有候选掩膜保持不变。

[独立复算](ensemble_report.py)按图比较压缩掩膜的多重集合，包括重复掩膜。每一项都保留原来 705×100 个候选，分数之外不更改内容。与不限制复用的 max 或仅看重叠的 overlap 比较，差异还包括门槛和分数尺度。不能只归因于去重。阶段一用冻结头 g624_lower，阶段二加入训练后的 dense624 和 sar624 并扩展权重范围。每个结果是一份融合预测，不再作为两个独立种子统计。得到旧候选需要的历史前向按等效计算量计数，本次复用了存量结果。

## 复验入口

使用 [RECIPE.md](RECIPE.md) 中的解释器、离线环境与 shared 参数。所有输出使用新的工作目录。以下给出 seed 5202，5203 按对应权重重复。训练结果须先按基础配方完成 score.py 的 dev 评分。多读出时改为给 score.py 传入每组目录下的 dev 子目录，不加 --names，将 scores.json 存在每组目录。复验要求原检测器与双头文件，updates.pt 只保存本轮参数和支路缓冲区。

```powershell
& $Gpu -I -B -X utf8 ./detail_tune.py @shared --seed 5202 --name dense624 --sensor grid --size 624 --rate 0.35
& $Gpu -I -B -X utf8 ./detail_tune.py @shared --seed 5202 --name sar624 --sensor grid --size 624 --rate 0.35 --sites 9-sar
& $Gpu -I -B -X utf8 ./detail_tune.py @shared --seed 5202 --name sarfit --sensor grid --size 624 --rate 0.15 --sites 9-sar --limit 2937
& $Gpu -I -B -X utf8 ./detail_tune.py @shared --seed 5202 --name nofit --sensor grid --size 624 --rate 0.15 --limit 2937
& $Gpu -I -B -X utf8 ./gain.py @shared --seed 5202 --name sg624 --size 624 --checkpoint sar624
& $Gpu -I -B -X utf8 ./calibrate.py @shared --seed 5202 --name cs --checkpoint sar624
& $Gpu -I -B -X utf8 ./calibrate.py @shared --seed 5202 --name cp --checkpoint plain624
& $Gpu -I -B -X utf8 ./calibrate.py @shared --seed 5202 --name cf --checkpoint sarfit
& $Gpu -I -B -X utf8 ./calibrate.py @shared --seed 5202 --name cn --checkpoint nofit
& $Cpu -B -X utf8 ./multiscale.py --work $Work --prior $Prior --source sar624 --arm dev --direct --extend --name multi_sar
& $Cpu -B -X utf8 ./../rfdetr_main_20261222/score.py --root $Root --directory "$Work/multi_sar" --out "$Work/multi_sar/scores.json"
& $Cpu -B -X utf8 ./ensemble_report.py --root $Root --work $Work --prior $Prior --out ./results/recheck --groups multi_sar
```

先按下段训练 plain624，再调用 cp 的读出。完整训练的两轮补充重排分别使用 --source sarfit --arm dev --direct --extend --name multi_fit 和 --source cf --arm boost_lower --extend --name multi_cf。各项分别完成评分后，ensemble_report.py 的 --groups 传入 multi_sar multi_fit multi_cf 得到第二批对照。两批表重叠的 multi_sar 和 prior 只计一次。

dense、dense9 对应 dense624、sar624 的 576 输入。plain624 和 shift624 将 9-sar 替换成 9-plain 和 9-shift。冻结双头的 sensor 与 scale 分别使用 readout.py 默认参数和 --size 672 --short。g576、g624 使用 gain.py 的 --checkpoint anchor，分别指定两个分辨率。dg624 读取 dense624。multi_score 用 multiscale.py 默认参数，multi_dense 将示例中的 sar624 替换为 dense624。独立比较见 [collect.py](collect.py)、[compare_readout.py](compare_readout.py) 和 [paired_runs.py](paired_runs.py)。
