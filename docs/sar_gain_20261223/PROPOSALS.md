# HRSID 验证集候选框融合与坐标偏差

2026-12-23 · [候选生成器](proposals.py) · [原融合器](../sar_design_20261222/assemble.py) · [COCO 框评估](../sar_design_20261222/box_eval.py)

本节只报告 **bbox AP**。固定上轮已经训练并导出的检测器，在 CPU 上重新合并原始框、匹配验证标注，不运行模型，不据此认定 mask AP 上升。没有使用官方测试图和测试标注。

## 数据、坐标与假设

- [HRSID JPG](https://github.com/chaozhong2010/HRSID) 的原图为 800 × 800。上轮检测器使用 3,090 张训练图。评估从 train2017.json 按项目验证名单筛出 552 张图、1,912 条标注和 20 个来源前缀。名单与标注摘要由 [evaluate.py](../rfdetr_prompt_20261222/evaluate.py) 核验。
- 真值使用 COCO 原标注的 bbox 和 area。预测以连续边坐标 [x₁, y₁, x₂, y₂, score] 保存，计分时仅转换为 [x₁, y₁, x₂−x₁, y₂−y₁]。不取整，不在计分环节额外加 1，不以掩膜紧框替换真值，不生成真值候选。IoU 从 0.50 到 0.95，每隔 0.05，单类、每图上限 100。AR100 为同一组 IoU 的平均召回率。表中指标以百分制表示。
- ScaleNet 训练框是非空掩膜的紧框，RF 检测器回归原标注框。[旧脚本](../sar_design_20261222/assemble.py)在**生成候选时**只将 mask 格式的右、下边界分别加 1 像素并截到 800，box 格式保留原坐标。这一转换有训练集依据。9,127 个非空训练掩膜的紧框减原标注框，四条边的中位差为 [0, 0, −1, −1]。旧检测器单独的原始 multi.json 直接进入 box_eval.py 时未经该转换，不能拿原始框分数当下表基线。
- 转换后的 d_detail_8201 在验证集上取分数至少 0.05 的候选，逐图按分数从高到低匹配尚未占用且 IoU 最高的原标注框，要求 IoU 至少 0.50。1,749 对的左、上、右、下边界预测减真值中位差约为 [+0.60, +0.37, +0.10, +0.25] 像素。右下偏移提示可以平移候选中心。选择一个横纵相同的 −0.375 像素偏移作为探索性检验。**偏移假设由验证集观察提出，同一验证集上的提升包含选择偏差**，无法据此推断测试效果。

## 融合设置

除另有说明外，输入权重全为 1。每个 `mask` 检测器在原转换后可由 `--mask-shift` 同时平移两端，碰到边界时缩小该轴平移量以保持宽高。默认值为 0，`box` 检测器不作平移。四个变体共同保留同样的每图 100 框上限。

| 变体 | 实现与对照 |
|---|---|
| baseline | 调用原始合并函数。偏移量为 0 时，单路、自研组合、扩展的验证候选及顺序均与旧版完全一致。新文件的 meta 新增参数和来源摘要，文件摘要会改变 |
| family | 在原合并函数前把第 j 个检测器权重除以同组模型数。同组总权重等于原权重均值。旧合并器按加权得分排序，权重变化也会影响成簇顺序 |
| consensus | 采用同样的组权重。按原始置信度从高到低选锚框，以锚框 IoU ≥ 0.53 形成固定邻域，避免移动均值沿相邻目标漂移。每个来源取置信度乘 IoU 最高的一票。首轮用组内调整后权重乘分数的 1.5 次方加权定位，第二轮再乘与首轮框 IoU 的平方。候选分数为 0.8 倍加权均分加 0.2 倍峰值，乘 0.5 加 0.5 倍加权平均一致度。缺席来源按零分处理。该变体同时改变成簇、定位及排序，不能独立归因 |
| rescue | 将 consensus 输入和输出的分数下限改为 cut 的一半。低分票仍可影响成簇、坐标和总分。最后统一按分数截断，不保证保留原方案的每个框。应单列新增分割成本 |

默认用 grid 作为来源分组，适合本次 ScaleNet 与 RF 两类检测器。可以显式提供 `--families detail detail local`，分别平衡两个细节模型与一个局部引导模型。单模型在前三种变体下保持相同的分数和候选，rescue 仅下调分数门槛。严格的逐模型对照还应固定后续分割器、细化头与评分。

## 实际验证记录

单路 S 使用 d_detail_8201。自研组合 F 使用 d_detail_8201、d_detail_8202、d_local_8201。扩展 R 使用 d_detail_8201、d_detail_8202 和上一轮微调的 RF 检测器。S 和 F 的 cut 为 0.020，R 为 0.065。表中偏移以原图像素为单位。F 的默认分组均为 mask，F 分组行显式使用 detail、detail、local。

| 输入 | 变体 | 偏移 | 候选数 | bbox AP | AP50 | AP75 | AR100 |
|---|---|---:|---:|---:|---:|---:|---:|
| S | baseline | 0 | 5364 | 64.073 | 88.676 | 75.241 | 68.907 |
| S | rescue | 0 | 7244 | 64.134 | 88.968 | 75.241 | 69.168 |
| S | baseline | −0.375 | 5364 | 65.908 | 88.593 | 77.283 | 70.690 |
| F | baseline | 0 | 5120 | 64.424 | 89.322 | 75.058 | 69.221 |
| F | family | 0 | 5120 | 64.424 | 89.322 | 75.058 | 69.221 |
| F | consensus | 0 | 5058 | 64.218 | 88.813 | 75.109 | 69.116 |
| F | rescue | 0 | 6917 | 64.315 | 89.155 | 75.101 | 69.435 |
| F | baseline | −0.375 | 5120 | 66.339 | 89.217 | 77.493 | 70.994 |
| F | consensus | −0.375 | 5058 | 66.209 | 88.732 | 77.526 | 70.868 |
| F | rescue | −0.375 | 6916 | 66.270 | 89.047 | 77.518 | 71.213 |
| F 分组 | family | −0.375 | 5171 | 66.205 | 89.217 | 77.520 | 70.952 |
| F 分组 | consensus | −0.375 | 5081 | 66.080 | 88.747 | 77.565 | 70.842 |
| R | baseline | 0 | 4862 | 66.839 | 90.248 | 78.076 | 71.606 |
| R | family | 0 | 5994 | 67.122 | 90.380 | 77.773 | 72.390 |
| R | consensus | 0 | 5970 | 67.249 | 90.334 | 77.833 | 72.620 |
| R | rescue | 0 | 10465 | 67.322 | 90.539 | 77.825 | 73.033 |
| R | baseline | −0.375 | 4854 | 67.618 | 90.263 | 78.450 | 72.442 |
| R | family | −0.375 | 5992 | 67.517 | 90.432 | 78.149 | 72.751 |
| R | consensus | −0.375 | 5973 | 67.720 | 90.314 | 78.208 | 73.028 |
| R | rescue | −0.375 | 10466 | 67.836 | 90.515 | 78.449 | 73.494 |

S 和 F 优先检验 baseline 加平移，候选数不增加，bbox AP 分别提高约 1.84 和 1.92 点，AP50 小幅下降。跨来源 R 推荐在固定分割器上比较 baseline 和 consensus 的相同平移。二者框 AP 相差 0.102，后者多 1,119 个候选。R 的 rescue 进一步增加 4,493 个候选，框 AP 提高 0.116，若边际开销过大可跳过。F 的 consensus 框 AP 低于对应的 baseline，说明这一分组和加权方式不一定适合同系检测器。以上均为探索性验证，掩膜 AP、端到端吞吐量以及测试泛化由独立后续工作判断。

## CPU 复算

运行环境为 Windows，Python 3.8.17、NumPy 1.23.5、OpenCV 4.8.0、pycocotools 2.0.7。上表计算调用候选生成器的 collect、box_eval.source.ground_truth 和 box_eval.official。首次试算对旧融合器均值作严格边界检查时，浮点结果略过 800 触发断言，改为仅在检查时允许 1e−7 像素误差后重算。没有截断均值、修改候选或改动评分器。单模型与扩展分支的入口另用内存中的输出替代磁盘写入，验证图像顺序、元信息及候选数。相同来源的完全相同预测重复输入并按来源归组时，简单无重叠样例的融合分数和坐标保持一致。

以下命令从本目录执行。`$cpu` 为上述 Python，`$jpg` 为 JPG 根目录，`$previous` 和 `$night` 分别为前一轮完整设计和夜间实验的私有目录，`$out` 为新建的私有输出路径。命令只生成验证候选和框评分。运行前选择一个不存在的 `$out`，并保证其父目录存在。

```powershell
$source = @("$night/d_detail_8201/multi.json", "$night/d_detail_8202/multi.json", "$previous/rf/val.json")
& $cpu -I -B -X utf8 proposals.py --work $previous --root $jpg --split val --out $out --inputs $source --grid mask mask box --weights 1 1 1 --cut 0.065 --variant consensus --mask-shift -0.375
if ($LASTEXITCODE -ne 0) { throw "Proposal generation failed" }
@'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path('../sar_design_20261222').resolve()))
import box_eval
folder, root = map(Path, sys.argv[1:])
parsed = json.loads((folder/'boxes.json').read_bytes())
assert parsed['meta']['split'] == 'val' and not parsed['meta']['oracle']
gt, groups = box_eval.source.ground_truth(root/'annotations/train2017.json','val')
assert len(groups) == 552 and len(gt['annotations']) == 1912
assert set(parsed['data']) == set(map(str, groups))
rows = [dict(image_id=int(i), category_id=1, score=s, bbox=[x,y,u-x,v-y])
        for i, boxes in parsed['data'].items() for x,y,u,v,s in boxes]
assert len(rows) == parsed['meta']['boxes']
print(len(rows), box_eval.official(gt,rows)[0])
'@ | & $cpu -I -B -X utf8 - $out $jpg
```

复算单路时只传第一个输入并改用 `--grid mask --weights 1 --cut 0.020`。自研三路将最后一个输入替换为 d_local_8201/multi.json，并改用 `--grid mask mask mask --weights 1 1 1 --cut 0.020`。各变体使用独立的输出位置。候选文件保持既有 boxes.json 格式，可以直接交给夜间的 [ship_head.py](../sar_night_20261223/ship_head.py) 与 [boundary.py](../sar_night_20261223/boundary.py) 验证分支。锁定方案以后的其他划分需要相应推理和核验入口，本节没有执行。

候选源码 SHA256 为 `e8c261894591d007aa6175f4eb171c09a944e21a5585d1ebe66d21f37340fbf0`。框评估源码 SHA256 为 `9e79927f8cfffd63fad9ee65240fb546517156af4e493f500145be2929eb6922`。
