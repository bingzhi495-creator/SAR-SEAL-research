# 复核与单图推理

沿用[上一轮数据、初始化与运行环境](../sar_hull_20261224/REPRODUCE.md)。源图为 [HRSID JPG](https://github.com/chaozhong2010/HRSID)。主模型沿用[效率研究的预训练和原始分支](../sar_efficiency_20261223/REPRODUCE.md)。推理用 PyTorch 2.10，历史评分用 Python 3.8 与 pycocotools 2.0.7。运行时使用 Python -I -B -X utf8，保留断言。公开仓库不提供原始数据、预测或权重。不要覆盖研究归档，重训后须用新的计算记录重新建立依赖指纹。

## 单图入口

以下示例中 NIGHT 包含基础检测和掩膜权重，BANK 包含深层检测器，QUERY 为候选查询权重目录，HULL 包含 wide 和 longmask。所有路径均由本地环境指定。只接受 800×800 SAR 灰度图。输出为原图坐标下 COCO 实例掩膜及置信度。

```powershell
& $env:SAR_PYTHON -I -B -X utf8 docs/sar_priority_20261224/infer.py --night $env:NIGHT --bank $env:BANK --model $env:QUERY --cache $env:HULL --variant extra --image $env:INPUT_GRAY --out $env:NEW_RESULT
```

[入口](infer.py)默认运行增加整图尺度的 extra。ref 为上轮原模型，filtered 为追加联合抑制，full 再增加大船补全，speed 和 native 分别为单路全视角和单路原尺度，overlap 仅做重叠抑制。单图入口已在一张含大船的验证图上通过端到端运行。另见[抽样一致性](results/online_check.json)。

## 评估顺序

1. [views.py](views.py) 用上一轮训练权重和 JPG 名单运行整图 256、320 两个尺度，四旋转。按 val 0 和 test 0、1、2 存储。原 384、512 分支由上一轮 vval、vtest、r1 和 r2 提供。融合不读标签。沿用长边至少 110、框面积至少 5500、前 16 框及原掩膜解码。两组独立生成候选，再用相同 0.60 掩膜 IoU 去重，每图最多 100 个结果。
2. [study.py](study.py) 在验证集用 1 至 4 依次运行，重放同一份固定主路。验证集使用既有折外校准，测试和在线推理使用既有完整验证拟合校准。阶段二与三的候选规则在验证样本上开发，曾试过小缺口填充、小面积扩边等策略。验证指标用于筛选，不能当作独立测量。
3. [freeze.py](freeze.py) 绑定各阶段和源文件后，[score.py](score.py) 按组重算原方案，对照上一轮逐图结果，并评价各变体。固定样本分组以文件名前缀为准。首轮单纯增加尺度和无面积校准的联合抑制只列第一组。第一次测试失利后保留全部记录。
4. [追加计划](FOLLOWUP.md)规定第二轮固定采用 extra，后续用 [followup.py](followup.py) 在相同验证集依序选择。再运行 [replicate.py](replicate.py) 复核三组，确认上一轮首组 extra 和 ref 指纹一致。所有阶段按各自独立权重评分，不合并预测。
5. [paired.py](paired.py) 每组计算相同来源的配对重采样。[summary.py](summary.py) 分别求各组 AP 差再在每次重采样中平均，报告百分位区间，并计算额外尺度的 AP 大区间。按 136 个前缀配对抽样 1500 次，去掉 1 个不含大目标的抽样。[matched.py](matched.py) 在各组近岸基准检出数量下统计最低虚警，以 score ≥ 0.30 和 IoU ≥ 0.50 匹配 ref、extra、filtered、full 和 speed 共同检出的实例；根据同一批实例的真实前景和预测前景分别计算配对缺失和外溢。这个诊断不提供测试集部署阈值。
6. [predictor.py](predictor.py) 对第二轮传入首轮配置指纹和追加配置指纹，四种模型在同图轮换顺序。[extra_speed.py](extra_speed.py) 另测原模型与新增尺度，前后次序交替。[online_check.py](online_check.py) 从源预测中取首图、最密集候选图、大面积预测图及增加候选最多图，有目的地核对分数、掩膜顺序、RLE。只验证这四图，不能保证所有图逐位一致。
