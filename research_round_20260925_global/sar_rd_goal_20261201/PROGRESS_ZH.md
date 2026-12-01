# 工程目标进度

2026-12-01。目标进行中，尚无通过验证并锁定的 RD 工程工作点。最终测试检测评分保持封存。工程资料与边界见[验收目标](GOAL_ZH.md)、[工程来源](ENGINEERING_ZH.md)、[公开专家基准的覆盖与角色核验](OPEN_SAR_REFERENCE_ZH.md)。

**搜索暴露。** 按各独立航过分组，把公开 XML 投影到 EPSG:6933 后取四角多边形并集。训练、验证、测试地理足迹分别约 37,220.74、4,511.88、15,051.65 km²。使用 Natural Earth 1:1,000 万陆地矢量初筛后分别约为 25,167.73、2,911.57、13,107.60 km²。这里的制图比例尺不表示 10 米精度。尚需核对实际已搜索的有效 RC 图域、近岸误差与无法判定的位置，才可将其中相应部分用作工程虚警分母。[面积核算](footprints.json) · [Natural Earth 数据](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/)

**配对迁移。** 已从固定发布版本取得真实 VH 复数 SLC、同编号 VH 距压和双域位置。以已训练的 SSDD Faster R-CNN 骨干在真实聚焦图上提取教师表示，用同一目标 RC 时距先验取固定 128×48 输入并计算 RD。船和明确非船都要求上游类别和 HIGH 标识。排除不完整边缘及同采集重复中心。训练 205 个候选（106 船 / 99 非船），独立验证 169 个候选（39 船 / 130 非船），各含 2 个采集。每种配方种子 17、150 步、批量 32。AUC / 平均精确率分别为 RD 分类 0.5120 / 0.2505、真实配对教师 0.5199 / 0.2548、同采集同类别错配 0.5213 / 0.2541。固定一轮未观察到超越错配的稳定优势。此工作点依赖已知候选位置，未测全搜索性能。 [预案](PAIR_PROTOCOL_ZH.md) · [实测](paired_teacher_pilot.json) · [训练代码](paired_teacher.py)

**完整验证裁片。** 首轮按同一规则全扫 311 幅，达到 34/42 个高置信 RC 支持框条件命中时，SAR 特征模型报 2,214 个候选，COCO 特征模型报 3,037 个。SAR 模型中有 1,986 个候选未判明，86 个候选仅与明确非船支持框关联，对应 67 个独立非船对象。追加困难非船微调后需要 4,982 个候选，未判明数增加到 4,757，关联的独立非船减少到 55。此次比较说明在当前配方下，削减一类已知非船告警并没有降低整体复核量。上述命中只基于已给出的 RC 慢时间–距离支持范围，高置信目标子集的条件召回不足以验收工程目标。 [全扫实测](weak_ranking/ACTUAL_ZH.md)

**复现。** 安装 NumPy、PyTorch、TorchVision、scikit-learn、tifffile、zstandard、requests，面积脚本另需 pyproj、shapely、pyshp。用公开获取脚本在本地取得指定版本的 RC 与 SLC，构建训练与验证上游事件索引。上游非船及船标签的完整获取说明见参考核验。下一命令使用上轮本地验证选出的成像教师权重，按首轮保存的裁片编号再次生成三个训练条件。图像和权重留本机。
```text
python paired_teacher.py --intake intake_local --focused slc_local --event-map engineering_local/train_val_event_map.json --teacher PATH_TO_SSDD_TEACHER --repeat-manifest paired_teacher_pilot.json --out repeat.json
```
