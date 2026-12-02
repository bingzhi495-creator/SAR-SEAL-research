# 冻结视觉特征的 SAR 与原生 RD 对应检验

实测配对来自相同卫星采集和公开单对象级裁片。SAR 的 64×64 为聚焦二维表面坐标。RD 的 64×64 为原生斜距×多普勒的降采样功率图。两个数组各边的长度相同，轴的意义不同。第一轮在冻结预训练特征上检查对应，避免将地面像元与同索引的多普勒像元直接对齐。[已有物理距离带对应](../native_rd_band_alignment/RESULT_ZH.md) · [来源与跨域适用性](../rd_modern_teacher_evidence/REVIEW_ZH.md)

固定五个早日原 298 个匹配，其中 293 个有完整的同日、同子波束、同类别、相隔至少 2.1 km 的无自配对照；拟合只用这 293 个，真配对和一对一换配对照使用同样对象。两七月旧校准 79 不参与新拟合。7 月 24 日、8 月 24 日、9 月 10 日的 154 对为既有开发范围，逐日保留。额外报告与训练和旧校准的目标中心间隔至少 2.1 km 的子域，母景足迹不是全独立。另按源端真类别构建错配，错配只作为训练和评估控制，身份不输入模型。

实际教师使用匿名官方公开发布的 DINOv2 Small，以及可用时另报 2025 Perception Encoder Tiny。强制冻结，从灰度按图 1% 到 99% 分位裁剪的单通道值复制到三通道。不同预训练骨干采用各自已公开的输入归一。全部特征向量使用局部图块特征的平均。另算原输入固定亮度分位、均值、标准差和校正偏度作为低维对应控制。先用早年图拟合的岭映射从冻结 RD 向量预测 SAR 向量。正向配对、换配及不映射均保留。另用亮度回归残差再做一样的映射，判断检索提升是否依赖整体强弱。输入归一、源统计和岭系数不读取晚日。所有拟合在早期完成，无需大规模训练。

每个晚日查询给真 SAR 和事先固定的同类错配 SAR 二选一，报告余弦分差、胜率及每个日期分母，机会为 50%。在可见源结构中只对一个模态做真实对象区域遮挡与等面积远处对照。SAR 根据作者地面框遮像素，RD 根据作者的物体局部距离区间遮整个多普勒轴，形成距离带干预；没有可直接当作目标在原生二维 RD 位置的框。每次在原归一坐标下填入原图中位亮度，等面积单域控制保持。只有真实遮挡的退化明显超过等面积对照，同时能跨日高于同类错配，才把对应入选模型设计。二选一结果反映有标记配对的表示质量，尚未验证整海查准率、召回率或面积虚警。保持正式三次确认未评分。

在 DINOv2 还检验保留斜距顺序的读出。8×8 图块特征沿聚焦方位或原生多普勒轴平均，留下 8 个按斜距排序的向量。用同一套早期线性变换预测对应斜距列，相同变换用于每一列。除整裁片全局均值外，固定比较已配对斜距、同类换配以及测试时把聚焦 SAR 斜距反转。反转不改对象或全局亮度，只用于检验排列增益。该读出不处理随运动变化的斜距位移。

## 最小复现入口

从[已有 OpenSAR 船和非船裁片准备入口](../REPRODUCIBILITY_ZH.md)生成同链普通工作区。下列路径 `DATA` 指普通实验目录，其中有两个公开裁片派生数组。`PROJECT` 指包含作者标签的研究目录。只在本轮三个开发日评价，正确对象和错配对象的逐行记录留在本地。

```sh
python matched_axis.py DATA PROJECT
python sources.py DINO_MODEL_DIR
python embedding.py DATA PROJECT dinov2 DINO_MODEL_DIR
python align.py DATA PROJECT dinov2
python embedding.py DATA PROJECT pe PE_MODEL_DIR
python align.py DATA PROJECT pe
```

DINOv2 使用 torch 2.2.2、transformers 4.48.3 和 NumPy 1.26.4。可把单独安装的 Transformers 路径通过 `--deps` 传给 `embedding.py`。Perception Encoder 使用[官方代码](https://github.com/facebookresearch/perception_models/tree/3e352cca660658d4b5c90f42a7808b11469e4c66)与[权重发布](https://huggingface.co/facebook/PE-Core-T16-384/tree/8b4722741a516c18e7d311f158f13c600fea6c78)。按 `pe_teacher.py` 的 `CODE` 列表保留文件原有相对目录，置于 `PE_MODEL_DIR/upstream`，权重放 `PE_MODEL_DIR`，额外依赖可装 `PE_MODEL_DIR/deps`。运行 `python pe_teacher.py PE_MODEL_DIR` 可做权重和尺寸的自检。权重与作者模型源文件从原始入口取得。[PE 参数和依赖版本](../rd_modern_teacher_evidence/PE_SMOKE.json)

独立复核用不同的岭方程实现逐对复算余弦，DINOv2 的 216 项和 Perception Encoder 的 128 项统计，分母、胜数和平局均一致，最大均值差为 8.99×10⁻¹⁵ 与 1.83×10⁻¹⁵。[独立聚合复算](independent_check.json)

