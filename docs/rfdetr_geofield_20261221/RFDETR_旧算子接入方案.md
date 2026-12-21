# 给 RF-DETR Seg Nano 接入已有 SAR 算子

**首选方案是把 GeoField 的局部形状分支放在分割头第 4 个空间块输出之后，原有 1×1 空间投影之前。** 保留像素中心对齐训练和原图上的 NORA。先验证这一处改动，再决定是否引入第二个算子。

2026 年 12 月 21 日。这里区分以往 Mask2Former 研究、这次完成的分割头合成测试和待做的 RF-DETR 真实验证。没有更改原模型、加载历史权重或重跑数据集。

## 1　位置与职责

```mermaid
flowchart TD
    A["SAR 图像"] --> B["RF-DETR 主干与特征投影"]
    B --> C["分割头上采样及空间块 1 至 3"]
    C --> D["空间块 4"]
    D --> E["新接入 GeoField 形状分支"]
    E --> F["原 1×1 空间投影"]
    B --> G["Transformer 解码器查询"]
    G --> H["原查询投影"]
    G --> J["检测框与置信度"]
    F --> I["空间特征与查询做通道点积"]
    H --> I
    I --> K["原图网格掩膜与概率"]
    J --> L["NORA 独立选择增删位置"]
    K --> L
    A --> L
    L --> M["最终实例掩膜"]
    style E fill:#d7f4ed,stroke:#007365,color:#064b41,stroke-width:2px
```

图示只画最终预测。训练标签的中心对齐发生在数据增强中，不属于推理图。前三层辅助掩膜读取各自的空间块输出，编码器候选用 `skip_blocks=True`，二者均不调用新算子。冻结原模型且输入相同时，这个位置能单独观察最终掩膜变化。如果联合训练，匹配与共享参数的梯度仍可能改变。

| 原有工作 | 值得尝试的位置 | 研究问题与优先级 |
|---|---|---|
| **GeoField 形状分支** | `segmentation_head.blocks[-1]` 的原始块之后，`spatial_features_proj` 之前 | 第一优先。核权重随局部内容变化，能否比均匀混合或全图共用一个核更好地保留细长轮廓 |
| **GeoKernel** | 查询和空间特征点积生成掩膜 logit 后，恢复到原图及阈值化之前 | 第二优先。用每条查询预测的朝向和椭圆先验修正响应，先检验短轴、非椭圆和相邻船的误差 |
| PSConv | 分割头上采样后的局部空间块，可以单独替换末块的深度卷积或做零门控残差 | 存在可检验的非刚性边界误差时再试。旧学位工作是形态偏移与注意力的组合，不能直接用同名卷积替代 |
| TEM、LIE | 分割头上采样之前，用单独旁路融合低层纹理和强度线索 | 当界面在低分辨率特征中已经消失时优先考虑。必须为分辨率、通道和坐标做适配 |
| SFEM | 替换某个空间块的通道混合或卷积路径 | 轻量化分支。原空间块已有深度卷积，是否省时应实测，另做精度、内存和延迟对照 |
| ROH 与 NORA | 原掩膜 logit 插值到原图后，按原分数确定候选，再做边界写回 | 保留现有末端作用。GeoField 改变特征，ROH 看到的概率、候选支持和可编辑像素也会变化 |

### 为什么选这里

令 E 是最后一个空间块的输出，q 是投影后的某条查询向量。对每个位置 u，局部核权重在邻域内归一化。形状门 s 按位置、通道调节混合结果。下式中的 W 表示原空间投影，含其偏置。

$$ E'_u=E_u+\gamma_s\,s_u\odot\sum_{\delta\in\Omega}w_{u,\delta}E_{u+\delta},\qquad z_{i,u}=q_i^\top W(E'_u)+b $$

投影前每张图只需处理一幅共享特征，查询向量仍按原始方式参与点积。原 GeoField 已经包含残差加法，外部再加一次 E 会使初始输出变成两倍。适配器把形状门初始化为 0，接入瞬间等价于原模型。

选择这个位置有两个实际原因。一是复用原来 Mask2Former 在读出掩膜前处理高分辨率特征的思路。二是 RF-DETR 的空间投影被多层共用，直接替换投影会同时干预早期辅助输出和编码器读出。把新算子放在最后一个空间块里面，可以限制直接影响范围。

**尺度限制。** 项目评估输入为 576×576，掩膜特征为 144×144。恢复到 800×800 后，相邻特征中心约隔 5.56 个原图像素，5×5 邻域的最外侧中心约隔 22.2 个原图像素。它可能帮助船体连贯性，也可能混入岸线或邻船。先把 5×5 作为复用配置，预定 3×3 为尺寸敏感性对照。它不负责直接逐格修补原图，仍需保留 NORA 的独立检验。

## 2　为什么先试 GeoField

以下是已完成的 PSeg-SSDD、Mask2Former-R50 旧记录。每行按编号 0、1、2 摘取 8,352 步末次评估。训练集为 train.json，test.json 参与了验证。旧记录用于筛选方向，不能视为 RF-DETR 或新盲测结果。

| 旧配置 | 三个编号的掩膜 AP | 平均 AP | 三个编号的 AP75 | 平均 AP75 |
|---|---|---:|---|---:|
| R0 旁路 | 53.4 / 52.0 / 51.8 | 52.40 | 63.7 / 61.6 / 61.6 | 62.30 |
| R1 容量对照 | 52.8 / 53.7 / 51.2 | 52.57 | 63.4 / 65.9 / 61.6 | 63.63 |
| R3 形状模式 | 53.3 / 53.3 / 52.5 | 53.03 | 65.4 / 65.3 / 62.0 | 64.23 |

R3 相对 R0 的 AP75 平均高 1.93 点，相对 R1 只高 0.60 点，逐次差为 +2.0、−0.6、+0.4。不能据此把全部收益归于空间变化核。单编号 0 的 R5 完整版本为 53.1 AP、64.1 AP75，均低于同编号 R3。GeoKernel 的历史八轮试验相对等参盲对照，APm 从 41.7 提高到 43.7，总 AP 从 30.1 降到 27.8。现有记录支持先做单个算子的受控试验。

复核入口为两盘总账的 GeoField 与几何增强记录，原始目录标识是 `gf_engage_b4/gf_r{0,1,3}_pseg`、`gf_seed/gf_r{0,1,3}_pseg_s{1,2}`。历史配置与新适配器分开编号。

## 3　可直接复用的接入代码

只在已经载入原始权重的底层 LWDETR 实例上操作。下例的 detector 指有 `segmentation_head` 属性的底层模型。仓库根目录需位于 Python 导入路径，适配器复用仓库现有的 `carrier/geofield_op.py`。

```python
from docs.rfdetr_geofield_20261221.rf_geofield import attach_geofield

detector.requires_grad_(False)
op = attach_geofield(detector.segmentation_head, mode="local", kernel=5)
params = [p for p in op.parameters() if p.requires_grad]
assert sum(p.numel() for p in params) == 22306  # C=256
```

[适配器](rf_geofield.py) 将原末块与 GeoField 包成一个顺序模块。先加载原权重再包裹，然后构造优化器、EMA 和分布式封装。恢复新结构时要先用相同模式构图，再严格加载新状态。适配后末块的权重名称包含 `original`，不要对旧权重直接宽松加载。不要在推理导出或编译后再插入。

保持基础模型参数冻结时还要固定其归一化统计、随机增强以外的随机层及候选生成规则。若训练需要调用 `sparse_forward`，请核对上层模型的训练标志和实际查询组数。不能简单给整网设为 eval 后假设仍走原稀疏监督路径。

| 新配置 | 操作 | 新增可训练参数 | 回答的问题 |
|---|---|---:|---|
| 不插入 | 完整保留原模型 | 0 | 额外训练和总收益 |
| `uniform` | 5×5 均匀核及可学习显著性门 | 21,969 | 普通平滑和门控能解释多少 |
| `image` | 同一图内共享一个学习核，保留局部显著性门 | 22,306 | 在相同可训练参数下，逐位置核是否必要 |
| `local` | 每位置预测核权重，保留局部显著性门 | 22,306 | 主验证方案 |

三个新配置各注册 27,058 个参数。原版 shape 或 capacity 把坐标清零后仍经过带偏置的网络，若位置门可训练，仍可能加入通道常量。适配器把该门锁在 0，并冻结未用分支。`image` 在核基组合前对各位置系数求空间均值再广播。这是新增的强对照，与原有 R1 不同。参数相同不保证计算代价完全相同。

## 4　接口实测与尚未完成的验证

本次在 CPU、FP32、PyTorch 2.2.2 上直接使用项目的 GeoField 和上游 RF-DETR 1.12.0 的分割头定义。当前解释器没有安装完整 rfdetr 包，隔离了上游 segmentation.py 前 435 行的类和依赖，省略未用的采样辅助函数导入。输入为随机张量，没有调用检测器权重或数据集。[检查代码](check_head.py) · [实测 JSON](synthetic_checks.json)

- 项目形状下，B=1、4 个空间块、C=256、164 条查询，掩膜输出为 1×164×144×144。新门为零时与原输出最大绝对差为 0。
- 训练稀疏接口返回 1×256×144×144 的空间特征、1×2132×256 的查询特征和标量偏置，2,132 来自 164×13 个分组查询。此项只验证张量接口。
- 小尺寸非方形输入上，三种配置的首步门梯度均非零。门更新后，局部模式的核基梯度范数为 0.02068，前三个辅助掩膜和编码器旁路保持原样，最终掩膜响应发生变化。通过严格保存格式回载、重复插入拒绝和稀疏因子重建检查。
- 导出前向与常规前向按绝对及相对容差各 1e−5 检查通过，三组最大绝对差约 1.91×10⁻⁵。未生成 ONNX 或 TensorRT 文件，未检验 GPU、混合精度、完整训练器或端侧吞吐。

在装有 RF-DETR 1.12.0 的兼容环境，从仓库根目录运行 `python -m docs.rfdetr_geofield_20261221.check_head` 可使用已安装的分割头复查。合成数值只说明图能连通，并不预测 AP 变化。

## 5　下一轮真实实验怎么安排

**第一阶段先关掉 NORA。** 从同一已完成的中心对齐 5202 检查点出发，冻结原有网络，按相同 FIT 数据、训练步数、采样次序、学习率日程和监督点口径比较 uniform、image、local，未插入模型另列。加一个同预算只微调原末块的对照，检查额外更新是否足以解释收益。先验证能原样回放 56.07176 AP。记录实际训练参数、每图时延和显存。

**第二阶段再开 NORA。** 对原模型和 local 分别保留未精修与同冻结头精修两格。先比较固定 ROH 迁移，再用相同的 FIT109、点头种子和 200 步各自适配，避免把新特征与旧点头失配误判成结构失败。比较两行精修增量之差，检查互补或重复补偿。基准来自同一组 5202 对齐实验。

| HRSID DEV705 | 原掩膜 AP | NORA 自然计数 AP |
|---|---:|---:|
| 原中心对齐 5202 | 56.072 | 56.865 |
| 中心对齐 + local | 待实测 | 待实测 |

**判读。** 主要看全部 1,782 条原标注下的掩膜 AP、AP75 和相同实例的连续 IoU。同步报告 APs、APl、AP90、窄船短轴分组、近岸及密集目标的误分漏分、拓扑变化和编辑量。若 local 仅优于旁路，却未优于 image 或 uniform，就不能把改善归给逐位置核。用第二个检测器种子与独立来源复验。正式联合训练还可能通过匹配与共享梯度改变检测框和排序，应重新检查候选身份。

GeoKernel 的改动在每个查询自己的响应图上。训练时上游匹配器按点采样，损失函数再处理匹配后的掩膜。若采用此路线，需要同步适配匹配成本、掩膜损失、推理和导出，单改推理只能叫后处理对照。

## 核验入口

- RF-DETR 1.12.0 固定版本的 [模型配置](https://github.com/roboflow/rf-detr/blob/639eac4555ceb89ef399ccda3fde716bbcfe34cb/src/rfdetr/config.py)、[分割头](https://github.com/roboflow/rf-detr/blob/639eac4555ceb89ef399ccda3fde716bbcfe34cb/src/rfdetr/models/heads/segmentation.py)、[调用路径](https://github.com/roboflow/rf-detr/blob/639eac4555ceb89ef399ccda3fde716bbcfe34cb/src/rfdetr/models/lwdetr.py)、[匹配器](https://github.com/roboflow/rf-detr/blob/639eac4555ceb89ef399ccda3fde716bbcfe34cb/src/rfdetr/models/matcher.py) 与 [损失函数](https://github.com/roboflow/rf-detr/blob/639eac4555ceb89ef399ccda3fde716bbcfe34cb/src/rfdetr/models/criterion.py)。默认 Nano 配置与本项目覆盖后的 576 输入、164 查询不同。
- 项目原有 [GeoField](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/6a1856e9d95d760b04efceff90eace287d0f9d35/carrier/geofield_op.py)、[Mask2Former 接入点](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/6a1856e9d95d760b04efceff90eace287d0f9d35/carrier/geofield_m2f_head.py)、[GeoKernel](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/6a1856e9d95d760b04efceff90eace287d0f9d35/carrier/geokernel_m2f_head.py)、[两盘研究总账](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/6a1856e9d95d760b04efceff90eace287d0f9d35/docs/experiment_atlas_20261221/SAR_项目与贡献总结.md)。
- [5202 共监督与精修对照](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/6a1856e9d95d760b04efceff90eace287d0f9d35/research_round_20260925_global/RFDETR_CENTER5202_DEV705_MATCHED_RESULT_20261120.md) · [NORA 原理、代码与实验](https://github.com/bingzhi495-creator/SAR-SEAL-research/blob/6a1856e9d95d760b04efceff90eace287d0f9d35/docs/nora_explained_20261221/NORA_算法与实验详解.md)。
