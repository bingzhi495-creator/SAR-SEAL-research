# 方法章节核查索引

本章以 HRSID 的 half_trim 为主，文中符号为便于表达而统一，阈值与经验系数均取自运行实现。原始设计、训练目标、预测组装和推理控制分开核对。

| 章节内容 | 一手实现与记录 | 核查要点 |
|---|---|---|
| 分支与参数 | [模型定义](../sar_efficiency_20261223/network.py) · [大船权重加载](../sar_priority_20261224/views.py) · [参数对照](../sar_architecture_20261224/CODE_MAP.md) | 单主路 50.83 M，大船增加 50.64 M。两路的两个残差骨干组互不共享。 |
| 纹理、尺度门控和检测损失 | [尺度门控](../sar_design_20261222/scale_net.py#L17-L60) · [目标与损失](../sar_design_20261222/det_cnn.py#L128-L181) | 门控导数是局部代数推导。通路权重下界不等于梯度下界。 |
| 邻域回归与整图投票 | [邻域回归](../sar_efficiency_20261223/fast_detector.py#L37-L65) · [跨视图](../sar_design_20261222/det_cnn_predict.py#L64-L113) | 坐标加权最小二乘解释只在权重固定时成立。视图均分分母含未命中视图。 |
| 查询评分 | [几何输入](../sar_rebuild_20261223/query_data.py#L21-L73) · [评分网络](../sar_rebuild_20261223/query_net.py#L14-L98) | 三个评分概率平均，邻框键与值的维度为 16 和 32。 |
| 双格标签、解码与损失 | [标签](../sar_design_20261222/crops.py) · [双格](../sar_design_20261222/phase.py) · [方向平均](../sar_night_20261223/ship_head.py#L15-L50) | 顶点格为整数顶点填充。iso 在方向维求均值，保留通道数。 |
| 原图边界校正 | [先验](../sar_design_20261222/native.py#L47-L49) · [法向位移](../sar_night_20261223/boundary.py#L31-L148) | Hellinger 恒等式为归一化分布下的理想形式，原代码使用二值边缘标签和稳定项。 |
| 主分、轮廓与校准 | [主解码](../sar_design_20261222/refined.py#L39-L106) · [查询合分](../sar_efficiency_20261223/ranking.py#L48-L78) · [校准](../sar_rebuild_20261223/online.py#L21-L33) · [原系数](../sar_efficiency_20261223/results/plan.json) | half_trim 使用 dual2 对应的 plain 轮廓与校准参数。校准前乘积分数有可证明的上界。 |
| 船体完整性训练 | [检测采样](../sar_hull_20261224/detector.py) · [分割目标](../sar_hull_20261224/completion.py) · [训练记录](../sar_hull_20261224/results/training.json) | 训练大船标注按面积，长框按长边，两个采样池可重叠。 |
| 大船分支融合 | [解码](../sar_hull_20261224/vessels.py#L25-L42) · [竞争](../sar_hull_20261224/fusion.py#L14-L53) · [调用](../sar_priority_20261224/route.py#L12-L19) | 合入两组尺度，使用 0.28 阈值主掩膜。当前配置关闭额外岸线规则与补全。 |
| 算力分配 | [执行入口](../sar_light_20261224/engine.py) · [纹理规则](../sar_light_20261224/switch.py) · [验证选择](../sar_light_20261224/results/gate.json) | 自适应版以原始八位灰度计算阈值，和强度归一化后的网络输入有不同数值范围。 |

以上均为既有代码或结果的核对，无新增训练。引用与文献检索由论文主文统一管理。本文对设计动机的解释不构成每一项均有独立增益的证明。
