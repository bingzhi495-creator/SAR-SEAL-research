# 同链 300 等效轮下的 SAR→RD 蒸馏预热对照

ESA OpenSAR Insight 的 Sentinel-1 距压慢时间 YOLO26n-Pose 学生为 300 轮。发布代码在前 30 轮按轮线性提升特征蒸馏损失权重，第 30 轮达到完整系数。优化器学习率另有余弦配置。这里检验这一项日程对本项目斜距 × 方位多普勒学生的影响。现有固定系数学生用同址或错配教师。新两臂沿用同一批数据、初始化、冻结教师和随机批次，仅替换前 30 等效轮的特征损失系数。两种输入轴及训练任务分别报告。 [ESA 官方模型卡](https://huggingface.co/opensar-insight/vessel-detection-model#model-description) · [作者固定配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/config.yaml#L82-L95) · [权重更新实现](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/small_model/utilities/kd_utilities.py#L506-L528) · [固定系数对照](../native_rd_range_feature_distillation/PROTOCOL_ZH.md)

- 重用五次拟合母采集的 93 艘船和 44 个明确非船。以逐母采集留一得到折外阈值，先写锁再评分四个历史留出母采集的 119 艘船和 37 个明确非船。阈值沿用先达到至少 75／93 艘、再选最佳查准的规则。对各方法同时报告冻结计数及事后同检 96 艘的明确非船数。后者是排序诊断。
- 两臂共用批量 24、三种子 11／29／47、2,949 参数 CNN、固定的类平衡采样和 300 等效轮。完整拟合每臂每种子 1,713 次实际更新、41,112 个样本槽位。教师每折每种子 180 步，做出同址斜距描述及同母采集同类错配描述。两臂共同使用原余弦学习率 0.002→0.00002、同一 AdamW 和相同权重衰减。
- 对每折的 N 个拟合对象，宏观第 e 个等效轮的更新边界为 ceil(eN／24)。预热轮按左侧首个覆盖当前更新的边界定义。第一轮系数为 0.25／30，第 30 轮达到 0.25，随后恒定。固定 0.25 的结果从已核验同配方记录读取，另复算固定功率护带以逐项核对相同评估。独立复跑锁和匿名结果。不保存权重、对象预测或原始数据。
- 将预热视为有用需要在同检 96 艘时优于同址固定系数、同预算错配预热和固定护带，并且冻结点满足工程查准与召回的对象窗准则。旧历史留出结果已公开，改动及检验限定为回顾性开发。整域面积误报、正式独立验收均未评分。
