# 短孔径 RD 脉冲上的 Mamba 小实验

Mamba 是用于有顺序数据的可训练状态空间层。本试验用同一候选、同一 64 个实测距压复数脉冲评估顺序建模。验证的是 RD 分支的时间上下文有无价值。既有聚焦与 RD 之间的斜距亮度对应分别保留，卷积和状态空间均不接收后日聚焦图。参考车载雷达按物理采样轴分开扫描的先例，采用沿真正的脉冲时间扫描。[SSMRadNet 原文](https://openaccess.thecvf.com/content/WACV2026/papers/Sen_SSMRadNet__A_Sample-wise_State-Space_Framework_for_Efficient_and_Ultra-Light_WACV_2026_paper.pdf) · [Mamba 原文](https://arxiv.org/abs/2312.00752)

沿固定候选的迁移校正轨迹读取两个极化。每两个连续脉冲为一项，得到 32 项，每极化三项量：中央三轨迹相对六根边轨迹的对数强度、中央三轨迹的相邻脉冲归一复相关实部及虚部。按窗原顺序或由独立固定随机数生成的逐候选乱序送入状态空间层。随机对照保留每对脉冲内部两点的时间关系和值集合。使用官方 Transformers 的 Mamba v1 CPU 逐步版随机初始化，隐藏 8、状态 4、层数 1。轻量一维卷积按相近参数量比较。两者都用均值和最大值汇聚、结合相同原分、以下降限幅 2.5 重新评分。输出层初始扣分 0.05。

训练沿用七月 24 日空间训练锚点、同一三固定种子、原七月工作点保护损失、160 步全批训练，每个分支在相同早日覆盖内拟合。两次七月空间校准按原规则锁点，晚日统一原基准阈也逐项计算。几何选择、完整两极化及等宽远带可测掩膜、回退规则、晚日 30,606 个候选、200 m 匹配沿用已固定的斜距与频谱方案。7 月 19 日保留原分。整景目标仍同时检查查准、召回与面积限制。三个正式确认保持未评分。单次全场 CPU 运行计时仅为本机小预算比较。


## 复现

沿用[斜距和谱实验](../west_range_doppler_joint/PROTOCOL_ZH.md)的固定候选以及普通几何准备，另需 PyTorch 2.2.2、Transformers 4.48.3。若 Transformers 装在独立目录，可给 `pulse_model.py` 传 `--deps DEPENDENCIES`。先复现斜距与谱的三份特征和汇总，时间序列分支逐日核对同一覆盖和原候选。

```sh
python pulse_input.py DATA 20200724
python pulse_input.py DATA 20200824
python pulse_input.py DATA 20200910
python pulse_model.py calibrate DATA
python pulse_model.py evaluate DATA
python ../west_range_doppler_joint/compare_locked.py DATA --study west_pulse_mamba
```

