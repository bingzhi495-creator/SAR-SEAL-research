> 历史处理分支采用无偏置对数、最近邻插值和未量化的分贝值。下文仅记录该分支，正式源码参数复算见上级目录。

# 同期丹麦聚焦 SAR 单模型对照

在 2024 年 4 月 3 日丹麦历史观测的中间 GRD 切片（绝对轨道 053265，原始产品时间中点所在的切片）上，用 xView3 竞赛第二名作者发布的单个 ResNet34 U-Net 检验民船中心定位。该观测晚于 2021 年竞赛和权重发布。沿用早先选定的整幅切片和同地同刻 30 秒双侧广播主参考，60 秒双侧广播作为敏感性分析。只计算能够播报并满足筛选规则的历史民船召回；未匹配物体的实际类别保留为待定。[作者模型](https://github.com/selimsef/xview3_solution/tree/558c15a979f889851b86a797518268944866e820) · [公开竞赛权重](https://github.com/selimsef/xview3_solution/releases/tag/weights)

1. 取作者指定的双通道 ResNet34 单模型，官方文件 `val_only_TimmUnet_resnet34_77_xview`。作者从竞赛验证分区训练；固定场景清单共 50 景，按代码的折 77 选择，其中 45 景用于拟合，5 景内部留出。入模的两通道依次为 VV、VH 的 Sigma0 分贝图。该模型没有外部海图输入，没有丹麦训练阶段。[训练命令和图单](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/train_all.sh) · [场景切分代码](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/training/val_dataset.py)
2. 从同一公开卫星产品恢复 VV 和 VH 观测、定标及噪声表。按竞赛白皮书读取精轨、去边界与热噪声、定标 Sigma0、采用 SRTM 1 秒高程和 20 米地形校正、取分贝、重投影至 10 米 UTM 网格、存半精度。地形校正和 UTM 重投影插值的细项未见白皮书规定，本次分别使用双线性与 GDAL 默认最近邻。由切片中心经度指定 UTM 33N。独立观测年份不同，处理软件版本与原始比赛产品的一致性需分项说明。[xView3 白皮书附录 C](https://iuu.xview.us/xview3_dataset_whitepaper.pdf#page=8) · [同源 Sentinel‑1 GRD](https://registry.opendata.aws/sentinel-1/)
3. 沿用作者数值预处理：有效值按（分贝 + 40）÷ 15，缺失值设为 0。维持原 3,584 像元、重叠 704 像元的整幅扫描，采用 FP16 和 180°旋转双向推理。中心强度严格大于 100 后做一次十字膨胀，对八连通分量取重心。分量中超过 8 个像元的船舶通道强度大于 100，或该通道均值大于 90，即判为船。分别报告全部物体中心和作者判为船的中心；后者作为船舶检测的主结果。[作者推理](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/inference/run_inference.py) · [连通分量规则](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/inference/postprocessing.py) · [最终类别规则](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/predict_test_single.py)
4. 检测中心转换到地面后，与广播参考作 200 米一对一关联。沿用项目按分值先后、取最近未用参考的规则。该单模型提交中的 confidence 为常数，使用连通分量平均中心强度规定处理顺序。分开汇总命中、重复响应和身份待定的未匹配中心。船舶检出率、误警密度和分割能力在原生 RD 上仍需另测。
