# 实测 RD 自监督训练与对照

2026-12-01 · 执行完成 · 单次 Sentinel-1C 采集的留出距离块 · 船舶检测更新数 0。

在同一次公开 Maya4 采集的三块复数距压上生成 84 个局部 RD 图块训练，保留整个距离块 80 的 28 个图块。每个留出图块使用三个预定掩膜，共评分 84 个带遮挡图块，合计 43,008 次遮挡格误差。慢时间窗有重叠，格数及窗数均不代表独立采集。输入幅度标度由训练块估计，队列及掩膜方案见[预案](PROTOCOL_ZH.md)。 [Maya4 数据论文](https://elib.dlr.de/227503/) · [公开数据入口](https://huggingface.co/buckets/ESA-philab/Maya4)

在 PyTorch 2.2.2 CPU 上训练随机初始化的轻型卷积网络，编码器与解码器采用 U-Net 式跨层连接，输出预测稳健插值的残差。20,265 个参数，40 次 AdamW 更新，批量 8，种子 17。前十步和末十步批平均 L1 分别为 4.984 dB 和 4.419 dB。任务受 CV 遮挡恢复训练思路启发。 [U-Net](https://arxiv.org/abs/1505.04597) · [基于遮挡的视觉自监督](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html)

| 方法 | 留出 MAE，dB | 留出 RMSE，dB |
| --- | ---: | ---: |
| 两侧边缘线性插值 | 5.266 | 6.897 |
| 每侧四格取中位数后插值 | 5.093 | 6.534 |
| 同距列可见频格中位数 | 7.071 | 8.636 |
| U-Net 式网络训练前 | 5.093 | 6.534 |
| U-Net 式网络 40 步 | 4.442 | 5.939 |
| 训练块逐频格中位数谱形 + 留出可见格距离列偏移 | 4.431 | 5.848 |

CNN 的 MAE 比预定的稳健插值低 0.651 dB。事后加入的频率统计对照在训练块拟合频率谱形，再按留出图块各距离列的可见频格对齐幅度。该对照的总体 MAE 和 RMSE 均略低于 CNN。CNN 的 MAE 在频格起点 8、48 优于此对照，在起点 28 较差。短步数结果支持 RD 训练入口和目标函数已跑通，模型超越频率先验或对船舶检出有增益仍未证实。

本地检查通过已知单音的频域轴向、遮挡区域大小、任意替换隐藏目标不会影响模型输入。独立进程重跑，除计时外所有汇总结果完全一致。 [程序](train_masked_rd.py) · [检查](test_masked_rd.py) · [汇总 JSON](result.json)

复跑需先按 [Maya4 试点说明](../../sar_rd_pilot_20261130/maya4/ACTUAL.md) 取得公开 RC 分块和解码脚本。在本目录运行：

```powershell
python test_masked_rd.py
python train_masked_rd.py --pilot-dir ../../sar_rd_pilot_20261130/maya4 --out result.json
```

如需在本机保存小网络权重，可加 `--weights-local masked_rd_local.pt`。原始回波和权重留在本机。
