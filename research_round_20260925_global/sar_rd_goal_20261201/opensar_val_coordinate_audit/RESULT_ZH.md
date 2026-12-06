# OpenSAR Insight 作者验证分区的距压坐标核查

从固定公开发布版匿名实读 **54,390 字节**，逐份解析作者验证分区的全部 **311 份 XML**。两次独立运行得到字节相同的聚合回执。共有 **340 条原标注对象记录**，其中船舶 182 条、明确非船 158 条。161 份裁片的对象表为空。原标注可能对应重叠裁片内重复出现的同一目标，空表的船舶状态保留未知。 [全量验真回执](receipt.json) · [固定发布版](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a/val)

## 实际坐标约定

- **裁片身份。** 用 SARProduct、SLCSwath 与裁片编号相互核对，保留 L0_burst_id 与 L1_burst_id 两个不同字段。254 片同时有两字段，57 片均缺。已有索引的裁片中，710B 的三个 IW 子波束分别为 L1−L0 等于 4、3、3，CD9E 三个均为 4。为复现实测脉冲时钟，需要逐母景、子波束同时校核对应突发和 SAFE 注记。 [作者追溯实现](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/slc2raw-main/slc2raw/SLC_2_RAW_traceability.py) · [原始时钟算法](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/slc2raw-main/slc2raw/raw_data_params.py)
- **中心与斜距框。** 令 c 为 Corner_Coord 中 SARData_Sample 的最小值，r 为其 SARData_Line 的最小值。全部 340 个对象的中心满足全景行号等于 r 加 Scene_Line 减 1。全景列号对 338 个等于 c 加 Scene_Sample 减 1，余两例分别另差 −4 和 −2 列。338 套完整整数框的左右边界均满足 RC_Local 等于 SLC 局部边界减 1，RC_Global 等于 c 加 RC_Local。另两条没有完整的距压框。发布 XML 的 RC 局部左右边界用零起点，固定源码中的左右界直接从 SLC 局部框复制，应以实际发行件核对。 [发布件回执](receipt.json) · [作者框生成代码](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/slc2raw-main/slc2raw/SLC_2_RAW_traceability.py#L130-L185)
- **慢时与多普勒。** RC 框的 Top、Bottom 是沿脉冲的慢时边界。实测 XML 有 2 个局部 RC 框和 13 个全景 RC 框的 Top 不大于零。将框作为标注支持时需按该裁片实际脉冲和斜距边界检查。沿慢时间轴加窗并执行 FFT 后，多普勒格取决于窗内相位演化，RC 框没有直接指定物体的谱格。连续窗口应保留各自脉冲中心。用名义斜距带作为弱监督时，要在同次回波上另行核验真实响应与错位对照。 [历史斜距验证](../native_rd_range_localization/RESULT_ZH.md) · [慢时移位实测](../native_rd_shift_audit/RESULT_ZH.md)

此次只读公开验证标签，未开信号阵列。实际 RD 裁片的窗支持、目标响应、模型检出和海面误报未评分。使用 Python 和 requests、zstandard，运行 `python -B study.py NEW_RECEIPT.json` 可复算。 [程序](study.py)
