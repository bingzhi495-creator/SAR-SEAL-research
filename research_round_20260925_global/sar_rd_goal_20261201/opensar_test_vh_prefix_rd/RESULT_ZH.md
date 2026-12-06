# OpenSAR Insight 作者测试分区的 22 个实测 VH 裁片

从作者固定发布版的测试距压归档匿名实读首 **48 MiB**，HTTP 206，旧 **256 KiB** 的前缀哈希完全一致。首次解码 **22 个完整 VH 复数阵列**。它们均属 2020 年 1 月 26 日的 **4681／IW1**，每片实际为 **614–664 脉冲 × 512 距离样本**。64 脉冲 Hann、16 脉冲步长获得 **810 个完整 RD 窗**，逐距 FFT 前后能量的最大相对 RMS 差 **2.87×10⁻¹⁶**。最后一个不完整归档成员被排除。 [固定作者测试归档](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a/test) · [实际读数](receipt.json) · [先前的分区来源核对](../opensar_full_split_end_to_end_admission/RESULT_ZH.md)

| 该前缀的高、中置信人工标注 | 船舶 | 明确非船 |
| --- | ---: | ---: |
| 与实际阵列配对的原记录 | 12 | 16 |
| 按同一母景与子波束的全景中心精确去重 | 11 | 16 |
| 两种相差一脉冲的中心均有实测 64×33 支持 | 11 | 14 |
| 支持充分且发布 XML 同时有 L0、L1 突发号 | 5 | 14 |

慢时中心采用发布距压框上下边界中点，按两个相邻索引核查一脉冲基准差异。斜距采用发布距压框左右边界中点，并逐对象验证左右边与聚焦局部框相差一个索引。完整支持要求窗在数组和标注脉冲范围内，两种取法的每行、每列均有非零实测复数值。该检查使用作者裁片的局部阵列，逐脉冲地理配准和真实多普勒格仍未知。 [作者追溯实现](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/slc2raw-main/slc2raw/SLC_2_RAW_traceability.py) · [公开验证分区坐标核查](../opensar_val_coordinate_audit/RESULT_ZH.md)

本轮只读取固定测试份额与 1,065 份作者 XML 标签，完整覆盖的是 22 个测试阵列。它们属于同一采集，只提供可复核的局部正、负对象窗。空对象表保留未知。新增工程评分海面 **0 km²**，工程精度、召回率和误报率仍未评分。运行 `python -B study.py NEW_RECEIPT_JSON`，依赖 NumPy、Requests、zstandard。 [复跑代码](study.py)

