# 丹麦 IW2 第 33 组的同次双极化成像对照

在丹麦 2024 年 4 月 3 日 IW2 第 33 组的 **18 个 500 m** 海格中，按几何位置取四个事前指定的窗口。四窗的 6,724 个网格样本，两种极化均取得可用的同次聚焦幅度。四个窗口中央预设对比检验没有出现单极化局部峰超过 8 dB 的读数。低反差船仍需人工查找和独立观测交叉核验。当前未执行 RD 模型检测和正式评分。 [原生回波几何](../denmark_april_iw2_geometry/RESULT_ZH.md) · [事前方案](PROTOCOL_ZH.md) · [成像回执](comparison.json)

四个窗口都位于三种方位指向假定下共同通过 −6 dB 的 500 m 格内。410 m×410 m 窗的等积并集为 **0.6724 km²**。Sentinel‑1A 同轨同次的双极化 GRD B0C5 跨越第 33 组的全部脉冲时刻。对应生产清单的 RAW 是同条带重叠母片 CC42，原生 RD 的读取母片是 C1E0。两种产品从同一条带观测获得，共用仪器与部分实际观测，因此可用于同次成像支持和对比。 [精确 STAC 条目](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20240403T052503_20240403T052528_053265_0674B9) · [产品关系](../denmark_april_iw2_geometry/RESULT_ZH.md)

分极化只读取所需八个原生 TIFF 块，VV 和 VH 含注记的读取分别为 6,671,297 与 5,888,383 字节。每极化有 245 个样点跨块，以所需邻块保持 3×3 功率估计。两个独立网络读取与解码输出逐字节一致。未保存任何测量瓦片或逐点值。运行 `python -B compare.py PROJECT grid500_common_minus6.json comparison-new.json`，`PROJECT` 为含共享 COG 读取器的发布资料根。 [公共无目标网格](grid500_common_minus6.json) · [复验](verification.json) · [复算程序](compare.py)
