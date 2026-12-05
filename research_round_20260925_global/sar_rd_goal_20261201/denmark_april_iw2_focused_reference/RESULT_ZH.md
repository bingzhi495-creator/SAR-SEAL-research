# 丹麦 IW2 第 33 组的同次双极化成像对照

在丹麦 2024 年 4 月 3 日 IW2 第 33 组的 **18 个 500 m** 海格中，按几何位置取四个事前指定的窗口。四窗的 6,724 个网格样本，两种极化均取得可用的同次聚焦幅度。四个窗口中央预设对比检验没有出现单极化局部峰超过 8 dB 的读数。低反差船仍需人工查找和独立观测交叉核验。当前未执行 RD 模型检测和正式评分。 [原生回波几何](../denmark_april_iw2_geometry/RESULT_ZH.md) · [事前方案](PROTOCOL_ZH.md) · [成像回执](comparison.json)

四个窗口都位于三种方位指向假定下共同通过 −6 dB 的 500 m 格内。410 m×410 m 窗的等积并集为 **0.6724 km²**。Sentinel‑1A 同轨同次的双极化 GRD B0C5 跨越第 33 组的全部脉冲时刻。对应生产清单的 RAW 是同条带重叠母片 CC42，原生 RD 的读取母片是 C1E0。两种产品从同一条带观测获得，共用仪器与部分实际观测，因此可用于同次成像支持和对比。 [精确 STAC 条目](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20240403T052503_20240403T052528_053265_0674B9) · [产品关系](../denmark_april_iw2_geometry/RESULT_ZH.md)

## 同期船位落入实测支持

在 64 脉冲中点 **05:25:05.045288 UTC**，沿用丹麦官方五类民用船范围和逐侧 30 秒夹持，完整名义突发足迹内有 **12 艘**，其中 **1 艘**位于 18 个共同 −6 dB 海格的并集。加 200 m 地理余量仍为 1 艘；四个已预选聚焦图小窗内为零。逐侧放宽至 60 秒时，名义足迹增为 14 艘，同一实测海格仍为 1 艘。这一位置为已验证的同期广播参照，尚无候选中心检出、完整船舶分母和正式工作点评分。[独立船位计数](official_reference.json)

跨次续读取公开日档曾停在目标时窗之前。采用早先按公开来源记录下载、未用于正式确认的独立原始日包副本，将本机 ZIP 的大小、原 CSV 的 CRC 及压缩与解压长度对照远端中央目录。随后顺序解码 **3,130,629** 个日期前缀行，读到 05:28:09 UTC，覆盖夹持时窗并保留后备时间。两次独立执行的匿名汇总逐字节相同。仅保存统计；原归档没有复制或发布。运行 `python -B official_reference.py PROJECT grid500_common_minus6.json official-new.json --official-cache ARCHIVE` 可复算，或从官方对象读取持续、相邻的压缩范围。 [来源与原始获取说明](../new_public_intake/README_ZH.md) · [主管部门](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) · [逐字节复验](official_reference_verification.json) · [复算入口](official_reference.py)

分极化只读取所需八个原生 TIFF 块，VV 和 VH 含注记的读取分别为 6,671,297 与 5,888,383 字节。每极化有 245 个样点跨块，以所需邻块保持 3×3 功率估计。两个独立网络读取与解码输出逐字节一致。未保存任何测量瓦片或逐点值。运行 `python -B compare.py PROJECT grid500_common_minus6.json comparison-new.json`，`PROJECT` 为含共享 COG 读取器的发布资料根。 [公共无目标网格](grid500_common_minus6.json) · [复验](verification.json) · [复算程序](compare.py)
