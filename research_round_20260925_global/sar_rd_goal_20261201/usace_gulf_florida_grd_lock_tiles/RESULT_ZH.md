# 新奥尔良与 Canaveral 船闸的同次 GRD 实读

已确认同次 USACE 过闸记录的三次 Sentinel‑1D 采集，都有匿名可读的双极化聚焦 GRD。分别在 Inner Harbor、Algiers、Canaveral 公开船闸参考点，用产品自身的地理系结点反向定位，再解压 VV、VH 各一个 **25 × 25** 近邻窗。六窗各有 625 个非零样本。 [同期过闸回执](../usace_gulf_florida_independent_lock_native_join/RESULT_ZH.md) · [聚合](receipt.json)

| 原始母景及同次 GRD | 本次读取的船闸 | 每极化读取块数 | 未定标 DN 中值 VV／VH |
|---|---|---:|---:|
| `F160`／`F22A` | Inner Harbor | 2 | 218／104 |
| `AC35`／`B96C` | Algiers | 1 | 201／98 |
| `D3B4`／`213F` | Canaveral | 1 | 176／68 |

对 `F160`，预定窗口跨两个 COG 瓦片。按行列交集拼接，验算每个极化各包含固定的 625 个样本。共解压 **8 个块、10,062,050 B** 的压缩图像数据，另读取六个 TIFF 头和三个 STAC 条目。原图、解压块和裁片只在内存中计算。 [Earth Search 公开数据](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd) · [公开 AWS 托管说明](https://registry.opendata.aws/sentinel-1/)

闸站坐标用于这一小邻域的幅度取样。过闸日志仍缺逐秒船体坐标，Canaveral 的行政记录也未区分同次休闲船艘数。原始复回波没有取得，无法给这三景生成原生 RD 或增加整景评分。这些未定标幅度仅用于确认同次聚焦对象可读。 [匿名原始访问与参照范围](../usace_gulf_florida_independent_lock_native_join/receipt.json)

`python -B probe.py receipt.json` 可匿名复读三个局部。`python -B verify.py` 可离线核对六窗与各块范围。 [复现脚本](probe.py) · [验算脚本](verify.py)
