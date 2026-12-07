# Valencia PORTIA 两景聚焦 GRD VH 像元实读

已在 EB75 与 F55B 各读取一块公开的同批成像 GRD VH 科学瓦片。按 TIFF 内嵌地理控制点线性定位到固定水听器附近，取 **25×25** 像元窗，两景各 **625 个像元均有限且非零**。按瓦片字节范围匿名返回 HTTP 206，解码后核验窗形状和校验摘要。[公开 Sentinel‑1 GRD](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd) · [PORTIA 与局部 burst 的同期核查](../portia_valencia_all_iw_sources/RESULT_ZH.md)

| 母景 | 实读科学瓦片压缩字节 | 有效非零像元 | 窗内原始 DN 中位数 | 最大 DN |
|---|---:|---:|---:|---:|
| EB75 | 912,074 | 625/625 | 43 | 329 |
| F55B | 1,023,713 | 625/625 | 57 | 314 |

另为每景读取 65,536 字节 TIFF 头和索引。窗以固定传感器而非船位为中心，所列幅值保留原始 DN 口径。PORTIA 窗口没有逐船位置，这次实读不能确定船体散射、背景无船或原生 RD 有效水域。新增可评分原生 RD 场景、船只身份和面积均为零。图块和像元均未落盘。运行 `python probe.py` 可复算收据。
