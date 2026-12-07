# Klaipėda 四处泊位的同次 VV/VH 聚焦参照

精确绑定 5996 原始采集的 Sentinel‑1A GRD **6B29** 在四个登记泊位附近取得 VV/VH 局部像素。实读两极化各 3 个 1024×1024 GeoTIFF 存储块，合计 **7,522,837 B** 压缩影像。另各读取 85,000 B 文件头，核验两极化的 **210 个地理控制点**完全一致。港务局公开地图服务提供四个泊位的在用线和 78 个 3 m 及更深的设计水深多边形。泊位线数据的公开编辑戳为 **2025-02-11**，早于 2025-07-24 过境。 [港务局地图](https://portofklaipeda.lt/uostas/uosto-planas/) · [泊位线服务](https://services7.arcgis.com/EqBbUyhxyibIMBG1/arcgis/rest/services/Uosto_planas/FeatureServer/0) · [设计水深服务](https://services7.arcgis.com/EqBbUyhxyibIMBG1/arcgis/rest/services/Uosto_planas/FeatureServer/2) · [官方生产清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/7/24/IW/DV/S1A_IW_GRDH_1SDV_20250724T045959_20250724T050024_060221_077BCD_6B29/manifest.safe)

| 泊位 | 原社区代表点距官方线 | 距线 20–80 m 的双极化亮像元 | 最大亮连通块 | 该大块能连到泊位线 20 m 内 |
|---|---:|---:|---:|---|
| 3 | 39.655 m | 20 | 18 像元，约 70 m 对角 | 是 |
| 80a | 1.399 m | 122 | 109 像元，约 235 m 对角 | 是 |
| 100 | 7.902 m | 0 | 无 | 无可测块 |
| 143 | 16.399 m | 77 | 57 像元，约 174 m 对角 | 是 |

逐泊位在港方设计水深覆盖内，以距线 **130–230 m** 派生背景对照。近泊位像元必须在 VV、VH 各自的原始 DN 中同时超过该泊背景的第 95 百分位。连通使用八邻域，最大块对角来自本地投影像元外接框。判断是否接岸时，在整个局部窗以同一阈值重新求连通域，取消 20–80 m 截带。泊位 80a 和 143 呈较明显的条状强散射，但两处最大块都延伸至岸线邻域，影像无法区分船岸双反射、港机或船体的单独贡献。泊位 100 的近带在该阈值下零响应，较远水面有强散射，不能作为无船负例。设计水深范围用于取样，未验证曝光瞬间的逐像素水面或船舶占据。 [匿名数值回执](receipt.json)

针对原生 RD 的第一轮四个窗口仍以旧社区点为中心，其中 3 号泊位代表点偏离官方线约 **40 m**。官方线长分别为 **290.438、314.546、92.444、453.172 m**，本轮 GRD 样本覆盖线邻域，未将四个原生窗外推到整条泊位。Earth Search 的 Sentinel‑2 L2A 查询对港区 **04:50–05:11 UTC** 返回 **0** 景。已查的港岸相机公开页提供直播，未取得过境帧。独立曝光船心仍为 **0**，新增正式评分面积 **0 km²**。 [原生波形范围](../klaipeda_5996_iw1_berth_echo/RESULT_ZH.md) · [Sentinel-2 同期目录查询](https://earth-search.aws.element84.com/v1/search?collections=sentinel-2-l2a&bbox=21.04%2C55.61%2C21.18%2C55.78&datetime=2025-07-24T04%3A50%3A00Z%2F2025-07-24T05%3A11%3A00Z&limit=20) · [海岸直播入口](https://lietuvoskameros.lt/en/vaizdo-irasai/)

未保存影像切块、逐船信息或原始坐标。运行 `python -B probe.py <回执路径>` 可重新读取科学数据，`python -B verify.py` 可离线核验。 [复算](probe.py) · [核验](verify.py)
