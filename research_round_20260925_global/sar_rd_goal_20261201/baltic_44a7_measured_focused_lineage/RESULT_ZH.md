# 44A7 实扫原生 RD 与聚焦图的共同范围

103D 生产清单列出 Level‑0 **44A7**。与第 4 组实际扫过的海面格相交后，有 **1,140,711 个 12.5 m 等积像元，178.23609375 km²**，全部属于 VV、VH 注记共同的 IW3 拼接范围。第 1 组没有与 103D 相交的有效像元。E717 的生产清单列出相邻 Level‑0 **A86F**。它可以作为同数据带的图像参照，保留独立来源。 [两幅 GRD 的生产谱系](geometry_intersection.json) · [原双极化实测图像](../baltic_44a7_focused_blind_corpus/RESULT_ZH.md)

| 聚焦图与 44A7 RD 组 | 有效图像与实扫水域的 IW3 空间交集 | 整组接收包时段内的 VV 零多普勒像元面积 | 同一地面格原选 64 脉冲接收窗内的 VV 和 VH 零多普勒像元面积 |
| --- | ---: | ---: | ---: |
| 103D／第 1 组 | 0 km² | 0 km² | 0 km² |
| 103D／第 4 组 | 178.23609375 km² | 50.23015625 km² | 0 km² |
| E717／第 1 组 | 206.875 km² | 47.28921875 km² | 0.37875000 km² |
| E717／第 4 组 | 233.78953125 km² | 74.67984375 km² | 0.77328125 km² |

重建了第 1、4 组实扫方案，逐格验证 3,310 和 6,602 个 250 m 海格与普通盲图掩膜一致。每组曾实际使用 13 个短窗，两组共用 239 个格。从同一格所用 64 个原始接收包的首末时间比较聚焦注记中插值的零多普勒时刻。103D／第 4 组的字面窗内计数为 0，使用接收时钟减 rank×PRI 得到的发射时钟仍为 0，放宽至该格所用接收窗中点 ±100 ms，有 44,113 像元、6.89265625 km²。整组与逐格测试比较的是两套时钟口径；结果不判定有无照射、原始实扫观测或目标同现。E717 两组有空间重叠，不能把表中两行面积相加作为物理海域。 [原实扫及其对象回执](../baltic_44a7_cross_group_alarm_union/RESULT_ZH.md) · [逐窗机器回执](geometry_intersection.json)

ASF 目录将 44A7 第 1、4 组的对应影像 burst 标为 `045850`、`045851`，指向起始时刻早于 103D 的同数据带聚焦 SLC `7531` 的 IW3 VV 第 8、9 项。目录记录的第 4 项相关 burst 终止于 05:08:44.539131 UTC，原生第 4 组接收包终止于 05:08:42.240211 UTC。GRD 官方拼接记录给出条带行列边界，未给出各 burst 在方位方向的具体接缝和每个 GRD 像元所使用的原脉冲清单。对 ASF 两个具体 burst XML 的匿名读取返回 307 至身份服务；CDSE 的匿名 SLC 节点列出 IW3 VV 注记，实际 XML 返回 401；LiveEO 公共清单中该固定前缀未找到对象。逐像元的生产 burst 和照射归属未从这些通道核实。 [ASF 第 1 组目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3275916855-ASF) · [ASF 第 4 组目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3275916926-ASF) · [官方拼接字段定义](https://s1.pages.eopf.copernicus.eu/s1-l12-rp/main/pfs/level_1_product_specification.html#sentinel-1-l1-swath-bounds) · [SLC 匿名注记回执](slc_annotation_access.json)

本轮没有读取 AIS、告警、读者标记或新的回波测量。当前 178.23609375 km² 是同原始切片、同子条带、实际扫描与图像共同有效的空间范围。逐像元共照射与专业人工真值均待建立，正式评分面积保持 **0 km²**。 [方案](PROTOCOL_ZH.md) · [复算程序](study.py)
