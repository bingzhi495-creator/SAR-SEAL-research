# Sentinel-1 IW RAW × 公开科研船独立导航记录

本轮从此前已纳入普通公开清单的 Sentinel-1 IW Level-0 母景出发，实读三艘德国民用科研船的船载导航汇总表，并另查荷兰 Pelagia 的公开站位事件。对选定的 21 个母景–航迹候选，以 UTC 产品起止时刻及前后各 180 秒，配对官方元数据的名义足迹。收据逐项记录母景全名、来源、字节数、哈希及位置统计。本次没有保存逐点坐标或下载更密的原始航迹。[PANGAEA 公开科研船索引](https://www.pangaea.de/expeditions/)

## 真实航迹配对

21 张导航表均完整实读，共解析 109,512 条位置记录。各表的不同时间戳之间的中位间隔均为 600 秒。合计 12 条位置记录落入对应产品的扩展时间窗，地理位置均在景外。54 条位置记录落入名义足迹，全部来自 Meteor M200 与 `C1E0` 的同一区域异日航迹。最近一条景内位置距离过境仍差 448,493 秒，约 5.19 天。因此精确过境时段和扩展时间窗内都没有找到同景船位。[Meteor M200 航迹](https://doi.pangaea.de/10.1594/PANGAEA.969381)

| 已读原始产品后缀 | 船载导航来源 | 位置记录 | 扩展时间窗内的位置 | 同时满足时间与名义足迹 |
|---|---|---:|---:|---:|
| `44A7` | [Meteor M205](https://doi.pangaea.de/10.1594/PANGAEA.982602) | 5,213 | 1 | 0 |
| `D14F` | [Maria S. Merian MSM102](https://doi.pangaea.de/10.1594/PANGAEA.939440) | 6,923 | 1 | 0 |
| `2BCB` | [Polarstern PS120](https://doi.pangaea.de/10.1594/PANGAEA.904054) | 3,770 | 1 | 0 |

## 荷兰科研船的独立站位记录

Pelagia `64PE474` 的官方站位页面返回 17 条带位置和时间字段的事件。与 `D14F` 同为 2021 年 7 月 30 日 UTC 的两条均在母景外，最近约 1,675 公里。17 条事件的时间字段均为 `00:00:00`，只用于日期筛选。数据产品报告的航区横跨冰岛与格陵兰之间。[Pelagia 站位事件](https://www.pangaea.de/expeditions/events/64PE474) [荷兰 NIOZ 航次数据](https://doi.nioz.nl/dataset/metalgate-cruise-data-00000001) [BODC 航次报告](https://www.bodc.ac.uk/resources/inventories/cruise_inventory/reports/pelagia_pe474.pdf)

## 适用范围与复现

该核查覆盖选择纳入的 21 对产品与航迹。600 秒采样可能错过短时穿越。名义足迹用于地理筛选，原始脉冲的有效单元仍需独立限定。单船航迹和航次站位均无法给出整区民船清单与海面分母。独立整景评分继续留空。

`python -B probe.py <普通公开产品元数据目录> receipt.json` 使用已有北欧普通航迹筛查的公开产品几何工具，匿名读取官方目录与导航表。`python -B verify.py` 离线检验每条回执和汇总，无须读取位置表。回执包含本次正式复现中所读响应体的总量。
