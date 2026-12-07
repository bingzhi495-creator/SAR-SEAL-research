# Ballard 同次聚焦雷达和船闸几何边界

Ballard 船闸运行日志与 2026 年 11 月 30 日 Sentinel‑1C `0151E2` 过境匹配。独立公开的 GRD `205D` 与该采集同行，并已取得真实聚焦幅度样本。生产 SAFE 的精确采集时间为 **02:01:14.634895–02:01:39.633148 UTC**，落在同一官方过闸记录 **01:48–02:12 UTC** 内。公开 Level‑0 母景的科学回波仍未取得。 [USACE 运行记录核验](../ballard_lock_operational_native_candidate/RESULT_ZH.md) · [ASF GRD 科学条目](https://cmr.earthdata.nasa.gov/search/concepts/G4432581070-ASF.umm_json) · [Earth Search 条目](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1C_IW_GRDH_1SDV_20261130T020114_20261130T020139_010560_0151E2)

| 极化 | 实际压缩块 | 解码块尺寸 | 闸站邻窗 | 非零样本 | 未定标 DN 中值 |
|---|---:|---:|---:|---:|---:|
| VV | 1,180,161 B | 1,024 × 1,024 | 25 × 25 | 625 | 158 |
| VH | 985,266 B | 1,024 × 1,024 | 25 × 25 | 625 | 74 |

用各 COG 内的 210 个地理系结点对闸站参考点做局地反向插值，定位到两个极化的同一行列和第 352 号瓦片。匿名 Range 请求解压实际像元，固定 25 × 25 样本全部有效，未保存裁片。插值暂用于窄范围取样，闸舱水面没有完成逐像元标定。表中的幅度用于核查数据可读性，没有解释为船体强度。 [公共 GRD 测量对象和保存哈希](receipt.json)

USACE 给出的标准闸舱长宽分别是大闸 **825 × 80 ft**、小闸 **150 × 30 ft**，以英尺换算的近似矩形面积分别 **6,131.6 m²**、**418.1 m²**。USGS 公开的模型目录和 README 已实读，确认模型覆盖湖华盛顿船渠与 Ballard 船闸。过闸日志里的实际使用闸舱与逐秒船体位置未知。上述几何只描述设施候选范围，尚无经核对的同次逐船清单或搜索面积。 [USACE 闸舱尺寸](https://www.nws.usace.army.mil/Missions/Civil-Works/Locks-and-Dams/Chittenden-Locks/) · [USGS 模型说明及数据](https://doi.org/10.5066/P15WSTNR)

`python -B probe.py receipt.json` 匿名重读相同两个聚焦块及官方小数据。`python -B verify.py` 核查留存数值和结论范围。本次不形成原生 RD 或独立整景成绩。 [复现脚本](probe.py) · [离线核验](verify.py)
