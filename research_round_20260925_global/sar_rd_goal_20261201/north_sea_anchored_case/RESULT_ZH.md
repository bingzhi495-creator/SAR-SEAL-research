# 北海锚泊静态船的独立盲筛对照

**真实 RD 的候选峰落到独立公告点约 38.7 m 处，但在该场 2,485 个候选里排第 2,166。** 所有三种方法在共同实际评分的 89.429184 km² 内，前 20 名或标准化峰值 ≥4 的候选均未在该点 200 m 内关联。最近共同可评分格相距 13.44 m，结果反映候选排序。本例只涵盖一处独立锚泊船参考，海中其他候选的对象身份未知。[预定口径](PROTOCOL_ZH.md) · [盲筛回执](blind.json) · [独立复核回执](association.json)

## 回波与覆盖

2025-03-12 的 Capella C13 VV 文件是 134,075×11,060 的 CI4 FX 产品。固定中央 64 个脉冲和 24 m 平面网格，实际只读 2,986,391 字节。统一海洋、物理时延和评分域留下 155,259 个格，对应 89.429184 km²。此数为格点间距估计的比较域。源目录和 CPHD 角点的约 498.76 km² 公共名义区域另计，未检测的位置不计入分母。[相位历史 STAC](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2025/capella-open-data-2025-03/capella-open-data-2025-03-12/CAPELLA_C13_SM_CPHD_VV_20250312101605_20250312101623/CAPELLA_C13_SM_CPHD_VV_20250312101605_20250312101623.json) · [伴随聚焦 STAC](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2025/capella-open-data-2025-03/capella-open-data-2025-03-12/CAPELLA_C13_SM_GEO_VV_20250312101605_20250312101623/CAPELLA_C13_SM_GEO_VV_20250312101605_20250312101623.json)

CPHD XML 纪元与实读首尾 PVP 相加得到发射 10:16:23.000000–10:16:40.451336、接收 10:16:23.006432–10:16:40.457792 UTC。STAC 为 10:16:05.739954–10:16:23.191302，起点相差 17.260046 秒。本次按实读 PVP 重建单窗，公开近同时的锚泊状态支持静态几何；没有独立秒级观测用于核定绝对钟差或船速。正式记录跨时，空中照片只有日期记录。3 月 13 日 Capella C15 有独立相位数据，但目标公告点距其足迹外边界约 2.22 km，未作为漏检或复测。[独立航海通告](https://www.trinityhouse.co.uk/notice-to-mariners/9/2025-stena-immaculate-humber-estuary) · [独立海岸警卫观测](https://hmcoastguard.uk/news/updates-vessels-incident-coast-east-yorkshire) · [第二项相位 STAC](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2025/capella-open-data-2025-03/capella-open-data-2025-03-13/CAPELLA_C15_SM_CPHD_VV_20250313220946_20250313220950/CAPELLA_C15_SM_CPHD_VV_20250313220946_20250313220950.json)

## 固定预算结果

| 固定臂 | 候选数 | 50 m 最早候选名次 | 120 m 最早候选名次 | 200 m 最早候选名次 | 最近候选 |
|---|---:|---:|---:|---:|---:|
| 真实 RD | 2,485 | 2,166 | 2,166 | 1,538 | 38.7 m |
| 相反多普勒 | 2,484 | 无 | 1,913 | 1,258 | 110.1 m |
| 正移 16 个频点 | 2,448 | 无 | 334 | 334 | 63.6 m |

筛选代码从未载入参考点。公告位置在候选哈希写入后另行读取。初版回执误将 PVP 字段个数 13 记为脉冲数。已核对计算记录中的 64 实测脉冲，并改正可读回执字段及复现代码，原探索文件与候选哈希保留。表中排名、覆盖与对照未重新计算。[筛选源码](blind.py) · [独立验证源码](score.py)
