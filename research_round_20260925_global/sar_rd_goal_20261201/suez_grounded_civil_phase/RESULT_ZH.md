# 苏伊士运河独立搁浅参照的真实 RD 盲筛

**在同一前 20 候选预算下，真实 RD 与相反多普勒在 200 m 和 250 m 内均有候选，120 m 内均无前 20 候选。** 250 m 内两臂最早均排第 7，固定正移 16 频点对照排第 333。该例证实大船搁浅公告附近可以出现高排名候选，当前规则在这一参照上没有区分正确与相反多普勒。候选邻近不能确认回波身份。[锁定前口径](PROTOCOL_ZH.md) · [实际回波汇总](blind.json) · [独立参照计分](association.json)

## 公开数据与独立参照

2021-03-25 的 Capella C02 HH Spotlight CPHD 与 GEC、GEO、SICD 各自确认同一采集标识 `a60fe42f-eae6-4684-a3ef-0b9ce18df389`，目录时间与文件名有差异。原包 20,401,318,924 字节，CI4 FX 为 248,179×20,481，本试验按段实际传输 5,406,572 字节。中央 64 脉冲共享的有效频带约 500.010 MHz。共同名义几何 24.998271 km²，三臂实际共同评分 42,436 个 24 m 格点、24.443136 km²，包含陆地、运河和岸缘。最近共同可评分格到海事报告位置为 13.23 m。该场景与 3 月 29 日塞得港北锚地实验是不同采集及地理水域。[相位历史目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-03/capella-open-data-2021-03-25/CAPELLA_C02_SP_CPHD_HH_20210325155811_20210325155835/CAPELLA_C02_SP_CPHD_HH_20210325155811_20210325155835.json) · [同次 GEC 目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-03/capella-open-data-2021-03-25/CAPELLA_C02_SP_GEC_HH_20210325155820_20210325155844/CAPELLA_C02_SP_GEC_HH_20210325155820_20210325155844.json) · [塞得港既有结果](../port_said_static_phase_pilot/RESULT_ZH.md)

CPHD XML 加实读 PVP 记录首尾发射 15:58:44.000195–15:59:08.076574 UTC，接收 15:58:44.004341–15:59:08.080722。STAC 记录 15:58:14.563146–15:58:44.657151，起点相差 29.437049 秒，绝对钟差没有校准。船旗国海事调查报告正文给出 3 月 23 日事件位置。运河管理局于 3 月 29 日汇报重新浮起，记录船尾在重浮过程有位移。3 月 25 日的评估采用调查位置作局部几何参照，实际采样秒内的船身中心、船位误差和姿态均未独立实测。250 m 宽容许度与原计划的 300 m 敏感性检查同时报告，以适应长约 400 m 的船体和位置记录对象不明。[巴拿马海事局原调查报告镜像，第 8 页与第 27 页](https://gcaptain.com/wp-content/uploads/2023/07/Final-Investigation-Report-Ever-Given-23-March-2021.pdf#page=8) · [运河管理局重浮通告](https://www.suezcanal.gov.eg/English/MediaCenter/News/Pages/nav_29-03-2021.aspx)

另外实测 Sentinel-2 3 月 24 日两个分幅的分类波段。公告位置所在的中心格均属高概率云第 9 类，200 m 内分别有 230/317 和 296/317 格该类。3 月 27 日 Landsat-8 有官方公开目录，匿名像素范围请求返回 403。没有使用独立光学船体中心或清水曝光掩膜，也没有把公开图像和日期统计当作实际船速。[Sentinel-2 分幅 0](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_36RVU_20210324_0_L2A) · [Sentinel-2 分幅 1](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_36RVU_20210324_1_L2A) · [Landsat-8 目录](https://earth-search.aws.element84.com/v1/collections/landsat-c2-l2/items/LC08_L2SP_175039_20210327_02_T1)

## 固定预算结果

| 冻结筛选臂 | 候选总数 | 50 m 最早 | 120 m 最早 | 200 m 最早 | 250 m 最早 | 300 m 最早 |
|---|---:|---:|---:|---:|---:|---:|
| 真实 RD | 632 | 无 | 161 | 8 | 7 | 7 |
| 相反多普勒 | 631 | 无 | 165 | 8 | 7 | 7 |
| 正移 16 频点 | 644 | 416 | 333 | 333 | 333 | 245 |

200 m 内真实和相反多普勒各 1 个前 20 候选，250 m 与 300 m 内各 2 个。频移臂在这三个半径均无前 20 候选。所有臂全域均无标准分 ≥4 候选。其余报警标签未知，混合地表排序不提供通航水域的召回率或误报率。[盲筛源码](blind.py) · [独立聚合源码](score.py)
