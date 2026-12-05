# 纽约湾 Capella 宽幅观测的船位与实测 RD 支撑

2024 年 10 月 1 日同次 Capella C09 HH Stripmap 的 CPHD 与 GEC 共同名义面积为 **498.4724 km²**。使用 Natural Earth 水面并内缩 20 m，地图水域为 **302.6347 km²**。完整 NOAA 当日档完成过境时间和共同足迹核查，过境内直接报位、中心 ±30 秒最近报位或中心两侧各 60 秒内插的并集中有 **10 艘**民船落在上述地图水域，6 艘报告速度至少 1 节。固定抽取三个原生短窗后，通过相对天线照射、共同差分时延及对照频点条件的合并水域为 **5.4706 km²**。即使采用整个过境的较紧时间口径，这片区域内也没有合格的同期民船位置。[船位汇总](result.json) · [实测支持](measured_support.json) · [短窗复查](measured_reference.json)

| 固定原生脉冲位置 | 实测脉冲 | 共同有效时延格 | 通过全部支撑阈值的 48 m 海格 | 在同一窗支持内的民船 |
| --- | ---: | ---: | ---: | ---: |
| 18% | 64 | 148 | 0 | 0 |
| 50% | 64 | 1,564 | 2,376 | 0 |
| 82% | 64 | 0 | 0 | 0 |

相位历史的实际发射时段为 00:11:35.225968–00:11:51.136320 UTC。用官方轨道对齐 CPHD 相对时钟，在独立保留的四个数据向量上，发射位置的最大残差低于 0.5 mm。三个固定窗真实信号共 4,838,400 字节。50% 窗的有效格均通过同一 CPHD 的标称驻留时间多项式复查。82% 窗虽然拥有共同频率格，其共同差分时延上下界重合，原采样点未落在该边界上，因此按照锁定的最低 64 格条件无法建立支撑。完整记录保留了原窗位和失败原因。[原生数据时钟](radar.json) · [固定方案](PROTOCOL_ZH.md)

这里的水域为通过已读回波和文件内相对天线模型的地面格近似。实际照射的绝对增益未做地面标定。完整 NOAA 时间与空间查询复现了此前地图水域的 10 艘计数。实测海格内零船只表示参照不足。该景没有报告船检命中率、完整负例、查准率或误报密度。跨平台测试使用商业 X 波段 HH，Sentinel‑1 IW 的独立工程确认仍未评分。

复算先执行 `admit.py` 生成公开源时钟和匿名地图参照，再按 `PROTOCOL_ZH.md` 运行 `measure_support.py`。依赖项目中原有的 `phase_history_rd` 和 `independent_open_pair_novel`。复算将发布方 10 m 海面 GeoJSON 放在数据根的 `independent_pass_inventory/catalog_cache/ocean.json`。已流式复核发布方文件 SHA‑256，与使用的 10,151,895 字节缓存完全一致。此次发布源只保留公开入口、匿名统计和数值支持摘要。 [核验回执](verification.json) [Capella 原始数据入口](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2024/capella-open-data-2024-10/capella-open-data-2024-10-01/CAPELLA_C09_SM_CPHD_HH_20241001001135_20241001001151/CAPELLA_C09_SM_CPHD_HH_20241001001135_20241001001151.json) · [NOAA 数据入口](https://www.fisheries.noaa.gov/inport/item/77594) · [Natural Earth 水面源文件](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_10m_ocean.geojson)
