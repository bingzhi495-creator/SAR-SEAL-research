# 波罗的海 5996 第 31 组连续水域盲扫

按事先固定的连续脉冲区和 500 m 水域格，Sentinel‑1A IW3 第 31 组本次实际计算并评分的搜索域为 **369.75 km²**。两个包头发射时间假设在同样三个格给出超过或达到局部对照功率 10 dB 的告警，对应每 100 km² **0.81 条原始告警**。先封存候选，再读外部公报坐标。搜索区涵盖两处已安装的固定设施，其中一处与告警在 500 m 内重合。另两处告警的目标类别未核实，固定设施邻近亮峰的散射来源也未核实，无法由此计算虚警概率或虚警密度。[盲扫前登记](prelock.json) · [盲扫回执](blind_receipt.json) · [外部参照回执](reference_receipt.json)

| 项目 | 包头减 rank×PRI | 再减 SWST |
| --- | ---: | ---: |
| 固定 1 km 去重后的排序候选 | 240 | 239 |
| 固定 10 dB 告警 | 3 | 3 |
| 10 dB 告警与固定设施 500 m 内一对一重合 | 1 | 1 |
| 前 12 名与固定设施 500 m 内一对一重合 | 1 | 1 |

固定设施若放宽至 1 km，重合数仍均为 1。两个时间假设的前 12 名在 500 m 内能全部一对一配对。二者重用同一原始波形，这是一项时钟敏感性核验。固定设施在窗口和水域格交集内共两处，另外八处超出本次搜索条件。固定设施周围可能有施工船，雷达响应也可能来自其他局部散射体，空间重合只支持固定非船干扰候选。[有效公报及登记固定参照](../baltic_5996_dated_nongeneric_reference/RESULT_ZH.md) · [运营方海上施工说明](https://balticpower.pl/construction-of-the-wind-farm/)

公开原始波形跨组内第 534–889 号脉冲，约为 2025‑07‑24 05:00:24.638–24.849 UTC。等面积格距为 500 m，外接格框为 218×22 格，轴向长 109×11 km。实际有 1,479 个相连完整海格进入评分，约占第 31 组波束地址条件 6,307 格的 23.5%。按聚焦中点波束时钟的标称 −6 dB 门，仍覆盖全部 1,479 格。要求该门同时承受 ±0.05° 轴偏时，交集为零。该差别与表中包头发射时刻扰动是两项不同的分析。绝对照射覆盖仍待独立标定。匿名实收 32 个原始块、10,382,295 字节，重建 356×17,218 复数斜距压缩矩阵。九项直接相关抽核的最大相对差为 3.03×10⁻⁸。[范围复核](geometry_extent.json) · [水域与波束先验](../baltic_5996_whole_water_steering/RESULTS_ZH.md) · [官方突发目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3621643842-ASF) · [原始目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20250724t045956-20250724t050028-060221-077bcd.zarr)

外部船舶参照依旧稀缺。经全日来源核验，FerryBox 月档在该组前后各 180 秒的目录范围内有零条同期测点。近岸 AIS 档案能否完整覆盖该窗、当时有多少实际船舶均待核实。波罗的海海洋环境保护委员会开放查看器公开的是 1 km 网格汇总，逐船历史数据有申请和使用协议。风电场运营方确认在该区域开展安装活动，公开建设记录缺少能与此次脉冲间隔直接对齐的独立船位和拍摄时刻。此次保留搜索和关联计数，船舶召回率、精确率、单位面积虚警及分割精度保持未评分。[FerryBox 实测覆盖](../baltic_5996_cmems_ferrybox/RESULT_ZH.md) · [HELCOM 公开网格](https://maps.helcom.fi/website/AISexplorer_v2/) · [HELCOM 历史 AIS 使用条款](https://helcom.fi/wp-content/uploads/2022/08/Rec-33-1-Rev.2.pdf#page=2) · [ORLEN 安装记录](https://www.orlen.pl/en/about-the-company/media/press-releases/current/2025/july-2025/orlen-commences-installation-of-europes-largest-offshore-wind-turbines-first-polish-offshore-turbine-now-in-place)

复算沿用相邻两项已公开物理研究的代码。台账只含聚合数值和校验摘要。协议、执行、原始告警聚合和公开参照回执依次保存在同目录。[固定规则](PROTOCOL.md) · [程序](scan.py)
