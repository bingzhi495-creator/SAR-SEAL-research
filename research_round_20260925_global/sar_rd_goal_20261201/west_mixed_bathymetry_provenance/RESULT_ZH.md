# 西非浅水报警在公开测深图上的资料来源

历史强工作点中，设施 50 m 以外有 **18 条明确非船**。按原 NOAA ETOPO 2022 定义，17 条位于 −25 m 至 0 m 的浅水带。GEBCO 2026 也将这 **17 条全部**放在同一水深带。GEBCO 给其中 **7 条**标明直接测量，代码均为光学传感器测深（TID 16）。另 **10 条**为间接来源（8 条卫星重力约束插值、2 条测量和推算混合后格网化）。因此，浅水聚集在此分层能跨产品保留，但地形格的观测依据并不相同。 [逐日聚合](results.json) · [原 ETOPO 分层](../west_mixed_bathymetry_recheck/RESULT_ZH.md) · [GEBCO TID 定义](https://www.gebco.net/data-products-gridded-bathymetry-data/gebco2026-grid)

| 设施 50 m 以外且 ETOPO 为浅水 | 八月总数 | 八月 GEBCO 间接来源 | 九月总数 | 九月 GEBCO 间接来源 |
| --- | ---: | ---: | ---: | ---: |
| 已匹配船 | 26 | 2 | 53 | 8 |
| 明确非船 | 12 | 6 | 5 | 4 |
| 未关联 | 5 | 0 | 76 | 52 |

按这个分层抽样，可优先复看间接格中的明显非船和九月未关联报警。若将分层直接用于删报警，条件会同时覆盖 **10 艘原匹配船、10 条明确非船和 52 条未关联报警**，而维持历史 80% 召回只有 1 艘余量。上表是逐角色覆盖，未重新删选和关联。GEBCO 格宽约 460 m，相近候选可能共享同一格。只有两天，且九月该格层只有 5 条明确非船，地域差异、原始标注分布和测深来源相互混杂。公开覆盖适合做人工复核分层，当前数据不足以把它作为船检训练标签或上生产的过滤器。 [聚合与统计范围](results.json) · [原工作点](../west_coherence_support_release/RESULT_ZH.md)

九月全部 156 条未关联都在设施 50 m 之外。ETOPO 将 76 条放在浅水带，GEBCO 将 114 条放在浅水带，其中 72 条共同浅、42 条仅 GEBCO 浅、4 条仅 ETOPO 浅。这一变化只能说明未关联样本在粗地形分层中的位置对产品选择敏感。这些报警仍缺同次身份验证，按原口径保持未关联。 [九月普通公开参照复核](../west_september_unknown_external_intake/RESULT_ZH.md)

两版模型可能共享底层测深。ETOPO 2022 将 GEBCO 2022 用作海底地形基底，GEBCO 2026 的 TID 只标注它自己的格点。采集瞬时潮位和具体回波身份仍待独立观测。现有 OCN 速度和原生频率约定的差异另有实测，明确的同次局部海况控制尚不具备两日共同实测覆盖。 [ETOPO 论文](https://doi.org/10.5194/essd-17-1835-2025) · [OCN 与原生背景](../west_ocn_native_compare/RESULT_ZH.md)

359 条报警落在 340 个不同 GEBCO 格，340 个匿名响应共 **342,303 B**，同位置两日 ETOPO 子集共 **830,124 B**。独立的聚合校验核对五种角色、原设施和浅水分层、字节上限及原阈结果。复用普通相干回放登记的 31,656,628 B，不新增 SAR/VH 读取或训练。工作点仍为 **133／165 艘、207 条计费、查准率 39.12%**，新增正式可评分面积 **0 km²**。 [代码](study.py) · [聚合校验](verification.json) · [登记方案](PROTOCOL_ZH.md)

```text
python -B -m unittest test_study
python -B study.py PROJECT DATA
python -B verify_aggregate.py
```
