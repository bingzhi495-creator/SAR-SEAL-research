# Newark 独立采集的执行状态

公开相位历史的元数据、发射时钟和约 8.867 km² 地图水面入场已实测。当前记录时一次 25,546,752 字节的有界回波范围请求仍在等待完整响应。尚无完整回波锁、候选列表或独立 AIS 命中结果。没有发起第二次回波读取。

`lock.py` 已执行先导元数据及几何检查，仍待完成同窗科学信号评分；`score.py` 已通过编译和导入，尚待盲锁后运行。资料来自普通公开 CPHD/STAC、人口普查局水面档与既有民用 AIS 档案。已有依赖为 `public_motion_rd_transfer/measure.py`、`phase_history_rd/{sample.py,water.py}`、既有普通研究根下 `denmark_rd_blind_search/search.py` 及常规地理运行环境。水面四县公开压缩档案的校验值与源目录在入场回执登记。参照评分还用既有官方固定航标的文献回执与独立民用 AIS 解析器。这个状态不能作为阴性检测、面积误报率或工程验收结果。 [入场](INTAKE_ZH.md) · [冻结协议](PROTOCOL_ZH.md)

