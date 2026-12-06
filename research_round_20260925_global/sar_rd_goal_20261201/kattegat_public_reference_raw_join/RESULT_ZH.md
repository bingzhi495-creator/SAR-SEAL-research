# Kattegat 公开检测档与匿名 IW 原始母景的同次核查

从作者固定 Git 快照实读 **117,256 字节** GeoJSON，189 个模型输出对应 49 个可识别的 Sentinel‑1 IW GRD 产品。采集期为 2026‑06‑01 至 2026‑08‑09。按卫星、绝对轨道、数据条带连接既有 145 个匿名可读 IW 原始母景，匹配数为 **0**，时段相交数为 **0**。原始母景范围止于 2025‑08‑25。发布说明提到合计运行了 50 景，实际 GeoJSON 只有 49 景有模型输出。准入核查只计这 49 个有来源 ID 的产品。 [作者快照](https://github.com/esamoun/dark-vessel-detection/tree/5ed4f36d7d0c5636f98e80324232f99c917d6b9c) · [检测档](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/map/detections.geojson) · [匿名回执](receipt.json)

149 个模型输出与 AIS 匹配，40 个为未匹配候选。作者说明 Kattegat 没有现场完整评分，项目报告的检测精度来自 LS‑SSDD。固定设施表实读 65 个重复响应位置，作者的 Anholt 外部核查在指定有效范围中引用 66 个近似公开位置，验证匹配 65 个，报告中位差 5.14 m。设施表可提供局部固定物参考，无法给出船舶分母或整海搜索域。新增可评分真值数和可评分面积均为零。 [作者评估范围](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/evaluation.md) · [作者设施核查](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/runs/structures-archive.json)

复算需要 Python 和既有普通 SARFish 准入核查的依赖，运行 `python -B probe.py ORDINARY_CATALOGUE NEW_RECEIPT.json`。本目录仅留匿名汇总和程序。 [复算程序](probe.py)
