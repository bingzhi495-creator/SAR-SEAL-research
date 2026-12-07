# Kattegat 作者补充档的完整范围和独立真值

GitHub 当前 `main` 与此前所查的固定版本 `5ed4f36d` 相同。实读此前未用于同次匹配的两个作者公开清单，各有 96 条箱区和影像 ID 组合。Kattegat 航道 49 景与原检测 GeoJSON 的 49 景完全一致。Anholt 47 景中有 25 景和航道共用，新增可识别的 22 个产品，联合为 71 个 Sentinel‑1 IW GRD 产品。两个清单对箱区分组和产品集合完全一致。作者所述没有检测输出的第 50 景在这两个航道清单中未列出。 [检索清单](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/runs/retrieval-archive.json) · [嵌入清单](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/runs/embedding-archive.json) · [原公开检测档](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/map/detections.geojson)

71 景的 Sentinel‑1 产品时间始于 2026‑06‑01，和原入场清单最晚止于 2025‑08‑25 的 145 景匿名可读 RFInject 母产品无时序交集。公开 44A7 为 2024‑10‑26，采集标识 `06E3F0` 在两个新清单中均未出现。无须由检测结果推定位置来完成这次排除。 [原母景核验](RESULT_ZH.md) · [44A7 官方元数据](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3275891210-ASF)

作者评价文档只明确一景开展目视对照，即 2026‑08‑09 的 Kattegat 图，使用六艘有 AIS 声明的船核对。同图目视核查、LS‑SSDD 留出分割的检测评价、以及档中 AIS 上可与不可匹配的候选分别回答不同问题。实读 Git 树及发布页，唯一版本发布未带资产，这些公开材料未提供覆盖该航道的独立逐船真值或无船水域表。新增可正式评分面积和独立船舶数均为 0。 [作者评估](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/evaluation.md) · [作者实际运行](https://github.com/esamoun/dark-vessel-detection/blob/5ed4f36d7d0c5636f98e80324232f99c917d6b9c/docs/running.md) · [聚合回执](archive_scope_followup.json)

复算时取两个链接的原 JSON，分别读 `archive.scenes` 和 `run.scenes`，按斜线拆成箱区和场景 ID 后取集合，再与检测 GeoJSON 的 `features[].properties.scene` 集合求交。七段下划线字段给出产品采集起止和轨道、采集标识，可直接比对上一份普通母景回执。目录仅保存匿名聚合。
