# 爱尔兰西岸 D3C7 同期民用救援记录核查

皇家全国救生艇协会 RNLI 的公开档案在 2024 年 7 月 13 日返回 **36 次启动记录**。D3C7 雷达母景外接框内，同日返回 **3 条救援事件位置**，其中 **2 条**落入精确名义面。最近的场内事件记录的出发时刻为 **11:15 UTC**，比 D3C7 接收段起点 **18:23:26.092 UTC** 早 **7 小时 8 分 26.092 秒**。按起止各放宽 180 秒公开查询，目标范围内的出发记录为 **0**。 [RNLI 救援数据](https://services1.arcgis.com/evM5NkxAYjTi6XPw/ArcGIS/rest/services/RNLI_Return_of_Service/FeatureServer/0) · [D3C7 官方条目](https://cmr.earthdata.nasa.gov/search/concepts/G3157867652-ASF.umm_json) · [D3C7 已有回波实读](../ireland_d3c7_reference/RESULT_ZH.md)

两条场内记录都标明救援艇到达事发现场，现场能见度为 GOOD，类型分别为 PEOPLE 和 LEISURE。字段文档将事件点定义为事发地，将时刻定义为救生艇出发 UTC。二者无法构成同一时刻、同一地点的实际船位，也没有逐船到达时间、连续航迹或全海面的可见范围。事件类型也不足以确认每次都有目标船。公开档案范围仅为 RNLI 参与的事件。

本轮新增可核验同步船只 **0**、完整真值面积 **0 km²**。这与已有实读波形的可用性分开记录，无法将救援记录的时间空白或范围覆盖当作无船负例。运行 `python -B probe.py receipt.json --verify` 离线核验实际 HTTP 时空回执与匿名计数，省略开关并用新路径可独立重做。输出不含事发坐标、人员、出艇站或船只身份。
