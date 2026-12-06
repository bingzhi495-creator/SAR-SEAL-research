# SeePerSea 民用船载记录与 Sentinel-1 IW 原始数据的反向查证

从作者的匿名公开样本实读 2 份 GNSS 和 2 份同步帧时钟。Barbados 近海样本为 120 个 GNSS 点、411 个同步帧，Sunapee 湖面样本为 120 个 GNSS 点、391 个同步帧。GNSS 文件使用相对秒，绝对 UTC 来自同步帧文件。空间查询仅用实测位置包围框和保守外扩，最终逐点检查产品足迹。六份额外相机标注 JSON 均可匿名读取，无内嵌图像。Barbados 的帧 0、2、4 各记录 15 个浮标和 1 个 `other`，Sunapee 的同编号帧各有 1 条 `ship` 标签。三帧类别计数不代表整段或不同独立目标。[Dartmouth 官方样本及协议](https://github.com/dartmouthrobotics/SeePerSea) · [作者匿名公开文件夹](https://drive.google.com/drive/folders/1w2WN3PNCfgZnELCBmSzNyGrrN_6ufLBF?usp=sharing)

|实测样本|帧时钟 UTC|同日覆盖 GNSS 的 ASF／CDSE 母片|13 日内覆盖 GNSS 的 ASF／CDSE 母片|最近日期差|
|---|---|---:|---:|---:|
|Barbados 近海|2023‑02‑22 10:34:17.434–10:35:17.329|0／0|2／2|约 72.7 小时|
|Sunapee 湖面负对照|2021‑09‑16 15:13:43.458–15:14:42.858|0／0|2／2|约 79.5 小时|

两样本实测时窗前后各 10 分钟的两个官方目录均无候选，13 日宽窗每地的两片分别覆盖相应样本全部 120 个定位点。该地理阳性对照说明两个目录能检出所查海区或湖区，最近影像时间仍远离相机记录。固定 145 个已核实匿名母片也都不与两段 GNSS 点相交。本次没有同期独立实船参考可用于原生距离多普勒检测评分，读取 Sentinel‑1 回波 0 B。发布方完整序列索引另列出 2022‑11‑02 Busan 和 2023‑02‑23 Barbados，只验证了目录日期，申请表后的完整记录仍未读取。[逐目录回执](receipt.json) · [完整档案入口及授权](https://seepersea.github.io/)

MarScenes3D 第三版另有船舶 3D 框及 5 Hz 同步记录，发布方明示公开版保留宿主机 ROS 时间戳，未提供原始 GNSS 或绝对地理位置。公开姿态表只有速度和姿态角。保持其发布边界，未用相对船体标注推测绝对位置，也未把它作为同期空间对照。[发布论文与数据字段](https://www.nature.com/articles/s41597-026-08704-z_reference.pdf#page=7) · [作者代码](https://github.com/wyt1004/MarScenes3D)

复查时运行 `python -B check.py <公开目录缓存路径>`。本次在内存中解析船载与相机文件，保留来源、类别汇总和文件校验值。[准入条件](PROTOCOL_ZH.md) · [复查代码](check.py)
