# Embed2Scale 人工核验单船标注与公开原始回波联表

从作者公开固定版本实读元数据及两个坐标标签表，合计 **950,425 字节**。三个表各有 **2,010 行**。两个像素轴标签的标识和数值均与主表一致。主表的 Sentinel‑1 Unix 采集时刻涵盖 **901 个不同秒、725 个 UTC 日**，从 2020 年 1 月 2 日到 2024 年 9 月 28 日。文件名未提供原始平台、轨道和 datatake 的完整组合。 [数据与说明](https://huggingface.co/datasets/embed2scale/S1-single-ship-downstream/tree/f72be474b44c339ef9870f4a2641c99589d7c6b9) · [作者论文](https://arxiv.org/html/2611.34899)

将每个标注与现有 **145 个**已核定 Sentinel‑1 IW Level‑0 RFInject 母景比较，共 **291,450 对**。每对检查标注位置是否落入母景名义足迹，另对作者给出的 WKT 船框检查几何相交。两种几何检查的结果均为 **0**。仅比较采集时钟时，最接近的一对仍相隔 **3,613 秒**。按前后 0、1、30、60、180 或 1,200 秒筛选，时空交集均为 **0**。 [公开原始数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [聚合回执](evidence.json)

主表的 `time_id` 是文件日期编码。实查该字段有 1,258 行比 Unix 时钟换算的 UTC 日期晚一天，其余 752 行一致。作者将 `timestamp_s1` 定义为 Sentinel‑1 采集时刻，因此以它做秒级比较，并用 `time_id` 做独立日级复核。两个日期口径分别与 43 和 45 个 RFInject 母景同日，地理交集仍均为 **0**。 [主表字段说明](https://huggingface.co/datasets/embed2scale/S1-single-ship-downstream#metadata-and-labels)

这 2,010 条记录是以 AIS 辅助筛选、人工核验的单船小图。作者筛选了清晰且仅含一船的裁片。可用于聚焦图定位研究，本轮无可配对原生 RD 测量，正式评分船舶与搜索海域均未增加。没有保存逐船数据或读取图像和回波像元。复算使用已核定的普通公开母景目录缓存。 [复算程序](probe.py)

另查 iVision-MRSSD。论文表 2 有 10 个 Sentinel‑1 源景，数据集发布 512×512 JPEG 和裁片内坐标。实际读取 DataCite JSON 和 Harvard OAI 记录均为 HTTP 200。DataCite 登记 1,496,320,799 字节的 RAR，没有独立内容 URL。OAI 记录没有完整的 Sentinel‑1 产品号。Harvard 精确原生 API 返回 HTTP 403，普通数据页返回 HTTP 202、无正文。由于没有取得可核对的逐景源清单，iVision 的重合情况保留为未知。这一轮未传输归档。 [原始论文表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10471922/pdf/#page=5) · [Harvard 数据条目](https://doi.org/10.7910/DVN/0NUWST) · [匿名目录回执](ivision_access.json)
