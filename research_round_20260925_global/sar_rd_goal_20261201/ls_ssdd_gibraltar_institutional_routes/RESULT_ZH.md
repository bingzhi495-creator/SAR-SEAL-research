# 直布罗陀第 15 景与 xView3 匿名整景准入结果

LS-SSDD 直布罗陀第 15 景的作者聚焦产品尾码为 `9027`，同平台、绝对轨道 `033046`、datatake `03D3F4`、采集时段覆盖的 Level‑0 产品尾码为 **`8D3A`**。项目已核验的作者整景标注包含 248 个专家框。其中 234 个框的中心和四角均落入 RAW 目录名义足迹。正式分母还需根据原始脉冲、可解码的测量支持、海面掩码和固定审查口径确定。 [原始数据论文](https://doi.org/10.3390/rs12182997) · [第 15 景已有配准](../ls_ssdd_gibraltar_registration/RESULT_ZH.md) · [标准通道早期实读](../ls_ssdd_whole_scene_l0_admission/RESULT_ZH.md)

| 通道 | 本轮匿名观测 |
| --- | --- |
| NASA ASF 直接云对象 | CMR 返回 HTTP 200，并明确列出对应的 S3 ZIP。对该同名对象实发 256 字节 Range，HTTP 403，AWS `AccessDenied`，无 `Content-Range`。 |
| CODE-DE | 精确 RAW、GRD 目录查询各返回唯一记录，均为 HTTP 200。RAW 下载域公开列出 VV 814,063,504 字节、VH 850,151,764 字节。对 VV 正式文件节点实发 256 字节 Range，HTTP 401，无 `Content-Range`。 |
| Copernicus CDSE | 精确 RAW 目录及文件节点均为 HTTP 200，测量文件名和字节数与 CODE-DE 一致。对 VV 正式文件节点实发 256 字节 Range，HTTP 401，无 `Content-Range`。 |
| ESA EOPF 样品 | 完整 collection 清单 HTTP 200，共 16 项且没有后页。5 项 Sentinel‑1 数据为 GRD、SLC 或 OCN；没有 Level‑0 collection。 |
| Luxembourg AI Factory 与 CREODIAS | Luxembourg 元数据页 HTTP 200，指向国家数据中心，ESA 机构报告注明用户须认证下载。CREODIAS 旧目录精确名探测 HTTP 502，保留为通道故障，无法据此推断产品库存。 |

本轮 NASA、CODE-DE 和 CDSE 测量成功读取 **0 字节**。三者分别是被拒的公开请求和可查到的公开目录。 [NASA CMR](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G1856791004-ASF) · [CODE-DE 节点与下载说明](https://knowledgebase.code-de.org/en/latest/eodata/Using-curl-and-wget-to-download-EODATA-products-from-CODE-DE-Lab.html) · [CDSE 节点说明](https://documentation.dataspace.copernicus.eu/APIs/OData.html#listing-product-nodes) · [ESA EOPF 列表](https://stac.core.eopf.eodc.eu/collections) · [卢森堡数据目录](https://data.aifactory.lu/en/datasets/0a571532-5dc0-11f1-b872-923d8e24dc48) · [ESA 报告第 10 页](https://sentinels.copernicus.eu/documents/d/sentinel/executive-sumary_workshop21_2024#page=10)

原始 xView3 官网实读 HTTP 200，公开页面标明注册或登录下载，栏目 `/dataset` 实测 HTTP 404。xView3 原作发布 554 个自动标注训练景、50 个验证景及 150 个公开榜单景。SARFish 原作说明有一个 GRD 未匹配到 SLC。已核对的作者表由 553/50/150 组成，因此按作者分区计数，未定位的唯一公开项属于自动标注训练分区。可识别的 200 个经人工与自动联合标注的验证、公开榜单景，均已在前一轮纳入 753 项清单，与 145 个匿名 RFInject 母景无同采集连接。正式留出的 237 个景仍未发布。 [xView3 官网](https://iuu.xview.us/) · [xView3 论文第 3 节](https://arxiv.org/html/2206.00897) · [SARFish 论文第 3 节](https://openaccess.thecvf.com/content/WACV2024W/CDL/papers/Luckett_The_SARFish_Dataset_and_Challenge_WACVW_2024_paper.pdf#page=5) · [既有 753 项实查回执](../sarfish_ossdd_full_scope/RESULT_ZH.md)

新增文献的两个候选各有不同用途。2026 年发布的 Sentinel‑1C/D 无压缩样本覆盖 2025–2026 年，数据可用性声明要求 CDSE 账号和 S3 凭据。同期公开的 Embed2Scale 有 2,010 个经人工核验的单船 GRD 裁片，作者从 AIS 候选中核对实际影像并只纳入每片单船，能够提供聚焦域定位候选，但不具备完整海面船舶分母。 [开放无压缩数据论文](https://doi.org/10.3390/rs18213682) · [Embed2Scale 原文](https://arxiv.org/html/2611.34899) · [数据说明](https://huggingface.co/datasets/embed2scale/S1-single-ship-downstream)

本轮新增正式评分船舶 **0**、正式评分海面 **0**。在无需服务登录的路径上，已有 44A7 的 **603.963125 km²** 独立聚焦图像审阅包可供两位盲审员逐片检查，目前无专业人工结果。若经普通官方授权取得 8D3A，则第 15 景可从已核验配准续做独立原生 RD 评估。 [44A7 审阅资格记录](../baltic_44a7_offline_blind_review/RESULT_ZH.md)

[方案](PROTOCOL_ZH.md) · [终端回执](access.json) · [复算入口](probe.py)
