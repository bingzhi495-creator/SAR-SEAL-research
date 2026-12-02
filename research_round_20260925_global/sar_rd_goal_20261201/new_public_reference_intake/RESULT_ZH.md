# 公开海事标注与同次原始 SAR 接入核验

本轮核对了三个独立发布来源和现有 145 次 ESA Φ-lab RFInject 原始观测目录。按逐条时间或时空覆盖对照，三者均未与这版原始目录配成新样本。核验只读取了发布方的小型元数据和公开目录，没有读取雷达科学载荷或进行评分。结论限于下列版本、查询条件和这一版原始目录。 [ESA Φ-lab 原始数据目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [复算代码](check_overlap.py) · [匿名汇总](overlap_check.json)

| 公开来源 | 作者参考的样本范围 | 与现有原始目录的核对 |
| --- | --- | --- |
| Embed2Scale `S1-single-ship-downstream` | 2,010 张人工复核的单船 VV/VH GRD 裁片，覆盖 725 个 UTC 日期。船位来自 NOAA AIS；元数据单独发布拍摄时间、地理位置和框。只对入选船提供标签，未标注点不能作为非船。 [发布页](https://huggingface.co/datasets/embed2scale/S1-single-ship-downstream) · [作者原文](https://arxiv.org/html/2611.34899v1) | 实读 786,958 字节元数据。2020-01-02 至 2024-09-28。即使放宽至原始产品开始前后 180 秒且暂不限制地理范围，也没有匹配。 |
| DLR Sentinel‑1 船迹标注 | 图块配人工描绘尾迹与 AIS 相关船参考。公开 ODS 有 632 条记录，29 个不同产品标识；可从标识恢复原生时间的 Sentinel‑1 采集集中在 2015 年上半年。该表用于船及尾迹研究，缺少同景非船清单和普查边界。 [发布页](https://zenodo.org/records/14197227) | 实读 518,824 字节元数据。可恢复原生时间的产品没有与 RFInject 同日，也没有前后 180 秒匹配。 |
| MMDEC 英吉利海峡多模态资料 | 2023-07-01 至 09-30 的区域性 AIS、环境与固定设施资料。船舶 SAR 输出为 SatShipAI 推断，作者未将它认定为人工验证真值。设施层可表达设施类型和区域，尚无该雷达搜索域逐对象船／非船普查。 [数据集](https://zenodo.org/records/17491518) · [数据论文](https://doi.org/10.1016/j.dib.2026.112629) | 实读 2,539 字节作者区域文件。四次 RFInject 过境日期落在这三个月内，名义原始产品足迹与作者区域均无面积相交。未读取 450,935,970 字节的 AIS 位置表。 |

## X 波段和历史 C 波段的接入边界

- **SDFSD-v1.0** 的作者论文统计 Umbra 211 景、Capella 41 景和其他雷达影像用于亚米级船类标注。可得 AIS 时使用以采集时刻为中心的前后 5 分钟筛选。其余船类有依赖码头类型、不同期光学或人工解译的路径。作者仓库公开了下载入口，目前未核实逐标签直接对应母产品 UTC／CPHD、以及哪条标注经过同次独立核验。可列作 X 波段聚焦标注候选。 [发布仓库](https://github.com/gisbingxin/SDFSD-v1.0) · [标签生成论文](https://doi.org/10.3390/rs16213952)
- **iVision MRSSD** 的 11,590 张 JPEG 图块包括船框和无船背景图块，使用六个雷达传感器，含 11 个 Capella 母场景。无船裁片提供背景训练样本，作者发布说明未提供这些裁片逐对象非船参考或可核用的原始回波连接。Dataverse 元数据 API 实测返回 403，未进一步读影像包。 [作者论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10471922/) · [作者数据](https://doi.org/10.7910/DVN/0NUWST)
- **加拿大 RADARSAT‑1** 有独立的 C 波段 FRED 原始数据目录。EODMS 集合元数据匿名返回 HTTP 200，标称覆盖 1996-02-01 至 2013-03-30，声明的公开条目资产为缩略图。美国沿岸定时条目查询未在限定时间内返回可用结果。加拿大官方公开处理服务可由底层原始档生成一级产品，AWS 匿名镜像仅已核到一级 COG。同期 NOAA 2012 年 1 月 UTM 10、18 区 GeoDatabase 档分别以 HTTP 206 返回各 16 字节头，体积为 603,860,220 和 516,420,140 字节。当前缺少匿名取得指定 FRED 实测回波字节和与同期轨迹有实质覆盖的记录。 [EODMS 原始目录](https://eodms-sgdot.nrcan-rncan.gc.ca/search/collections/Radarsat-1-Raw) · [加拿大官方处理示例](https://github.com/eodms-sgdot/radarsat-notebooks/blob/main/examples/radarsat1_l1_processing.ipynb) · [AWS 镜像](https://registry.opendata.aws/radarsat-1/) · [NOAA 历史索引](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2012/index.html)

可直接使用的增量是 Embed2Scale 的独立同次船标注，用于聚焦图上的单船定位、分类或迁移前检验。若要评估同链 RD，需要先核到同次原始复回波并固定有效搜索域。若要报告船／非船或真实误警率，还需要覆盖该域的独立明确负例或逐警核验。现有几条来源未同时满足这些条件。
