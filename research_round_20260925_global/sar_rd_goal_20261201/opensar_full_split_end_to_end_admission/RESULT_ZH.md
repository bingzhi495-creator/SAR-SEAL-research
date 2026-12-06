# OpenSAR Insight 的独立测试母景、实际入场与标注面积

**三套发布分区有明确的同链训练和测试来源。现有公开标签和原始输入仍没有建成完整海面的工程真值。** 从固定版本匿名实读 **743,432 字节**的三个完整 XML 包，共 **4,047** 个不同裁片，另读取发布者 630 条人工筛选文件记录和筛选代码。训练、验证、作者测试分别有 10、2、3 个 SLC 母景，源产品及同平台、绝对轨道、数据带、采集时段均无分区重叠。15 个母景与当前 145 个经核 RFInject 原始母景同采集匹配为 **0**。这是发布者分区的来源核查。 [固定发布版](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a) · [全量回执](receipt.json)

| 作者分区 | XML／母景数 | 有 L0 组索引的 XML | 原 XML 有船／有明确非船的裁片 | 进入人工筛选发布清单的裁片 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 2,671／10 | 2,487 | 1,022／391 | 203 |
| 验证 | 311／2 | 254 | 115／58 | 13 |
| 测试 | 1,065／3 | 1,031 | 387／189 | 100 |

作者测试 XML 中有 555 个空对象表。其余记录共 **766 条船舶、860 条明确非船**，计数含所有发布置信级、可能有重叠裁片或同物重复。可见性清单覆盖 100 个不同 XML，其中 99 个在两极化均入选。原代码的筛选对象是裁片／极化上标注框的可见性与对齐，也纳入部分对齐。入选覆盖不表示对所有船舶重新普查，空对象表未计为真阴性。 [作者发布说明](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset#manual-review-for-higher-quality-subset) · [可见性筛选代码](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/large_model/scripts/filter_dataset.py)

## 测试裁片覆盖与原始档案

| 作者测试 SLC | XML 数 | 裁片并集内名义海面 km² | 可见性筛选内名义海面 km² | 选为最接近的 RAW 候选／裁片在共同名义面内 km² |
| --- | ---: | ---: | ---: | ---: |
| 2020-01-26 · 4681 | 343 | 3,314.164 | 668.113 | 0A48／3,295.975 |
| 2020-02-14 · 1D44 | 317 | 4,191.908 | 231.293 | 90FB／3,910.134 |
| 2020-09-28 · 2228 | 405 | 5,520.447 | 438.366 | 2A56／5,248.076 |
| 逐采集合计 | 1,065 | **13,026.519** | **1,337.772** | **12,454.186** |

采用 Natural Earth v5.1.2 海面、EPSG:6933 与官方 SLC 名义足迹裁切。可见性筛选面积约为 XML 名义海面 **10.27%**。三个母景最接近的 RAW 候选按 CDSE 实测目录时间交叠长度选择，三者均有精确 ASF 条目。全部 **7 个**同数据带、同轨且精确时段相交的候选都做了目录和匿名访问检查。三件 SLC 生产清单下载均返回 401，生产切片身份未最终确认。RAW 产品 ZIP 的七次匿名范围请求均返回 401，RFInject 两极化具体目录 14 个均为空。两个 9 月 RAW 候选能列出共 12 个 DAT 节点，12 次单字节测量请求均返回 401。 [CDSE 公共目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [ASF 公共目录](https://search.asf.alaska.edu/) · [逐景回执](receipt.json)

作者裁片归档的匿名入口分别实读 **262,144 字节**，HTTP 206，RAW 包约 **7.18 GB**，距压复数包约 **4.23 GB**。两个前缀解压后均得到合法 TAR 目录头，未解码回波。该入口适合按作者固定测试裁片进行后续预注册的短窗盲测。表中面积均为名义几何交集，未核实实际 RD 支持、独立完整目标清单或正式误报面积。新增正式可评分海域 **0 km²**。 [作者测试归档](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a/test) · [工程验收口径](../GOAL_ZH.md)

第二次独立运行复现标注计数、面积、时钟、状态码和裁片前缀指纹。七个 ASF 和两个 CDSE 原始目录响应的正文指纹各有差异，这九个字段以外的结构化输出完全相同。 [独立复算记录](verification.json)

使用项目普通公开目录缓存执行 `python -B study.py PUBLIC_CATALOGUE_CACHE NEW_RECEIPT_JSON`，需要 requests、zstandard、pyproj 和 Shapely。运行 `python -B -m unittest test_admission` 核验同母条件与未知标签的解析。 [复算代码](study.py)
