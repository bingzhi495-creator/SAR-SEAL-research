# iVision-MRSSD 原始发布包的源景核查

从 DataONE 实读 Harvard Dataverse 发布者的原始 JSON‑LD。对象共 **3,683 字节**，SHA‑256 与 DataONE 的内容标识一致。其分发字段给出 Harvard 数据文件 **7122075**，归档总长 **1,496,320,799 字节**。普通匿名 GET 按 Harvard 的原生下载流程返回 HTTP 303，随后分段读取取得匹配的 HTTP 206 和 `Content-Range`。记录中只保存固定源地址和匿名交付域名。 [DataONE 原始分发元数据](https://cn.dataone.org/cn/v2/object/sha256%3A9979b4ce4ce553cf710c715b91627d461fa751ab594b4c98a4fd23eb9c2ec08a) · [Harvard 固定档案](https://dataverse.harvard.edu/api/access/datafile/7122075)

从 RAR5 的 Quick Open 索引读取 11,544 个缓存图像头，再核对缓存条目原始偏移之间的 16 个缺口。在合计 **2,750,321 字节、19 次 HTTP 206** 的目录读取中，解析了 **23,180 个普通文件条目**及 9 个目录。两个层次的 CRC 分别用于核对缓存结构和成员文件头。文件为 11,590 个 JPG、11,590 个 TXT，训练、验证、测试各有 8,112、2,318、1,160 个一一对应的图像和标注。完整文件目录中没有单独的源景清单、地理配准文件或完整的秒级采集时间。 [RAR5 格式说明](https://www.rarlab.com/technote.htm) · [目录回执](scan_complete.json)

作者表 2 记录 **10 个 Sentinel‑1 输入影像**。公开目录的 Sentinel 裁片为 `Sen_<编号>_<行>_<列>.jpg`，包含 01–95 共 95 个内部编号。缺少内部编号到输入影像的公开映射。这些编号无法核实为独立卫星采集，也无法按平台、轨道、datatake 和 UTC 与 145 个 RFInject 原始母景配对。第三方复刻的两个公开训练与分析笔记本均沿用类似的训练目录结构，没有给出卫星源景编号。 [原论文表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10471922/pdf/#page=5) · [公开复刻源码](https://github.com/mebrahimi2/SAR-Ship-Detection-YOLOv12m/tree/52317b2f89ce3e3c425997ae0be637dd57b89f3b)

检查图像内嵌元数据时，从具有 RAR 未压缩 JPG 成员的全部 **34 个** Sentinel 内部编号各取一个代表裁片。34 项原地成员头与缓存匹配，34 项 JPEG 均解析到图像扫描段，33 项只有常见 APP0 格式段，1 项另有 APP1 元数据段。检验均未发现完整 Sentinel‑1 ID。其余 61 个内部编号的裁片压缩数据和其他裁片的内嵌元数据保留为未检查。该补查的 69 次 206 合计 **1,152,931 字节**，其中包括对同一索引的复验。 [裁片头抽样回执](stored_jpeg_samples.json)

本轮正式评分船舶和水面面积新增均为 **0**。与 RFInject 的同次重合情况保留为未知。 [固定方案](PROTOCOL_ZH.md) · [复算程序](probe.py)
