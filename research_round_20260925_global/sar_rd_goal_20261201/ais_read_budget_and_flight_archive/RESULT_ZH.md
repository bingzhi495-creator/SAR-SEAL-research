# 原始船位档的有限字节核验与 DLR 北海外场资料

## 长滩 2025 年 12 月 19 日官方全类别档

NOAA 原始日档大小为 **257,128,157 字节**。文件头实际为 Zstandard 帧，首帧声明解压长度 **905,101,303 字节**、窗口 2,097,152 字节并带校验。对文件首、尾分别取 65,536 字节都返回 HTTP 206。文件尾缺少 Zstandard Seekable Format 的索引标识，日档目录也未提供单独的时间到压缩偏移索引。[NOAA 2025 年点位档说明](https://www.fisheries.noaa.gov/inport/item/77594) · [当日日档](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-12-19.csv.zst) · [Zstandard 可定位格式说明](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)

在内存从头解析 **17,825,792 字节**，读出 616,316 条完整位置记录。样本在当日 UTC 小时 00、01、02 各有 319,438、294,736、2,142 条。雷达名义中心 18:07:31.700 UTC 前后 180 秒在已读全国样本中均无记录。这一结果只说明读到的字节段尚未到达过境时段。没有据此推定雷达场景是否有船，也没有重算既有结果。不相交的早期样本无需再次下载。NOAA 的定界点位导出可在原始档上选择日期与地理范围，官方流程要求用户邮箱下单。已有货船和油轮子档仍为这一景实际取得的参照。[同景独立子档核验](../bounded_umbra_ais_intake/RESULT_ZH.md) · [NOAA 定界导出流程](https://coast.noaa.gov/data/marinecadastre/ais/accessais-help.pdf)

## 2026 年匿名 Parquet 替代档的实际页索引

NOAA 派生的一份公开美国水域清洗数据有 2026 年 1–6 月 181 个日分区。2026-02-19 日文件为 83,443,446 字节，点位、UTC 时间、匿名查询所需的船舶标识、速度与航向存在，清洗后字段缺少船型。对 2026-02-19 的该文件先取 65,536 字节页脚和 25,392 字节索引范围。使用 Arrow 读取的元数据及独立解析的 Apache Parquet OffsetIndex 和 ColumnIndex 验证，该文件有 **7,677,695 行、63 个行组**，每组只有一个时间页，经纬度列在各组各有一或两个页。

使用当天两次长滩公开雷达的目录时间 04:45:15.500、19:35:09.500 UTC，各前后 180 秒，以覆盖候选附近水域的同一固定外接框预检。将时间、纬度和经度的页上下界换算成行号范围再求交，每个窗口均保留 63 个行组、360 个数据页。仅标识、时间和经纬度就需 **62,926,406 个压缩字节**，包含所需字典页，超过 20 MB 的单次查询预算。因此未读取实际位置列。该结果取决于这一文件的页布局，不能外推其他发布者的 Parquet 档。[派生档卡片与许可](https://huggingface.co/datasets/BigRatz/ais-2026-clean) · [日文件索引](https://huggingface.co/datasets/BigRatz/ais-2026-clean/tree/main/clean/us) · [Apache Parquet 页索引规范](https://github.com/apache/parquet-format/blob/master/PageIndex.md)

## 有同步实测的民用研究外场

DLR 实验论文附录记录 2016 年 6 月 28–29 日北海 F-SAR 外场的同步 X、L 双波段相干观测和 AIS。第一天的 Cuxhaven 与 Helgoland 覆盖机会船舶，具备与民用参照对齐的物理条件。另有 2019 年 11 月 Cuxhaven 附近 DBFSAR 多通道外场，机载 AIS 接收机提供配对参考。这些来源证明相干测量与独立参考真实同场，但目前的 DLR 产品目录只列 RGI、GTC、INF，两个系列的资料均须向提供方申请。产品说明中的独立 RAW 文件结构和 RGI 中的聚焦斜距 SLC 属于不同处理级别。这次未核验到可直接下载的原生复数脉冲及逐报文时间文件。公开 HAXR 港区资料确有同小时匿名 AIS，其雷达数据是转扫站极坐标振幅，可以做独立的船舶跟踪实验，不能据此完成合成孔径雷达同链 RD 的验证。[外场原始论文，附录 B](https://publikationen.bibliothek.kit.edu/1000149979/149205620#page=174) · [F-SAR 官方目录](https://geoservice.dlr.de/data-assets/flly3lyccu22.html) · [DBFSAR 官方目录](https://geoservice.dlr.de/data-assets/ut65rxvgp478.html) · [F-SAR 产品说明](https://www.dlr.de/de/hr/downloads/images/institut/sar-technologie/f-sar/F-SAR_DIMS-products.pdf/%40%40download/file) · [HAXR 发布说明](https://zenodo.org/records/18759623)

以上范围核验没有保存任何逐船标识、船位或逐报文时间，也未读取雷达科学数据或运行评分。

