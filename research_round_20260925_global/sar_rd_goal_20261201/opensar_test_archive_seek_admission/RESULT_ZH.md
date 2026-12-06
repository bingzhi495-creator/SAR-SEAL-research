# OpenSAR 作者测试母景的定长随机读取核查

用额外 **99,091,456 B（94.501 MiB）**实查固定测试归档和标签，低于 96 MiB 限额。**1D44 和 2228 两个独立母景新增实读阵列为 0**。目前核实的固定公开入口，没有提供可由该预算跳到这两个母景的成员目录或逐裁片文件。 [作者固定发布树](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a/test) · [目录与范围回执](archive_index_receipt.json)

- 作者固定发布根和递归测试树返回完整 HTTP 200，名录列出 4 个测试归档，未列单裁片或压缩索引。作者项目页面可读，项目 GitHub Release API 返回空列表。公开的人工复核 CSV 只提供文件名及分区，未给压缩偏移。
- 距压归档 HEAD 确认可请求字节段，对象总长 **4,226,758,338 B**。距压及原始回波两档的末 **262,144 B** 匿名返回 HTTP 206，末尾均缺失 seekable Zstandard 标准尾魔数。另在距压归档的 1/8 至 7/8 七处，各精取 **262,144 B**，均没有找到可见数据帧起点，也没有明文成员名。有限分段不能排除其它位置的拼接帧或发布途径。 [Zstandard seekable 规范](https://github.com/meta/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
- 进一步实读连续 **92 MiB**，从字节零按 Zstd 块边界解析，在首帧走过 **923 个完整压缩块**至字节 **96,349,037**，未见首帧终止。该前缀完整解出 **45 个**距压 TAR 成员，均归属于先前已评的 **4681／IW1**。尾部未完成成员也属该母景。 [实际连续前缀回执](prefix_inspection.json)

两个目标母景的成员压缩偏移仍未核实。本次没有访问整档、单独保留回波阵列或新增评分。独立复跑分别执行 `python -B index_probe.py NEW_INDEX_RECEIPT_JSON` 和 `python -B prefix_probe.py`，两脚本共请求约 94.501 MiB 科学与标签档案。 [范围探测](index_probe.py) · [连续前缀检查](prefix_probe.py)

