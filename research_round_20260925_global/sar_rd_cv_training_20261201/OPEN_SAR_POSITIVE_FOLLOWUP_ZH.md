# OpenSAR 高置信船舶正例的有界获取复查

2026-12-01 · 固定发布 e90a0c0465cfb8484b4f356ef968d976054f453a · [首轮入场核查](OPEN_SAR_INTAKE_ZH.md)

- 从公开发布端各读 47 MiB 的训练、验证 RC 归档前缀，均经 HTTP 206 验证起始字节为 0。另完整读取训练、验证 XML 归档 466,628 与 54,390 bytes。累计 99,087,162 bytes（约 94.50 MiB）。
- 依据发布 XML 筛选 Is_Vessel=True、Confidence=HIGH、距压框坐标有效的候选，计训练 388、验证 33 个裁片。读取 25 个训练 RC 成员头和 24 个验证 RC 成员头，没有命中已筛选的正例。RC 流停在限定字节内，末尾不保证成员载荷完整。只登记归档包中出现的编号。训练段从 1778 到 1813，验证段先到 2052，随后读到 503、504、506、507。
- 后续可以 569（验证，同场景的下一子波束已开始出现）作定点目标。仅从标注与成员排序推测其可能出现在更远位置。文件没有被证实支持按成员名随机访问，也未实际取得该数组。训练目标仍以 275、395 等高置信候选为起点。
- 本次真实正例读回 0，RD 船舶监督训练与检测评分均未执行。距压慢时间框在未来只用于提出有标签提示的时窗，仍需独立核验对应回波和全搜索域背景。

[训练归档](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/main/train) · [验证归档](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/main/val)
