# Ai2 专家船舶标注与匿名原始回波的覆盖交叉

Ai2 公共维护仓库的 SQLite 快照实读 18,935,808 字节。按作者的 Sentinel‑1 船舶点检测用途筛选，涉及 2,913 个聚焦产品记录、39,954 个标注窗及 61,655 条点标签。按产品和像素坐标精确去重后为 61,617 条。该计数来自当前公开文件和上述查询，表示图像点标签数。作者论文另外报告 55,499 个由海事专家标注的船位，论文口径与仓库快照的具体差异尚未核实。[作者论文 §2.2](https://arxiv.org/html/2312.03207#S2.SS2) · [固定仓库快照](https://github.com/allenai/vessel-detection-sentinels/tree/60b003d059937a9fcddbf6e1c9b64c00c33c0279)

用 145 条已核实的公开 RFInject Level‑0 母产品时间区间，与 Ai2 产品的 UTC 采集时刻比较。18 个 UTC 日期有交集，共形成 193 对同日产品。最接近的一对距离原始片段边缘 **126 秒**。保守地在 RFInject 每个片段起止各扩 70 秒后，仍为 **0 对**。因此这一交叉没有增加能同时使用专家标注与匿名复数回波的评估区域，未计算模型指标。范围仅及发布的两个输入快照。[匿名原始档案](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [原始清单](../independent_pass_inventory/inventory.csv) · [计数和源指纹](receipt.json)

作者共享的标签按窗口组织。未来即使取得同次原始产品，仍须核对窗口是否完整标注、可判船尺度、母景隔离与复数回波的可搜面积。发布结果用 `python -B audit.py INVENTORY.csv receipt.json` 复算。程序只对作者固定快照建临时只读查询，退出即清理。两次独立获取的聚合输出逐字节一致。复现文件不包含标注库、逐船位置、瓦片或权重。[复算入口](audit.py) · [复验](verification.json)
