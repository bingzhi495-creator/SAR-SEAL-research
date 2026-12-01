# 公开实测船舶距压回波与标注配对

2026-12-01。固定 OpenSAR Insight 版本 `e90a0c0465cfb8484b4f356ef968d976054f453a`。统计的是发布者标注和实测回波的对应。 [公开数据](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a)

以 32 MiB HTTP Range 分段读取、检查范围和长度，在本地恢复顺序解压流。训练、验证、测试沿用发布者的互斥采集组。每个裁片使用 VH 极化，原始归档另含 VV 极化。匹配同 ID 的复数距压阵列和 XML，核对采集日期、校验值、形状、有限值以及框是否完整落入阵列。标签采用发布者在距压慢时间与斜距坐标中提供的 HIGH 船舶和 HIGH 非船候选。未标注区域留作未知。可用对象在 RD 多普勒轴上的真实位置和整个海域目标完备性仍需独立核验。

| 入场划分 | 采集组 | 含船裁片 | 有界船舶对象 | 含明确非船候选的裁片 | 有界非船对象 | 两类兼有裁片 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 初始训练前缀 | 2 | 78 | 120 | 50 | 126 | 11 |
| 全部训练 VH | 10 | 379 | 527 | 306 | 714 | 49 |
| 全部验证 VH | 2 | 33 | 42 | 57 | 153 | 9 |
| 全部测试 VH | 3 | 189 | 264 | 175 | 753 | 39 |

初始训练截于第 78 个有界 HIGH 船舶裁片，ID 5860，两类按同一连续 VH 顺序和相同终点截取。初始训练两组的船舶数量为 101 和 19，非船候选为 125 和 1。验证两组的船舶为 1 和 41，非船候选为 25 和 128。完整训练、验证和测试分别覆盖 2,671、311 和 1,065 个不同的 VH 裁片编号。完整训练记录独立保存，初始训练结果对应当时使用的样本。

表中对象数按裁片内标注计数。按采集编号和发布者全图中心像素在各类内去重后，完整训练保留 525 个船舶中心和 710 个明确非船中心，验证保留 42 和 153，测试保留 263 和 751。初始训练前缀的相应数量为 120 和 126。中心去重适用于统计覆盖区内的位置；同船跨时相身份仍可能相关。船舶与非船候选的比例受发布者候选筛选影响。

发布者的原始 XML 中，有 HIGH 船舶且带本地距压框的训练、验证、测试裁片分别为 388、33、195 个。对应的明确 HIGH 非船候选分别覆盖 308、57、176 个裁片。有界数量会因裁片边缘剔除对象而减少。此次获得了训练、验证、测试实测正例，入场指标用于确定哪些样本可以进入弱监督实验。评价是否完成以及是否达到指标由独立实验记录说明。

三个划分的全部 XML 和距压归档均已逐字节计算 SHA-256，六个结果均与固定版本发布者公布的 Git LFS 对象一致。训练、验证、测试距压归档的字节数分别为 10,395,354,466、1,393,837,268 和 4,226,758,338。完整性记录含每个文件的长度和摘要。[归档完整性记录](archive_integrity.json)

## 复算

同一固定数据版本的距离压缩后复数回波、完整 XML 和下列运行产生的本地阵列均保留本机。分片目录支持中断后续读。运行 `acquire_positive.py` 获取公开归档和有界船舶，使用 `--all-labels` 可同时恢复全部 XML 和裁片所属的采集组。`scan_publisher_nonship.py` 在同一缓存流筛取明确非船候选，`verify_public_cache.py` 以官方 Git LFS SHA-256 验证完整归档。脚本依赖 Python、requests、NumPy 和 zstandard。

```text
python acquire_positive.py LOCAL --splits train --requested 78 --min-scenes 2 --prefetch 4
python scan_publisher_nonship.py LOCAL --splits train --train-stop-id 5860
python acquire_positive.py LOCAL --splits val test --requested 1000000 --prefetch 4 --all-labels
python scan_publisher_nonship.py LOCAL --splits val test
python acquire_positive.py LOCAL/full_training --cache-root LOCAL --splits train --requested 1000000 --prefetch 12 --all-labels
python scan_publisher_nonship.py LOCAL/full_training --cache-root LOCAL --splits train
python verify_public_cache.py LOCAL
python summarize_admission.py LOCAL native_admission.json --include-full-training
```
