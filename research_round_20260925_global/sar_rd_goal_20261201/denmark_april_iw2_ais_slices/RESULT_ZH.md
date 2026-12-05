# 丹麦官方 4 月 3 日 AIS 日档的短字节读取核验

提供方公开 ZIP 当前使用固定 ETag，官方对象长度 549,963,316 字节。对其中 117,600,000、118,000,000、118,400,000 三个偏移分别实读 262,144 字节。在总计 786,432 字节的初次试验中，每个响应为有效的相邻 HTTP 206 范围，整组用时约 14 秒。每个偏移另对前 131,072 字节核查 DEFLATE 块头并尝试按 CSV 列结构识别持续有效行，三段均未恢复可信的 CSV 行。未筛查具体 AIS 位置或计算命中率。 [发布方历史 AIS 入口](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) · [初读](pilot.json) · [结构复核](pilot_structure.json)

从字节零的单独 131,072 字节阳性对照可确认 ZIP 成员头和 DEFLATE 方法。使用正确起点能解出 6,949 个含完整日期的单调时间行，覆盖 00:00:00–00:00:44 UTC。在中段候选块起点，使用未知历史字典代替真正的 32 KiB 字典，少量候选虽可解码成数万字节，但首个短读出没有恢复行间换行符，也没有形成可检验的 05:25 船位。RFC 1951 允许块间回引，字节范围和动态块头本身不足以恢复全部记录。该游标试验没有证明带已核验字典的内容索引不可行。 [DEFLATE 规范](https://www.rfc-editor.org/rfc/rfc1951.html) · [并行 DEFLATE 解码的字典与误识别问题](https://arxiv.org/abs/2308.08955)

发布方历史入口指向公开 ZIP。公开 Open Waters 源码的默认丹麦档案导入起始日期为 2025-10-01，早期匿名航迹会按分钟舍入。Global Fishing Watch 的全球船舶存在产品选择每船每小时一条，发布方亦说明一般不能下载原始 AIS。这两个公开方案在所核实的文档口径下都不足以复现预登记的 2024-04-03 05:25 左右每侧 30 秒船位。dkais 提供把下载后的本地 ZIP 转为 Parquet 的方式，项目文档没有提供已托管的对应 4 月 3 日 Parquet。 [Open Waters 源码说明](https://github.com/openwatersio/aiscast/blob/main/server/README.md) · [Global Fishing Watch 每小时产品](https://globalfishingwatch.org/platform-update/global-ais-vessel-presence-dataset/) · [原始数据说明](https://globalfishingwatch.org/faqs/can-i-download-raw-ais-data/) · [dkais 资料](https://github.com/andyrids/dkais)

试验仅保存源码、响应摘要、同一对象的指纹和候选计数，未保存 AIS 原始内容、位置或直接身份。`python -B probe_blocks.py pilot-new.json 117600000 118000000 118400000 --length 131072 --byte-zero-control` 可复核第二批候选结构检查和字节零对照。正式位置核验应使用连续的可审计解码或带已验证历史字典的索引。无法恢复的区间维持未知。
