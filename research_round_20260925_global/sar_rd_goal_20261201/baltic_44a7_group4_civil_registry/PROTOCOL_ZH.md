# 44A7 第 4 组实测水域的独立档案与年度船籍核验

研究对象为 **2024 年 10 月 26 日** Sentinel‑1A RAW 44A7 IW3 VV 第 4 组。恢复原锁定两个快时柱段、**6,602 个 250 m 水格、412.625 km²** 及每格已有 64 脉冲窗指派，要求两个原几何摘要相同。复核原丹麦参考使用采集日公开日档的相同 CRC、同样的民用过滤及两侧各 30 秒的插值。原已知该组固定检测器有一条未关联民船位置，两个报警分支及其阈值沿用历史盲测，不为此次档案核验重调。 [原第 4 组预案](../baltic_44a7_group4_blind_transfer/PROTOCOL_ZH.md) · [原面积锁](../baltic_44a7_group4_blind_transfer/prelock.json) · [原参考计数](../baltic_44a7_group4_blind_transfer/ais.json)

第二接收源为 Figshare 公开 AIS 档，复用第 1 组已经检验的等长字节读取和 2024‑10‑26 05:08:08–05:09:40 UTC 条件。第 4 组使用自己的包头时间、实际盲扫网格及对应脉冲窗。要求一个广播键在原窗首、中、尾均能双侧插值并在同一格内。报告是否与官方已知参照同键、同窗及位置差值，也报告第二源独有的位置参照，但不从混合 AIS 投影推断民用身份。对官方已经锁定的键，额外以**采集年份 2024**在 Kystverket 公开历史船籍查询船型，单独以原采集日期查询静态消息。只保存聚合，不保存标识符、船位、回波或报警坐标。 [第二 AIS 来源与结构](https://doi.org/10.6084/m9.figshare.29062715.v3) · [Kystverket 公开 API](https://kystdatahuset.kystverket.no/ws/swagger/index.html)
