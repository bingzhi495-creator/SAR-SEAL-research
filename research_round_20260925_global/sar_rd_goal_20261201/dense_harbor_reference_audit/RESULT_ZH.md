# 密集商港同次原始雷达与独立参考核验

**塞得港 2021-03-29 是本次核实覆盖最大的候选。** 已读到公开 Capella CPHD 的原始产品元数据与首尾脉冲参数，并与同次聚焦 GEO 目录配对。两者共同覆盖约 **201.58 km²**，其中 **112.78 km²** 落在亚洲开发银行（ADB）独立公布的北锚地内。ADB 当日记录有 **32 次按到达日计的穿越、其中 19 次完整穿越**。这些数覆盖整日和作者定义的运河区域，无法给该卫星采集里的逐船位置或可评召回分母。核查范围内尚未取得足量且可公开使用的秒级逐船参考。[ADB 数据及许可](https://data.humdata.org/dataset/maritime-passageway-transits-during-disruptions) · [来源与数值](intake.json)

## 塞得港原始覆盖和参考边界

发布方条目为 `CAPELLA_C03_SM_CPHD_HH_20210329185145_20210329185152`。以匿名范围读取头、XML 和首尾 PVP 共 19,614 字节。实际为 70,160 × 6,327 条目、CI4、HH。GEO 与 CPHD 通过平台、模式、极化和文件名内起止码配对。CPHD 名义足迹为 201.7826 km²，CPHD 与 GEO 共同足迹 201.5839 km²。ADB 北锚地多边形为 808.1103 km²，共同足迹与其交集占北锚地约 14.0%。另两个 ADB 区域（大苦湖、南锚地）均无交集。面积以 WGS84 椭球求算，尚未扣除真实回波或推理格不支持的区域。[Capella 原始目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-03/capella-open-data-2021-03-29/CAPELLA_C03_SM_CPHD_HH_20210329185145_20210329185152/CAPELLA_C03_SM_CPHD_HH_20210329185145_20210329185152.json) · [ADB 三个区域几何](https://github.com/ADB-Data-Division/ais_passageways/blob/main/data/suez_canal.geojson)

文件名时段为 UTC 18:51:45–18:51:52，CPHD XML `CollectionStart` 加首尾 PVP `TxTime` 得到 18:51:52.000–18:51:58.831429。两种时钟的起点相差 7 秒，尚未用独立观测校正该早期产品的绝对时钟。不能用文件名直接给运动船做秒级同步。2024 年上海两个样本的名义起时与 CPHD XML+PVP 起时一致，说明这里的差值只应针对具体产品检查。[Capella 公开资料与 CC BY 4.0](https://registry.opendata.aws/capella_opendata/)

ADB 的 3,421 字节公开 CSV 为 2021-03-01 至 04-30 的 61 个日值，列含日穿越量、完整穿越量、停留与闲置时长。原文的北锚地分析确实使用同一事件期间的商业船 AIS。作者明确限制原始位置公开，所述地面接收数据还经过 5 分钟抽稀。早先论文中同景的 61 艘 SAR 计数来自聚焦图检测，现有发布未提供独立逐船水域真值。因此三种证据可用于研究海域与传感器配对，均不能直接代替实测 RD 的独立逐船标注。[ADB CSV](https://data.humdata.org/dataset/5665da77-dc27-4421-a640-9ff07effe1e2/resource/0123b5f5-daf2-487b-8443-bdda2563b68c/download/suez-canal-daily-transits-ais.csv) · [独立 AIS 研究及其使用边界](https://doi.org/10.1371/journal.pone.0320129) · [此前同景研究核验](../public_phase_catalogue_followup/RESULT_ZH.md)

## 其他实际候选

| 候选 | 实读原始 CPHD 时钟 UTC | CPHD 与 GEO 共同名义足迹 | 独立参考状态 |
|---|---|---:|---|
| 上海 2021-04-04 | 12:59:19.000–12:59:22.890175 | 101.5991 km² | CPHD 与文件名起时相差 4 秒。已查作者 AIS 日不符 |
| 上海 2024-05-07 | 21:15:44.000–21:16:11.352344 | 24.9951 km² | 已查作者 AIS 日不符 |
| 上海 2024-05-12 | 19:04:16.000–19:04:41.468643 | 24.9998 km² | 已查作者 AIS 日不符 |

大连海事大学作者发布一份 CC BY 4.0 的上海港未预处理 AIS。上海目录公开列 383 个 CSV，声明总计 12,174,573 字节。五个分散的文件首尾匿名小范围实际读到的 UTC 均为 2023-09-22 或 23。读取合计 17,408 字节文件内容，仅保留日期聚合和字段。本次抽查不能排除未抽中文件还有其他时间。按相应日期核对 Capella 公开数据桶，22 日列出 0 个对象前缀，23 日仅有 1 个 CPHD 项目且实际目录位置在美国北卡外海，不覆盖上海。[作者 AIS 发布](https://doi.org/10.17632/drntjjtcv8.1) · [Capella 目录](https://registry.opendata.aws/capella_opendata/)

## 丹麦／波兰侧的覆盖和压缩限制

已有 145 个公开 RFInject 样本的复核在严格丹麦范围内只有已知的四月和十月采集。扩展至波兰水域后，另有 2023-06-15 16:28:13–16:28:46、2024-12-18 16:28:11–16:28:44 和 2025-07-24 04:59:56–05:00:28 UTC 三个不同日期的目录候选。它们与本轮用于距离诊断的 Bornholm 区域中心最近分别约 176.3、176.6 和 168.7 km。这些数仅为空间距离，未推定接收范围。波兰 Gdynia 海事局明确运营 12 座 AIS 接收点并维护历史港航记录，所查公开入口无这三个采集时段的逐位置文件。[RFInject 开放目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [前期波兰水域结果](../independent_public_coastal_pairs/coast_screen.json) · [Gdynia VTS 官方说明](https://www.umgdy.gov.pl/en/marine-safety/vts-zatoka-gdanska-en/supporting-systems-of-vts-zatoka-gdanska/)

丹麦 2024-12-18 日档返回 206，共 552,315,940 字节。2025-07-24 日档的当年目录入口返回 404，而发布方历史桶根目录返回 206，实测为 789,080,305 字节。两者都只有一个 DEFLATE 成员，没有找到独立的时刻索引。2023-06-15 两个指定日档地址均返回 404，月包可用性未测试。仅看 ZIP 尾无法证明文件包含指定位置／时刻。已知丹麦相似清晨档达到约 05 时曾需顺序读 120.6–130.0 MB，因此本轮不从单成员前缀盲读至过境时刻。[丹麦官方档案及使用说明](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/) · [2024-12-18 日档](https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/2024/aisdk-2024-12-18.zip) · [2025-07-24 日档](https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/aisdk-2025-07-24.zip) · [此前顺序传输量](../denmark_official_october_window/RESULT_ZH.md)

核验在 40 MiB 限额内，仅保存公共链接、产品时钟、覆盖面积、匿名统计和可用性。雷达复数科学数据读取量为 0。没有读取冻结资料、持久化船位、生成候选或新评分。[机器可读回执](intake.json)
