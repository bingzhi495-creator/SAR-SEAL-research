# 两个补充商港采集的入场核验

这两个公开条目是在原三个正式确认之外按产品、公开时间与 AIS 可得性查到的。均实读 CPHD、SICD 头、实际矢量时钟和部分复样本，取得同次产品与聚焦地理编码资产的匿名范围读。下表船数只用货船／油轮衍生完整日分区和双方目录的共同名义足迹。完整 NOAA 日包获匿名范围可读性校验。两地有效水面、雷达报警和全日评分尚未计算。

| 商港 | 原生形状、极化 | 全发射期、中心短窗、前后各 60 秒的参考数 | 前后各 120 秒 |
|---|---|---:|---:|
| 休斯敦船舶航道，2025-12-04 | 95,938×39,200，VV | 1／0／0 | 1 |
| 巴尔的摩港入口，2024-03-28 | 48,997×135,000，VV | 0／0／1 | 2 |

休斯敦完整发射为 UTC 15:54:00.003328 至 15:54:14.765499。中心 64 脉冲为 15:54:07.452393 至 15:54:07.462076。唯一同期直接报位为 15:54:09。子档全日 118,928 行，通过 ZIP 成员 CRC 核验。官方全日路由支持 206，大小为 187,609,071 字节。[发布方产品](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/8947f8dd-0234-4d8d-a535-b082a929cfc0/2025-12-04-15-54-07_UMBRA-07/2025-12-04-15-54-07_UMBRA-07.stac.v2.json) · [NOAA 日档](https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-12-04.csv.zst)

巴尔的摩完整发射为 UTC 03:28:58.005015 至 03:29:07.388897。中心 64 脉冲为 03:29:02.738074 至 03:29:02.750134。子档全日 145,041 行，通过 ZIP 成员 CRC 核验。官方全日路由支持 206，大小为 215,015,096 字节。[发布方产品](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/0baf46cc-2755-45f0-ac7b-1402a8b0fc4c/2024-03-28-03-29-02_UMBRA-08/2024-03-28-03-29-02_UMBRA-08.stac.v2.json) · [NOAA 日档](https://noaaocm.blob.core.windows.net/ais/csv2/csv2024/ais-2024-03-28.csv.zst)

产品采用 Umbra 的 CC BY 4.0。货船和油轮只是原始民船来源的一部分。现有匹配规模支持两种独立的小样本对照，单景工程验收仍缺足量同步标签与覆盖独立性核验。[Umbra 开放资料说明](https://registry.opendata.aws/umbra-open-data/) · [AIS 衍生资料](https://zenodo.org/records/22169952) · [NOAA 原始资料说明](https://coast.noaa.gov/accessais/)

