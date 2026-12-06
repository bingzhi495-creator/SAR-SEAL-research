# Ancona E642 近时记录的独立时钟与身份复核

E642 唯一在 ±5 秒内的岸站报位**早于官方 IW1 202720 突发 4.914 秒**。在本公开记录时间上假设加 5 秒，有一条报位落在官方突发内。零偏移或 ±1 秒均为零。加 10 秒也为零，因为报位已越过官方突发范围。这里的偏移只作敏感性，没有设备校准支持，官方突发时间也不能替代逐位置有效照射时段。 [原独立岸站档案](../ancona_e642_terrestrial_ais/RESULT_ZH.md) · [固定更紧时窗](../ancona_e642_terrestrial_ais/TIGHT_WINDOWS_ZH.md)

同一匿名位置键离突发中点最近的前后岸站记录分别为 **5.353 秒**和 **354.647 秒**，前后相隔 **360 秒**。两端净位移为 **11.12 m**，球面净变化约 **0.031 m/s**。这只说明两个稀疏端点近，实际路径、瞬时速度、发射时钟仍未核。当地台站归档已知按键只保存间隔超过五分钟的数据，原固定 ±30、60、180 秒口径都没有同键的双侧夹持。 [公开台站](https://www.iz6cus.it/progetti/ais-decoder/) · [固定解码器](https://github.com/codepuker/ais-decoder/blob/b944c6e9302edf4f5ee3980f6a8344dfe2ce322d/decoder.php#L185-L252)

| 信息源 | 实际或官方核查 |
| --- | --- |
| ITU MARS 公开船台登记 | 表单、精确查询与公开详情均返回 HTTP 200，这条近时记录有 1 条当前船台登记。独立已知民用客船的正对照同样命中 1 行，能打开公开详情。该候选详情没有确认 2022 年同期登记或明确民用船种。 |
| GFW 公共在场产品 | 数据说明实际可读，公开在场产品按每船每小时一个位置生成。未读取到满足本次秒级条件的独立船位。 |
| exactEarth／Kpler 历史位置服务 | 匿名 GetCapabilities 请求返回 401。公开文档的历史能力与可匿名实际获取分列。 |
| 公开 RFInject 的 145 个普通母景 | 145 个公开母景中，只有 E642 落入以 Ancona 港为代理点、文献给出的 45 海里名义接收范围，最近其他名义足迹距代理点约 172.9 km。此值为球面距离，经度纬度目录多边形用于定位最近点。 |

[ITU MARS](https://mmsapp.itu.int/mmsapp/shipstation/list) · [民用客船正对照权威记录](https://vocab.nerc.ac.uk/collection/C17/current/BMQJ/) · [Ancona 台站的覆盖说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC8070621/) · [GFW 在场产品字段](https://api-doc.globalfishingwatch.org/our-apis/documentation/docs/v3/general-api-doc/key-concepts/) · [Kpler 历史位置说明](https://servicedocs-sm.kpler.com/historical-vessel-points-and-tracks-hvp-hvt/)

本次仍没有新的独立同期正例、民船身份及工程评分。脚本重新读公开 7z，核验全年 5,040,655 条与当天 14,492 条，保留匿名数值。运行 `python -B verify_clock.py DATA`，重复加 `--verify`，已有台站和雷达目录使用普通入口。 [匿名聚合](results.json) · [复算](verify_clock.py) · [复核摘要](verification.json)