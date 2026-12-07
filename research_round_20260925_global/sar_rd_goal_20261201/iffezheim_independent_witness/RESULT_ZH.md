# Iffezheim 两次民用船闸过境的公开影像核验

在已核定的 2023-11-09 05:43:23–05:43:27 UTC 与 2024-06-03 17:16:30–17:16:34 UTC 原始接收段附近，没有取得可核证两座闸室是否有船的独立同期公开影像或报位。2024 年的通航限制仍可作为制度旁证。此次不追加雷达小窗，也未以通航限制判定水面为空。 [既有实读包时及通航范围](../iffezheim_rhine_closed_reach_native/RESULT_ZH.md)

| 实读来源 | 核验结果 |
| --- | --- |
| [Wikimedia 船闸影像](https://commons.wikimedia.org/wiki/Category:Iffezheim_lock) | 匿名搜索直接分类全部 79 条，共 20,543 B、无下页。原始日期字段中两个目标日均 0，只有 2023-12-16 落在目标两年内。缺失或非标准日期仍单列。 |
| [WFBW 公共直播和录像](https://wfbw.de/infothek/streamings/) | 实读页面确认存档对象是邻近的鱼类洄游通道，无船闸水面视角证明。 |
| [Baden TV 6 月 3 日原视频](https://www.baden-tv.com/mediathek/video/nach-starken-regenfaellen-so-steht-es-um-das-hochwasser-in-der-region/) | 新闻说明 Karlsruhe 一带停航，网页标注 17:03。公开 MP4 以 HTTP 206 实取前 65,536 B，影片、轨和媒体头的创建及修改时间全为 0。未核实拍摄 UTC 或船闸视场。 |
| [德国航空航天中心 DLR P04 洪水水掩膜](https://activations.zki.dlr.de/de/activations/items/ACT163/) | 实取 3,467,193 B，并验证 GeoTIFF 成员 CRC。广域栅格几何上包含两闸门点。但两闸外接框 731 格中 **704 格为 GeoTIFF 指定的 NoData 0**，其余 27 格值为 1。官方标为 17:17 水掩膜，由 Sentinel‑1 派生，无法提供独立的船体可见性和逐船身份。未从掩膜确定所用切片编号或曝光 UTC。 |

公开莱茵航运资料确有内河 AIS 接收和按月统计，未取得两次过境的逐船历史点或闸门秒级日志。近时影像或可访问的通航状态只能覆盖各自记录的对象、地点与时刻。两次正式闸室占用证据依旧为 0，新增正式评分水面 0 km²。 [莱茵航运委员会 AIS](https://www.ccr-zkr.org/en/inland-ais) · [官方按月过闸统计](https://www.ccr-zkr.org/files/documents/om/om25_I_en.pdf#page=21)

运行 `python -B check.py receipt.json --verify` 核验聚合，改用新的回执路径且省略 `--verify` 可重做实际读取。读取过程仅处理历史公开文件，保存响应摘要和聚合计数。
