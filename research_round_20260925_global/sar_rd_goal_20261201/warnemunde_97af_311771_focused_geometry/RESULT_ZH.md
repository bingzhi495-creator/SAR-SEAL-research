# Warnemünde 97AF 的同源聚焦与民用水域

已核对公开 NBS 5A1C 的 SAFE manifest，其 Level‑0 science 唯一为原始 97AF。ASF 概念 G4442603137 提供 311771 IW1 的 VV，真实的同母景 VH 概念为 G4442603202。两极化对应 Sentinel‑1D 相对轨道 146 升轨和绝对 burst 12428232。两 ASF 概念的时窗均为 2026-12-06 16:52:20.960373–16:52:24.045763 UTC，聚焦零多普勒首行为 16:52:19.803939 UTC。目录范围为官方聚焦条目，不能直接作为原生脉冲首末。 [NBS 官方目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1D/2026/12/06/IW/catalog.xml) · [ASF VV](https://cmr.earthdata.nasa.gov/search/concepts/G4442603137-ASF.umm_json) · [ASF VH](https://cmr.earthdata.nasa.gov/search/concepts/G4442603202-ASF.umm_json)

本轮实际读取 NBS 聚焦 ZIP 元数据 **993,316 B**，包含真实 VH XML 940,566 B。聚焦图的 1,457 个方位行有有效支持。用聚焦轨道和实际有效样点掩膜，北侧港外水面、中部民用港区、南侧渠段的三个固定宽泛锚点均在 VH 有效样点内。公开地籍地理资料 ATKIS WFS 的 7 个港池和 8 个海面要素实读后，与民用框及同次 VV/VH 足迹求交为 **19.286798 km²**。两档官方类别覆盖三个锚点中的两个，南侧锚点不落在这两层。民用矩形内双极化名义几何的面积为 39.549689 km²。该水面为地图类别和雷达几何，尚无同窗水面查全。 [州地理服务](https://www.geoportal-mv.de/portal/Geowebdienste/Fachthemen/Topographische_Karten) · [匿名复算回执](results.json)

真实聚焦标注给出 PRI 582.367437 µs、rank 9 及聚焦方位首行，而生产 AUX_CAL、AUX_INS、AUX_PP1 与同次北段 311802 已实读验证的文件严格一致，直接沿用已测波束表。生产 VH IW1 −3 dB 的相对轴范围为 −0.087100° 至 +0.081944°。先验两个斜距原点用同采集批次邻段的 SWST，97AF 的实测 PDU 与生产等效原点须按该景自身包头更新。 [既有同源生产波束](../horten_311802_beam_support_audit/RESULT_ZH.md)

本步骤未读取原始波形、聚焦科学像元或 AIS。正式可独立评分水域为 **0 km²**。复算命令 `python -B -X utf8 study.py replay.json`。

