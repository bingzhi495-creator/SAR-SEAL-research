# 厄勒海峡 Limhamn 小船港岸基相机历史核验

2024‑04‑03 Sentinel‑1A C1E0 的原始母景和同次 IW2 聚焦突发都覆盖瑞典 Limhamn 小船港的公开参考点。港口参考点距已实测的第 33 组共同支持区最近 **1.212 km**。实际查询港务运营方列出的 **9 路**相机图像地址，9 个 Internet Archive 当日索引均完整返回 HTTP 200，均无 2024‑04‑03 的公开收录记录。没有取得同期曝光，因此没有新增可评分的船舶标签或可验证的共同可见水域。 [小船港相机](https://www.smabatshamnen.se/webcam/) · [查询回执](receipt.json) · [原有第 33 组实际支持](../denmark_april_iw2_focused_reference/RESULT_ZH.md)

## 实际覆盖

| 核验范围 | 结果 |
| --- | --- |
| 母景 C1E0 | 05:24:34.688–05:25:07.088 UTC，港口参考点在母足迹内 |
| 同次聚焦 IW2 `359447` | VV、VH 各一条，均覆盖港口参考点，05:25:04.544–05:25:07.667 UTC |
| 第 33 组既定共同支持 | 18 个 500 m 格。参考点到支持区边界 1.212 km |
| 第 30 组既定共同支持 | 24 个 500 m 格。参考点到支持区边界 20.380 km |

使用 CMR 发布的同轨道、同数据条带目录多边形；格网转 UTM 33N 计算距离，未将港口参考点当作每台相机位置或相机视界。小船可辨性、有效相机视场和实际雷达搜索面的交会需要同期原影像。 [港口参考点表](https://www.havneguide.dk/sites/default/files/2025-05/frihavnsordningen-fh25.pdf#page=1) · [瑞典官方港图，第 68 页](https://www.sjofartsverket.se/globalassets/om-oss/lagrum/sjofs/2010-2014/2013-4.pdf#page=68) · [VV 突发](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2918401326-ASF) · [第 30 组格网](../denmark_other_iw2_admission/grid30_500_common_minus6.json)

## 历史影像

运营方说明实时图像每分钟更新。实际选读港口入口及两路西向相机的现时 JPEG 头，三个对象均 HTTP 200 且为 1,920×1,080，头内未找到原始曝光 EXIF 时间。九路另逐一查最近收录时刻，收录时刻最近的是港务办公室东向，2024‑03‑30 15:48:51 UTC，比第 33 组参考时刻早 **308,174.045 秒**。实际历史 JPEG 头可匿名读取，返回尺寸 2,688×1,512，档案时间响应头与索引一致。另一路 2024‑03‑30 收录在 15:48:20 UTC，其余七路最近为 2023‑06‑28。可验证的时间是档案收录时刻，实际曝光和完整历史留存仍未知。 [Internet Archive API](https://archive.org/help/wayback_api.php) · [九路字段和返回值](receipt.json)

同港另一公开相机目录 TouriSpo 的实际日期选择器从 **2026‑04‑17** 开始，本次显示五条近期图像链接。目标日早于最早可选日期。不同公开页面可引用同一相机，页面数不计为不同观测平台。 [TouriSpo 公开日历](https://www.tourispo.com/museum/disgusting-food-museum-malmoe/webcam/harbor-malmoe-limhamns.htm)

保留公开目录、匿名距离和传输摘要。该结果适用于上述公开地址和时段，海面实际船数和未判定报警仍未知。用 `python -B probe.py CONTINUATION_ROOT receipt.json` 可复核，输入为已发布的续作目录及其中的两份固定格网。 [核验规则](PROTOCOL_ZH.md) · [程序](probe.py) · [收据](receipt.json)
