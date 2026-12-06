# 波罗的海 5996 的有日期固定非船参照与丹麦港务档案

**2025 年 7 月 24 日的 Sentinel‑1A IW3 第 31 组已有 10 个独立固定非船位置进入条件支持。** 格丁尼亚海事局当日有效的第 10 号令列出已立桩的 10 个位置。10 个位置均在 5996 的母产品与第 31 组官方足迹内，分别落入 10 个完整的 500 米模型格，合计 2.50 km²。第 25 组无交点。第 14 号令列有 20 处，其主管机构标明次日即 7 月 25 日才生效，因此当日主分析只使用第 10 号令列出的 10 处。[生效日期及第 10 号令](https://www.umgdy.gov.pl/akt_prawny/zarzadzenie-nr-10-dyrektora-urzedu-morskiego-w-gdyni-z-dnia-11-czerwca-2025-r-w-sprawie-ustanowienia-stref-bezpieczenstwa-wokol-obiektow-morskiej-farmy-wiatrowej-baltic-power/) · [第 14 号令及其生效日期](https://www.umgdy.gov.pl/akt_prawny/zarzadzenie-nr-14-dyrektora-urzedu-morskiego-w-gdyni-z-dnia-8-lipca-2025-r-w-sprawie-ustanowienia-stref-bezpieczenstwa-wokol-obiektow-morskiej-farmy-wiatrowej-baltic-power/) · [第 31 组官方目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3621643842-ASF)

## 已定物理规则复核

| 现有条件 | 10 个固定参照位置通过的模型格数量 |
| --- | ---: |
| 有效斜距和静态相位 | 10 |
| 正向波束地址，标称 −3 dB／−6 dB | 10／10 |
| 正向波束地址，三种轴偏共同通过 −3 dB／−6 dB | 0／10 |
| 聚焦中点时钟，标称 −6 dB | 10 |
| 聚焦中点时钟，三种轴偏共同通过 −6 dB | 0 |

本轮只计算登记位置落入的原格，以原参数复算轨道、包头、姿态、海图和同一组物理门。包头与官方突发的实际起始时刻一致。所有 10 格的海图像元均低于最低天文潮面 10 m。10 格的先验选窗都不同于曾用于独立数值验证的固定第 724–787 行；这些选窗依托此前对第 31 组全有效距离列与所有合法 64 脉冲起点的真实回波核对。本轮没有读取新科学回波。基础位置的固定物属性与共同条件支持已核验，单个散射峰对应哪个物体、真实绝对照射与盲告警分数仍待确定。航行限制包含通航例外，监管范围不支持船数为零的推断。[既有实测全窗与海图规则](../baltic_5996_whole_water_steering/RESULTS_ZH.md) · [本轮物理回执](cells.json) · [官方原始回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20250724t045956-20250724t050028-060221-077bcd.zarr)

## 哥本哈根－马尔默港务记录

使用港务机构公开网页的日期筛选表单实际请求。2024‑04‑03 至 04‑04、2024‑10‑26 至 10‑27 两项均返回 HTTP 200 和空响应。2025‑07‑24 至 07‑25 返回 33 条港务记录，当前发布表显示状态均为已离港；2026‑11‑25 至 11‑28 的访问对照返回 50 条。港务页面列出的三个港口参考点均在 5996 母足迹之外。页面列示 ETA、ETD 与状态，仍缺独立证实的海上逐船位置与途经时钟。两次 2024 年返回为空只能说明该接口未交付请求日期的记录。[CMP 公开船舶表单](https://www.cmport.com/terminals/ships-in-port/) · [匿名请求回执](receipt.json)

波兰著作权法第 4 条将规范性法令和官方文件列为著作权客体的例外。RFInject L0 的发布说明声明 CC0‑1.0，同一存储桶的许可证正文也标为 CC0‑1.0，首行名称写成了 SLC。CMP 港务网页可匿名查询，未核实港务原始记录有开放再分发许可。本记录保存出处和匿名汇总。复算需要 requests、BeautifulSoup、PyMuPDF、shapely，条件格复算另沿用相邻波罗的海物理程序和 pyerfa 2.0.1.5。未留存个体坐标、船舶资料行或法规原文件。正式检测指标未评分。[波兰官方法律文本第 4 条](https://eli.gov.pl/api/acts/DU/2022/2509/text.html) · [RFInject L0 发布说明](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/README.md?code=true) · [同桶许可证](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/LICENSE) · [CMP 公开网页政策](https://www.cmport.com/legal/privacy/) · [目录与港务查询](probe.py) · [条件支持计算](conditional_cells.py)
