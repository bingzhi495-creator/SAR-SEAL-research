# 挪威公开航空档案与原始 IW 航段配对核查

使用 Kartverket 的公开 `Norge i bilder` 航拍元数据服务，分别提交四个已核定原生 Sentinel‑1 IW 母景的完整官方名义多边形，共取得 **1,598 条母景–项目记录**。公开项目表没有同日可确认的航拍；最近的是 D14F 与 `Nordland 2021`，项目拍摄日期字段比雷达过境早 3 天。该字段没有逐片秒级曝光时刻，仍无法确认同日独立可见船舶。正式评分海面新增 **0 km²**。[Kartverket 航拍入口](https://kartverket.no/til-lands/flyfoto) · [公开元数据接口说明](https://norgeibilder.no/dok/webtjenester.pdf) · [可核准的原始回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

| 原生母景与 UTC 日期 | 空间查询记录 | 最近非卫星项目拍摄日期字段 | 日期偏差 |
| --- | ---: | --- | ---: |
| 2BCB，2019‑06‑10 | 219 | 2019‑06‑15 | +5 天 |
| C7E5，2019‑03‑10 | 920 | 2019‑04‑16 | +37 天 |
| D14F，2021‑07‑30 | 276 | 2021‑07‑27 | −3 天 |
| 6669，2024‑03‑11 | 183 | 2024‑07‑14 | +125 天 |

直接重查 `Nordland 2021` 项目仍只返回 2021‑07‑27 的日期字段，未返回单幅编号和曝光时刻。对 D14F 名义足迹内的 Brønnøysund、Rørvik 和 Namsos 三个民用港区参考点，该项目的查询均为空。上述结果仅约束项目目录及三个港区查询点，不能排除档案中另有同日拍摄的单幅照片。Kartverket 说明单幅垂直原片目录需要 GeoID，并且该目录工具本身仅提供元数据。未申请访问或获取照片。[原片目录访问说明](https://kommunikasjon.ntb.no/pressemelding/17992443/sok-etter-flyfoto?lang=no&publisherId=17848449) · [公开服务与账户服务](https://www.geonorge.no/nib)

本次复算 8 次匿名读均成功，总计 **1,574,822 B**。飞行项目记录按发布的类型字段排除卫星和名称明确为镶嵌产品的记录。地理条件是以母景名义足迹查询项目，未确认实际波束水面、原片可见范围或清晰度。[机器可读回执](receipt.json) · [可复算脚本](probe.py)

```text
python -B probe.py --cache <ordinary-public-catalogue-cache> --out receipt.json
```
