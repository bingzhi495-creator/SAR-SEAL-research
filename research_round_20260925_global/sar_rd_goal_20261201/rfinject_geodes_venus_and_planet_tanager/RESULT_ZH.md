# CNES VENµS、Planet Tanager 与安科纳 AGEA 历史航摄准入

CNES VENµS 的 151 次实际曝光时空查询全部成功，均返回 0 项。Planet Tanager 公共样本中有 23 对同日配对，实际单项时间接近的最小差为 1,359.582 秒，23 对均无名义母景交集。安科纳的 20 cm AGEA 影像存在真实图幅，但本次读取的逐图幅元数据未给实拍时刻。本轮新增可正式评分海面 0 km²。[CNES GEODES 产品查询文档](https://geodes.cnes.fr/support/api/) · [Planet 公开 STAC](https://www.planet.com/data/stac/tanager-core-imagery/catalog.json) · [Marche 发布说明](https://www.regione.marche.it/Regione-Utile/Ambiente/Cartografia-e-informazioni-territoriali/WMS)

## CNES VENµS

使用 VM5 L1C、L2A 单次曝光产品，空间分辨率约 4.1 m。对 RFInject 的 145 景逐景用母景外框和母产品首尾各扩 180 秒查两个集合。对 E642、44A7 和 5996 再查严格时间及同 UTC 日期，增加 6 次。已有公开产品可在其已知秒级时窗、足迹范围复得两个处理级别。无任务日期和另一地点均返回零。以产品的 `start_datetime` 和 `end_datetime` 筛查曝光。例如已知产品实拍为 2023-10-16 14:29:14 UTC，STAC 的 `datetime` 为 2024-11-22 11:28:35.216 UTC，因此查询不能用后者代替原始采集时刻。[THEIA 任务及复访说明](https://www.theia-land.fr/en/blog/product/venus/) · [GEODES 字段说明](https://geodes.cnes.fr/metadonnees-offertes-par-lapi-stac-de-geodes/) · [主回执](receipt.json)

## Planet Tanager

遍历九个公开主题的 276 条单项链接。去重后 153 个产品键。产品键编码至百分秒，对全 145 景做时间筛查。对 23 对同日候选，实读 18 个不同单项的 STAC、复核完整时刻和产品面，未读取资产。Planet 公开样本范围独立于已有 Carbon Mapper RGB 目录，且不代表商业全档。5996 的四个同日候选有三个属于拉普拉塔河口附近，约在 14:48:26–14:48:35 UTC，精确尾端间隔最短约 9 小时 48 分。另一个在美国犹他州，时间相差约 14 小时。该批样本的三十余米像元仍需按船体大小单独验证可见性，即使未来出现同期产品。[Planet 公开样本条款及目录](https://www.planet.com/data/stac/tanager-core-imagery/catalog.json)

## 安科纳岸区航摄

在 E642 名义面内固定 13.49–13.55°E、43.59–43.65°N 的港区和近岸小窗。查到 8 个 20 cm AGEA 2022 主体图幅，全部项目级 XML 匿名成功。目录图幅并集在小窗内为 30.113620 km²，与 Natural Earth 海面名义相交 12.368281 km²。记录出现的是目录生成、同步和修改日期。拼接服务缺少公开逐图幅曝光时间字段，本次没有形成同次船舶参考。保持检查范围局限在这个安科纳窗口；若另有可核用的航线曝光档，仍需对时和检验可见水面。[AGEA 官方服务](https://geoportale.agea.gov.it/image/rest/services/AgEA/Ortofoto_AgEA_2022/ImageServer) · [岸区图幅及时钟回执](agea_receipt.json)

ASI 已公开指向 GEOSS 的 PRISMA 元数据入口。此环境实查该链接未完成 TLS，文档中的旧 OpenSearch 入口返回 404，ASI 影像站转入登录页。PRISMA 无可验证的时空返回，本轮保留未检查状态。波兰 GUGiK 公共航片 WFS／WMS 请求未从当前环境完成连接，亦保留未检查。[ASI PRISMA 目录通告](https://www.asi.it/en/2023/08/the-catalogue-of-prisma-acquisitions-is-now-freely-available-on-geoss-portal/) · [GUGiK 公开航片索引](https://www.geoportal.gov.pl/en/data/photogrammetric-aerial-imagery/)

`python verify.py` 可离线复核。`python probe.py <普通目录缓存> <新回执>` 重查光学产品；`python agea_pilot.py <同一目录缓存> <新回执>` 重查安科纳岸区。均依赖普通公开母景索引与海面缓存。输出只保留公开元数据摘要和派生统计，没有读取像元或雷达回波。