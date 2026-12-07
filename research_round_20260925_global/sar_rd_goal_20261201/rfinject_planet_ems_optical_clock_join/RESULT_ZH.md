# Planet 与 Copernicus EMS 公开光学档案的 RFInject 同期筛查

与 **145 个**已核验的公开 Sentinel‑1 IW 原始母场逐一配对，两种独立光学资料在各母场前后 **180 秒**内均未给出可评分的同期海面。Planet 的公开选定目录没有同窗场景。Copernicus EMS 的已读取任务中，最近的同地高分辨率光学映射来自 `79BF` 对应区域，仍晚 **319,858 秒**，约 **3.70 天**。本分支新增正式可评分整景 **0 幅**、海域 **0 km²**、已确认船体 **0 艘**。[原始母场目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [实读回执](receipt.json)

## Planet 发布方公开档案

读取 Planet 历史公开 SkySat、灾害样例和教育样例，以及 Source Cooperative 上 Planet Crisis Response 当前所列事件。根目录之外 **133 个**对象全部返回 HTTP 200，包括 35 个目录、73 个集合、25 个带实际拍摄时标和几何的场景条目。73 个集合的公开时空范围均不能同时覆盖这批母场之一。回执 `planet.nodes` 中的 25 个 `type=Feature` 各有 `capture_utc` 和有效几何字段，代码将它们逐条与 145 个母场时钟比较，共 **3,625 次**。`planet.item_clock_checks` 只列已进入前后 180 秒的配对，因此为空。Harvey 历史样例实读到 2017‑08‑31 的精确拍摄时刻，早于原始母场最早的 2019‑03‑10。牙买加 Melissa 档案也查了两组事前参考图，不以灾害发生时间代替采集时间。未展开大规模的非目标光学分支，未读取影像像元。[Planet 历史公开 STAC](https://www.planet.com/data/stac/catalog.json) · [Planet Crisis Response](https://source.coop/planet/disasterdata)

## Copernicus EMS 制图档案

公开综合目录 **1,071 个**任务，其中 876 项为应急响应。专用明细目录列出 270 项。用母场前后 14 天、名义轮廓距任务中心不超过 4° 的宽筛查保留 6 个任务，再使用产品标注的曝光时刻和制图范围配对。4 个任务返回 HTTP 200，2 个旧任务的明细接口返回 403。补读这两份公开任务页，分别为希腊—保加利亚边界山火和奥地利阿尔卑斯洪水，源图曝光时刻仍未取得。四个可读任务按任务内去重共 69 条带时刻的输入记录，其中仅 `EMSR728` 的 3 条光学输入在名义制图范围内与 `79BF` 相交。最近的是 SPOT‑6，拍摄于 **2024‑06‑07 10:08 UTC**，距雷达窗口终点 319,858 秒。官方控制 `EMSR842` 实读到 GeoSat‑2 和 Pléiades 两条分钟级曝光时间。任务中心只用于筛查，制图范围只用于几何预筛，源图有效像元和水上可见性未核。EMS 允许公众读取制图产品及输入元数据，源卫星像元另有访问条件。[山火任务页](https://mapping.emergency.copernicus.eu/activations/EMSR638) · [洪水任务页](https://mapping.emergency.copernicus.eu/activations/EMSR414) · [官方明细 API](https://mapping.emergency.copernicus.eu/about/how-to-harvest-cems-mapping-data/emergency-response-data/) · [源影像访问说明](https://mapping.emergency.copernicus.eu/about/using-of-earth-observation-data/)

145 个母场覆盖 2019‑03‑10 至 2025‑08‑25。时间比较使用产品名中的完整雷达区间和光学拍摄时间。范围内一次可复算请求共读取 **1,765,003 B** 公共元数据和状态响应。档案中没有合格同期观测，意味着该路线无法确认当时海上目标及空水域覆盖。运行 `python -B probe.py ORDINARY_CMR_CACHE --output receipt.json` 复算，需要 `requests`、`shapely` 和已核验的普通 CMR／CDSE 目录缓存。[复算脚本](probe.py)
