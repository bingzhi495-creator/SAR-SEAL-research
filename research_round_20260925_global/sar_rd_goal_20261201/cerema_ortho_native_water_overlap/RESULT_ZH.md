# GéoLittoral 航摄影像与公开 Sentinel‑1 L0 的水域联合筛选

在 145 个已核实的公开 RFInject 母景中，法国 Cerema 本次实际审阅的航摄发布包增加 **0 km²** 同时满足时空门槛的独立光学水域。法国本土 CAB1 的原始母景名义足迹包含约 **9,791.14 km²** 开放水面，过境时该近岸范围在日出前。法属圭亚那完整逐张曝光目录虽可匿名取得，但距唯一进入宽区域预筛的原始母景 **207.30 km**，日期也隔开六年以上。整景检测工程指标未评分。[ESA 原始归档](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Cerema 官方发布](https://www.geolittoral.developpement-durable.gouv.fr/telechargement-et-flux-de-donnees-a802.html)

## 逐张曝光和面积的实际覆盖

匿名实读并复核三个完整 ZIP 的内部 CRC，合计 65,144 B。法国国家目录的现行航线和曝光中心条目说明对外提供的这批明细为法属圭亚那。三个文件实际各含 **860 个曝光中心、43 条航线、48 个 RGB 索引瓦片**。860 条 UTC 均精确到分钟，覆盖 2018 年 8 月 23 日至 11 月 10 日的 16 天，记录的太阳高度范围为 24.92° 至 77.64°。瓦片索引与 Natural Earth 1:10m 海面在当地 UTM 粗略相交为 **9,248.05 km²**。面积按瓦片边界计算，是制图覆盖的上界，尚需有效像素和曝光足迹核验。[曝光中心](https://www.data.gouv.fr/datasets/ortho-littoral-v3-position-des-nadirs-centre-des-cliches) · [航线](https://www.data.gouv.fr/datasets/ortho-littoral-v3-axes-de-vol-ortho-livres) · [海面定义](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/)

母景 5659 的采集为 2025‑01‑19 09:21:43–09:22:16 UTC。它是 145 个母景里唯一与较宽法属圭亚那筛查框相交的一景。按同一坐标系比较，其与已发布 RGB 索引的相交面积为 **0 km²**，覆盖内曝光中心为 **0**，距最近曝光日 2,262 天。已从匿名 RFInject 普通入口读取确切 VV 数组说明，本轮未取得匹配的航空照片或测试船位。[5659 原始数据入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20250119t092143-20250119t092216-057511-07152b.zarr)

## 法国本土过境及访问范围

CAB1 的采集为 2020‑12‑27 06:06:40–06:07:13 UTC。NASA 科学母产品为 G1988015384‑ASF，另有 G1988015417‑ASF 元数据兄弟条目。两个时间戳相同，按一次过境计。RFInject 的 VH 数组说明也可匿名实读。使用 NOAA 太阳方程，在北部近岸与母景公共区域边界每约 0.02° 取样，过境首尾太阳高度为 **−16.97° 至 −14.91°**。本轮实际取得的 Cerema 逐张目录没有本土曝光时钟。该天文结果约束同期普通日照 RGB 航摄，其他类型的现场传感资料尚待证明。[CAB1 官方科学母产品](https://cmr.earthdata.nasa.gov/search/concepts/G1988015384-ASF.html) · [CAB1 公开 VH 入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1b-iw-raw-s-vh-20201227t060640-20201227t060713-024884-02f5f6.zarr) · [NOAA 计算公式](https://gml.noaa.gov/grad/solcalc/solareqns.PDF)

官方目录对航线和曝光中心的许可字段为未注明，GéoLittoral 对基础正射影像另有使用说明。旧 WFS 入口实测返回停用页面，现行 WMS 在本轮连接超时。实际分析仅用直接公开的三份索引文件。汇总回执与脚本保留稳定入口、源指纹和覆盖结果，未保存照片、单张位置或原始复回波。[官方访问及使用条件](https://www.geolittoral.developpement-durable.gouv.fr/acces-aux-donnees-et-metadonnees-a1108.html)

