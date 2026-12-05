# 独立民用港靠参考与船闸覆盖筛查

2026-12-05 实测。哥德堡新增一个民用渡轮泊位级参考及对应的公开实测商业原生相位历史。船闸路线取得真实业务日志正对照，现有 Sentinel-1 样本未达到时空配对。整景检测 precision、recall 和非 AIS 小船覆盖继续记为未确认。

## 哥德堡民用渡轮参考

- 官方 2026 年 11 月 STAC 列表一页完整，34 个对象含目录节点，4 条 CPHD 产品元数据。哥德堡 C18 Spotlight HH 的原生相位历史支持精确 HTTP Range。实读 8,192 字节头、11,184 字节 XML、三条 PVP 和 512 字节信号，共从 CPHD 读取 20,680 字节。CI4 大端解码得到 128 个非零 I/Q 对。CPHD 的相位历史域为 FX，传感器、极化及成像模式与本项目主 Sentinel-1 样本不同。 [Capella 官方开放数据目录](https://capella-open-data.s3.us-west-2.amazonaws.com/index.html)
- 同一产品的 STAC 起止为 2026-11-21 06:11:40.266476–06:12:40.266189 UTC。CPHD XML 的 CollectionStart 为 06:12:40.000000 UTC，以首末 PVP TxTime 作为相对秒相加得到 06:12:40.000000–06:13:39.999713 UTC。起点相差 59.733524 秒，实际对齐待核。港靠筛查覆盖两套解释的时间并集，外加前后各 60 秒，以覆盖港方分钟级记录的舍入范围。 [Capella 原产品 STAC](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2026/capella-open-data-2026-11/capella-open-data-2026-11-21/CAPELLA_C18_SP_CPHD_HH_20261121061139_20261121061239/CAPELLA_C18_SP_CPHD_HH_20261121061139_20261121061239.json)
- 港务局的匿名历史界面查询 11 月 20 日零点至 22 日末，返回 65 条到港和 60 条离港，其中标为实际的分别为 63、58。按明确的 UTC 查询范围再次裁剪后剩 62、57。对共有港靠编号要求两端各一条实际事件、同一非空泊位，且完整跨过上述时间并集和缓冲，得到 8 个港靠区间。其中 1 个对应丹麦航线民用渡轮泊位。该时段内恰好没有新的实际进/出港事件，覆盖时段的业务区间提供了驻泊参考。港务局未在接口中说明每条实际时间的原始观测方式。 [港务局公开界面](https://www.portofgothenburg.com/maritime/arrivals-departures/) [港方泊位说明](https://www.portofgothenburg.com/maritime/berth-specifications/) [丹麦渡轮泊位对应关系](https://msi.nga.mil/api/publications/download?key=16694491%2FSFH00000%2FPub193bk.pdf&type=view#page=113)
- 运营商公布的固定渡轮码头标记位于 CPHD 名义轮廓内，距离最近景边 624.336 米。按设施附近范围取 1 公里圆，仅部分落入轮廓。瑞典海事局 2018 年勘测所列 Masthuggskajen 一处岸外疏浚区位于轮廓内，面积 1,910.858 平方米，距最近景边 611.198 米，外扩 200 米后仍完全覆盖。2026 年海事局公布的相邻更新水域也单独做了轮廓复核。码头标记和两个海图区域是地理参照。实际港靠记录只提供该泊位的占用时间范围，缺少渡轮在原生 RD 像元的同期独立位置和全水域船舶清单。 [渡轮运营商固定设施](https://www.stenaline.se/rutter/goteborg-fredrikshamn/hamnen-i-goteborg) [瑞典海事局 2018 年图表](https://ufs.sjofartsverket.se/pdf/2018/723EN.pdf#page=9) [2026 年海图更新](https://ufs.sjofartsverket.se/en/Current/NoticeDetails?from=products&notice=20456)

## USACE 船闸评估单元

- 官方服务的独立总量接口与几何接口均返回 234 个闸室点。本项目的 145 个已登记 Sentinel-1 公共 Level-0 父景中覆盖这些点的场景为 0，按 0.02 度距离加宽后仍为 0。Capella 2026 年 11 月 4 条公开 CPHD 元数据内对美国闸室同样为 0。比较依据为正式父景轮廓，Sentinel-1 数字限于本项目已经核对的元数据清单。 [USACE 闸室要素](https://services7.arcgis.com/n1YM8pTrFmm7L4hs/ArcGIS/rest/services/Locks/FeatureServer/0) [Capella 开放目录](https://capella-open-data.s3.us-west-2.amazonaws.com/index.html)
- 已有的 2025-02-09 New Orleans Umbra‑08 采集最近闸室中心距名义轮廓 2,105.227 米，闸室名义尺寸的半对角线为 65.771 米。独立业务 API 对该水系的同一闸室返回 15 条实际过闸记录，包含到达、开始和结束；到达时间覆盖当地 2026-11-19 09:10 至 11-21 22:18。官方文档公开 30 天滚动窗，OpenAPI 只列行政水道与闸号字段。原场景日期和闸室几何都未配对。 [Umbra 官方 STAC](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/7eed79b0-ce73-4044-8a57-c775567e4168/2025-02-09-03-59-17_UMBRA-08/2025-02-09-03-59-17_UMBRA-08.stac.v2.json) [USACE 公共服务说明](https://data.defense.gov/Featured-API/) [USACE OpenAPI](https://ndc.ops.usace.army.mil/ords/lpms/open-api-catalog/json/)
- 闸室方法适合将封闭闸室在已记录过闸时段的船队占用当作有限对象计数，需先核实正式有效雷达覆盖、闸室运营时钟、空闸日志完整性和艇/驳船/分批过闸规则。港口全水域、未记录对象或没有业务事件的水面仍缺少完整的在场与缺席标签。本轮未据此计算准确率、精确率或召回率。

复现可用 Python 3.10+ 与 requests、Shapely、pyproj 执行 `python -B probe.py --catalog-cache <已公开的 CMR/CDSE 父景元数据工作目录>`。省略该参数时，只运行公开网络与商业雷达部分。滚动业务数据的返回条数可能更新。发布文件只保存公开来源、聚合统计和受限响应摘要。

