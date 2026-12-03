# 塞得港的原始时钟和独立影像复核

**塞得港 Capella 2021-03-29 的公开产品时钟已可复算。** 用同次聚焦 GEC 的轨道检查原始 CPHD 发射与接收时间，补偿后有效发射时段为 UTC **18:51:45.248074518–18:51:52.079503121**。跨日期存在可读的 Sentinel-1 和 Sentinel-2 替代视角。最近可覆盖整个北锚地公共区的独立雷达影像晚 **21 小时 05 分 26 秒**，光学影像早 **10 小时 10 分 16 秒**。这些间隔无法提供逐船同期真值。[时钟回执](clock.json) · [辅助观测回执](external_looks.json)

## 同次时钟的物理查核

按发布方采集 ID 匹配 CPHD 与 GEC。匿名读取 CPHD 头、XML、首／四分之一／中心／四分之三／末矢量的 PVP 与两份目录及 GEC 扩展元数据，共 **139,178 字节**，其中 7 次 CPHD 范围精确位置见回执。对 GEC 的 122 组 ECEF 位置和速度使用三次 Hermite 插值，只用 CPHD 中心矢量拟合延时；另四个矢量作为检查。官方 STAC 显示升轨、左视，目录原生 UTC 为 18:51:45.250290–18:51:52.081718。[CPHD 条目](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-03/capella-open-data-2021-03-29/CAPELLA_C03_SM_CPHD_HH_20210329185145_20210329185152/CAPELLA_C03_SM_CPHD_HH_20210329185145_20210329185152.json) · [GEC 轨道元数据](https://capella-open-data.s3.us-west-2.amazonaws.com/data/2021/3/29/CAPELLA_C03_SM_GEC_HH_20210329185145_20210329185152/CAPELLA_C03_SM_GEC_HH_20210329185145_20210329185152_extended.json)

| 核对量 | 发射 | 接收 |
|---|---:|---:|
| 加到 CPHD XML 时钟的修正 | −6.751925482113 s | −6.751925482038 s |
| 未校正的最小轨道位置差 | 51,882.94 m | 51,882.94 m |
| 校正后的四个留出矢量最大位置差 | 0.623 mm | 0.614 mm |
| 校正后的首矢量 UTC | 18:51:45.248074518 | 18:51:45.252504874 |
| 校正后的末矢量 UTC | 18:51:52.079503121 | 18:51:52.083933477 |

校正后末接收时刻与 GEC 扩展元数据停止时刻相差约 48.6 µs。这些偏差量衡量同发布方两份产品的轨道一致性。相同卫星的绝对 UTC 仍未经其他传感器时间标定。未读取复数信号或 AIS 位置。[复算入口](verify_clock.py)

## 独立视角的查核

在原先定义的 112.783538 km² 北锚地、CPHD 和 GEO 交区，以其外包框查询 Earth Search，再与整个多边形求交。以校正的中心发射 UTC 18:51:48.663837505 为零点，前后各四小时内，Sentinel-1 GRD、Sentinel-2 L2A、Landsat Collection 2 L2 的目录命中均为零。另查 Capella 同日发布目录，6 个条目均来自同一次采集，唯一 CPHD 即已知样本。Maxar 与 Vantor 的公开灾害事件总目录未列出苏伊士事件。日本宇宙航空研究开发机构的 ALOS-2 专题列出 3 月 26、31 日和 4 月 6、9 日观测。[Earth Search 目录及接口](https://earth-search.aws.element84.com/v1) · [Capella 同日目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2021/capella-open-data-2021-03/capella-open-data-2021-03-29/catalog.json) · [JAXA 独立观测](https://earth.jaxa.jp/ja/earthview/2021/03/31/1722/index.html)

| 覆盖同一北锚地公共区的最近独立观测 | UTC 开始 | 相对时差 | 实际载荷入口 |
|---|---|---:|---|
| Sentinel-1A VV GRD，升轨右视 | 2021-03-30 15:57:14.916340 | 晚 75,926.253 s | 前 32 字节，206，TIFF |
| Sentinel-2B 36RVV L2A 真彩，两个处理版本 | 2021-03-29 08:41:33.099 | 早 36,615.565 s | 前 32 字节，206，TIFF |

两者名义目录均覆盖公共区域的 112.783538 km²。两个光学版本的瓦片级云量为 29.55%、35.76%，未开展像素级云／水筛查。天气量只描述目录产品。前一篇研究提及的 3 月 29 日 08:25:59 Sentinel-2 光学来自运河南侧，不能替代北锚地资料。此次保留精确时差、有效的读入口和遮挡未核状态，候选与参考船位均未生成。[Sentinel-1A 条目](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20210330T155714_20210330T155739_037230_046288) · [Sentinel-2B 条目](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_36RVV_20210329_1_L2A) · [南侧研究](https://doi.org/10.1017/S0373463322000364)

## 用途

下一步同次 RD 工作可以沿用已校正的 UTC，验证 RD 和 Capella 聚焦图的几何对应。当前只核实到隔时的另一传感器观测。对静止岸线的空间配准可以另作使用，船舶真值要等独立同期位置影像或合法数据源。报告不计雷达候选、船舶召回和误警率。[原海域和独立 AIS 授权范围](../dense_harbor_reference_audit/RESULT_ZH.md)
