# 公开 Level‑0 沿海过境的非 SAR 同期目录筛查

从 145 个已经与官方目录核对的 ESA Φ‑lab Sentinel‑1 IW 原始母产品出发，预选中心纬度在 ±56° 内、与简化后的 Natural Earth 海面估算相交至少 800 km² 的 23 景。按产品名的 UTC 起止时段前后各放宽 180 秒，对独立光学目录做时间和原始名义外框的联合查询。**79 次限定查询均成功，未返回满足条件的目录条目。** 每个来源另取一条实际记录作阳性对照，七个对照均成功。面积估算只用于预筛，未计算雷达有效搜索区域或探测性能。[ESA 原始回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Natural Earth 海面](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/) · [匿名筛查回执](result.json)

| 独立观测目录 | 已成功的时空查询 | 名义外框命中 |
| --- | ---: | ---: |
| DLR DESIS 30 m 高光谱 | 23 | 0 |
| NASA EMIT 60 m 高光谱 | 23 | 0 |
| Suomi NPP、NOAA‑20、NOAA‑21 VIIRS 夜间光地理定位档 | 10／10／7 | 0／0／0 |
| NASA 机载 AVIRIS‑NG／AVIRIS‑3 | 4／2 | 0／0 |

VIIRS 的抽查以先前登记的 10 个沿海案例为限，NOAA‑21 的数据期筛除三个早期案例。其约 750 m 原生分辨率和光信号检测条件限制了对相近船只或未亮灯船只的区分。机载目录只查询本轮筛出的美洲母景，亦按仪器时间期筛选。DLR、NASA 的两个高光谱载荷与宇航员拍照是不同采集来源。正对照验证目录响应可用。本次没有查到影像交会，无法继续核查实际载荷逐行时刻、细条带有效范围、云或海面可判读性。结论限定于这些目录、查询窗和候选区域。[DLR DESIS 产品目录](https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/DESIS_HSI_L2A) · [NASA EMIT 产品](https://doi.org/10.5067/EMIT/EMITL1BRAD.001) · [NOAA VIIRS 指南](https://www.star.nesdis.noaa.gov/JPSS/documents/UserGuides/VIIRS_Imagery_EDR_Users_Guide_TR_NESDIS_150.pdf) · [NASA AVIRIS‑NG 说明](https://impact.earthdata.nasa.gov/casei/instrument/AVIRIS-NG/)

芬兰环境研究所发布的 Sentinel‑2 人工船舶标注清单包含 11 个训练图幅和 7 个测试图幅。没有覆盖 2021 年 9 月 22 日已实读的芬兰 Sentinel‑1 Level‑0。和全部 145 景比较，唯一日期一致的是 2022 年 8 月 28 日。官方目录核实该光学图幅位于芬兰湾以北的芬兰西岸，开拍于 09:55:49.024 UTC。对应日期的雷达母产品位于巴西内陆，结束于 08:27:42 UTC，两套官方多边形无交集，时差为 1 小时 28 分 7.024 秒。该人工标注发布适用于原光学船舶任务，此处没有取得可以独立判读同期 Level‑0 船舶的图幅。[芬兰发布方与清单](https://github.com/sykefi/marine-vessel-detection) · [人工标注档案](https://zenodo.org/records/15019034) · [官方光学产品](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(04824ec6-87fc-4da3-820e-87499bfa2e19))

现有 VMS 和 AIS 各限其法定或实际覆盖船队。智利同日 VMS 先例已实读四类官方报告，但 2025 年 3 月 31 日目标母产品附近在 ±10 分钟内没有合格报告。两类报位即使合并仍需核查未覆盖、未广播及漏检船舶，并对实际搜索区域内的未关联报警作独立判断。[智利官方资料核查](../patagonia_iw_vms_admission/RESULT_ZH.md) · [加拿大 VMS 服务范围](https://www.dfo-mpo.gc.ca/fisheries-peches/sdc-cps/vessel-monitoring-surveillance-navire/index-eng.html)

运行 `python -B screen.py CMR_CACHE replay.json` 时，`CMR_CACHE` 指向现有普通公开元数据目录。小型响应、候选数量及官方来源均有回执。没有下载实际雷达或光学像元，没有读取逐船身份或位置，也未进行正式评分。[复查代码](screen.py)
