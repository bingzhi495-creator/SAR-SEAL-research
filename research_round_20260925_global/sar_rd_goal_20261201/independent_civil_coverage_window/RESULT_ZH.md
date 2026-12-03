# 独立民用参考入场核查

美国巴尔的摩桥梁事故提供一个已核验的静态近岸小试场。两次相差 3.5 秒的 Umbra 相干采集覆盖相同现场，NOAA 同日另有实测航空光学覆盖，NTSB 和 USACE 文档共同提供一处受困船体及桥梁残骸的独立历史状态。这个组合可以核查固定船体和紧邻固定结构的可分性。事故应急区允许获批船艇通行，光学与 SAR 的采集时刻也相隔数小时，因此无法为过境时的其它船艇或空水域提供完备真值。[NTSB 源记录](https://www.ntsb.gov/investigations/pages/dca24mm031.aspx) [NOAA 现场航空调查](https://www.noaa.gov/news/noaa-science-experts-assets-responding-247-to-francis-scott-key-bridge-disaster) [USACE 船体移离日期](https://www.army.mil/article-amp/284167/usace_responds_to_francis_scott_key_bridge_collapse) [海岸警卫队当日公告](https://www.navcen.uscg.gov/sites/default/files/pdf/lnms/lnm05202024.pdf#page=75)

## 雷达采集与公开访问

| 平台与日期 | 名义孔径 UTC | 中心 UTC | 方位角／入射角 | 名义面积 km² | CPHD 公开对象字节数 |
|---|---|---|---|---:|---:|
| Umbra-07，2024-03-28 | 03:28:57–03:29:01.400001 | 03:28:59.200000 | 220.0045°／49.2246° | 24.9972 | 3,379,836,720 |
| Umbra-08，2024-03-28 | 03:28:58–03:29:07.400000 | 03:29:02.700000 | 221.7503°／48.4944° | 24.9925 | 52,935,850,944 |
| Umbra-04，2024-03-26 | 15:26:54–15:26:59 | 15:26:56.500000 | 309.6312°／49.3005° | 24.9950 | 18,773,467,904 |

三景 VV Spotlight 的 STAC、CPHD、SICD 与 GEC 对公开匿名请求均可取得目录或对象头。总文件体积要求后续按实验限定范围读取。03-28 两景的孔径重叠 3.400001 秒，共同名义面积 24.0656 km²，方位角仅差约 1.75°。联同 03-26 不同方向的一景，共同名义面积 23.5482 km²。面积按三景 STAC 面叠加后用 UTM 18N 计算。三景几何均覆盖官方记载的事故点。两次 03-28 采集属于同一事件与相近视角，03-26 可用于额外的固定结构视角核查。未读取三景的雷达像元或相干数据。[Umbra-07 STAC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/0d23a41d-6441-4800-b8b7-9f1997d5e7dc/2024-03-28-03-28-59_UMBRA-07/2024-03-28-03-28-59_UMBRA-07.stac.v2.json) [Umbra-08 STAC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/0baf46cc-2755-45f0-ac7b-1402a8b0fc4c/2024-03-28-03-29-02_UMBRA-08/2024-03-28-03-29-02_UMBRA-08.stac.v2.json) [Umbra-04 STAC](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/39ed2cff-7f84-45a6-810f-c8c466b6fe49/2024-03-26-15-26-56_UMBRA-04/2024-03-26-15-26-56_UMBRA-04.stac.v2.json) [Umbra 开放数据许可](https://registry.opendata.aws/umbra-open-data/)

## 光学可读性与参考范围

NOAA NGS 公开服务提供 3 月 28 日的三次飞行图层。按官方事故点所在的同一 z15 Web Mercator 瓦片请求，每层均返回 256×256 图像。瓦片内 65,536 个像元中心全部落在 03-28 两个 Umbra 名义面内。`a`、`b`、`c` 的非透明像元分别为 58,544、63,270、58,981，事故点所在像元在三层均有实际内容。三块网络载荷共 214,557 字节。本步只分析覆盖用的透明通道，不用 RGB 识别船体，也不据此判定可见空水域。[NOAA NGS 官方图层清单](https://storms.ngs.noaa.gov/storms/fskb_2024/services/index.json) [NOAA 事故航拍入口](https://storms.ngs.noaa.gov/storms/fskb_2024/index.html)

每次飞行的公开原始 JPEG TAR 都支持匿名字节段。对各 TAR 的前 98,304 字节，仅检查首个 JPEG 的 APP1 头。三个 EXIF 的 `DateTimeOriginal` 依次为本机 20:27:55、20:38:33、20:45:24，且没有时区偏移和 GPS UTC。三个文件名中的时刻标记也与 EXIF 各相差约七分钟。两套标记均不足以确定本次 SAR 与个别航空曝光的精确 UTC 差，不能作为秒级的同刻船检参照。报告中 3 月 28 日的光学几何仅用于已由官方证实在同一事故处保留的静态实体。[NOAA NGS 事故航拍入口](https://storms.ngs.noaa.gov/storms/fskb_2024/index.html) [NTSB 独立状态记录](https://www.ntsb.gov/investigations/pages/dca24mm031.aspx)

另在两次雷达名义面内查询 Earth Search 的 Sentinel-2 L2A 与 Landsat Collection 2 L2，时间窗为孔径中心前后 6 小时。3 月 28 日 Umbra-07 无相交条目。3 月 26 日 Umbra-04 命中一景 Landsat 9，目录时刻为 15:46:30.570969 UTC，晚约 19 分 34 秒，场景云量为 72.51%。未读取这景图像来判定局部云况或船体。[公开 Landsat 条目](https://earth-search.aws.element84.com/v1/collections/landsat-c2-l2/items/LC09_L2SP_015033_20240326_02_T1)

随后使用 `b` 飞行 RGB 层完成一次独立人工标记，阅读时未见雷达候选或得分。现场窗口内记录了一个清晰固定船体的可见部分、一段相连桥梁结构、两段分离桁架，以及一处船体与钢结构重叠区。船首被桁架遮挡。仅选择可明确识别的部分，重叠区单独标记，未把水面或未标记物当作负样本。该窗口使用 z17 瓦片，16 个请求中有效解码 15 个，RGB 内容共 457,618 字节。未保存影像，精确标记仅用于内部盲复核。

雷达候选与这些独立记录的对应关系仍待验算。局部设施级误判可以在这一小范围内核验。闭航区内仍可能存在救援与应急船艇，且航拍会记录不同时间的船只。其它候选保留为未判定。

## 其他来源的核查结果

- WebCOOS 的官方相机发现 API 匿名请求返回 HTTP 403，文档说明需登记后取得授权。USGS CoastCam 有公开带 UTC 和标定的海岸影像，但所核查的 Cape Cod 站面向海滩与近岸波浪。未证实其存在与原始回波同时的可辨民用船全覆盖。[WebCOOS 访问说明](https://stage-webcoos.srv.axds.co/docs/doc/access/) [USGS CoastCam 采集说明](https://www.usgs.gov/programs/cmhrp/science/usgs-coastcams) [USGS Marconi Beach 标注元数据](https://cmgds.marine.usgs.gov/catalog/whcmsc/SB_data_release/DR_P17OF3UP/CACO02_imagery_metadata.html)
- DLR ShipSG 有人工船体掩膜和两台固定相机的局部覆盖，逐图仅一个对象有地理标注，正式公开入口目前要求请求文件许可。HAXR 数据提供真实岸基 X 波段强度和 UTC 小时，但公开站点仅给相对坐标，文件以 UTC 时刻而非日历日期索引。两者尚无核实的绝对位置与时刻连接到同次卫星原始回波。[DLR ShipSG 数据说明](https://www.dlr.de/de/mi/ueber-uns/abteilungen/maritime-sicherheitstechnologien/methodik-prozessierung/shipsg-ship-segmentation-and-georeferencing-dataset) [ShipSG 授权页](https://zenodo.org/records/15000157) [HAXR 数据说明](https://zenodo.org/records/18759623)

本报告没有复制个别船舶坐标、身份、原始图像或轨迹，也未连接正式确认数据。实际观测计数和公开产品时钟见[几何与访问回执](intake.json)。
