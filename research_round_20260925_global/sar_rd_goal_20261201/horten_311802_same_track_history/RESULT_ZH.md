# Horten–Moss 311802 同相对轨道历史重访核验

当前过境及两个最近历史重访在 ASF CMR 的精确 IW1 burst 中均为相对轨道 **146、升轨、311802、VV/VH**。CDSE 当前 24FB 母产品的完整属性和 Earth Search 的同轨 GRDH 查询独立给出相对轨道 146。11 月 24 日与当前同为 S1D，优先用于同仪器背景比较。11 月 30 日为 S1C，用于跨平台敏感性。 [ASF Sentinel-1 Burst 文档](https://asf.alaska.edu/datasets/daac/sentinel-1/bursts/) · [Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd)

| 日期 | 平台 | ASF 311802 UTC | SLC 后缀 | 母 RAW 后缀 |
|---|---|---|---|---|
| 12 月 6 日 | S1D | 16:53:46.466957–49.552347 | 24FB | 379E |
| 11 月 30 日 | S1C | 16:53:33.610453–36.693787 | 6AC3 | DF9F |
| 11 月 24 日 | S1D | 16:53:47.080116–50.165506 | 0372 | 6DF6 |

当前另有相邻 RAW 0C85，之前同次重读确认与 379E 的对应波形逐字节相同，只计一次当前过境。三条时窗表示 ASF 给出的聚焦 burst 产品范围。 [既有去重回执](../horten_moss_exact_native_focus_access/RESULT_ZH.md) · [NBS 11 月 24 日目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1D/2026/11/24/IW/catalog.xml) · [NBS 11 月 30 日目录](https://nbstds.met.no/thredds/catalog/nbsArchive/S1C/2026/11/30/IW/catalog.xml)

11 月 24 日的 ASF 绝对 burst ID 为 12052376，NBS 0372 VV/VH 原始 XML 均为 12052375。两极化的感知起时和 ASF 精确到微秒一致。产品后缀 0372、相对 311802、IW1、146 升轨与时间联合确认配对，保留两来源各自绝对 ID。 [ASF 11 月 24 日 VH](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4426775283-ASF)

三天实际从 NBS ZIP 按范围读取 12,558,860 B 元数据。每天有 21.190454 km² 的名义双极化 N50 水域，五个固定渡轮泊位均落在两个 ASF 足迹中。按测量 TIFF 的条带布局、精确 SLC 零多普勒投影及逐行有效样本掩膜复核，将两港泊位均值点和牵连两点的航线中点作三个固定锚，各极化当天均为 0／3 个完整 5×5 窗。因此读取聚焦科学像元为 **0 B**，这三个锚不能作为固定像元对照片。此局部结论不会扩展到已在同一 burst 中另行验证过的船位。 [聚合回执](results.json)

三个 SLC 的 IPF 均为 004.03，原生聚焦斜距格距 2.329562 m，方位格距约 13.91 m，且两极化的定标和噪声表均实读。11 月 24 日与 12 月 6 日的 S1D 处理辅助文件 AUX_CAL、AUX_INS、AUX_PP1 全部相同，中幅入射角相差约 0.002°。11 月 30 日 S1C 使用平台专属的三个辅助文件，中幅入射角与当前相差约 0.063°。公共定标元数据允许进一步做各景分别校正的同口径复核，本轮因固定锚掩膜没有有效像元，跨期辐射一致性未实测。

独立航次记录在 11 月 24 日、11 月 30 日及 12 月 6 日分别证实 2、3、3 个确切渡轮跨越时段。11 月 30 日从 2,224 条公开 AIS 顶点得到一个满足本试验双侧时窗及名义覆盖的正参照，夹逼间隔 10 s，burst 内无实报。12 月 6 日在此次 35 分钟窄范围复核得到一个独立关联，保留此前更宽工作中的独立结果。11 月 24 日完整 35 分钟 AIS 查询未在限时内返回，关联数量为未确认。两次历史过境均有实际航次活动，正式独立可评分水域仍为 **0 km²**。 [Entur](https://developer.entur.org/pages-realtime-intro/) · [Kystverket](https://kystdatahuset.kystverket.no/ws/swagger/index.html)

复算命令为 `python -B -X utf8 study.py replay.json`，依赖 requests、NumPy、SciPy、pyproj 和 shapely，无原始雷达回波下载。

