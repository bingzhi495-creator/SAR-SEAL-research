# 同期公开光学目录与 CLS 船舶标注归档

在 145 景 RFInject 公布的 Sentinel‑1 原始母产品中，选取名义海水相交约 ≥800 km² 的 36 景。人道主义开放街图团队 OpenAerialMap v2 公开目录对每个母景外框做两次限时搜索，72 次数据请求均返回 HTTP 200。采集窗前后各扩 180 秒，以及同一 UTC 日期的两类查询，均返回 **0 个条目**。该范围已经包含 13 个高纬母产品。2022 年公开图像阳性对照返回有效 STAC 条目，原生记录的像素间距约 0.0104 m，时标是首尾间隔一小时的名义区间。即使检索中出现正项，也需要核对给定时间是否为实拍、实际有效像素的海面交集、水面清晰度和可辨船体尺度。[OAM 图片目录](https://imagery.hotosm.org/) · [STAC 时空查询说明](https://docs.imagery.hotosm.org/usage/using-imagery/) · [实际足迹与时间估计标志](https://docs.imagery.hotosm.org/dev/ingest/schema/) · [逐次回执](oam_receipt.json)

## 爱琴海 2022 年 10 月 25 日原生过境

NASA CMR 科学母景 DD75 的采集为 **16:15:27–16:15:59 UTC**，名义母景足迹全部位于 UTM 35N 常规经度带。另核对原生约 1 m 的 Satellogic EarthView 开放发布。当日完整目录为 15,325,105 字节，通过 26 个 4,096 字节匿名区间探测和一段 20,125 字节局部读取，只检查与 35N 相邻的目录片段。片段中所有可解析的链接区号按字典序排列，34N 后接 35S，35N 链接为 0。此结论限定于读到的区号排序邻接片段及这一发布版，未遍历其余日期、区号或商业影像档案。作者 STAC 的完整光学实拍时刻应从单项元数据读取。>10 MB 的日目录未整份下载。[NASA 科学母景](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2525061474-ASF) · [Satellogic 开放数据与分辨率](https://registry.opendata.aws/satellogic-earthview/) · [发布方目录格式](https://satellogic-earthview.s3.us-west-2.amazonaws.com/index.html) · [范围响应](earthview_receipt.json)

## 法国 CLS Sentinel‑2 专家标注

作者版本提供 60 景和 1,147 个船样，许可为 CC BY 4.0。3,500,000 字节 gzip 头部切片可匿名读取，三个首部场景目录分别带有 2022‑07‑17 06:32:28、2022‑09‑18 03:55:21、2022‑09‑08 00:41:06 的名称时刻，与已核实 RFInject 母产品 UTC 日的重合数为 0。仅检查归档头部三个目录名，其余 57 景与逐像元曝光仍未核对。没有打开逐船标签文件。Sentinel‑2 10 m 波段只能为具备足够对比和清晰度的船体提供参考，短于数个像元的小目标可辨性需要独立验证。[CLS 作者档案与许可](https://zenodo.org/records/10418786) · [Sentinel‑2 官方波段分辨率](https://sentiwiki.copernicus.eu/web/s2-mission) · [归档前缀回执](cls_receipt.json)

本轮没有准入同期独立光学可评分面积或船舶真值。`screen.py` 依次接收普通母产品缓存、既有 36 景公开目录回执及输出路径。`airborne_satellite_samples.py` 接收同一缓存和输出路径，用 `--source earthview` 或 `--source cls` 分别复核。源档的影像和标注未保存为文件。
