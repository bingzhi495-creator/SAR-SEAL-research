# 阿尔及利亚安纳巴 473C 民用防波堤历史参照

2020 年 6 月 28 日 17:28 UTC 的 RFInject 473C 母景覆盖安纳巴港入口两条大型民用固定防波堤。CDSE 精确同轨、同一数据段并与 473C 起始时刻吻合的 SLC 203D、GRD E297 和重打包 GRD 0438 的图幅覆盖两点。公开对象存储实际对 E297 VV 影像及配套注释返回 HTTP 206，各读 101 字节并核对文件签名。雷达对象仅验证交付，原始 RD、雷达目标归属与当日全海面评分仍待核验。[RFInject 公共目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Copernicus OData](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [回执](receipt.json)

港务资料和航海资料确认防波堤位于商业港入口。阿尔及利亚 1965 年公报已记录北侧 Jetée du Lion 的加固工程，后续英国水道测量局 2023 年航海通告又记录施工完成。当前坐标能作检索入口，2020 年图像用于核实当时存在的结构范围。[安纳巴港务局](https://annaba-port.com/fr/informations-nautiques) · [1965 年公报](https://www.joradp.dz/FTP/jo-francais/1965/F1965079.PDF#page=8) · [2023 年航海通告](https://msi.admiralty.co.uk/NoticesToMariners/DownloadFile?batchId=dee9b0cf-cd50-427a-b1f1-0a236cc3ab72&fileName=28snii23.pdf&frequency=Weekly&mimeType=application%2Fpdf#page=94)

通过公开 COG 按字节分段分别解码了 6 月 27 日和 6 月 30 日的两张 10 米真彩近景，日期分别在雷达过境前约 31 小时和后约 41 小时。两景均可见防波堤。单次人工近似标记与当前目录候选坐标比较，北堤的差距约 11–23 米，南堤约 63–73 米。光学分辨率和几何偏差将准入范围限定为两处固定结构邻域，单塔像元、移动船舶、同秒空海面均没有确认。未保存光学图像或波形，只保存日期、聚合距离、人工标记及分段摘要。[Sentinel‑2 公开 COG](https://registry.opendata.aws/sentinel-2-l2a-cogs/) · [两座灯塔索引](https://ibiblio.org/lighthouse/dzae.htm) · [南堤位置目录](https://www.marineradar.com/ar/lighthouse/annaba-jete-sud-14893) · [判读回执](VISUAL_REVIEW.json)

## 重放

环境依赖 `requests`、`numpy`、`pyproj`、`Pillow`、`Shapely`、`tifffile`。默认运行只落地小型回执。设置 `--preview-directory` 可临时生成两幅小裁片供复核。

```pwsh
python -B -X utf8 probe.py
python -B -X utf8 verify.py
```
