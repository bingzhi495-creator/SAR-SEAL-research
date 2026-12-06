# 墨西哥湾 SAR Ship Gulf 与 RFInject 原始切片的同期核查

SAR Ship Gulf 发布了带自动 AIS 船类标签的 GRD 裁片。对固定发布树的 **194 个 Sentinel‑1 IW GRD 母产品**及 RFInject 匿名根目录中的 **145 个原始 Zarr**逐一核对卫星、绝对轨道、数据带与采集时间。3 个 GRD 与同一 RFInject RAW 共享卫星、轨道和数据带，但逐切片时间分别相隔 **321、346、371 秒**，同次切片时间相交为 **0**。该 RAW 的匿名回波头实读为 HTTP 200，公开阵列为 **866×23,842 complex64**。 [固定发布树](https://huggingface.co/datasets/mshaya/sar-ship-gulf/tree/820ae84a00677d535c4db315adffb129b0d4a835) · [RFInject 数据公开入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

在 3 个 GRD 的联合时间窗口，官方 ASF 编目实读返回同轨同数据带的另外 5 个 IW RAW。五个科学 ZIP 的单字节匿名请求均走到 **307 → 302 → 401**，取得科学数据 **0 B**。图像裁片从 AIS 调取船类，不提供无 AIS 船或整个海面的人工目标清单。另一条声称发布 4,306 个 SLC 裁片的论文记录在其可读 Zenodo 文件清单中只提供论文 PDF。独立的 GRD 数据 DOI 确实列有船类标签和图像包。 [官方 RAW 编目查询](https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C1214470561-ASF&temporal=2024-12-07T00%3A33%3A52Z%2C2024-12-07T00%3A35%3A34Z&page_size=200) · [GRD 数据 DOI](https://doi.org/10.5281/zenodo.21000650) · [SLC 论文记录](https://doi.org/10.5281/zenodo.20492437)

回应体和状态按公共入口保存，未下载船类标签文件、图像、波形或逐船身份。新增独立工程评分面积为 **0 km²**。程序可由 `python -B study.py NEW_RECEIPT_JSON` 复查，档案访问状态以实测为准。 [复算与收据](study.py) · [匿名汇总](receipt.json)
