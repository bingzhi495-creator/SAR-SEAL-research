# CLS 专家标注 60 景的完整公开时间清单核查

法国 CLS 专家标注发布在 Zenodo 的第 2 版包含 60 景、1,147 个船舶样本。官方记录 API 和版本表显示第 2 版只附 65,974,886 字节的单个 gzip tar，第 1.1 版只附 26,751,961 字节的旧包。没有独立场景清单或按成员提供的 CSV。公开文件清单可读，gzip 内部成员目录请求返回 HTTP 403。此次使用作者手稿表 V 的 **60 条完整评价目录时刻**。HAL 官方元数据核对了手稿标题及编号，表格按可公开读取的作者手稿副本转录。另从正式发布包有限读取前 6,200,000 字节，检验到的 5 个目录时刻全在表中。剩余 55 个目录的 gzip 载荷未经逐项读取。[作者原稿与 HAL 记录](https://hal.science/hal-04359761) · [可读取的作者表 V 副本](https://www.scribd.com/document/810702426/paper-hal) · [CLS 正式数据发布](https://zenodo.org/records/10418786)

60 条作者文件名时刻跨 **28 个 UTC 日期**，其中 S2A 32 条、S2B 28 条，日期范围 2022 年 5 月 9 日至 9 月 20 日。与 145 景已核验 RFInject 母产品比较，得到 **11 对同日、0 对严格时间重合**。母景起止各扩 180 秒时，仅 08:30:01、08:30:30 两条 S2B 名称时刻进入，分别晚于 2022 年 8 月 28 日 BAF1 原始母景尾时刻 139、168 秒。BAF1 位于巴西内陆，与 Natural Earth 海面无交集，局部投影估算距海至少约 375 km。Copernicus 对 BAF1 官方母景足迹在 06:27:10–10:27:42 UTC 查 Sentinel‑2 L1C 返回 0。作者名称时钟无法替代实际曝光校准，这两条均未获得可供海船评分的时空配对。[逐景时间比对](table_receipt.json) · [Natural Earth 海面](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/) · [ESA 原始母产品发布](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## 独立光学标注的完整可索引对照

从 MARIDA 官方 ZIP 完整中央目录读得 4,528 个成员，唯一 Sentinel‑2 日期及瓦片键有 63 个，范围 2015 年 11 月 29 日至 2021 年 1 月 23 日。作者发布含专家逐像素船舶类别。唯一同日键 2021 年 1 月 3 日 18QYF 对应加勒比海 Sentinel‑2A，官方 L1C 名义采集 15:26:41.024 UTC，晚于 E6F3 原始母景结束 214.024 秒。该原始母景位于土耳其，两个官方足迹交集为零。读取了目录和官方几何，没有读取标注像素。另从独立大学作者 ShipWakes 的 ZIP 完整中央目录确认 1,751 个成员、581 个人工关键点 JSON。文件名含可追溯 ESA 产品时刻，数据对象为尾迹，本轮只登记结构。[MARIDA 作者方法](https://doi.org/10.1371/journal.pone.0262247) · [MARIDA 正式发布](https://zenodo.org/records/5151941) · [同日 Sentinel‑2 官方条目](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(72e1cac0-f73a-4faf-bbab-bf34cba3a3dc)) · [ShipWakes 作者档](https://zenodo.org/records/7947694)

复核用 `python -B compare.py CMR_CACHE table_receipt.json` 重做全部时间连接和巴西名义水域核验。附录保存元数据入口、区间字节指纹和聚合计数。新增工程可评分船舶真值为 0，未计算检测分数。
