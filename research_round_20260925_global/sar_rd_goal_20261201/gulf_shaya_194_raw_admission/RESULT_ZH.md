# 墨西哥湾 194 个公开标注母景的原始回波准入核验

读取 Shaya 公开数据的固定版本清单，共 18,342 个 AIS 关联的 GRD 裁片，分属 194 个母景。文件名给出的采集日期为 2024 年 8 月 11 日至 12 月 26 日。与现有 145 个 RFInject 原始产品比较，原始产品名的起始时间前后 180 秒内没有候选。时间最近的一对同轨道、同数据任务，仍相隔 346 秒。其名义轮廓不相交，最近边缘约相距 2,153 km。 [Shaya 固定资料](https://huggingface.co/datasets/mshaya/sar-ship-gulf/tree/820ae84a00677d535c4db315adffb129b0d4a835) [RFInject 原始产品](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

另用官方目录查到了两个准确同次的 RAW 母产品。裁片最密的 `0D54` 有 398 个公开裁片文件，其 RAW `1E04` 在 00:18:54.321144–00:19:26.720696 UTC 采集，名义轮廓与该 GRD 的相交比例约 90.0%，采用经纬度平面面积。时间最近的 GRD `BA13` 的准确同次 RAW 为 `34A0`，名义相交比例约 88.1%。398 是 GRD 的裁片文件数，尚未验证裁片逐条落入实际可用的原始波束。 [ASF 1E04 科学条目](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3283055595-ASF) [ASF 34A0 科学条目](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3319302944-ASF)

两个准确同次 RAW 的 VV 和 VH 在 RFInject 的精确 Zarr 路径均返回 HTTP 404。CDSE 打包读取均返回 HTTP 401。ASF 先转至自身正式分发服务器，再返回指向 Earthdata 登录的 HTTP 302。未进入登录或取得原始回波。两个母景仍可作为已找到明确配对的候选。 [CDSE 1E04 管理记录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(97d4b27b-fda2-4932-bc41-774a81c65b9d)) [CDSE 34A0 管理记录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(cd092d8d-11c2-44a6-9847-66f22c67c623))

作者说明以 AIS 报位为裁片中心，匹配窗为前后 10 分钟，且未进行人工标注。公开清单可补充聚焦图上的已选正样本。全海面评估仍缺少同次可读原始波形和覆盖整个搜索域的独立目标普查。本次新增可评分海域为 0 km²。复算程序输入现有 RFInject 普通目录缓存，仅输出聚合结果。 [发布者数据说明](https://huggingface.co/datasets/mshaya/sar-ship-gulf)
