# 新航次资格核查：OpenSAR Insight 佛罗里达 RFI 场景

**2020‑12‑16 佛罗里达海域未取得合格的同期船位和目标回波。** 此次补齐之前仅有场景名称的记录，核实原始母产品、发布裁片范围、公开船位查询及相应数据访问边界。尚无模型输出或正式工程分数。

## 采集、裁片及实际读取

从 OpenSAR Insight RFI 固定发布版实际解码 1,047 份 XML，按发布分割为 824、129、94，分别对应 15、3、3 个 SLC 母采集。此前的船检测数据是同一项目的另一个发布目录。本次核查的 26 个佛罗里达裁片来自 `S1A_IW_SLC__1SDV_20201216T233626_20201216T233654_035718_042E05_FEEA`，CMR 聚焦时间为 23:36:26.984–23:36:54.886 UTC。其 XML 标记中 14 个有 RFI，12 个无 RFI。它们是干扰标记，未提供船舶真值。[RFI 场景说明](https://opensarinsightweb.web.uah.es/rfi_detection.html) · [固定数据发布](https://huggingface.co/datasets/opensar-insight/rfi-detection-dataset/tree/cade58383747941cbf2f96db4f75539facc9d7cf)

对应时段、轨道与 datatake 的 CMR 原始产品为 `S1A_IW_RAW__0SDV_20201216T233624_20201216T233657_035718_042E05_5764`，时间 23:36:24–23:36:57 UTC。ASF 匿名 Range 返回 `307 → 302 Earthdata 登录`，请求没有取回目标原始数据。作者训练档确实支持限定字节。在 262,144 个实收压缩字节中解出了真实 `.dat` 成员的 1,309,696 个数据字节，首成员对应芬兰 2020‑03‑28 IW2，非佛罗里达场景。末尾未出现标准可寻址 Zstd 索引标记。未取得目标成员的可直接寻址范围，也未作整档下载。[NASA Sentinel‑1A RAW 档案](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html) · [作者训练原始档](https://huggingface.co/datasets/opensar-insight/rfi-detection-dataset/blob/cade58383747941cbf2f96db4f75539facc9d7cf/train/train_raw.tar.zst)

## 官方船位查询

NOAA PMEL 的匿名 2020 AIS 查询可按 UTC 时间和空间坐标返回实际点。对 23:33:40–23:39:40 UTC，未限制空间时实际得到 52 条报位，其中最早 23:34:55，最晚 23:39:35。施加覆盖全部 26 个裁片的外包框后零条，使用范围更宽的 RAW/SLC 包络仍为零。裁片外包框扩大到中点前后各约 10 分钟后仍为零。同一裁片外包框的时间阳性对照分别得到 22:02:48 和 23:49:57 UTC，两条报位到 SLC 中心分别相差约 94 分钟和 13 分钟。去掉空间约束的计数和同框异时结果均证明接口实际返回了该日数据。这里的零限于该服务给出的查询覆盖。NOAA 官方整日 CSV.ZST 和 ZIP 均实测支持 `206`。CSV.ZST 独立复查读取 2,097,152 个连续压缩字节，解码 78,609 条全国报位，实际时间只到 00:15:50 UTC，观察到 9,138 次时间回退。此读取未触达 23:36 采集窗口。ZIP 只读取 256 字节核验格式。[PMEL 2020 点查询元数据](https://data.pmel.noaa.gov/pmel/erddap/info/AIS2020_AIS/index.html) · [NOAA 2020 年原始发布索引](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2020/index.html)

## 北海旧航次访问

2020‑09‑28 丹麦 OpenSAR Vessel 航次已见于项目 SARFish 工程映射。官方 AIS 对象服务的 `aisdk-2020` 前缀实测返回零个键，2020‑09‑28 日对象返回 404 `NoSuchKey`。2020‑07‑19 05:52–06:00 UTC 对应南挪威候选的 Kystverket 匿名位置接口 HTTP 200，成功标志为真，返回零个航迹顶点。它与此前四个 RFInject 挪威过境的来源记录分开保留。两条访问结果都不能推断现场没有船。[丹麦 AIS 档案入口](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) · [Kystverket 公开接口](https://kystdatahuset.kystverket.no/ws/swagger/index.html)

`probe.py` 和 `receipt.json` 对应固定发布的 XML、短 Range 回波、官方母产品及匿名时间窗查询。`daily_prefix.py` 和 `daily_prefix.json` 对应官方整日 CSV.ZST 的有限前缀。全程未保存船只身份、单点坐标或波形。
