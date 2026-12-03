# 瓦伦西亚港 Sentinel‑1 IW 原生 RD 与同期民用港务记录

2025 年 5 月 5 日这景同时具备匿名可读的 Sentinel‑1C IW Level‑0 复数回波，以及不同机构发布的同期港务实报。ESA Φ-lab 发布的基线 VH 回波两组均已实读，NASA CMR/ASF 目录验证母产品 `G3522241517-ASF` 的采集窗为 18:01:45.854–18:02:18.254 UTC。两组首脉冲与对应聚焦 IW3 孔径起始时钟相差 0.089 和 0.359 毫秒。读取内容来自未注入的 `echo`。 [NASA 母产品](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3522241517-ASF) · [ESA Φ-lab 基线回波](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1c-iw-raw-s-vh-20250505t180145-20250505t180218-002199-004ab4.zarr)

| RFInject VH 组 | 同采集 ASF IW3 孔径 | 源脉冲 UTC | 复算 RD | 匿名读取 B |
|---|---|---|---:|---:|
| 5 | 18:01:50.352–18:01:53.470 | 18:01:50.352089–18:01:50.370476 | 32 × 512 | 876,295 |
| 8 | 18:01:53.110–18:01:56.228 | 18:01:53.110359–18:01:53.128761 | 32 × 512 | 882,920 |

32 个连续有效脉冲的样本做距离匹配和 Hann 加权慢时间 FFT。两组原生多普勒格距均为 52.68179 Hz。直接复数相关和直接 DFT 的最大相对误差分别为 7.45×10⁻¹⁶ 和 9.92×10⁻¹⁶。表内字节含各自回波和包头元数据，另有 8 个首包范围合计 65,536 B 用于复核时钟。两个目录孔径与固定港区诊断矩形相交 36.08% 和 100%。诊断矩形和两块真实波形的中心距离窗需另做斜距地理投影和可搜索范围核验。 [组 5 回执](echo_receipt.json) · [组 8 回执](echo_whole_nominal_port.json) · [港区官方地图](https://www.valenciaport.com/en/port-authority-valencia/infrastructure/port-maps/)

港务历史查询实读 567 条全月已结束的 ESVLC 挂靠记录。其中 564 条具备有序的实际进离港时间。一条双实报的时间顺序异常，另外两条并非双实报。**26 艘不同船的实际挂靠窗覆盖两个孔径的联合时段**。2 分钟安全边界下仍为 26 艘，收紧至两侧各 120 分钟后为 21 艘。26 条中有 23 条带码头字段，涉及 10 个不同码头文本。四条逐船细节的匿名点验均进入登录页。公开名单支持同期港内存在民船，其中各船的实际泊位、坐标、是否移动及能否被两个局部 RD 窗搜到均待独立确认。 [港务局历史查询](https://www.valenciaportpcs.net/PortCalls/Search/Util?isHistoric=true&lang=es&portOfValencia=true) · [查询字段说明](https://www.valenciaportpcs.net/portcalls/Help) · [聚合记录](valencia_reference.json)

法国气象局 2025 年船舶气象公开点档的对照查询返回 258,246 条全年记录。瓦伦西亚这段 8 分钟窗全球有 36 条观测，母产品包围框内为 0。另一个 2025 年 3 月 15 日 Labrador 候选对应的 8 分钟窗全球和母产品包围框内均为 0。这些数量只描述参与船舶气象观测的档案覆盖。 [法国气象局观测说明](https://www.data.gouv.fr/datasets/archives-annuelles-des-observations-navires) · [限窗查询回执](ship_weather_receipt.json)

两组 RD 均未运行船舶检测评分。这次核验提供一个不同日期与地区的 Sentinel‑1 IW 跨域诊断候选。后续整景验收须以实际可搜索水面和可独立定位的合格船舶参照为分母。公开产物只包含来源回执及聚合数量，原始回波、船名、船号与逐船时刻未落盘。

