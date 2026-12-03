# 2024 年美国 Sentinel‑1 IW 同链参考筛查

**状态：Savannah 有官方同时船位，原始回波访问需 Earthdata 登录。RFInject 2024 未形成独立海事配对。** 本轮只做候选资格核查，尚无 RD 检测、定位、水域像元匹配或正式测试成绩。

## Savannah 近海候选

此前 2024‑10‑04 Savannah 的原始雷达案例来自 Capella。以同一港区搜索 NASA CMR，10 月 4 日 UTC 的 Sentinel‑1A RAW 结果为零。前一天两张真实的 Sentinel‑1A IW 双极化 RAW 切片覆盖 Savannah 邻近区域，分别为 F81F（23:29:58.903–23:30:31.302 UTC）和 6F0B（23:30:23.903–23:30:56.302 UTC）。它们共享同一轨道及采集切片组，后续若可获取应按一个日期和场景拆分。两条 ASF 下载均返回 `307 → 302 Earthdata 登录`，NASA 公布的同名 S3 对象经 HTTPS 匿名 Range 请求返回 `403`。这两条轨道数据不在 RFInject 官方基线产品清单中。[NASA CMR Sentinel‑1A RAW](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html) · [ASF 数据门户](https://search.asf.alaska.edu/) · [RFInject 基线产品清单](https://huggingface.co/datasets/RFInject/v1/blob/main/RFInject.csv)

官方 NOAA 2024‑10‑03 GeoParquet 的第 7 组投影解码了 732,889 条实际点记录。四个字段是 UTC、WKB 点、匿名统计所需船只标识和 SOG。共接受 14,690,971 个投影字节、58 个符合 `206`、确切 `Content-Range` 和固定 ETag 的子区间。足迹由 CMR 原始产品标称多边形给出。相对每个产品时段中点的窗口及产品标称首末时间内，实测如下。[NOAA 2024 InPort](https://www.fisheries.noaa.gov/inport/item/73064) · [NOAA GeoParquet 资料说明](https://github.com/NOAA-OCM/ocm-marinecadastre-ais-vessel-traffic)

| 切片 | ±30 s 点 / 唯一标识 / 运动 | ±60 s 点 / 唯一标识 / 运动 | ±180 s 点 / 唯一标识 / 运动 | 标称起止点 / 唯一标识 / 运动 | ±60 s 双侧运动船 |
| --- | ---: | ---: | ---: | ---: | ---: |
| F81F | 6 / 6 / 1 | 12 / 12 / 3 | 47 / 41 / 9 | 4 / 4 / 0 | 0 |
| 6F0B | 0 / 0 / 0 | 2 / 2 / 1 | 9 / 7 / 1 | 0 / 0 / 0 | 0 |

运动采用 1–50 kn，有效船只标识采用九位整数。双侧要求同一标识在中点两侧各有一条满足运动条件的报告。文件内第 6 组的时间统计也与窗口相交，本轮只读取第 7 组。因此表中正数是实测下界，零只适用于读取范围。标称覆盖未经过子波束、仪器有效脉冲、实际观测水域或运动失配校核。完成独立全景计分还需要取得原始回波、核查第 6 组、精确映射波束和水域。

此前 Charleston 的全投影结果也来自 Capella。2024‑08‑11 23:19 UTC 的扩围有 0 条报告，2024‑08‑26 16:41 UTC 的严格窗口有 3 条候选级参考。这些结果在本轮只用于排除重复传感器和日期路径。

## RFInject 2024 美国覆盖

复读官方清单的 145 个唯一产品，其中 25 个为 2024 年。产品标称几何对美国本土、阿拉斯加、夏威夷、波多黎各及美属维尔京群岛、关岛及北马里亚纳、美属萨摩亚和部分美国离岛宽域做初筛。唯一美国宽域交会为 2024‑12‑07 00:40:40.669–00:41:13.068 UTC 的北部大平原跨境切片 `S1A_IW_RAW__0SDV_20241207T004040_20241207T004113_056879_06FC24_42EC`。这组宽域矩形用于排除候选，精确坐标在回执内。官方公开回波存储端给出 666 字节的 `complex64`、866×23842 阵列元数据。USGS NHD 的 Lake Darling 水体与标称足迹相交，属于内陆保护区水域。只有目录和水域交会还不能确定实际雷达覆盖。[ESA Φ‑lab RFInject L0](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [USGS National Hydrography Dataset](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer) · [USFWS Lake Darling 航行活动](https://fwsnextappprod.prod.acquia-sites.com/locations/upper-souris/boating-motorized)

官方 2024‑12‑07 CSV.ZST 的验证前缀为 2,097,152 B、71,364 条记录，实际最早至最晚为 00:00:00–12:53:41 UTC，出现 29,625 次时间回退。±30/60/180 s 的全国实读分别为 0/0/8 条，标称足迹和 Lake Darling 里均为 0。该顺序前缀仍未读完首个压缩帧，时间端点覆盖不能证明完整窗口，零仅适用于实读前缀。

## 复查材料

- `savannah_projected.py` 读取固定大小投影，在内存聚合并写 `savannah_projected.json`。
- `rf_inject_scope.py` 复查 RFInject 公布清单、当日 CMR、Lake Darling 和 NOAA 有限顺序前缀，写 `rf_inject_2024_scope.json`。
- 两个回执只保留来源、固定窗口、标称公共覆盖范围和聚合数量。没有保存 AIS 身份、单点位置、雷达波形或凭据。
