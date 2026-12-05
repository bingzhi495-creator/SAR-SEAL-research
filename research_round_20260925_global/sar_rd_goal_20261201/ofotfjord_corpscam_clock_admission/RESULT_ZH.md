# 挪威峡湾与美国港区岸基相机的同期核验

挪威 Ofotfjord 近岸公开相机档案在 Sentinel-1A 原始航段 **2BCB** 采集当日未提供可读图像。另有美国 ERDC CorpsCam 实际对外提供多个岸基相机的历史快照，但查尔斯顿、波士顿、纽约湾本轮核查的原始相位历史采集时段内没有快照。核查新增同期参照船 **0**，新增可评分水域 **0 km²**。[Ofotfjord 档案](https://www.ofotfjorden.no/arkiv) · [ERDC CorpsCam 历史数据说明](https://storymaps.arcgis.com/stories/f26cbb9a3c7f45ab88da9c0f445167b8) · [机器可读回执](receipt.json)

## 挪威的 Sentinel-1 原始航段

原始母产品的时段为 **2019-06-10 05:29:01–05:29:33 UTC**，Ofotfjord 地区的粗略外包矩形与母产品目录足迹相交。这个交集未核验相机取景角或雷达实际波束。公开图像归档页在本次访问显示记录从 **2022 年 1 月 1 日**起。真实查询 2019 年 6 月 10 日的同一相机档案缩略图端点，得到 HTTP 404。对照日期 2022 年 1 月 1 日得到 HTTP 206，按范围实读 256 字节并核实 JPEG 起始签名。两项使用同一公开图像入口。[相机部署说明及署名许可](https://www.ofotfjorden.no/en/about) · [公开原始回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

挪威海岸管理局的 Kystverket H2API 文档还列出按相机和开始、结束时刻读取图像索引的接口。本次普通匿名传输未取得站点目录。当前证据只限定已经实际读取的 Ofotfjord 公开档及所用连接条件。[H2API 接口说明](https://mobvaer.kystverket.no/v4/)

## 美国商业雷达相位历史的跨平台核验

读取了 CorpsCam 原始单帧层的公开对象目录，核验全部查询页均未截断。五个 Charleston Capella 雷达时段核对 Folly Beach Pier 的 `c1` 相机。8 月 11 日、8 月 26 日、9 月 6 日目录分别返回 3、5、6 张快照，全部落在发射窗外。最近是 **2024 年 8 月 26 日 18:08:24 UTC** 的相机帧，比目标发射窗开始早 **734.81 秒**。实读这张图的前 65,536 字节，确认为 4,032 × 3,024 JPEG，图头未发现 EXIF 采集时刻字段，时间采用档案对象名。以码头许可文件和 NOAA 同名观测站的两处位置代表相机附近，五景 CPHD 与 GEC 的共同目录足迹距码头约 7.77–26.25 km，时差最小的一景距码头约 22.49–22.85 km。距离为地理邻近性量测，未据此推定相机取景范围。[CorpsCam 公共查看器和目录](https://coastalimaging.erdc.dren.mil/viewers/CorpsCam_Viewer_Public.html) · [码头许可文件](https://www.sac.usace.army.mil/Portals/43/docs/regulatory/publicnotices/June_2019_PN/SAC-1993-10031_CharlestonCo_CharlestonCountyParkandRecreation_FollyBeachPierReconstruction.pdf#page=1) · [NOAA 同名观测站](https://www.ndbc.noaa.gov/station_page.php?station=fbps1) · [四个 8 月雷达时窗](../charleston_capella_august_admission/RESULT_ZH.md) · [9 月相位历史](../charleston_native_rd_trial/RESULT_ZH.md)

Boston Harbor 相机在 2025 年 3 月 15 日和前一 UTC 日各有 7 张快照，距离 02:19 UTC 采集最近约 **4 小时 20 分钟**。纽约湾 2024 年 10 月 1 日的 `c1` 快照在 Fire Island 和 Manasquan Inlet 的实读目录中均为 0。快照资料仅表达查询站点、产品层、日期和相机当时对外可读的内容。相机可见海面没有按取景角、遮挡和分辨率标定，整景召回、误警率及小船漏标仍无相机验证证据。[波士顿实际时窗](../boston_march15_official_reference/RESULT_ZH.md) · [纽约湾实际时窗](../ny_bight_oct01_wide_reference/RESULT_ZH.md)

可用 Python、Requests、Pillow、Shapely 和普通公开目录副本复算。脚本只保存公开来源、时间、计数、摘要和几何检查。图像与雷达原始数据未加入本次输出。[复算脚本](audit_camera.py)
