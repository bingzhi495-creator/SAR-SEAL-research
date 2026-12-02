# 小样本与独立船舶参考的可用性复核

2026 年 12 月 3 日核验。真实 NISAR 候选的采集和配对清单见 [民用海域原始回波配对资料](INTAKE_ZH.md)。

| 公开入口 | 文件与大小 | 匿名核查结果 | 可支持的用途 |
|---|---|---|---|
| NASA ASF 验证版 NISAR，丹麦 2026-10-23 | [RRSD G4403991710-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4403991710-ASF)，2,761,949,184 B。 [RSLC G4409802646-ASF](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4409802646-ASF)，5,603,590,144 B。 | 官方 HTTPS 的匿名 HEAD 均先返回 303，再返回 403。官方说明下载和流式读取需要 Earthdata 登录。 | 真实数据已达目录配对，海域有效回波和检测参考覆盖仍待核查。[官方访问说明](https://nisar-docs.asf.alaska.edu/access-overview/) |
| NASA 预发射样例 | ALOS-1 PALSAR Rosamond，2008-10-12 的原始和聚焦 HDF5。 | 匿名 HEAD 均为 303 后 403，未核实文件大小。 | 早期格式参考，传感器为 ALOS-1，地点为陆地样例。[NASA 数据说明](https://science.nasa.gov/mission/nisar/data/) · [样例产品](https://science.nasa.gov/mission/nisar/sample-data/) |
| ISCE3 公开开发库 | [REE_L0B_out17.h5](https://github.com/isce-framework/isce3/blob/develop/tests/data/REE_L0B_out17.h5)，6,102,024 B。 [REE_RSLC_out17.h5](https://github.com/isce-framework/isce3/blob/develop/tests/data/REE_RSLC_out17.h5)，150,300 B。 | 两个官方仓库原文件均 HEAD 200。 | 预发射雷达回波模拟器数据，可检验 HDF5 读取、变换和聚焦接口。[JPL 模拟器说明](https://calvalportal.ceos.org/html/portal/sarc/documents/documents/CEOS%20SAR%202019%20NISAR%20Model-Based%20Evaluation%20Shen%20Final%2011-13-2019.pdf#page=7) |

ASF 官方教程示范采用 Earthdata 登录，样例访问为 GCOV。NASA/JPL 发布的另一组基于航空 UAVSAR 的仿 NISAR 产品主要提供聚焦和协方差，对当前任务仍需真实 RRSD 配对。当前核验未找到匿名可读取、同时含小尺寸真实 NISAR RRSD 和对应 RSLC 的教程样本。[ASF 官方教程](https://asfopensarlab.github.io/NISAR_Cookbook/nisar-data-access/) · [JPL 航空替代数据说明](https://uavsar.jpl.nasa.gov/science/documents/nisar-sample-products.html)

## 波罗的海独立船舶广播

已有 Sentinel-1A VV 过境的公开实测回波为 `s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr`。既有普通目录报告该过境的名义波兰水域约 17,775 km²。Hütten 的另一路接收源来自 aisstream.io，覆盖 2024 年 7 月 29 日至 10 月 27 日。论文图 1 的接收图与表 5 的波兰商业港观测支持区域覆盖，不能确定雷达实际采集约 32 秒内的逐船覆盖。这里是既有同一次过境的另一套 AIS，适合考虑新的地理分区和独立资料复核，过境数不增加。[ESA 回波条目](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr) · [原论文与接收图](https://www.mdpi.com/2673-7418/5/4/69) · [作者档案](https://doi.org/10.6084/m9.figshare.29062715)

| 作者档案文件 | 大小 | 本轮核验 |
|---|---:|---|
| `ais_messages_baltic.parquet`，文件 ID 54720737 | 1,084,806,012 B | 单一 Parquet，无独立日包。官方 HEAD 或只请求末尾 8 字节均未取得有效内容，出现 HTTP 403 或 202 空响应。 |
| `base_stations_baltic.geojson`，文件 ID 60777175 | 44,287 B | 匿名核验未取得有效内容，出现 HTTP 403 或 202 空响应。README 指明其记录全期 147 处静态站，没有给出雷达采集时段的逐站在线状态。 |
| `README.txt`，文件 ID 60777181 | 3,560 B | 已读取。确认位置报文、时间、船舶类型等字段，未列接收站标识。 |

档案注明 CC BY 4.0。研究主要采集运动状态的 AIS-A 位置与静态船舶报文。漏收、非广播船和其他航行状态限制其全海船舶分母，静态报文也不能直接当作新的同期位置。未核实 Figshare 压缩分组能否在 30 MB 内定位该日，未读取原始 AIS 行或雷达文件，未进行模型评分。[作者档案元数据](https://api.figshare.com/v2/articles/29062715)

## 民用 GRD 对照

普通项目记录显示，145 个公开 RFInject 母产品中有 5 个与美国本土检索框相交，与既有海水掩膜交集均为零。美国官方站点另有 Houston 2025-01-02 的 Sentinel-1 同次目录，已公布 NOAA 日包的前 4 MiB 足以确认原始采集窗口内有 100 艘民船报位，实际回波仍需正常官方访问。Finland 和 Adriatic 的既有公开过境分别适合少量已知船和固定设施诊断。现阶段无法据此构造未用的完整海面船舶判决参考。[RFInject 足迹核验](../north_atlantic_source_check/coverage.json) · [Houston 广播与官方测量访问](../houston_public_reference/RESULT_ZH.md) · [芬兰实搜条件](../finnish_full_water/RESULT_ZH.md) · [亚得里亚独立参考](../adriatic_vessel_reference/RESULT_ZH.md) · [NOAA AccessAIS](https://coast.noaa.gov/accessais/)

公开的 LS-SSDD 原作者基准有 15 幅大图，前 10 幅训练、后 5 幅测试，含人工船框和纯背景区域，可做聚焦影像独立整图筛选。现有项目记录已用过前 10 幅的抽样。本地普通缓存已有原 ZIP 的中央目录，未见后 5 幅整图副本。目录确认 11–15 号各有 VV、VH 整图和整图框 XML。最小的单极化整图是 12 号 VV，压缩成员 160,749,331 B，对应 XML 10,581 B。其 600 块独立 VV 裁片压缩合计约 161.0 MB，单块最大约 0.45 MB。已有程序支持按 ZIP 成员范围读取，可以先限量抽取固定块。作者说明先处理原始 16 位 TIFF，再转为 JPEG 并统一重采样尺寸。公开 JPEG 支持图域读出的受控验证，整海面积与物理分数另需海水掩膜、像素地理变换和定标。正式入场还需核对当前模型的所有训练来源与 11–15 号采集的独立性。[作者原文](https://www.mdpi.com/2072-4292/12/18/2997) · [作者数据入口](https://github.com/TianwenZhang0825/LS-SSDD-v1.0-OPEN)