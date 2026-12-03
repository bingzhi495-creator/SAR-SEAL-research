# 东京湾与加拿大商港的同次原始 SAR／独立船舶参考核验

**东京湾是本轮最接近密集独立评价的候选。** 独立研究者公开登记了 91 天的海上 AIS-A 数据，论文报告约 **688 万条运动位置报文**。同一观察期内已有 **8 次 Sentinel-1A 聚焦 GRD** 覆盖东京湾粗筛区域，2024-10-27 的公开 VV 文件实测 206。该过境的原始 RAW、聚焦 SLC 和 GRD 也已逐产品核对。原始文件当前匿名访问转入 Earthdata 登录并返回 401。AIS 提供方为 CC BY 4.0 登记，实际 Figshare 下载／API 检查返回 403，尚无逐次观测的独立船数和可评分水域。[作者论文](https://doi.org/10.3390/geomatics6010010) · [AIS 目录与许可](https://doi.org/10.6084/m9.figshare.29037401) · [匿名回执](intake.json)

## 东京湾

作者在论文 §2.1 明确规定 AIS-A 接收期是 `2024-07-29T00:00:00Z` 至 `2024-10-27T23:59:59Z`，运动报文时间精度至秒。10 月 27 日 20:44 UTC 的雷达记录落在此声明时段内。公开 DataCite 记录实测 200，说明列有 `ais_messages_tokyobay_2024.parquet`，包括 UTC、位置、船类及航速。项目总登记量为 95,447,958 字节，同时包含栅格、港区和其他产物。分别用 DOI 正常跳转、Figshare 公共 API 和公开顶层下载路由核验，响应为 403。尚未核实归档中最后一条实际 UTC 报位、各过境是否有同期记录及分组可用性。[论文 §2.1](https://www.mdpi.com/2673-7418/6/1/10) · [原始登记说明](https://api.datacite.org/dois/10.6084/m9.figshare.29037401)

Earth Search 的 62,098 字节元数据记录 8 个覆盖东京湾粗框的原始采集日期，分别为 8 月 4、16、28 日，9 月 9、21 日，10 月 3、15、27 日。粗框含陆域，和作者定义的东京湾水域、以及真实雷达有效格有区别。10 月 27 日近同次详情如下。[Earth Search 官方目录](https://earth-search.aws.element84.com/v1) · [公开 VV 产品](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20241027T204356_20241027T204421_056293_06E4DE)

| 10 月 27 日同轨同采集产品 | UTC | 实际访问 |
|---|---|---|
| RAW `056293_06E4DE_E4B1` | 20:43:52–20:44:24 | 307 → 302 → 401，回波读取 0 字节 |
| SLC `056293_06E4DE_13A8` | 20:43:55–20:44:22 | ASF 元数据 200 |
| GRD `056293_06E4DE_9C25` | 20:43:56.061697–20:44:21.060110 | 匿名 TIFF 前 32 字节，206 |

145 个 ESA RFInject 公开母产品的普通记录中，东京湾和大阪湾粗框覆盖均为 0。Capella 官方东京分类有 4 个条目，列出的 CPHD 为 0。对跨商业供应商的公开目录镜像检查 15,155 条元数据，找到东京湾粗区域 CPHD 指针 17 条，日期落在东京 AIS 区间内为 0。最近时段外的 Capella 指针是 2024-11-23，未将镜像指针计作科学文件实读。这些结果约束上述目录和版本。若要做同链 RD，最直接的候选仍是已经配对的 ASF RAW 加东京湾数据发布者的时间点文件，二者均须有合法可读入口。[ESA RFInject](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Capella 东京分类](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-capital/capella-open-data-tokyo/collection.json) · [跨供应商目录及生成说明](https://github.com/pmuguda/open-sar-triad) · [ASF 登录说明](https://docs.asf.alaska.edu/api/basics/)

## 加拿大

从同一商业目录发现温哥华九个候选和鲁珀特王子港一个候选。全部从 Umbra 发布方获得目录、CPHD XML 和实际首尾 PVP。温哥华均为同一片 Burrard Inlet 周边，约 25.006 km² 名义足迹，真实采集长约 1.71–2.18 秒。包含陆域，适用水面与候选覆盖未计算。鲁珀特王子港公开样本为 2024-05-29 18:18:14.000685–18:18:36.639022 UTC，172,362×47,916 个 CF8 样本位置，VV 极化，25.004 km² 名义足迹。两港例子均实际确认同次 GEC TIFF 和 SICD NITF 的前 32 字节返回 206。没有读取信号块或聚焦栅格块。[Umbra 公共资料及许可](https://registry.opendata.aws/umbra-open-data/) · [温哥华 2025-12-02 条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/934f1531-fa20-46af-a2bb-f4a79a68caff/2025-12-02-06-26-54_UMBRA-09/2025-12-02-06-26-54_UMBRA-09.stac.v2.json) · [鲁珀特王子港条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/224090df-a9b9-4a6f-8527-c1567bc5dfd1/2024-05-29-18-18-25_UMBRA-05/2024-05-29-18-18-25_UMBRA-05.stac.v2.json)

- **加拿大 AIS。** Ocean Networks Canada 明确经数据请求表开放历史航行资料及分析服务。MERIDIAN 的历史卫星 AIS 面向经申请的合作单位，列明用途和再共享限制。加拿大运输部开放报表为聚合指标。本轮未发起外部数据申请。[ONC 数据访问](https://www.oceannetworks.ca/science/community-based-monitoring/marine-domain-awareness-program/) · [MERIDIAN 入场条款](https://meridian.cs.dal.ca/vessel-tracking-data/) · [加拿大交通统计口径](https://tdih-cdit.tc.canada.ca/en/marine-and-port-dashboard-supplementary-information)
- **另一路公开观测。** 基于 ONC 的 VTUAD 匿名登记实测前 4,096 字节为 206，列有 UTC 起止和民船类别，官方 DataCite 说明的采样时段为 2016 年 5 月至 2017 年 5 月，和这些 Umbra 日期不重叠。该资料按水听器记录和 AIS 生成单船声音场景，不能从其无船背景项推定其他日期的雷达水面。没有读其音频文件。[VTUAD 数据及许可](https://doi.org/10.5281/zenodo.23773305)
- **候选期独立检查。** 温哥华的同一粗水域在九个预定时窗内查到 6 个 Landsat／Sentinel-2 条目，最近一景比 2026-02-19 19:30:44 UTC 的 Umbra 早 1,379.475 秒。鲁珀特王子港前后各 4 小时同目录为 0。NASA/NOAA PMEL 的加拿大时空请求超时，不能据此推定无报位。近时间光学的名义覆盖不代表水面清晰，也不代表同一艘船在间隔内保持原位。[Earth Search](https://earth-search.aws.element84.com/v1) · [NOAA PMEL 查询说明](https://data.pmel.noaa.gov/pmel/erddap/rest.html)

资料读取限于小型目录、CPHD 时钟及元数据、两件海港同次产品头和一份公开匿名登记开头。未形成可发布的单船标签、检测分数、密集船舶召回或整海误警分母。[聚合记录](intake.json)
