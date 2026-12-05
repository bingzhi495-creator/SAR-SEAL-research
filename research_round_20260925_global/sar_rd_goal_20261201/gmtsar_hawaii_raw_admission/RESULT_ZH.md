# 夏威夷 COSMO‑SkyMed 原始样例的匿名入口核验

GMTSAR／Scripps 的公开教程为夏威夷基拉韦厄火山口提供 2014 年 1 月 5 日和 21 日两次 COSMO‑SkyMed 第二星 HH 原始采集。档案清单的名义 UTC 时段先后为 04:03:32–04:03:40 和 04:03:27–04:03:34。1 月 21 日原始 HDF5 的实际文件前缀可匿名读取。NOAA 同月 Zone 5 档案也可匿名读取，目前只核验了 ZIP 成员目录。尚无实测海面、同期船数或船检评分。 [GMTSAR 原始样例清单](https://topex.ucsd.edu/gmtsar/downloads/) · [实际范围回执](receipt.json)

| 公开对象 | 实际核验 |
| --- | --- |
| COSMO‑SkyMed 教程外层 gzip | HTTP 206，从 1,080,066,116 字节对象起点读取 131,072 字节。验证所见 TAR 成员头的校验和，实读 README 824 字节和 1 月 21 日 HDF5 前缀 195,740 字节。该原始成员长 1,140,743,304 字节，实读前缀具有标准 HDF5 文件签名。 |
| HDF5 目录与信号 | 按 TAR 声明长度初始化只读文件接口，并严格限制实际可读字节。打开 HDF5 时首次因缺失而中止的段为成员内偏移 1,140,701,112–1,140,725,863。内层偏移不能直接作为外层 gzip 字节范围。未取得文件中实际时钟、足迹或可用回波样本。 |
| NOAA 2014 年 1 月 Zone 5 | 同一 54,068,192 字节对象的首字节和末尾 32,768 字节均为 HTTP 206。ZIP 中央目录共 62 个文件。最大成员 `a0000000c.gdbtable` 压缩为 38,567,558 字节，解压为 133,150,421 字节。未读取该成员，未验证逐时或实际照射区域的船位覆盖。 |

已有 GMTSAR 原始读取器从 `/S01/B001` 解析复数回波的量化分量，并读取轨道、采样频率和距离啁啾参数。单体 gzip 未随样例入口发布可定位内层所需位置的索引。在小读取预算内，已可靠定位到的第一个实际障碍是靠近 HDF5 末端的目录访问。若有按源方条款使用的独立 HDF5 副本或有可复核索引的对象，先核验完整时钟、数据布局和水面足迹，再限定 NOAA 记录的查询范围。官方常规 Hawaiʻi Supersite COSMO‑SkyMed 获取按 ASI 条款执行。公开教程证明存在跨星实测原始样例，现阶段没有证据表明它可用于休斯敦 056F 同次 Sentinel‑1 IW 评分。 [作者原始读取器](https://github.com/gmtsar/gmtsar/blob/master/preproc/CSK_preproc/src_raw/make_raw_csk.c#L95-L135) · [ASI Supersite 获取说明](https://geo-gsnl.org/access-to-cosmo-skymed-supersite-sar-imagery/) · [NOAA 数据定义](https://www.fisheries.noaa.gov/inport/item/48845) · [先前的休斯敦准入](../houston_056f_exact_grd_pair/RESULT_ZH.md)

另一条 L 波段样例线索是 JAXA 公开清单中的意大利威尼斯 2007 年 4 月 24 日 `ALPSRP066490900`，列有同一采集的四极化未聚焦 1.0、聚焦 1.1 和地理编码 1.5G。日英两个 JAXA 原站页面在本次都返回 HTTP 200 的临时服务不可用页面。NASA CMR `C1206485320-ASF` 在 2007 年 4 月 24 日全天、12.0–12.9°E 与 45.0–45.7°N 官方检索范围命中 0 个条目，限制于所查询的 ASF 集合。JAXA 样例未实读，独立逐船参照未建立。 [JAXA 样例清单](https://www.eorc.jaxa.jp/ALOS/en/alos/datause/a1_sample_e.htm) · [ASF 未聚焦产品说明](https://docs.asf.alaska.edu/datasets/palsar/) · [NASA CMR 范围查询](https://cmr.earthdata.nasa.gov/search/granules.umm_json?collection_concept_id=C1206485320-ASF&bounding_box=12.0%2C45.0%2C12.9%2C45.7&temporal=2007-04-24T00%3A00%3A00Z%2C2007-04-25T00%3A00%3A00Z&page_size=15)

休斯敦 056F 另核对 Copernicus 当前 STAC 目录。实际翻完 5 页，共 443 个不同集合，正对照的 Sentinel‑1 GRD 与 SLC 集合均为 HTTP 200。目录的 Sentinel‑1 分组另有 ETAD、全局镶嵌、OCN、OCN WV、SLC Burst 和 SLC WV，未列 Level‑0 RAW。常见两个集合名 `sentinel-1-raw` 与 `sentinel-1-l0` 返回 404。当前 STAC 目录因此没有提供 056F 的未聚焦测量资产。此前核验的 OData 在线目录仍有效。 [CDSE STAC 目录](https://stac.dataspace.copernicus.eu/v1/collections?limit=100) · [CDSE STAC 说明](https://documentation.dataspace.copernicus.eu/APIs/STAC.html) · [056F OData 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(9f8e6030-2ccd-4354-a634-29890faf92c9))

运行 `python -B admission.py` 复核两个样例对象的 HTTP 206、对象长度、内容摘要和有限格式可读性，需 Windows `curl.exe` 与 Python `h5py`。两次独立进程复查的匿名结果文本一致。单次公开科学档传输 163,841 字节。保留的文件只有代码、文字和聚合回执。 [复算入口](admission.py)
