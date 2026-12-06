# 丹麦公开生态航测与原生 RD 海面参考筛查

固定的 145 个 RFInject Sentinel‑1 IW RAW 母产品，与丹麦三个海区 41 个实际航摄日期对照后，无同日且母景与调查区域相交的记录。两条仅同日条目对应加拿大西北地区 E777、婆罗洲 3AED。丹麦官方航摄报告中的 Kriegers Flak II 岸站观测计划与数字航摄日期分开登记。[Kriegers Flak II 第一年](https://ens.dk/media/5273/download#page=38) · [Kriegers Flak II 第二年](https://ens.dk/media/7443/download#page=41) · [Kattegat 与 Hesselø 合并年度飞行表](https://ens.dk/media/7440/download#page=27) · [Bornholm 航摄报告](https://ens.dk/media/5893/download#page=16) · [目录回执](receipt.json)

另对全部 41 个日期与海区运行 ASF 和 Copernicus 两套原生 RAW 目录查询，另加两个已知 44A7 阳性对照。ASF 在 12 个日期返回 24 项，Copernicus 在 14 个日期返回 28 项，合并后去重为 28 项，仅按同日 UTC 与区域外框相交入选。Kriegers Flak II 与 Kattegat/Hesselø 外框包含公开航点。Bornholm 使用更宽的区域外框进行初筛；相交率是经纬度平面占外框比例，不代表实际拍摄海面覆盖率或精确时空相交。[ASF 查询文档](https://docs.asf.alaska.edu/api/keywords/) · [Copernicus OData 文档](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [目录回执](receipt.json)

## Bornholm 实际相机时钟

Energinet 公布的官方匿名 Azure 路径可列出 Bornholm 全部 17 天航摄资料，达到目录日期核对。对同时拥有雷达目录候选的五日进一步读取公开、与相机 `.seq` 文件成对的飞行 GPS 附件。在内存中解析 128 个文件、523,525 行时刻，发布聚合时间和 HTTP 摘要。原记录的时区未确认，保守地将每个当日时钟包络两侧各扩两小时。该包络可含掉头及无影像可用的航段，扩大覆盖只会低估与雷达的最短时间差。[匿名访问指南](https://ens.dk/media/5849/download) · [相机时钟回执](bornholm_clock_receipt.json)

| Bornholm 日期 | 候选 RAW | 成对 GPS 附件 | 公开相机记录时刻包络 | 保守最近时差 |
| --- | ---: | ---: | --- | ---: |
| 2021-11-27 | 1 | 16 | 08:04:16–12:26:45 | 39 分 18 秒 |
| 2021-12-19 | 3 | 10 | 08:06:10–13:39:00 | 73 分 07 秒 |
| 2022-01-10 | 2 | 15 | 08:08:38–12:38:58 | 59 分 37 秒 |
| 2022-10-09 | 3 | 17 | 08:48:35–13:33:54 | 79 分 01 秒 |
| 2023-02-22 | 2 | 70 | 09:00:16–14:18:21 | 111 分 11 秒 |

五日中已配对公开相机记录的最短时差仍超过预先使用的 ±180 秒准入窗口。部分相机序列未发现同名 GPS 附件，未据此推断其逐帧覆盖。真实航摄设计为相互分开的抽样条带。Bornholm 案例即使将来取得同秒影像，也需要独立核验对应的航线、相机间隙和海面覆盖，并限于已查证的空间评分。其余两区目前完成实飞日与雷达目录筛查，逐相机时钟和逐帧覆盖待核验。新增可正式评分整景为 0，整数景性能及工程误报指标保持待确认。运行读取官方报告、目录和指定相机关联 GPS 元数据，无本地第三方 PDF 副本、无影像或AIS 数据下载。[Bornholm 航摄方法](https://ens.dk/media/5893/download#page=14) · [Kattegat 航摄方法](https://ens.dk/media/7441/download#page=42) · [核验脚本](verify.py)

## 重放

使用包含 PyMuPDF、requests 和 Shapely 的 Python 环境。`catalog_cache` 指公开的 145 个母景普通目录元数据缓存。运行以下命令后，`verify.py` 可离线逐字段重算两份回执的关键计数及保守时差。原始 HTTP 摘要可能随服务提供的格式或内容更新变化。

```pwsh
python -B -X utf8 probe.py ../independent_pass_inventory/catalog_cache receipt.json
python -B -X utf8 probe_bornholm_clock.py receipt.json bornholm_clock_receipt.json
python -B -X utf8 verify.py
```
