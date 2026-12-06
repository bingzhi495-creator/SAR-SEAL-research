# 82C1 法国 EVHOE 船载航测与独立海事观察

法国 EVHOE 2020 民用渔业调查与公开 Sentinel‑1A IW **82C1** 存在同日活动和航次级空间交集。法国船载导航和气象开放目录各有 **26 个航迹示意顶点**落在母景内。公开顶点只有经纬度，无法确定哪个在 2020‑12‑03 **18:06:16–18:06:48 UTC**。逐次实读 ICES 作业数据后，四条目标日记录均在名义足迹外，并且时间均在过境窗口之外。此次未取得同一时空的独立船舶位置，也未建立完整正例或核实净空窗口。[聚合回执](admission.json) · [复现程序](probe.py) · [离线核验](verify.py)

| 来源 | 实测 | 适用范围 |
| --- | --- | --- |
| Ifremer 船载导航和气象 | 导航目录有 500 个简化顶点，气象目录有 501 个。两条简化轨迹均穿过母景，且各有 26 个顶点在内。公开元数据列本船受控导航 104 MB、船载气象 57 MB。 | 只验证航次级空间重叠。目录预览无逐点时钟，两份同源预览不计作两艘船。直接页面最初返回 HTTP 206 HTML，正式复跑短窗口返回 HTTP 429。发布者篮子页显示常规下载表单，本轮没有提交下载表单或读取大文件。 [航次 DOI](https://doi.org/10.17600/18000661) · [导航元数据](https://campagnes.flotteoceanographique.fr/getfile?id=303560_1&campaign=) · [发布者下载入口](https://donnees-campagnes.flotteoceanographique.fr/panier) |
| ICES 作业实录 | 依法国 EVHOE 2020 Q4 实读 **156 条**有效记录。整季有 **7 条**作业的端点连线或端点进入名义足迹，目标日 4 条均无空间交集。最近的当日作业结束在母景开始前 **8656 秒**。即使给 GMT 分钟时刻在两端各加 59 秒，仍无同期作业。 | 放网、起网端点及其连线只作几何预筛，作业登记也不覆盖该船两个作业之间的连续航行。 [实际接口](https://datras.ices.dk/webservices/DATRASWebService.asmx?op=getHHdata) · [单位与时间规范](https://www.ices.dk/data/Documents/DATRAS/3.1.DATRAS_dataproducts_units.pdf) |
| Pelagis 船上观察 | 同数据集 OBIS 匿名接口目标日窗口未返回记录。2020 全年阳性查询返回 20 条示例、索引总量 3788。 | OBIS‑SEAMAP 发布说明明确其公开观察表缺少观察时刻，不能用当天索引空白认定无船。 [Pelagis 发布说明](https://seamap42-prod.env.duke.edu/dataset/1403/html) · [OBIS 数据](https://obis.org/dataset/924c4d25-6358-44a3-8f4d-24086256ad3e) |
| 苏格兰人工船舶调查 | 独立研究有 866 次岸测和 1109 次船测，直接提供 AIS 漏观的研究证据。 | 数据声明为按请求提供，未发现匿名逐次时空登记。本轮未借用研究汇总作为任何过境真值。 [研究原文](https://doi.org/10.1016/j.marpol.2025.106719) |

82C1 的实际回波已在普通公开材料中验证，现有本轮只读取公开参照元数据和作业行。精确时间来自 NASA CMR 并与既有普通匿名目录一致。法国船载路径若取得授权发布的时间序列，可继续验证 18:06:16–18:06:48 UTC 的本船有效报位与 RD 实际空间是否相交。即使成功，该船仍只提供单船定位，不构成整水域的查准率、召回率或虚警强度分母。[NASA 母景目录](https://cmr.earthdata.nasa.gov/search/concepts/G1974046750-ASF.html) · [既有公开回波](../celtic_82c1_iw_admission/RESULT_ZH.md)

复跑用 `python -B probe.py <continuation_public> <普通公开母景缓存> <输出 JSON>`。需要 requests、Beautiful Soup、PyProj 和 Shapely。离线核验用 `python -B verify.py`。保存内容只含汇总和公开响应摘要，不保存逐点船位或影像。
