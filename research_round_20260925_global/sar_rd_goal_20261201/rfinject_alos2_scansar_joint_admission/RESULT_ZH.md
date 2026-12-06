# 日本 ALOS‑2 ScanSAR 与公开 Sentinel‑1 原始海景的同期目录核查

对已经核定的 43 个 RFInject 名义涉海 Sentinel‑1 IW Level‑0 母采集逐景查询 NASA ASF 的 ALOS‑2 PALSAR‑2 ScanSAR Level‑1.1 官方目录。使用原始母景的外接框和采集起止各放宽 180 秒，43 次查询全部返回 HTTP 200，读取目录响应正文 **13,615 字节**，无同期候选。新增正式评分海面 **0 km²**。 [ASF 目录集合](https://cmr.earthdata.nasa.gov/search/concepts/C3315903479-ASF.html) · [JAXA 开放产品范围](https://www.eorc.jaxa.jp/ALOS/en/dataset/alos_open_and_free_e.htm) · [逐景目录回执](receipt.json)

同期查询前，实际读取集合总命中数 114,377。通过目录首项的公开起止时刻和范围回查，返回两项，含预期的 `ALOS2010632250-140804-WBDR1.1__D`。用同一范围改查 1999 年任务开始前的时窗得到零条。每次目标请求均核对全球上下文命中数和返回条目数一致。若返回候选，程序再按目录多边形检查与母景的正面积相交。陆海选择沿用已公开的 Natural Earth 名义海面筛查。 [既有母景海面范围](../rfinject_iss_hsi_catalogue_join/RESULT_ZH.md) · [RFInject 公开波形入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

结果限于所查 ASF 公开集合、现有 RFInject 母景清单和规定时窗。未读取测量像元，无法推断目录以外的同期观测或实际船舶情况。即使取得同期 ScanSAR 图，仍需核对可见船舶尺度、岸线配准、面向小船的遗漏与完整逐船参照。使用 `python -B study.py ORDINARY_CATALOGUE_CACHE NEW_RECEIPT_JSON` 可复算，依赖 requests、NumPy 和 Shapely 2。 [程序](study.py)
