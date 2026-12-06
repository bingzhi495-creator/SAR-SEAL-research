# 韩国海洋水产部公开 AIS 样例与黄海 3244 原生 RD

黄海 **3244** 的公开 IW 原始信号可读，先前已在两个分组实际读取 **44,000,685 B** 回波并扫描 **531.75 km²**。本次新核查韩国海洋水产部船舶动态 AIS：独立取得的全部 **55 条**公开样例都来自 **2022-01-01**，完全晚于 3244 的 **2021-12-14 22:05:31–22:05:58 UTC**。给源方日期留出 24 小时时区容差，最小差仍超过 16 天。本次没有新增同步船舶标签或可评分净空水域。 [官方 AIS 数据说明](https://www.data.go.kr/data/15129186/fileData.do?recommendDataYn=Y) · [既有原生 RD 实扫](../deepowt_3244_blind_fixed_controls/RESULT_ZH.md) · [本轮实际回执](receipt.json)

- 官方页面给出的 2018-09-01 至 2023-03-04 是可提供档期，并具体说明样例以外的日期需另行申请。匿名下载同一发布附件两次，均 HTTP 200，共同正文为 **3,878 B**，SHA-256 一致。官方 OpenAPI 实测只公布页码、每页数和输出格式；匿名请求 HTTP 401。未联系对方或访问受限数据。 [OpenAPI](https://infuser.odcloud.kr/oas/docs?namespace=15129186/v1)
- 官方说明的坐标比例为 60,000，按其转换 **55/55** 条坐标超出地理取值。以 AIS 船位标准单位 1/10,000 角分，即每度 600,000 单位，作敏感性核查，55 条均变为合法坐标，聚合范围约 126.582–126.583°E、33.109–33.155°N，且 **0/55** 落入 3244 官方名义足迹。源方仍未确认该附件转换比例，日期排除独立成立。 [USCG 船舶 AIS 位置报告字段](https://www.navcen.uscg.gov/ais-class-a-reports)
- 当前匿名实读 3244 的第 11 组 VH 阵列结构为 **1,409 × 23,886 complex64**。此次仅读取数组结构，未再次读取科学回波。本轮结论限该条公开 AIS 样例和 3244，区域其他日期的实际 AIS 覆盖仍未观测。 [可匿名读取的公开 VH 阵列说明](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/s1b-iw-raw-s-vh-20211214t220531-20211214t220558-030027-0395d6.zarr/burst_11/echo/zarr.json)

使用 Python、Requests、Beautiful Soup、Shapely 和既有普通公开母产品目录缓存可复跑。保存项只含数据源、响应摘要、聚合范围与计数。

```text
python -B study.py <ordinary-public-catalogue-cache> <new-receipt.json>
```

