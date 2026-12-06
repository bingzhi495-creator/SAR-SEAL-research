# 博尼法乔海峡帆船案例与 Sentinel‑1 IW 原始档案

Copernicus 公开文章用 **2025 年 9 月 1 日**博尼法乔海峡的 Sentinel‑1 场景讲解三艘参赛帆船遇到的不同风况，并给出场景和三个示意船位链接。四个链接均实际解析到当日 **01:00:00–23:59:59.999 UTC** 的图像选择区间，排序参数为最近采集。链接显示的是浏览图像范围，三个浏览图中心没有各自船载 GNSS 的曝光时钟。 [Copernicus 原文](https://dataspace.copernicus.eu/gallery/2025-4-1-following-ocean-race-sentinel-1) · [场景](https://link.dataspace.copernicus.eu/agvp)

在当日的区域目录查询中，官方目录实际返回同地区 **2 景 IW RAW 与 4 条 GRD**。两个 RAW 都空间覆盖三个浏览图中心，各可按平台、绝对轨道和数据带匹配到自己的普通 GRD 和 COG 版。

| 原始产品尾码 | 官方采集 UTC | 可复核的官方条目 |
| --- | --- | --- |
| F26B | 05:28:33.993355–05:29:06.392891 | [Sentinel‑1A](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(8f19fa27-c08e-40e4-bfd0-6693f3a8be90)) |
| AD70 | 17:21:07.940000–17:21:40.340000 | [Sentinel‑1C](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(7d97a5ee-6bcf-44f8-b226-aba9805cbeea)) |

两母景的六次匿名范围请求全为 HTTP 401，读入雷达科学数据 **0 B**。两母景均不在当前 145 项可核 RFInject 母景快照中。案例未给出经过独立解释的完整水面和逐目标清单，本轮新增同期独立可评分船只、可核净水域均为 **0**。 [实际目录及访问回执](receipt.json) · [已有帆船科学档案筛查](../emodnet_oceanrace_native_sailboat_admission/RESULT_ZH.md)

复现用 `python -B study.py <ordinary-public-catalogue-cache> <new-receipt.json>`，依赖 Requests、Beautiful Soup、Shapely。保留发布链接、时间范围与聚合计数。

