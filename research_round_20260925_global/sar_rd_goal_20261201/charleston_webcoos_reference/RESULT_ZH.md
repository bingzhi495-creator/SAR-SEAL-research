# Charleston 岸基相机与实测雷达的同期参照复核

对既有的 2024 年 9 月 6 日 Charleston 宽带 Capella 采集，核对了独立的 NOAA／SECOORA 领航站岸基相机。相机在 2024 年 1 月已有历史图示，公开技术材料说明它每分钟切换视角拍照，按六个视角轮巡。此次确认相机所属 NOAA 水位站距两份雷达目录共同覆盖区边界约 **4.04 km**。目标时段的影像和相机当时的各视角地面覆盖尚未取得，新增可用于整景评分的参照船和海面均为 **0**。[NOAA 部署与六视角](https://nauticalcharts.noaa.gov/hsrp/meetings/2024/spring/presentations/D1_M_Westley_CO-OPS_Updates_and_Outlook_March_2024_HSRP.pdf#page=7) · [SECOORA 相机](https://secoora.org/) · [实测 Charleston 雷达](../charleston_native_rd_trial/RESULT_ZH.md)

## 采集时钟和海面范围

公开 Capella CPHD 与 GEC 同次产品及 NOAA 潮位站 8665530 的元数据均返回 HTTP 200。此前核验的实际脉冲为 **14:25:01.110229459–14:25:19.074133525 UTC**，中央对齐时刻为 **14:25:10.092262428 UTC**。以 NOAA 水位站位置近似同址的相机位置，测试其是否落在两份 Capella 目录多边形的交集中，再算其到交集最近处的局地距离。水位站位于交集外约 4.04 km。这个距离衡量几何邻近性，远处水面能否看清、是否有遮挡、同一相机朝向及实际可定位覆盖仍待检验。此前雷达实测水域为 **13.488768 km²**，本次未把任何名义多边形增记为独立观测。[原始雷达公开条目](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2024/capella-open-data-2024-09/capella-open-data-2024-09-06/CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519/CAPELLA_C10_SS_CPHD_HH_20240906142501_20240906142519.json) · [NOAA 站点元数据](https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/8665530.json) · [源秒级时钟](../charleston_civil_ais_reference/RESULT_ZH.md)

## 影像访问状态

| 实际请求 | 结果 |
| --- | --- |
| 相机专属 WebCOOS 公开网页 | HTTP 200 前端页面，未交付目标帧 |
| 相机的专属元数据、最新帧，以及 14:22–14:28 UTC 的历史元素请求 | 三项均 HTTP 403 |
| 按公开 S3 路径样式查询该日归档前缀及 14:2x UTC 分钟前缀 | 两项均 HTTP 403／AccessDenied，未返回对象清单 |
| 提供方文档直接给出的 Currituck JPG 对照 | HTTP 206，读取 128 B，确认 JPEG 文件起始字节 |

先前的访问记录只检查了通用相机列表。此次核对了与实测过境绑定的独立相机、时间和目录，并用明确公开的另一站图片证明对象分发本身可读。Charleston 的匿名列举失败只限制现有访问证据，目标日的档案保留及画面内容仍未知。每分钟轮换一个视角也不能给其他视角补上雷达秒窗。接入后仍需要精确时标、视角与足迹、清晰度和船舶判读，再决定由哪片水域提供参考。[相机公开页](https://webcoos.org/cameras/nwlon_charleston/) · [资料访问规则](https://stage-webcoos.srv.axds.co/docs/doc/access/) · [公开 S3 文件对照](https://stage-webcoos.srv.axds.co/docs/doc/providers/) · [匿名回执](receipt.json)

`python -B check.py <输出 JSON>` 可复核，依赖 `requests` 和 `shapely`。输出只保存访问状态、字节数、摘要、公开来源及近似距离。
