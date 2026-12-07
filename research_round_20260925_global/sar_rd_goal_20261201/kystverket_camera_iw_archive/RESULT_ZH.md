# 挪威官方 H2API 和威尔士 WCMC 岸基历史曝光准入

本轮取得新的官方相机目录可读性证据。挪威海岸管理局 H2API 的站点目录可匿名读取，纳入 145 条已发布 IW 原始母景后有 **25 个站点**名义空间重合。25 个相机集合请求均实际返回 **HTTP 401、0 B**。在威尔士，三个 CoastSnap 公开图册可读取，图册显示的照片晚于 82C1 采集多年。两条路线共新增同期影像 **0**、可评分水面 **0 km²**。

## 挪威港口及前岸相机

公开 H2API 文档列出站点、相机、按 UTC 查询图像记录及按档案时标取照片的独立路径。之前因代理连接失败只核过站点入口，本轮用常规公开 HTTPS 实读站点目录 **163,123 B，191 个站点**。在四个 IW 母景内找到 25 个固定站点。站点坐标用于目录级几何配对，尚未证实各站装有相机或视野覆盖过境时的水域。 [官方 H2API 文档](https://mobvaer.kystverket.no/v4/) · [已有 Ofotfjord 范围证据](../ofotfjord_corpscam_clock_admission/RESULT_ZH.md) · [公开雷达母景](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

| 已发布 IW 母景 | 站点代表点匹配 |
| --- | ---: |
| 2BCB，2019-06-10 | 11 |
| C7E5，2019-03-10 | 4 |
| D14F，2021-07-30 | 9 |
| 6669，2024-03-11 | 1 |

另对 Narvik Havn 的文档式相机 1 查询 2019-06-10 05:26–05:33 UTC 的索引，并对 05:30 UTC 尝试读取一个图像对象，均返回 HTTP 401、0 B。该响应只证明访问需要授权，未确认型号、编号或历史画像实际存在。不会据此判断当时水面无船。 [2BCB 已有科学回波范围](../norway_2bcb_lillevik_camera_native_join/RESULT_ZH.md)

## 威尔士 82C1 独立图册

Pembrey Harbour、Burry Port Lighthouse、Laugharne 三个站点位置代理均进入 82C1 母景，2020-12-03 18:06:16–18:06:48 UTC。三页各 HTTP 200，各有 25 个不同的秒位文件名，均为 2026 年。实际读取一张 Pembrey 已公开缩略图，JPEG 取样显示 **187 × 141**，其原对象前缀另实读 **16,384 B**，识别为 **5712 × 4284**。未在读取范围内发现原始拍摄时刻和时区 EXIF。页面文件名提供标称时间，无法用 2026 年样本给 2020 年过境作船位参考。主管中心说明首个 CoastSnap 安装由 2021 年 9 月加入的成员参与，政府会议在 2023 年记录各郡正在部署。公开图册范围和项目年代构成独立的时间限制。 [Pembrey 图册](https://www.wcmc.wales/coastsnap-sites/pembrey-harbour) · [Burry Port 图册](https://www.wcmc.wales/coastsnap-sites/burry-port-lighthouse) · [Laugharne 图册](https://www.wcmc.wales/coastsnap-sites/laugharne) · [中心项目年代](https://www.wcmc.wales/about) · [政府会议纪要](https://www.gov.wales/flood-and-coastal-erosion-committee-meeting-25-may-2023-minutes-html) · [82C1 既有光学路线](../wales_optical_support/RESULT_ZH.md)

两套资料均未完成相机取景和雷达有效水面配准，本轮不分配船舶正例及无船负例。运行 `python -B camera_audit.py PUBLIC_ROOT NEW_RECEIPT.json` 可复查。图册内容和公开站点数量可能随更新变化。 [实读回执](receipt.json)
