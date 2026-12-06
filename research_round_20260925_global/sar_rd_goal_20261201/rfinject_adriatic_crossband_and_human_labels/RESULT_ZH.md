# 安科纳及波罗的海三景的跨频目录和公开船舶标注准入

对 E642、44A7 和 5996 的 CONAE SAOCOM 实际产品目录查了严格时窗、前后各扩 180 秒和同日，共 9 次查询全部成功。三个过境的前两种时窗均无候选。同日查到两个独立拍摄，最近边界分别距 Sentinel‑1 26 分 37 秒和 31 分 26 秒，两者在简化 Natural Earth 海面上均无交集。三个 SAOCOM 条目的匿名下载权限均为关闭。公开判读资料也未增加这三景可正式评分的海面或船舶参考。[CONAE 公开目录](https://catalog.saocom.conae.gov.ar/catalog/) · [目录及授权说明](https://catalogos.conae.gov.ar/catalogo/catalogoSatSaocom.html) · [RFInject](https://huggingface.co/datasets/RFInject/v1)

| Sentinel‑1 母景 | 同日外框目录条目／独立 SAOCOM 拍摄 | 最近的 SAOCOM 真实时段 UTC | 距母景最近边界 | 母景面／名义海面相交 km² |
|---|---:|---|---:|---:|
| 安科纳 E642，2022-10-06 | 2／1 | 04:52:52–04:53:06 | 1597 s | 0／0 |
| 波罗的海 44A7，2024-10-26 | 1／1 | 04:36:58–04:37:12 | 1886 s | 1077.18606／0 |
| 波罗的海 5996，2025-07-24 | 0／0 | 无目录返回 | — | — |

两个 E642 条目的卫星、首尾时刻、轨道路径和行号相同。它们与母景外接矩形相交，转用官方母景多边形后交集为零。44A7 相交部分在本次海面遮罩中全部为陆地。另查同一日期的 CONAE 全球计划图层，三个周期的记录数分别为 3418、3113、3153，各周期取已知图幅的同一空间过滤均返回正例，而所有目标母景外框返回零。规划与实采属于不同档案，两个同日实拍已经通过实采目录确认。本轮不据此用规划图层推断拍摄全集。[CONAE 周期图层说明](https://geoportal.conae.gov.ar/mapstore/faq/visor-ciclos-saocom/faq.html) · [回执](receipt.json)

## 第三方船舶解释及开放条件

- **芬兰环境研究所光学人工标注。** 实读发布页 15 个物理采集图幅和作者方法中 17 个，按卫星、精确时刻与瓦片合并得 18 个位置图幅、14 个不同 UTC 时刻。与 RFInject 全部 145 景共一对同日，芬兰图幅 UTC 09:55:49，巴西母景 BAF1 08:27:10–08:27:42，前后各扩 180 秒没有任何重合。[芬兰发布页](https://zenodo.org/records/10046342) · [作者表格](https://mayrajeo.github.io/ship-detection/dataset_conversion.html)
- **意大利 COAST 多频档。** 亚得里亚海公布与 Sentinel‑1 的 COSMO‑SkyMed 15 对及 SAOCOM 12 对，报告 331 个 Sentinel‑1 标注目标。文章限定多频配对小于 15 分钟，发表的数据可用性声明要求保密。无法从其公开聚合验证 E642 是否入选或是否有人工作过该母景整片水面。[论文表 2 与数据声明](https://doi.org/10.3390/rs15061582)
- **MAMMS。** 数据页描述 111 张 Sentinel‑2 图及 3708 个船舶标注。匿名读取发布页确认文件受限，需办理使用协议，公开页未给可独立匹配的逐景 UTC。[MAMMS 数据页](https://zenodo.org/records/17979190)
- **丹麦 Kattegat 项目。** 实读公开图表中 189 条模型输出，49 个唯一 Sentinel‑1 GRD，时间从 2026-06-01 至 2026-08-09。与 145 个母景在前后各扩 180 秒内交会 0。该项目在当地用模型和 AIS 匹配，另在 LS‑SSDD 测量检测器，Kattegat 地图不提供独立逐船确认。[数据地图](https://esamoun.github.io/dark-vessel-detection/map/) · [评估记录](https://github.com/esamoun/dark-vessel-detection/blob/main/docs/evaluation.md)
- **Shaya SLC 分类。** 实读发布页的唯一附件 161,056 字节并核对 MD5。论文数据范围为 2024 年 5–8 月墨西哥湾，从 AIS 等来源自动生成船型标签。论文记录未直接列出可按同次母景过滤的附件。作者另发的 SAR Ship Gulf 为 GRD 单船裁片，地域相同。[SLC 论文记录](https://zenodo.org/records/20492437) · [独立 GRD 裁片记录](https://zenodo.org/records/21000650)

## 复现

`python verify.py` 可离线复核两份只含元数据和计数的回执。`python probe.py <普通公开母景目录缓存> <新回执>` 重查 SAOCOM 和公开标注入口，`python supplement.py <同一缓存> <新补充回执>` 重查 Kattegat 和 Shaya。复查依赖 requests、beautifulsoup4、Shapely 2、pyproj、PyMuPDF，及同级普通公开目录脚本。没有下载图像、雷达回波、船舶身份或逐船标注。未做正式工程评分。