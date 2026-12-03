# 三个 Sentinel‑1 IW 候选的公开独立参考复核

三景的 NASA ASF Level‑0 母产品目录及 ESA Φ-lab 基线回波数组元数据均匿名实读成功。下表按同一过境起止各外扩 60 秒，筛查法国气象局公开船载观测。三个时窗在该观测档案的全球结果和各自母产品内均为零。船载气象观测的采样覆盖与 AIS 不同。 [船载气象档案](https://www.data.gouv.fr/datasets/archives-annuelles-des-observations-navires) · [ESA 基线数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

| 候选 | ASF RAW | 采集 UTC | 第 0 组基线元数据 |
|---|---|---|---|
| 英吉利海峡 | G1988015384-ASF | 2020-12-27 06:06:40.000–06:07:13.000 | VH，79 × 24,098 |
| 厄瓜多尔瓜亚基尔湾 | G2357454051-ASF | 2022-07-20 23:36:51.000–23:37:24.000 | VV，957 × 23,848 |
| 洪都拉斯湾 | G2804711603-ASF | 2023-11-20 11:46:00.779–11:46:33.179 | VV，426 × 19,804 |

英吉利海峡另实读法国海上应急协调档案。06:05:40–06:08:13 UTC 全国无新警情。时段重叠的 6 条行动在母产品外接矩形内，其中 3 条行动的登记坐标也落在实际母产品多边形内。关联统计记载 3 艘商业船只参与。公开坐标指向应急行动，所列时标为接警和处置完成，无法确认每艘船在雷达过境秒级窗口的位置。 [法国海事部门公开档案](https://www.data.gouv.fr/datasets/operations-coordonnees-par-les-cross) · [时空字段定义](https://mtes-mct.github.io/secmar-documentation/schema.html)

厄瓜多尔和伯利兹的渔业主管部门通过 Global Fishing Watch 公开可视化船舶监测资料。发布方声明原始 VMS 仍归各国主管部门，公开地图提供可视化，当前逐轨迹下载暂停。瑞典 Sjöfartsverket 的历史 RAIS 可按区域提取，发布方公开资料订购入口。VLIZ 的实时部署保存 2021 年底起的记录，OpenAIS 文档中的位置输出使用 30 分钟分桶。对上述来源未获得这三景的秒级船位。 [Global Fishing Watch 公布沿革](https://globalfishingwatch.org/transparency/) · [VMS 下载范围](https://globalfishingwatch.org/faqs/can-i-download-raw-vms-data/) · [瑞典 RAIS](https://sjofartsverket.se/sv/tjanster/sjokortsprodukter/digital-data/ais-data/) · [VLIZ 部署](https://open-science.vliz.be/applications-tools/open-ais) · [OpenAIS 时间字段](https://open-ais.org/docs/API/)

这是资料准入复核。未读取实际回波，未形成可定位的独立船舶分母，未计算检测指标。未落盘个体身份或事件位置。 [复查脚本](probe.py) · [匿名计数及响应摘要](coastal_receipt.json)

