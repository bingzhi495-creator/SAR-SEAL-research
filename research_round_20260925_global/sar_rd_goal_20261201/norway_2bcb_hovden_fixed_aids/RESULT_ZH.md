# Hovden 固定航标的安装日期与 2BCB 突发覆盖

在 LoVe Node 1 同次 **2019-06-10 05:29:11.397475–05:29:14.530143 UTC** 的 Sentinel‑1A IW3 VH 突发内，独立海图通告确认一座过境前已建成的固定民用航标。Hovden 805100 的 WGS84 地面参考取 **东经 14.556833333333334°、北纬 68.8185°**，在防波堤外端，距 LoVe Node 1 的文献坐标约 11.43 km。[官方突发](https://cmr.earthdata.nasa.gov/search/concepts/G3053869139-ASF.umm_json) · [先前原生回波实测](../norway_2bcb_love_acoustic_admission/RESULT_ZH.md) · [现行航标表](https://nfs.kystverket.no/fyrlister/fyrliste_nordland.pdf#page=187)

| 官方时点 | 805100 状态 | 坐标 |
|---|---|---|
| 2015 年第 17 号通告 | 港口工程拟设新灯 | 68°49.106′N，14°33.429′E |
| 2016-09-20 | 已建，新灯入海图，旧灯 805200 删除 | 68°49.11′N，14°33.41′E |
| 2020 年第 1 号通告 | 在该位置调整灯扇 | 68°49.11′N，14°33.41′E |

2016、2020 通告给出相同坐标，分列在雷达过境前后。2015 计划点距完成通告点约 14.7 m。当前航标表的更细坐标可作后续定位敏感性对照。三部历史通告 PDF 均已匿名在内存完整读取并解析对应页，合计 4,160,871 B。安装及随后同址调整支持这处固定目标在过境时存在。尚未从本轮雷达读取辨认灯塔，也未判别同一距离格内的防波堤、邻岸和灯塔各自贡献。 [2015 计划，第 40 页](https://www.kartverket.no/efs-documents/editions/2015/efs17-2015.pdf#page=40) · [2016 建成，第 23 页](https://www.kartverket.no/efs-documents/editions/2016/Efs18-2016.pdf#page=23) · [2020 调整，第 44 页](https://www.kartverket.no/efs-documents/editions/2020/Efs01-2020.pdf#page=44)

此外，NVE 的 Ånstadblåheia 陆上风场于 **2018-10-15** 投运。对官方点图层实读 **14** 个塔位，14 个均进入同一突发目录多边形。点图层的数据采集日期为 2019-12-04，晚于雷达过境。风场可用于附加地面控制，风机具体结构及运行状态仍需专门证据。 [NVE 投运公告](https://www.nve.no/konsesjon/konsesjonssaker/konsesjonssak?id=148&type=A) · [NVE 风机点图层](https://kart.nve.no/enterprise/rest/services/Vindkraft2/MapServer/4)

运行 `python -B probe.py` 可复算，需 Requests、Shapely 与 `pdftotext`。本次未增加独立同期船位，新增已评分面积 **0 km²**。 [聚合回执](receipt.json)
