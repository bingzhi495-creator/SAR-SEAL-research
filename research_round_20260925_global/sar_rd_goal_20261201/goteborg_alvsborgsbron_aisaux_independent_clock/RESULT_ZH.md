# Sentinel-1C/D 船舶广播与哥德堡独立时间核验

Sentinel‑1C/D 自带 AIS 观测，但实际 AIS 产品只向授权用户开放。另有一条公开、实际解码的哥德堡岸基影像可用于检验同时性。最接近的画面烧录时刻比 Sentinel‑1D 突发有效窗结束晚 **28.089670 秒**。新增同期船舶正例 **0**，新增正式独立可评分水域 **0 km²**。 [ESA 产品资料](https://sentiwiki.copernicus.eu/web/s1-products#AIS-AUX-Products-Overview) · [哥德堡公开摄像档案](https://archive.org/details/trafikkamerarkivet-2026-09-06)

## 星载 AIS 的产品和访问范围

- Sentinel‑1C/D 的 AIS 接收机在独立的 VHF 通道接收广播，源包含时标和通道标记。AIS RAW 经过标准解码后形成 AISAUX，测量 XML 只收已解码且通过 CRC 的消息，另有定位 KML 和含采集时间的清单。标准时空位置消息可含 MMSI、经纬度、精度、航向和转速等，其他消息可只含静态或安全信息。该接收机与 C 波段 SAR 可同时工作，常规的 IW SAR RAW 包不能解出 AIS 广播。 [AISAUX 规范](https://sentiwiki.copernicus.eu/__attachments/1673968/Sentinel-1-AIS-Auxiliary-Product-Format-Specification.pdf) · [Level‑0 产品结构](https://l0.pages.eopf.copernicus.eu/l0/main/pdfs/S1/s1_pdfs.html)
- 欧空局的处理代码公开，两个 SAFE 测试资料由作者明确标为模拟。本次实读源 README 复核这个区别。CDSE 官方答复称现有实际 AIS 产品由 Copernicus 参与国授权指定实体使用，未提供通用匿名档案。本次没有读取实际 AIS 波形或逐船报位。即使以后获得实际 AIS，也只能核对成功接收的广播，安静船舶、未装机船舶以及覆盖缺口仍需独立光学或雷达参考。 [ESA 处理器](https://github.com/esa/sentinel1-ais-processor#example-test-cases) · [CDSE 官方访问答复](https://forum.dataspace.copernicus.eu/t/availability-of-sentinel-1-ais-data/4798/2)

## 2026 年 9 月 6 日 Älvsborgsbron 过境

ASF 和 CDSE 共同找到位于哥德堡 Göta älv 桥位附近的双极化突发 **092701 IW3 / 8B21**。ASF 名义时窗 **17:01:29.010–17:01:32.128 UTC**。CDSE 有效时窗 **17:01:29.010470–17:01:29.910330 UTC**。平台采用明确的 CDSE 母 SLC 产品字段 S1D。06E7、5D32 两个原始母档在 MET Norway 均返回真实 HTTP 206 及 ZIP 签名，本次只读每档 32 字节。 [ASF VV](https://cmr.earthdata.nasa.gov/search/concepts/G4300478377-ASF.umm_json) · [CDSE VV](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts(d22045aa-afbf-45c4-8372-4e535b61d190)) · [MET Norway 06E7 原档](https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/09/06/IW/S1D_IW_RAW__0SDV_20260906T170105_20260906T170137_004460_00844F_06E7.zip)

逐帧复核了档案在这六小时索引中的四台桥位机，共八个画面。第二帧的接口 PhotoTime 与实际图内烧录相差 58–686 秒。北侧南向机位的 PhotoTime 为 **17:01:31 UTC**，落入 ASF 名义时窗，但已经晚于 CDSE 有效窗 **1.089670 秒**。该帧实际烧录 **19:12:57 CEST**，折算 **17:12:57 UTC**。以烧录比较，最近的是南侧北向镜头 **19:01:58 CEST**，晚于 ASF 结束 **25.872 秒**，晚于 CDSE 结束 **28.089670 秒**。 [逐帧索引范围与来源说明](https://github.com/elliotwahl/trafikkamerarkivet#arkivets-struktur) · [桥位 12–18 UTC 实际档案](https://archive.org/download/trafikkamerarkivet-2026-09-06/index-12.json)

| 桥位机号尾码 | 两帧索引 UTC | 两帧图内烧录 CEST | 画面所见 |
| --- | --- | --- | --- |
| 4500050 | 14:11:01 / 17:01:01 | 16:11:57 / 19:02:57 | 公路和岸地 |
| 4500051 | 14:10:31 / 17:01:31 | 16:22:58 / 19:12:57 | 桥两侧局部水面，前帧见一艘小船与尾迹 |
| 4500052 | 14:11:00 / 17:01:00 | 16:11:58 / 19:01:58 | 桥两侧局部水面 |
| 4500053 | 14:11:00 / 17:01:00 | 16:11:58 / 19:02:58 | 公路和岸地 |

两个可见水面的镜头均被桥面及悬索切割。标注时段内各机实际只有两帧，此现象只适用于已读档案。烧录绝对钟差未经校准，项目保留距目标窗最近的时间候选，船影不计入同刻查全。 [瑞典桥梁与位置说明](https://www.trafikverket.se/vara-projekt/projekt-i-vastra-gotalands-lan/alvsborgsbron/)

运行 `python -B probe.py receipt.json` 可复读摄像包、两个目录和两份 32 字节雷达档案头。聚合仅含画面摘要、双时钟差和来源。原始雷达科学字节、AIS 原报文、影像均未落盘。
