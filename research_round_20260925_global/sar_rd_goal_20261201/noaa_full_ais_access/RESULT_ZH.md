# 查尔斯顿配套 NOAA 全船型报位入口

在官方日档核实了 2024 年 8 月 11 日的全国 AIS 报位。服务器回应 HTTP 206，ZIP 尾部 65,536 字节可读。目录只有一个报位 CSV，压缩后为 403,816,357 字节，解压后为 1,102,779,639 字节，采用 Deflate。实际读取只覆盖末尾范围，未解压或读取任何报位行。此前一次代理访问中断，重试核实了同一官方主机。单成员无法在 ZIP 目录级直接截取一个港口的小时间窗。[官方日档](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/index.html) · [NOAA 元数据](https://www.fisheries.noaa.gov/inport/item/73064)

NOAA 的 2024 年 8 月轨迹 Parquet 另有可独立取回的页脚，核实 1,704,751 条轨迹、14 个行组。结构包括 UTC 起止时间与 MultiLineString，未见逐顶点时间字段。官方说明指出，报位以分钟取样，成线按日期与断点拆分。轨迹可用来筛选覆盖范围，成像时刻的逐点船位仍需报位来源。本轮未读取行组或轨迹几何。[官方轨迹说明](https://github.com/NOAA-OCM/ocm-marinecadastre-ais-vessel-traffic/blob/main/docs/ais-tracks-readme.md)

查尔斯顿两幅 8 月 11 日裁片在货船与油轮档案的固定窗口内没有保留报位，全船型覆盖仍未确认，正式独立评分仍待完成。[目录和结构回执](result.json) · [查尔斯顿覆盖核定](../charleston_capella_august_admission/RESULT_ZH.md)
