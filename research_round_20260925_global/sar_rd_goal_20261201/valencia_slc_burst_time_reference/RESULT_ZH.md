# Valencia 同次 SLC 时标与实际处理设置核验

核验了同次 Sentinel‑1C IW3/VH 产品的 **9 个连续突发段**。CDSE 公开突发目录的观测起点与 RFInject 独立公开入口中实际首包 UTC 的最大差为 **11 μs**。ASF 与 CDSE 对其中两个精确匹配的突发段给出相同的聚焦零多普勒首行时标。原始首包时间与聚焦首行是不同定义，目录之间的微秒级一致性支持突发段绑定，仍需另外验证原生回波的绝对定位。[目录及包头回执](timing.json)

## 观测起点与聚焦首行

九个段来自同次原生组 **5、8、11、14、17、20、23、26、29**，对应 SLC 相对突发编号 **219318–219326**。实际首包减 CDSE 起点依次为 **+7、0、+9、+2、+11、+4、−3、+6、−1 μs**。同一原始采集的相邻 SLC 产品还通过组 32／突发 219327 检验，差值 **+8 μs**。部分目录展示标题冠以 S1A，绑定时使用明确标为 C 的平台字段、S1C 原产品路径、采集编号和突发编号。[CDSE Burst API 说明](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html)

| 同一数据采集的突发段 | CDSE、ASF 聚焦零多普勒首行 UTC | CDSE、ASF 观测起点 UTC |
| --- | --- | --- |
| 219318（组 5） | 18:01:49.201730 | 18:01:50.352082 |
| 219319（组 8） | 18:01:51.962342 | 18:01:53.110359 |

ASF 给出 **1,517 行、2.0555563 ms／行**。两处历史窗口在同一 UTC 的比较格点为 y3 **640.45–649.40**、y4 **669.02–677.97**（零起算），表示时标落在聚焦网格的哪里，不构成原生脉冲至空间像元的标定。两条目录记录的 **首行减沿轨 ANX 时标**均得到 17:51:16.257507 UTC，距另列的产品级升交点时间 17:51:16.263779 UTC **6.272 ms**。这两个字段的差异不能直接归为原生包时钟偏置或波束延迟。ASF 覆盖结束与 CDSE 目录结束的含义也不相同，两条均相差 **2.218419 s**。[ASF 突发段 219318](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3522283249-ASF) · [ASF 突发段 219319](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3522283156-ASF) · [CDSE 突发段 219319](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts(09f3102a-58d3-43c5-b52b-eabac08ebf85))

## 生产处理设置与辅助产品

同次原始生产清单指定 **AUX_PP1 G20250220T125150**。完整匿名读取 **46,121 字节**，核验 MPC MD5。IW 内部 SLC、SLC 和 GRDH 产品行均设 **correctBistaticDelayFlag=true、correctBistaticDelayMethod=Coarse**。同次 GRD 产品标注确认校正已应用、LUT 为 `IW_Default`，且 TOPS 处理选择 `Only Echo Lines`。按 IPF 算法式 9‑72，Coarse 是在 SLC 处理结束后，按中心子幅 **IW2** 中距在方位标注中采用统一时移。逐距离样点的 Fine 校正另有定义。历史 PP1 中未发现可核验的独立锁存时刻修正开关，精确同产品 IW2 的首样点双程距离时标仍欠缺。[原始 AUX_PP1](https://sar-mpc.eu/download/62cc61ae-3994-4cb1-9976-afcaefed20ef/) · [ESA IPF 算法 §9.23](https://sentiwiki.copernicus.eu/__attachments/a_756fb6a7b0748da60a84b616db0d25be9f6a5115eeb185b38bfd75c6382d562e/DI-MPC-IPFDPM%20-%20Sentinel-1%20Level%201%20Detailed%20Algorithm%20Definition%202022%20-%202.5.pdf?cb=68b1b7de2b2941fa5cfc5745b54238dd#page=149)

CDSE STAC 已定位真正的同次 IW3 VH SLC XML，匿名 HTTPS 下载返回 **401**，两个对象网关均为 **403**，ASF XML 路径的匿名 HEAD 为 **404**。同次 ETAD **8DCB** 也有公开目录，标注和 NetCDF 文件已定位，精确 XML 节点匿名返回 **401**。本次两个主复算程序合计实际读取 **469,703 字节**公开目录、头部、GRD 标注前缀和 PP1，无完整 SLC XML、ETAD 修正值、波形或船标注输入。没有据此修正任何场景时偏或登记可评分面积。[CDSE SLC STAC](https://stac.dataspace.copernicus.eu/v1/collections/sentinel-1-slc/items/S1C_IW_SLC__1SDV_20250505T180148_20250505T180215_002199_004AB4_8FE2) · [CDSE ETAD STAC](https://stac.dataspace.copernicus.eu/v1/collections/sentinel-1-etad/items/S1C_IW_ETA__AXDV_20250505T180148_20250505T180215_002199_004AB4_8DCB) · [处理设置回执](processor_and_etad.json)

