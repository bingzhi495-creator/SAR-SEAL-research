# 瓦伦西亚港同期泊位与跨传感器核验

**2025 年 5 月 5 日 18:01:50.352–18:01:56.228 UTC 的 Sentinel‑1C IW3 观测尚未取得独立船位或实占泊位记录。** 本轮沿用原港区诊断框。现有 26 条实际挂靠记录保留为港内停留证据。港务局的公开方法把整次挂靠定义为穿过港区第二水域的进出间隔，把实靠泊定义为首根缆绳接系到最后一根缆绳解脱的区间，并单列锚泊和引航阶段。港方操作规程也给出一个实例，通用码头名称在没有具体系缆桩或泊位段时可对应多个相邻岸段。本轮未取得该过境时刻逐船的系缆区间及实占岸段。 [港方阶段定义](https://www.valenciaport.com/wp-content/uploads/Tiempos-escalas-2019-Metodologia.pdf#page=5) · [码头分配规程](https://www.valenciaport.com/wp-content/uploads/Procedimiento-GENERAL-de-atraques-en-NCTV_FIRMADO.pdf#page=7) · [既有挂靠回执](../s1_iw_valencia_may2025/valencia_reference.json)

| 核验途径 | 已核验到的内容 |
|---|---|
| Copernicus 和 Earth Search 过境时窗 | 在 17:59:50–18:03:56 UTC 的查询中只返回原 Sentinel‑1C 轨道 002199、同一采集 004AB4 的聚焦和检测产品。 |
| Earth Search 整日 | 另有一景同日不同卫星获取的 Sentinel‑1A GRD，目录时刻为 **06:10:22.949213 UTC**，比目标过境起时早约 **11 小时 51 分钟**。该景是独立的早间观测。现有到离港区间无法证明船舶在这段时间内一直占用同一泊位。 |
| 公开光学数据 | Planetary Computer 单独查询整日 Sentinel‑2 L2A 和 Landsat C2 L2，两者均为 0 条。ESA 公布的瓦伦西亚 Pléiades Neo 案例属于 2024 年 10 月洪涝，日期不同。 |
| 其他雷达 | Capella 官方日目录四个产品全部读到元数据，共两个采集，一个在美国加利福尼亚，另一个在澳大利亚西部，均不与港区相交。ICEYE 官方公开集合没有目标日的采集条目。Umbra 公开桶的社区索引在目标日和港区框内返回零条。 |
| 固定相机 | Meteo365 的港口方向页面说明回放为滚动 24 小时并要求注册，Wayback 的目标时刻查询无该页面快照。Las Arenas 官方旅游直播页面的西班牙文和英文网址最近可查网页快照分别在 2025 年 7 月 17 日和 10 月 10 日，没有取得目标日的视频帧。 |

未下载遥感影像或视频资产。早间 GRD 可用于有时间标注的定性比较。同期静态船舶的评价仍需可核查的泊位占用记录或独立带时刻与空间标定的图像。 [目录及网页回执](source_receipt.json) · [ESA 光学案例](https://lps25.esa.int/lps25-presentations/presentations/2720/_2720.pdf#page=8) · [港口方向直播](https://meteo365.es/es/livecams/valencia-puerto.php) · [官方旅游直播](https://www.comunitatvalenciana.com/en/valencia/valencia/webcams/valencia-las-arenas)
