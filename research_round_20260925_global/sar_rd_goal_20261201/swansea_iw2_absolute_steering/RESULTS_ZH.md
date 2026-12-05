# Swansea IW2 的姿态核验与方位波束时钟

在已经实测的 Swansea 64 脉冲窗口上，新读取整个公有突发的 1,548 个包头。时间为 2020-12-03 18:06:23.100975–24.166679 UTC，方位地址从 240 增至 760。相邻地址变化为 0 或 1，拟合相对变化率 489.913 地址/s。结合生产文件的 0.979863325°/s，得到相对角度步长 0.002000077°/地址。把 511.5 定为电气零点的显式假设给出 18:06:23.654901 UTC，比 ASF 聚焦时钟中点晚 5.221 ms，比原始阵列中点晚 21.073 ms。公开包格式给出地址域及含义，仍缺按地址校准的绝对指向表。[公有包头](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Sentinel‑1 包头规范](https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf#page=47) · [ASF 同突发完整元数据](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3012741605-ASF)

ASF 首个感测时刻与原始首脉冲符合至包头量化误差内。ASF 首聚焦行时刻为 18:06:22.096707 UTC，1,512 行的中点为 18:06:23.649680 UTC。CDSE 同一绝对和相对编号、同一多边形及行列数的记录，感测开始与首聚焦时刻均比 ASF 早整整一小时，两者相对时差一致。当前计算以 ASF 和原始包头交叉核准的时钟为准。ASF 发出的精细 XML 地址匿名读取返回 307 并指向认证主机，本次未解码其正文。[同源 CDSE Burst 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts) · [相同 ASF XML 地址](https://sentinel1-burst.asf.alaska.edu/S1A_IW_SLC__1SDV_20201203T180618_20201203T180646_035525_04274E_34D7/IW2/VV/1.xml)

同次采集生产 GRD 提供 GM2000 下行姿态，窗口两侧姿态记录为 18:06:22.749999 和 23.750004 UTC。结合两条 USNO 最终地球定向记录和精轨，把天线机械轴投影到地固坐标。预先登记的坐标解释在 64 个脉冲中均通过右视和前向检查，三个四元数对照均为 0/64。前向机械轴与水平航向相差约 0.06553°，机械法线离天底约 29.89009°。跨 1,925 个水面格中心，按机械宽边射线推算的几何多普勒相较同次生产 GRD 的几何多项式仅高 0.2590–0.2608 Hz。回波统计得到的生产数据多普勒为 43.44–43.63 Hz，单独记录。几何多普勒吻合量化了姿态投影一致性，电气查表和接收波束控制规律仍待验证。[USNO 地球定向数据](https://maia.usno.navy.mil/ser7/finals2000A.all) · [ESA 姿态坐标定义](https://sentiwiki.copernicus.eu/__attachments/1673968/GMV-CPOD3-TN-0025-Sentinel-1-Properties-for-GNSS-POD_v2.0.pdf?inst-v=deb3c111-a0cc-4324-9ec7-279c0bf712f8#page=8) · [ESA 产品格式的多普勒字段定义](https://sentiwiki.copernicus.eu/__attachments/a_5d8a355336074550216faed21c971c0c65afa039c4636b3e29bfd9f93298421a/S1-RS-MDA-52-7441-Sentinel-1Product-Specification-v3.17.1.pdf?cb=33fb0d1e3e6b352759057478ddfd1660#page=184)

## 固定水域上的对照

继续使用既有 250 米和 500 米图层中已经满足实测斜距、海图及静态相位条件的 1,925 和 448 格。对每格的四角、64 个脉冲、两个发射时间解释和三个海面高程假设分别检查发射和接收射线。

| 波束计算假设 | 250 m −3 / −6 dB | 500 m −3 / −6 dB |
| --- | ---: | ---: |
| 带实测姿态和正向命令地址 | 0 / 0 km² | 0 / 0 km² |
| 带实测姿态和 ASF 聚焦时钟中点 | 0 / 0 km² | 0 / 0 km² |
| 带实测姿态和原始头尾时钟中点 | 0 / 0 km² | 0 / 0 km² |
| 将首个聚焦行错作波束零点 | 0 / 0 km² | 0 / 0 km² |
| 倒置方位命令符号 | 0 / 0.125 km² | 0 / 0 km² |

倒置命令下的两个 250 m 网格在轴角共同 ±0.05° 条件下也消失。正向命令与姿态模型复核了两级门限下的零合格面积。这个结果适用于已登记的有限脉冲、区域、轴角模型与阈值。真实回波仍存在，实际电气波束照明面积和整景标签分母尚未确认，工程指标未计算。

复现共读取 6,667,674 B 公有源，其中包头正文 2,920,000 B。这一轮重用已核验的公开范围掩模，无新增波形读取。中间包头、姿态、轨道及地球定向数据只在内存中处理。用 NumPy、SciPy、Shapely、PyProj、Requests、tifffile、zstandard、pyerfa 2.0.1.5，以及同层的 swansea_iw2_water_support 和所需公开固定源脚本运行 python -B measure.py。
