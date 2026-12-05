# 格丁尼亚独立采集的实测 RD 水域与波束对照

2024-12-18 16:28:40.619102–40.655785 UTC，Sentinel‑1A 2AE9、IW1 VV、第 32 组的第 554–617 行。固定实读连续六个距离分块，在同一组已验证读数上把可用距离范围扩到 838.225461–850.611914 km（完整距压与守卫内）。64×8,928 个原生复样点产生 64×5,557 个有限非零 RD 单元。三个共用分块的 SHA-256 与既有测量相符，直接匹配滤波与 Parseval 检查通过。这次计算未输入历史泊位位置。[原始 RFInject 2AE9](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20241218t162811-20241218t162844-057049-0702e9.zarr) · [ASF 同组元数据](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3335107556-ASF)

## 同次姿态和实测覆盖

相邻两件公开 GRD 3C91 与 5613 的下行姿态记录夹住实测窗，时刻分别为 16:28:39.749997 与 16:28:40.750000 UTC。生产清单分别绑定 2AE9 和同数据采集内相邻并有时间交叠的原始切片 9975，且均绑定同一 AUX_INS 和 AUX_CAL。本次按实际时间拼接姿态，未比对重叠原始复数包。使用 GM2000 姿态、USNO 最终地球定向和 ESA 精轨，预先选定的机械轴解释在全部 64 个脉冲符合前向右视，三个备选解释均为 0/64。以 344 个水面格中心校核机械宽边几何多普勒，较产物几何多项式仅高 0.1802–0.1824 Hz。[3C91 官方生产清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/12/18/IW/DV/S1A_IW_GRDH_1SDV_20241218T162815_20241218T162840_057049_0702E9_3C91/manifest.safe) · [5613 官方生产清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/12/18/IW/DV/S1A_IW_GRDH_1SDV_20241218T162840_20241218T162905_057049_0702E9_5613/manifest.safe) · [USNO 地球定向](https://maia.usno.navy.mil/ser7/finals2000A.all)

实读完整 1,409 个连续原始包头，方位地址为 176–824。以 AUX_INS 转向速度估计相对角度步长为 0.002000198°/地址。把公开地址域中点 511.5 假定为绝对电气零点，所得时刻为 16:28:40.718603 UTC，与 ASF 聚焦时钟中点相差 +0.436 ms。该时间一致性和包头变化约束过境时钟与相对扫描，绝对电气地址表和接收波束控制规则仍缺独立核准。[Sentinel‑1 数据包规范](https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf#page=47) · [Sentinel‑1 处理说明](https://sentiwiki.copernicus.eu/web/s1-processing)

| 水域与方位模型 | 250 m | 500 m |
| --- | ---: | ---: |
| 水深低于 LAT 1 m、实读斜距与静态相位 | 256.00 km² | 244.25 km² |
| 下行姿态与正向命令，−3 / −6 dB | 10.375 / 21.50 km² | 6.00 / 17.00 km² |
| 同上，−6 dB 且共同通过 ±0.05° 轴偏 | 4.75 km² | 0.50 km² |
| 下行姿态与 ASF 聚焦中点时钟，−3 / −6 dB | 10.5625 / 21.8125 km² | 6.00 / 17.25 km² |
| 反向命令，−3 / −6 dB | 14.625 / 24.875 km² | 10.50 / 19.25 km² |
| 将首聚焦行错作转向零点，−3 / −6 dB | 0 / 0 km² | 0 / 0 km² |

面积来自 ASF 多边形内的 EPSG:6933 整格。水面由完整相交的 EMODnet 海图像元判定。发射和接收射线均按 64 脉冲、两个时钟解释与 EGM96 ±5 m 高程条件逐角验证。全时窗、全角点同时处在轴线 ±0.04° 的固定子域为零，两种模型中的面积因此都应理解为条件性增益面积。同日 GESLA 邻近潮位匿名查询没有返回可用数据，本次未进行现场潮高改正。[EMODnet LAT 水深](https://emodnet.ec.europa.eu/en/bathymetry) · [GESLA 站库](https://uhslc.soest.hawaii.edu/erddap/info/global_hourly_gesla/index.html)

## 实测功率与对照

空间域由前述元数据固定。正向命令 −6 dB 域的 344 个不同距离—多普勒格中，预测中心功率在 236 格强于反号多普勒，相对功率中位差为 +3.23 dB。相同中心相对固定 −8、+8 格的中位差分别为 +0.78 dB、+0.02 dB。正向 −3 dB 域中心相对反号为 120/166，中位差 +3.22 dB。未使用方位增益的 4,000 个不同距离—多普勒格中，预测中心相对反号为 2,011/4,000，中位差 +0.065 dB。各组格点可能共享回波结构，未视作独立目标。结果支持这一段波形的有方向性响应，对精确频点的优势较弱。反向命令得到较大模型面积，面积大小本身无法独立确定绝对指向或命令符号。

本轮成功测量读取 13,708,225 B 公有输入，其中 1,450,301 B 为压缩回波。原始回波、海图和注记均只在内存中处理。没有同期逐船独立标签，未计算整域召回、精度、误报量或工程分母。

复现需要同层的 gdansk_gdynia_2ae9_transfer、gdansk_gdynia_native_geometry、swansea_iw2_absolute_steering 和 swansea_iw2_water_support 及普通公开依赖。安装 NumPy、SciPy、Shapely、PyProj、Requests、tifffile、zstandard、pyerfa 2.0.1.5 后运行 python -B measure.py。
