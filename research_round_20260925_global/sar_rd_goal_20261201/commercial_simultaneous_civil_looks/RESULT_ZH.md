# 韩国南部近岸一组同时双星 SAR 的观测几何

2023 年 6 月 20 日，Umbra-04 与 Umbra-05 在同一近岸水域以各自的单站 SAR 采集。实读两星 CPHD 内逐脉冲 Tx/Rcv 时间，按发射与接收时刻均值计，记录时间重叠 **2.760495 秒**。在共同水面范围内取一个内部点，将两星相位中心插值到同一标注 UTC **12:06:09.383749**，得到两个水平视线夹角 **18.120°** 和矩阵条件数 **6.272**。相较已核验的 Baltimore 双星样本（0.554°，206.8，足迹中心），这对采集在各自取点处提供了更好的水平速度投影几何。两对观测均未验证实际船舶速度误差。[Umbra-04 产品](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/6068e50b-0892-4bb8-8ee9-0eba7e14f5df/2023-06-20-12-06-08_UMBRA-04/2023-06-20-12-06-08_UMBRA-04.stac.v2.json) · [Umbra-05 产品](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/597432a7-2f33-4100-8054-6b0c7b86b708/2023-06-20-12-06-09_UMBRA-05/2023-06-20-12-06-09_UMBRA-05.stac.v2.json) · [实测记录](result.json)

| 指标 | 实读与计算 |
| --- | ---: |
| Umbra-04 实际记录首、末脉冲均值时刻（UTC） | 12:06:07.004909–12:06:10.763997 |
| Umbra-05 实际记录首、末脉冲均值时刻（UTC） | 12:06:08.003501–12:06:11.773773 |
| 目录共同足迹面积 | 14.101 km² |
| Natural Earth 共同海水面积（目录几何近似） | 2.428 km²（17.22%） |
| 共同水面取点处三维视线夹角 | 14.316° |
| 最弱水平方向的单位噪声放大倍数 | 5.700 |
| 两星相位中心距离 | 203.701 km |
| 实读 CPHD 头、XML 和 PVP | 47,874 + 47,870 字节 |
| 实读 CPHD SIGNAL 回波 | 0 字节 |

采集筛选使用社区索引，按不同平台、目录足迹共同面积至少 1 km²、名义时刻间隔小于等于 150 秒筛过 Umbra 12,623、Capella 1,175 和 ICEYE 723 条产品记录。对预设的商港地理范围，得到 8 个目录采集时段标示有重叠的产品对。目录记录可含重复产品别名，配对数用于本次筛选。韩国双星样本的足迹中心距筛选中的釜山民用商港参考点约 74.9 km。最终证据取自业主提供的匿名公共 S3 目录与对象，实际范围 GET 验证 HTTP 206、精确字节区间、对象总长和 ETag。海水交集使用 Natural Earth 1:10m 海水层及局部面积近似。 [筛选记录](candidates.json) · [Umbra 开放档案与许可证](https://registry.opendata.aws/umbra-open-data/) · [Umbra CPHD 产品说明](https://docs.canopy.umbra.space/docs/delivered-product-types) · [Natural Earth 海水层](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/)

视线矩阵每一行是单位三维视线在东、北基上的投影。弱方向噪声倍数取最小奇异值倒数，对应等方差、独立的径向速度输入误差。相位中心取两个天线位置均值，时间依据两产品报告的 CPHD 时钟，跨星绝对定时、相位校准、实际共同波束有效区和船舶真值均待验证。因此这组可用于讨论公开档案的几何可观测性，无法计入 RD 检测或船舶速度的实测样本。分别运行 `candidates.py` 生成发现索引记录，并使用 `verify_pair.py <catalog_cache> result.json` 复核指定采集。`catalog_cache` 中 `ocean.json` 的 SHA-256 为 `f9696a1337c746a0f6c8c13bc60d0f230d2ef8d105198d5657726c8f8e763fc2`。 [复核代码](verify_pair.py)
