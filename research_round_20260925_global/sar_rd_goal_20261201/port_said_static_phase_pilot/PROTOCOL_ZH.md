# 塞得港单窗物理配准试验

在读取相位历史复信号或 GEC 像素前固定地理域和方法。以官方 CPHD、同次 GEC、ADB 北锚地和 Natural Earth 海面四者交集在 EPSG:32636 的质心为中心，取 4×4 km 投影正方形，海岸与几何边缘内缩 250 m。使用 CPHD 原始参考面 24 m 网格。四分之一单元点均须处于该区域内。用文件声明的参考矢量附近一个完整 64 脉冲窗，按实际 PVP 采样构建差分距离 × 方位多普勒。已登记的同发布方修正仅用于报告 UTC，物理预测使用实际矢量及彼此的相对时钟。[前序时钟回执](../port_said_clock_second_look/clock.json) · [海面集合](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/) · [北锚地](https://github.com/ADB-Data-Division/ais_passageways/blob/main/data/suez_canal.geojson)

固定海面静止假设，分别在真实几何多普勒、频率反号、正向循环错移 16 格读取同一 RD 的功率。三分支沿本窗相同距离支撑和网格。仅从同次 GEC 32 倍概览读取固定水域相交瓦片作归一配准检验。GEC 用双线性插值到同一网格，且四个像元均需有限正值。报告各分支和 GEC 的功率秩相关，以及统一 13×13 外窗扣 5×5 内窗、至少 36 个共同有效背景点的局部标准分秩相关。区域、选窗和错移量不依据船位、雷达强度或天气而定。对照仅针对单个短孔径、同次成像处理和共同地理支持，不使用船舶标签、不评检测召回与误警。所有回波和影像像素在内存处理，CPHD 读取上限 3 MiB，GEC 字节上限 8 MiB。
