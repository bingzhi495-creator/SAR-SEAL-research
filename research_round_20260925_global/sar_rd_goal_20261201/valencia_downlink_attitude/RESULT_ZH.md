# Valencia 同次 Sentinel‑1C 实测姿态来源与脉冲时标

**同次 VH GRD 产品公开发布了实际下传来源的姿态四元数。** 对绝对轨道 2199、数据采集 004AB4 的产品，匿名精确读取标注 XML 前 262,144 字节，HTTP 206。取到完整的 25 条 UTC、GM2000 姿态、角速度和欧拉角记录。产品标注分别为 `attitudeSource=Downlink`、`attitudeDataFileUsed=false`、`orbitSource=Auxiliary`、`orbitDataFileUsed=true`。姿态样本间隔约 1 秒。四元数最大范数误差为 8.3×10⁻⁸，属于数值一致性检查。原生窗口 y3、y4 均被 **2025‑05‑05 18:01:53.000000 与 18:01:53.999995 UTC** 夹住。[实际产品 XML](https://sentinel-s1-l1c.s3.amazonaws.com/GRD/2025/5/5/IW/DV/S1C_IW_GRDH_1SDV_20250505T180149_20250505T180214_002199_004AB4_741D/annotation/iw-vh.xml) · [ESA 产品规范表 6-52](https://sentiwiki.copernicus.eu/__attachments/1673968/S1-RS-MDA-52-7441-Sentinel-1-Product-Specification-2025-3.16.3.pdf?inst-v=deb3c111-a0cc-4324-9ec7-279c0bf712f8#page=155) · [匿名数值回执](attitude.json)

## 真实时标附近的姿态变化

ESA IPF 算法 §9.23.1 将下行回波的慢时间定义为接收时标。按式 9-71，用第 8 组实测 rank、PRI、SWST 核算，首采样门参考下发射比接收约早 **6.021731 ms**。后续快时间采样点以及仪器的发射／锁存修正需要沿各自定义处理。原先固定地物试验中的经验 **+2.966 ms** 并非这一发射／接收时差。按实际窗口端点时标对单位四元数做最短弧球面插值，y3、y4 窗内相对旋转分别为 **0.001121°、0.001122°**，对应首采样门参考的发射／接收间相对旋转约 **0.000367°**。这些量刻画约 1 Hz 姿态样本插值得到的相对变化，窗口内各脉冲没有独立发布的实测姿态点。[ESA IPF 算法 §9.23](https://sentiwiki.copernicus.eu/__attachments/a_756fb6a7b0748da60a84b616db0d25be9f6a5115eeb185b38bfd75c6382d562e/DI-MPC-IPFDPM%20-%20Sentinel-1%20Level%201%20Detailed%20Algorithm%20Definition%202022%20-%202.5.pdf?cb=68b1b7de2b2941fa5cfc5745b54238dd#page=149) · [仪器辅助文件规范表 6-2](https://sentiwiki.copernicus.eu/__attachments/1673968/S1-RS-MDA-52-7443%20-%20Sentinel-1%20IPF%20Auxiliary%20Product%20Specification%202025%20-%203.15.pdf?inst-v=edeeb585-a079-43c5-850b-337320319499#page=80)

## 坐标约定和目前可复算的结论

S1C/D 仪器源包规范 §3.2.3 将**传输源包**四元数描述为 ECI–J2000，Q0 为实部；姿态分字 23–30、独立的 GPS 姿态时间 37–40。适用 S1C 的 CPOD 技术说明 §2 给出控制／机械坐标轴，+X 平行 SAR 天线长轴并沿名义飞行速度，+Z 垂直辐射面并指向辐射侧。同一说明把 **L0 SAR 注记**表述为当地零多普勒至控制坐标系的姿态，并区分名义姿态中惯性至零多普勒的转换。这些定义对应各自的表示环节。现有 L1 GRD 标注给出 GM2000 及下传来源，尚无法单凭四元数字段确认该处理环节的轴定义和旋转方向。[S1C/D 源包规范 §3.2.3](https://sentiwiki.copernicus.eu/__attachments/1673968/S1CD-IF-ASD-IF01-0005-Sentinel-1C-1D-SAR-Space-Packet-Protocol-Data-Unit-2.0.pdf?inst-v=1d5d1a47-ceec-4a48-8345-fc161fc5e777#page=22) · [CPOD S1C 姿态及机械轴定义](https://sentiwiki.copernicus.eu/__attachments/a_a6184f59020921365ccb6d634659069315cb16e019c4e81ed62157a4d785e4a0/GMV-CPOD3-TN-0025-Sentinel-1-Properties-for-GNSS-POD_v2.0.pdf?cb=dee887560f10cf1a2ed9f424d3f3f0c5#page=8)

用公开精密轨道和粗略格林威治恒星时作量级排错。若把 GRD 数值直接按源包标称 Q0 实部将旋转或其逆应用于机械坐标轴，所得 +Z 分别偏离星下方向 **152.74°、118.29°**，均指离地半球。将 Q3 当作实部的两种诊断方向也未满足所测试的机械轴一致性。该检查不包含精密地球定向，也未选择任一变换。阵列电子扫描、仪器时间修正、波束绝对方向和可计分海域均未确定。实验没有读取回波阵列、AIS 或固定地物响应，未拟合任何偏移。[相对姿态及物理方向检验](attitude.json)

## 其他匿名入口

- CDSE 的 S1C AUX_PROQUA 精确覆盖查询返回 0 项，另一个邻近文件的有效时段从 2025‑05‑06 23:59:42 UTC 才开始。这限定了当天该公共入口的查询结果。AUX_PROQUA 格式本身区分实测、插补与模拟有效历元，发现文件也应检查质量标志。[CDSE Sentinel-1 辅助产品目录说明](https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html) · [CPOD 文件格式 §7.1](https://sentinels.copernicus.eu/documents/d/sentinel/copernicus-pod-service-file-format-specification#page=101)
- RFInject 第 8 组匿名读取实际导出的 32,768 字节头部，前 18 条头保留 `data_word_index`，相应 16 位姿态字内容未见于这些记录。按该批导出的字段，姿态分字与独立时标无法从索引重组。真正的 L0 二进制源包采用不同交付形式。[RFInject 第 8 组导出](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/s1c-iw-raw-s-vh-20250505t180145-20250505t180218-002199-004ab4.zarr/burst_8/zarr.json)

标准复算脚本只读同次 XML 前缀、公开目录、L0 头部导出前缀与小段公开轨道。上述一次完整脚本共读取这四部分 **499,107 字节**。早期标注路径探查另外核验了相同条目。只保存数值回执、源码和说明。[复算源码](probe.py) · [发布清单](RELEASE_FILES.txt)
