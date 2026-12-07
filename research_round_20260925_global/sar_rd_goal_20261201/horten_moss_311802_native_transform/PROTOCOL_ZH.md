# Horten–Moss 公共原始回波解码及 311802 时钟实测

本次目标是验证与官方 311802 雷达窗同期的 0C85 原生回波。直接复用公开 NBS 测量 DAT 的已核对波形字节范围，只读 32 条连续 VH 回波。对比开放的 ASF 311802 时钟、SAFE 注记、主次头和无传输缺失检查。读取早段和中窗的原始仪器 swath 标识时，不将内部数字直接当 IW1／IW3，独立用抄录自原包的范围抽取模式及连续组来核实际采集层。即便目录和真实包时钟吻合，也只在真实波束和几何坐标验证后将具体船位投影到距离–多普勒格。 [NBS 地面站公开资料](https://www.met.no/en/free-meteorological-data/Download-services) · [Sentinel‑1 空间包协议](https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf) · [独立 AIS 位置接口](../horten_moss_iw311802_position_interface/RESULT_ZH.md)

原生包仅取固定 NBS 0C85 VH ZIP 94821275–95323854 的首尾包含区间。SHA 需与前次原生实读一致。以 sentinel1decoder 1.1.1 解析次头和 FDBAQ，逐包与批量解码比对；从包头得到真实采样率、波长、脉冲重复间隔、参考调频率及脉宽。距压窗口的 512 个起点以有效距离列中点为中心。方位脉冲用 Hann，然后中心化、单位范数 FFT。以显式内积对比若干距离和多普勒数值，报告尺寸、坐标量纲和残差。同窗内独立 AIS 位置锚只当作时间匹配，绝不以强峰拿来定位置。不导出轨迹坐标、原始回波、样本裁片或模型权重。不据此给出正式查准、召回、告警面积。 [解码器指定版](https://pypi.org/project/sentinel1decoder/1.1.1/) · [验证做法先例](../a50c_native_dualpol_rd/RESULT_ZH.md)
