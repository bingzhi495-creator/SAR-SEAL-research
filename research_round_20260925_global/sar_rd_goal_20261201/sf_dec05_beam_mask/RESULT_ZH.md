# 旧金山湾 12 月 5 日实读短窗的天线覆盖模型

Umbra‑08 的 CPHD 1.1.0 元数据明确绑定了独立的发射和接收天线相位中心及方向图。原短窗从矢量 84,568 开始，含 64 个连续脉冲，使用每脉冲从索引 33,472 开始的 2,048 个频率样本。64 个矢量记录的发、收天线轴均为正交单位向量，电子指向余弦均为零。按每个脉冲记录的天线坐标轴投影视线，计算发射与接收相对增益之和，并对整窗取最小值。由两套轴的叉积得到该窗的发射与接收波束轴。场景参考点的最小双程相对增益为 −0.00556 dB。频带实读范围约 9.5914–9.6086 GHz，产品天线模型的参考频率为 9.8 GHz，元数据未提供频移或主瓣展宽修正参数。本报告使用该参考频率方向图模型。[Umbra 产品定义](https://docs.canopy.umbra.space/docs/delivered-product-types) · [NGA CPHD 天线字段定义](https://raw.githubusercontent.com/ngageoint/sarpy/master/sarpy/io/phase_history/cphd1_elements/Antenna.py) · [既有实读短窗](../independent_sf_fx64_probe/RESULT_ZH.md)

海面面积以岸线向水内收缩 20 m 后的 CPHD、SICD、STAC 足迹交集为限。将其离散为 UTM 10N 的 20 m 网格，保留中心与四角均在海面的完整网格。射程条件要求在所有脉冲上落入实读差分斜距轴内，且距离两端至少一格。增益条件再要求每格中心与四角在整个短窗的双程相对增益均达到预先指定的 −3 dB，−6 dB 用于敏感性比较。该水域多边形面积为 3.405796 km²，满足完整网格条件的面积为 3.1712 km²。[湾水面来源与边界](../sf_authoritative_water_pair/RESULT_ZH.md) · [匿名回执](result.json)

| 地面模型 | 斜距条件内完整水域网格 | ≥−3 dB 网格与面积 | ≥−6 dB 网格与面积 |
| --- | ---: | ---: | ---: |
| WGS 84 零椭球高 | 7,928 | 4,021 / 1.6084 km² | 7,776 / 3.1104 km² |
| CPHD 名义参考平面 | 7,928 | 4,061 / 1.6244 km² | 7,781 / 3.1124 km² |

另从同一产品读取 80,544 字节天线支撑表。两张阵列增益表中心样本与元数据 46.973575 dB 的差均约 0.00000016 dB。每张阵列支撑表的中央 625 格与方向图多项式的单程误差均方根为 0.163 dB。在采样表相对增益 −1.5 dB 附近 ±0.5 dB 内，最大单程差为 0.214 dB。使用产品方向图多项式固定海面范围，支撑表比较用于说明模型近似误差。没有独立实测天线增益、目标遮挡或报警覆盖。本轮没有读取 AIS、逐船位置或信号块。[支撑表字段定义](https://raw.githubusercontent.com/ngageoint/sarpy/master/sarpy/io/phase_history/cphd1_elements/SupportArray.py) · [复查代码](audit_water.py)

Baumgartner 等在真实机载 X 波段距离压缩回波上验证了原生距离–多普勒 CFAR，提供短窗检测和海杂波控制的先例。Marino 等在 12 景 TerraSAR‑X、RADARSAT‑2 及 ALOS PALSAR 上按同期 AIS 对照多种子视检测，提供独立参照设计的先例。两者分别采用机载距离压缩数据和已聚焦 SAR 子视。NASA 的 Umbra 质量评估面向地球科学数据适用性，尚无该次旧金山湾短窗的独立增益校准可引用。[机载距离–多普勒 CFAR](https://doi.org/10.3390/rs11111270) · [多星 SAR 子视与同期 AIS](https://doi.org/10.3390/rs70505416) · [NASA Umbra 数据质量评估](https://ntrs.nasa.gov/citations/20260004654)

使用 `python -B audit_water.py replay.json` 可复查。`beam_mask.py` 的 `load_beam`、`gain_min`、`range_mask` 和 `admit_cells` 可单独重建元数据模型及对给定 WGS 84 地心地固坐标的网格判定。
