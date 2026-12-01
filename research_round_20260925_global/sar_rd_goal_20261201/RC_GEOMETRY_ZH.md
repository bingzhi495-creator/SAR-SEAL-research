# 从实测 RC 脉冲反查聚焦像素与搜索海面

2026-12-01。使用 Sentinel-1 IW 的公开 VH 产品元数据，把局部 RD 窗口中心的慢时间脉冲和斜距列转到聚焦裁片，再转到地表。无需拟合验证标签。核对覆盖十个训练航过及两个验证航过。验证两景共 311 张实测全图。测试检测评分保持未执行。

## 物理坐标与参考框

发布方先根据卫星速度、天线转速和每个 burst 的多普勒调频率得到聚焦图方位行到原始脉冲的比例，再按合成孔径长度向前后拓宽原始块。读取原始块时，超出 burst 开始位置的脉冲被截去。距离压缩沿快时间执行，发布的距离重采样把 IW1、IW2、IW3 对齐成 512 列。变换输入含产品号、子波束、聚焦裁片四角、实际数组形状和相应 SAFE 产品标注 XML。 [发布方的行转换](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/slc2raw-main/slc2raw/raw_data_params.py#L70-L119) · [追溯和标注框](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/slc2raw-main/slc2raw/SLC_2_RAW_traceability.py#L110-L203) · [原始块裁切](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/L0Patcher-main/L0Patcher/generate_l0_patch.py#L142-L191) · [距离重采样](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/l0_to_range_compressed/l0_to_range_compressed/compress.py#L69-L85)

设相邻聚焦行间隔为 $d_t$、脉冲重复频率为 $f_p$、方位调频率与波束扫描引起的多普勒变化率为 $k_a,k_s$，则每个零多普勒聚焦行对应 $s=f_p d_t k_a/(k_a-k_s)$ 个慢时间脉冲。设 $b$ 为首聚焦行的 burst 内脉冲中心，$L$ 为孔径脉冲数，$q=\lfloor b-L/2\rfloor$ 为申请的裁片起点，$c=\max(1,q)$ 为实际起点。实测阵列从 0 开始计数的脉冲 $t$ 对应聚焦裁片行 $(t+c-b)/s$。发布 XML 的名义脉冲坐标先加 $q-c$ 再进入这一公式。训练修正值为 −70 至 0 个脉冲，验证为 −46 至 0。验证 141 片发生前端截断，170 片保留原申请起点。发布的局部 RC 框中心直接使用距离列。聚焦 XML 的 Scene_Line、Scene_Sample 从 1 计数。 [实现](rc_geolocation.py)

每景三个子波束的 SAFE 标注文件从公开 SLC 压缩包按字节范围读取，归档 CRC 和逐文件 SHA-256 留档。核查训练 362 张、验证 311 张实测阵列，物理公式与实际脉冲行数逐片完全相同。验证 XML 的 340 个聚焦中心均用于检查经纬度，338 个有完整成对 RC 与聚焦框。另两个仍保留聚焦参考。 [SARFish 的公开 SAFE](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/tree/aa7bb6c451baa2da5d282e224d9ee4f5e95631f5/SLC/validation) · [训练汇总](rc_geo_train_summary.json) · [验证汇总](rc_geo_val_summary.json)

| 验证时的比较对象 | 数量 | 中位数 | 95 分位 | 最大值 |
| --- | ---: | ---: | ---: | ---: |
| 修正后 RC 框中心到聚焦框中心，绝对行误差（像素） | 338 | 0.58 | 0.96 | 1.16 |
| 修正后 RC 框中心到聚焦框中心，绝对列误差（像素） | 338 | 0 | 0 | 0 |
| 修正后 RC 框中心到上游 WGS84 海上对象参考（米） | 338 | 28.56 | 38.13 | 47.52 |
| 将发布框直接当实测脉冲到同一参考（米） | 338 | 32.74 | 604.48 | 743.11 |
| 已知聚焦中心经裁片四角双线性插值到上游 WGS84（米） | 340 | 33.01 | 42.68 | 51.60 |
| 已知聚焦中心经 SAFE 时空地理控制点插值到上游 WGS84（米） | 340 | 33.76 | 40.06 | 45.52 |

使用同次实测训练采集的 RC 和聚焦 SLC 振幅另做验证。每 8 个距离列分一组，聚焦时间曲线按估计孔径展宽，在两种变换均覆盖的内部脉冲，对比预测和实测的时间强度相关。179 张前端裁切的训练配对中，114 张修正后的相关更高。平均相关从 0.090 增至 0.134，10 个航过有 9 个的平均差为正。绝对相关较弱，这项实测结果支持整体偏移方向。单船多普勒格中心和模型告警定位精度仍需另行评估。 [固定训练裁片与逐航过结果](geometry_pair_train.json) · [实测配对检验](check_pair_registration.py)

## 有效海面与岸线敏感性

利用 SAFE 每行首末有效距离采样、实际脉冲起止以及 64×32 滑窗最边缘可达中心，取相邻有效聚焦行共同覆盖的范围。按裁片四角插值得到 WGS84 多边形，同次航过内取并集，在 EPSG:6933 中计算面积。算法略过的窗口或裁片还需从分母中剔除。原生 GeoJSON 在本机保存，按 RFC 7946 使用经度、纬度顺序。 [几何核查程序](audit_rc_geolocation.py) · [逐景海面核验](make_searchable_sea.py)

| 验证航过 | 海陆裁剪前有效域（km²） | Natural Earth 水面（km²） | GSHHG High 海面（km²） | GSHHG Full 海面（km²） |
| --- | ---: | ---: | ---: | ---: |
| 2020-05-03，CD9E | 1,441.425 | 556.846 | 528.210 | 526.289 |
| 2020-11-21，710B | 2,652.553 | 2,079.346 | 2,043.333 | 2,040.777 |
| 合计 | 4,093.977 | 2,636.192 | 2,571.543 | 2,567.066 |

Natural Earth 采用 1:10,000,000 比例尺。GSHHG 2.3.7 的一级边界分开海洋与大陆、海岛，二至四级区分湖泊、湖中岛及岛中水体。两景中 GSHHG Full 显示内陆水域 0.247 km²。两图同时标成海面的范围为 2,522.539 km²。Natural Earth 标成水面而 GSHHG Full 标成陆地或内水的范围为 113.653 km²，占 Natural Earth 水面 4.31%。相反方向的差为 44.527 km²。海岸图不能复原采集时刻全部岸线、潮位和人工设施。尚未用同期独立高分影像或人工逐段检查全部搜索域，实地海陆核验比例未知。 [GSHHG 作者说明](https://www.soest.hawaii.edu/wessel/gshhg/) · [Natural Earth 图层](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/) · [高分辨率统计](val_water_sensitivity_high.json) · [全分辨率统计](val_water_sensitivity_full.json)

## 复现入口

先根据发布标签档案中的产品号下载相应 SAFE 元数据。运行环境需要 NumPy、SciPy、Shapely、pyproj、pyshp、requests、zstandard、tifffile。训练审计可按训练汇总中的产品号和固定裁片 ID 复现。 [元数据取用程序](fetch_safe_geometry.py)

```text
python fetch_safe_geometry.py --output engineering_local/safe_annotations --products S1A_IW_SLC__1SDV_20200503T051344_20200503T051413_032396_03C03F_CD9E S1A_IW_SLC__1SDV_20201121T175319_20201121T175346_035350_04214D_710B
python audit_rc_geolocation.py --split val --cache engineering_local --safe engineering_local/safe_annotations --rc-dirs weak_ranking/val_private --summary rc_geo_val_summary.json --features-local engineering_local/val_searchable.geojson
python make_searchable_sea.py --features engineering_local/val_searchable.geojson --natural-earth geometry_local/ne_10m_land.zip --water engineering_local/val_searchable_water.geojson --gshhg engineering_local/gshhg-shp-2.3.7.zip --gshhg-water engineering_local/val_water_gshhg_full.geojson --resolution f --summary val_water_sensitivity_full.json
python check_pair_registration.py --safe engineering_local/safe_annotations --rc-dirs intake_local/train intake_local/full_training/train --slc-dir slc_local/train --cohort geometry_pair_train.json --summary geometry_pair_train.json
```
