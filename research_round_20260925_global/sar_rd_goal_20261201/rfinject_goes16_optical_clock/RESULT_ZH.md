# 两个 RFInject 民用母景的 GOES‑16 光学与云况核查

已读原始回波的厄瓜多尔 `ADC5` 和智利巴塔哥尼亚 `C426` 各找到一个新的独立 GOES‑16 全盘扫描，扫描时窗均覆盖 Sentinel‑1 母景。两景红光和云掩膜均实读。按名义母景中心与时刻估算，两次太阳都在地平线以下。两景可补充过境附近的云量与照明背景，均未新增可评分船舶真值或可判读海面阴性标签。[GOES‑16 ABI 产品说明](https://www.ncei.noaa.gov/products/goes-terrestrial-weather-abi-glm) · [实读回执](receipt.json)

| 已实读原生母景 | 母景 UTC | GOES 文件扫描 UTC | 云掩膜 晴／可能晴／可能云／云 | 红光良好质量格 | 中心近似太阳高度 |
| --- | --- | --- | ---: | ---: | ---: |
| 厄瓜多尔 `ADC5` | 2022‑07‑20 23:36:51–23:37:24 | 23:30:21.1–23:39:51.9 | 1,833／1,160／1,733／8,681 | 214,531 | −4.40° |
| 智利 `C426` | 2025‑03‑31 09:42:56.908–09:43:29.308 | 09:40:21.1–09:49:51.9 | 0／14／86／6,562 | 106,583 | −14.40° |

在公开的母景多边形内，以 GOES 固定视角网格中像元中心计数，包含可能出现的陆地，未套用原生有效海面掩膜。云掩膜约为星下 2 km，C02 红光约为星下 0.5 km，离轴像元实际更大。红光良好质量仅表示产品质量标志，ADC5 和 C426 反射率中位数分别约为 0.000317 和 0。卫星全盘扫描时窗不能确定该局部像元的实际曝光时刻。未用这些结果辨认船体、验证海面是否空白或计算模型精度。[ADC5 官方 RAW 目录](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G2357454051-ASF) · [C426 官方 RAW 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(9484cbcc-c1d0-48d8-0de6-01075648256d)) · [ABI 固定网格](https://www.star.nesdis.noaa.gov/atmospheric-composition-training/satellite_data_goes_imager_projection.php) · [太阳高度估算](https://www.gml.noaa.gov/grad/solcalc/solareqns.PDF)

公开 NOAA 桶四个原始 NetCDF4 文件的总公开大小约 578 MB。只按所需 HDF5 范围读取，共验证 130 个 HTTP 206 响应和 2,107,116 字节科学文件片段。每次检查 `Content-Range` 对应请求范围及发布大小。短时雷达实测来自此前的普通公开回执，本次未读 SAR/RD 或保存原始影像。正式评分状态没有变化。[NOAA GOES 公共入口](https://registry.opendata.aws/noaa-goes/) · [ADC5 原生回波验证](../ecuador_adc5_port_admission/RESULT_ZH.md) · [C426 原生回波验证](../patagonia_iw_vms_admission/RESULT_ZH.md)

复现 `python -B probe.py receipt.json`。需要 `h5py`、`numpy`、`requests` 与 Shapely 2.x。
