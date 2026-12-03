# 10 月 26 日第 10 组的同次过境 GRD 对照

可匿名读取同一次 Sentinel-1A 过境的 VV 成像幅度。已用 8 个 TIFF 块在此前完成的第 10 组普通 RD 候选库上解码真实像元。14 个不同低预算告警均有可用的中心和局部背景值。本次对齐针对旧整组候选，新的中央 64 脉冲实验另行核验。[公开 GRD 条目](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0) [第 10 组预登记](../denmark_public_burst_geometry/october_narrow_route.json)

## 数据和覆盖

- RAW 采用 `S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7` 的第 10 组，子条带 IW3，VV，实测脉冲时间为 05:08:46.920967–05:08:47.756767 UTC。GRD 为 `S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D`，名义观测为 05:08:41.927837–05:09:06.926205 UTC。绝对轨道 56269、任务数据获取 `06E3F0` 均一致，GRD 时间包含该组脉冲。[Earth Search STAC](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0) [ASF 公开目录](https://api.daac.asf.alaska.edu/services/search/param?granule_list=S1_045853_IW3_20241026T050845_VV_63AB-BURST&output=geojson)
- 对应的 ASF 单视复数条目 `S1_045853_IW3_20241026T050845_VV_63AB-BURST` 可匿名检索几何，实际波形 URL 对 4 KiB 范围请求返回 HTTP 307，目标为 ASF 登录服务。此次使用公开 GRD 的原始测量 COG 和 XML 定位。GRD 对每个 burst 做多视幅度检测，将斜距投影至地距，并合成为连续场景，丢失复相位。它支持同次过境的强度与位置对照，无法提供相干孔径或相位参考。[ASF Burst Extractor 授权说明](https://sentinel1-burst-documentation.asf.alaska.edu/) [Sentinel-1 产品处理规范](https://sentiwiki.copernicus.eu/web/s1-processing)
- 以公开摘要校验已完成的普通候选库 SHA-256 后，取第 10 组 `core` 的 80,459 个搜索格点中心。候选库采用 EPSG:3035，逐点转换 WGS 84 后检查名义 SLC 多边形，并由影像 VV XML 的地理网格反解 GRD 像素。80,459 个中心全部在两者共同几何范围内。这个计数验证地理支撑，不声称每个格点的像元均已解码，也不给出新增独立参考船数或面积。[普通候选库摘要](../scandinavia_candidate_union/blind.json)

## 实际范围读取与对照

12 MiB 预设上限下，共收到 7,471,890 字节的 GRD 数据，其中 2,203,948 字节为标注和 TIFF 头，5,267,942 字节为 8 个实际测量块。匹配产品与 SLC 几何目录另外返回 10,738 字节。14 个不同告警的 126 个中心和环形点均读到有限值，其中一个点用相邻块共同补全 3×3 像素窗口。未读取 AIS、整景影像或正式确认数据。[公开 VV COG](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D/measurement/iw-vv.tiff) [公开 VV 标注](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D/annotation/iw-vv.xml)

每点取原生 3×3 像元的平均 DN 平方并转成 dB。每个告警在投影平面使用等角度的 8 个 160 m 背景点。中心和至少 5 个背景点需有有限 GRD 读数且距 RD 搜索中心不超过 75 m。计算告警中心减去可用背景点中位数，最后按候选来源汇总。75 m 是本次背景点的邻近判据，表示附近存在 RD 搜索中心。测得的强度差只能说明局部反射情况。

| 旧普通候选来源 | 告警数 | 中心和背景均合格 | 中心相对背景的中位差 dB |
|---|---:|---:|---:|
| 经典低预算 | 8 | 8 | +3.61 |
| CNN 低预算 | 9 | 9 | +0.54 |
| 混合低预算 | 7 | 7 | +0.54 |
| 合并按精确位置去重 | 14 | 14 | +0.90 |

本表中的候选组有重叠，样本量小，且只比较指定地面位置的相对未定标强度。运动船的焦点位置可能偏移。本次结果建立了无凭据的成像幅度对照入口，不能用于比较该三种方法的检测精度、误警率或相干处理质量。

[读取脚本](measure.py)在该续作的 Python 环境中运行，依赖 NumPy、SciPy、pyproj、requests、Shapely 与项目的公开 COG 读取模块。用 `--data-root` 指向包含已完成普通候选库 `scandinavia_candidate_union/blind_20241026.npz` 的续作目录，输出[汇总记录](comparison.json)。原始候选坐标、影像块和点值不落盘。
