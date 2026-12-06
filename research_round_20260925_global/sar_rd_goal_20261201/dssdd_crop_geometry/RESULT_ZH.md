# DSSDD BA1E 裁片定位与同次采集的公开几何

DSSDD 的 BA1E 场景有 138 个裁片保留完整来源与裁剪编号。利用公开作者影像的重叠像素，核实了这些裁片在作者处理后栅格中的相对位置。同次采集的公开 RTC GeoTIFF 已可读取，作者栅格与地理坐标之间仍缺少可独立核对的共同控制点。 [DSSDD 原论文，第 2.2 与 2.4 节](https://doi.org/10.3390/s21248478) · [DSSDD 固定发布版本](https://github.com/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/tree/b93c0ae86dbfcb7548cc3113a54cf11736c3ed77)

## 作者裁片的相对像素位置

作者先对 Sentinel‑1 IW SLC 做校准、去突发拼接、极化协方差处理与多视，再做两轮裁剪。元数据中文件名以 `r_c_u_v` 结尾。对 29 个有标注的大裁块，实际核验的相对位置为 `x = 1703 c + u` 和 `y = 1311 r + v`。其中 `r,c` 为大裁块的行列编号，`u,v` 为 256 × 256 裁片在大裁块中的像素偏移。公式只给出作者处理后栅格的相对坐标，整体原点尚未检定。

每对裁片在预定平移域内比较重叠区的全部 RGB 像素。三个跨列和五个跨行测试各得到唯一平移，匹配区在至少一个通道上具有像素变化。一个同裁块对照得到 256 × 64 完全相同的 RGB 像素区。另一个沿错误大裁块轴搜索的负对照，在同一平移域内没有命中。临时解码了 17 张作者 PNG，共 877,476 字节，影像与标注行未写入发布产物。 [作者固定版本的裁片与标注](https://github.com/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/tree/b93c0ae86dbfcb7548cc3113a54cf11736c3ed77)

## 公开几何的核验范围

| 来源 | 实测结果 |
|---|---|
| Copernicus 的 BA1E SLC Burst 目录 | 用完整父级产品名筛到 27 条 VV burst 几何，IW1、IW2 和 IW3 各 9 条，均返回地理轮廓。 |
| ASF 的 BA1E SLC Burst XML | 匿名请求返回 HTTP 307，目的主机为 ASF 认证服务，未获得官方 SLC 逐行像素到地理控制点。 |
| Microsoft Planetary Computer 的 GRD 和 RTC | 两个 STAC Item 均返回 HTTP 200，绝对轨道为 37168，datatake 为 046065，与 BA1E 相同。RTC STAC 资产原生投影为 EPSG:32651。 |
| Microsoft 同次采集的 RTC 小窗 | 地理边界切片接口匿名返回 HTTP 200 和 525,050 字节，核到 256 × 256 TIFF 及其像元尺度、地理配准点和坐标系统三个标签。该 GeoTIFF 提供同次采集的独立地理参照，未证明对应某个作者裁片。 |

官方来源。 [Copernicus Burst 目录说明](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html) · [ASF XML 接口说明](https://sentinel1-burst-documentation.asf.alaska.edu/) · [同次采集的 RTC STAC Item](https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/S1A_IW_GRDH_1SDV_20210326T095454_20210326T095519_037168_046065_rtc)

Copernicus 的目录轮廓支持验证场景来源和 burst 分布。用于船舶框地理投影仍需核验 SNAP 处理后完整栅格的原点和采样参数，或跨作者裁片与地理 RTC 图找到独立、分布合理的控制点并估计误差。本轮已验证的地理裁片控制点为 0，读取 Level‑0 波形为 0，新计入评分水域面积为 0。

## 复现

用固定提交 `b93c0ae86dbfcb7548cc3113a54cf11736c3ed77` 稀疏签出作者 `annotations/HorizontalBox` 和 `annotations/RotatableBox`。运行 `python -B check_crop_geometry.py DSSDD_SPARSE_CHECKOUT geometry.json`。脚本仅在内存中读取路径中明确列出的 PNG、官方目录和公开 RTC 小窗。结果文件保留来源与汇总，检查范围由 `RELEASE_FILES.txt` 列出。
