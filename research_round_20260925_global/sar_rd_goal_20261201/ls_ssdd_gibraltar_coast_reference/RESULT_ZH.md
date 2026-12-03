# LS-SSDD 第 15 景的独立参照与名义海面

直布罗陀测试景在 2020 年 6 月 16 日 18:18:12–18:18:37 UTC 观测。公开海岸数据可以约束名义海面和作者框的近岸状态。本次在同期光学目录和公开 xView3/SARFish 场景对照表中未找到可配对的新船舶标注。可评分水面仍须由同次原始回波和已核验的成像几何确定。[原始 GRD 和作者图配准](../ls_ssdd_gibraltar_registration/RESULT_ZH.md)

## 海陆覆盖与岸边不确定性

沿用已有的左右翻转和像素中心缩放。把作者框中心及四角转入公开 GRD 的 210 点 WGS84 格网，再与 Level‑0 官方轮廓求交。通过 NOAA/SOEST 的 GSHHG 高分辨率 L1 层实取相交范围内 18 个陆地多边形。服务器几何请求采用 0.00035° 简化参数，几何响应压缩传输 1,026,701 字节。按 WGS84 椭球柱面等积投影算得名义共同地面约 39,419.60 km²，陆地约 12,851.83 km²，海面补集约 **26,567.76 km²**。此前使用大地线边界算法得到的名义总面积约 39,458 km²。这里投影的是目录几何边线，计算口径相差约 0.10%。[GSHHG 官方说明](https://www.ngdc.noaa.gov/mgg/shorelines/shorelines.html) · [实际查询的高分辨率图层](https://services7.arcgis.com/WSiUmUhlFx4CtMBB/arcgis/rest/services/GSHHS_GlobalCoastlines_HighResolution/FeatureServer/0) · [既有覆盖收据](../ls_ssdd_gibraltar_registration/footprint.json)

| 作者框的名义覆盖 | 框数 | 海侧中心 | 陆侧中心 | 框压陆 | 中心距岸约 ≤150 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部作者框 | 248 | 230 | 18 | 22 | 21 |
| 中心和四角均进入共同目录范围 | 234 | 218 | 16 | 20 | 19 |

对第二行中被 GSHHG 划到陆侧且投影距岸超过 150 m 的 6 个框中心，另行实读 2020 年 ESA WorldCover 原生 10 m 像元。两个 COG 元数据头和两个数据块合计 235,874 字节，其中 **4 个是永久水体，2 个是建成区**。这项针对分歧样本的核对仅约束对岸线的依赖。两套图层定义、空间边界及配准误差均可能影响结果，不据此增删船框或判定错标。WorldCover 使用年度多源影像，年度分类无法提供过境瞬时的船只位置。[ESA WorldCover 2020 数据](https://esa-worldcover.org/en/data-access)

## 其他独立来源的实际覆盖

| 来源 | 实测对过境的支持范围 |
| --- | --- |
| Sentinel‑2 L2A、Landsat Collection 2 L2 | 共同外接矩形的同一 UTC 日均 0 景。邻日阳性控制分别返回 24 和 11 条目录记录。 [Copernicus Data Space](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [Earth Search STAC](https://earth-search.aws.element84.com/v1/) |
| NASA ISS 配准照片 | 四个 Z7 公开瓦片 HTTP 200 且完整解码，在过境前后 24 小时及 180 秒均为 0 个与外接矩形相交的公开图层足迹。该图层是经过筛选的照片子集。 [NASA 公开地图](https://eol.jsc.nasa.gov/ExplorePhotos/) |
| xView3/SARFish | 实读公开产品对照表 753 行，2 行 GRD 为同一 UTC 日，与本景同一轨道及 datatake 的记录为 0。没有该景的第二套公开标注产品由这张目录确认。 [官方产品对照表](https://github.com/DIUx-xView/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv) |
| 西班牙 IGN 民用港岸 | 对阿尔赫西拉斯湾的局部区域，官方 WFS 返回 196 条陆水边界及 66 条岸线构筑物记录，每层实际解码两个几何条目。当前公开固定图层不具备 2020 年过境时标，只支持岸线和设施的空间复核。 [西班牙 IGN 服务说明](https://www.ign.es/web/seccion-hidrografia) |

可运行 `python -B probe.py AUTHOR_ZIP_CENTRAL_DIRECTORY`，依赖相邻的已核验 GRD 配准源码、NASA 瓦片读取器和原作者公开 ZIP 普通目录。仅保存聚合数量及源信息，船框坐标、图像、个体船舶信息没有导出。上述来源不能确定未标船、瞬时全部海上目标或有效搜索面积。
