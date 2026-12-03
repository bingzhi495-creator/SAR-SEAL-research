# LS-SSDD 整景人工船框与同次 Sentinel‑1 Level‑0 核对

已将 LS-SSDD-v1.0 作者手册所列的 15 个 Sentinel‑1 GRDH 编号逐一关联到同次 IW 原始产品。五幅官方测试景的原始产品均在 Copernicus 目录在线，实际匿名波形请求进入认证或返回 401。本项目现行 RFInject 基线公开清单中没有这 15 个精确原始产品。因此这批资料具备明确的同源候选和可读人工框，尚未形成可评分的独立 RD 测试集。[作者发布](https://github.com/TianwenZhang0825/LS-SSDD-v1.0-OPEN) · [原始论文](https://www.mdpi.com/2072-4292/12/18/2997) · [Copernicus 下载说明](https://documentation.dataspace.copernicus.eu/APIs/OData.html#product-download)

## 可核验的产品身份与作者划分

匿名分段读取作者 8,330,179,676 字节 ZIP 的目录、内部手册及标签统计所需成员，按本地成员头、大小和 CRC‑32 核对。作者手册第 2 页提供 15 个精确 Level‑1 GRDH 编号。以编号中的卫星、采集模式、绝对轨道、datatake 和 UTC 秒级时段查询 NASA ASF，每景各有一个文件名时段覆盖整个 GRDH 的同次 Level‑0 产品。重复的产品与元数据条目按产品合并。按经纬度平面面积比较，Level‑0 名义目录轮廓覆盖 86.96% 至 92.80% 的 GRDH 目录足迹。名义轮廓比例有待逐波束实测地理覆盖复核。手册中第 08 景及第 13 景的 UTC 日期分别应采用 2020‑06‑20 及 2020‑04‑11，论文表格日期分别晚一天。[NASA ASF CMR](https://cmr.earthdata.nasa.gov/) · [原 ZIP 入口](https://drive.google.com/file/d/1-fSKYsKr5wuYuXJE2CDX_Yfr4Ylwjfqm/view)

作者 `train.txt` 和 `test.txt` 经逐项核对，训练包含 01–10、6,000 个裁片，测试包含 11–15、3,000 个裁片，文件名交集为 0。五幅测试整景 XML 合计 2,378 个 `ship` 框，每个框均在声明的 24,000 × 16,000 像素范围，统计未保存原坐标。下列后缀需与收据内完整商品 ID 一起使用。

| 作者测试图号 | 作者论文所列区域 | GRDH UTC 起始 | GRDH 后缀 | 同次 RAW 后缀 | 船框 |
| --- | --- | --- | --- | --- | ---: |
| 11 | 台湾海峡 | 2020-06-16 10:01:39 | D4B2 | 65C2 | 746 |
| 12 | 新加坡海峡 | 2020-06-06 11:17:23 | 2122 | 128F | 760 |
| 13 | 马六甲海峡 | 2020-04-11 23:03:55 | CAB1 | A18F | 273 |
| 14 | 加的斯湾 | 2020-06-18 02:07:11 | EC43 | FDE2 | 351 |
| 15 | 直布罗陀海峡 | 2020-06-16 18:18:12 | 9027 | 8D3A | 248 |

官方地理复查发现，第 14 景的论文地区与手册编号冲突。精确手册产品 EC43 的 AWS 定位点和 ASF CMR 参考范围均在阿曼湾附近。以 ASF 原生多边形为例，其外接经纬度为 55.955–58.759°E、24.536–26.464°N。产品 EC43 和 FDE2 的同次目录关系成立，第 14 景作者标注与这套数据的确切对应尚未证实。ASF 精确记录中的第 11、12、13、15 景名义位置与论文的大区域描述相符。第 15 景的 AWS 官方定位和具体影像尺寸也已实读，尚无覆盖作者 JPEG 的已有坐标变换。 [ASF 第 14 景精确条目](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G1870261352-ASF) · [源图与作者归档几何复查](../ls_ssdd_test_grd_source_geometry/RESULT_ZH.md)

## 读取限制和可用范围

- 五个 ASF 原始 ZIP 的无账号 32 字节请求均从数据池收到 HTTP 307，接收端随后返回 302 并指向 NASA Earthdata 登录。五条 Copernicus 产品目录各返回一条在线条目，产品数据端点均 HTTP 401。各站目录公开，实际下载需按站点以授权账号正常登录。此轮未用凭据或发起数据获取申请，取得原始回波 0 字节。[NASA ASF 数据访问](https://docs.asf.alaska.edu/api/basics/) · [Copernicus 用户令牌说明](https://documentation.dataspace.copernicus.eu/APIs/Token.html)
- 这些标注由专家在 VV 聚焦强度图人工绘制，参考 AIS 与 Google Earth 平台以辅助纠错。公开的 VH 伴随图沿用 VV 框。标签独立于本项目 RD 检测结果，来源仍是同次雷达的聚焦影像。空框覆盖限定在发布图像审查范围，未量化漏标或水面有效观测范围。标注坐标基于校正、去斑、转成 JPEG 并重采样后的图像，投影到原始脉冲构成的 RD 网格需要逐像元变换核验。此轮没有进行波束几何、速度修正或检测计分。[作者标注和图像处理](https://www.mdpi.com/2072-4292/12/18/2997)
- 可用 `python -B probe.py RF_INJECT_NAMES_JSON` 复算。参数为普通公开目录中的产品名列表。脚本依赖 `requests`、`pypdf` 和 `shapely`。收据仅保留目录 ID、聚合标签数量、判定范围及 HTTP 返回状态。
