# LS-SSDD 第 14、15 景的公开 GRD 几何

第 15 景手册产品 `9027` 的公开 VV GRD 和完整定位格网可匿名实读，覆盖直布罗陀海峡周边，与论文地区一致。第 14 景需先解决作者源景身份冲突。手册指定 `EC43`，该精确产品的地理定位落在阿曼湾周边，论文图 3(n) 却将第 14 景标为加的斯湾。`EC43` 与同轨道原始产品的目录关联仍成立，目前无法确认作者第 14 景 JPEG 应关联哪个 L1 产品。[LS-SSDD 作者论文图 3及手册入口](https://www.mdpi.com/2072-4292/12/18/2997) · [第 14 景手册商品 STAC](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20200618T020711_20200618T020736_033065_03D491) · [第 15 景手册商品 STAC](https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/S1A_IW_GRDH_1SDV_20200616T181812_20200616T181837_033046_03D3F4)

| 作者图号 | 手册 GRDH 后缀 | 原生 COG 宽 × 高 | 定位点外接范围 |
| --- | --- | ---: | --- |
| 14 | EC43 | 25,644 × 16,722 | 55.951–58.760°E，24.535–26.463°N |
| 15 | 9027 | 25,667 × 16,705 | 6.288–3.153°W，34.904–36.811°N |

Earth Search STAC 对两景返回完整精确商品名及 AWS 资产路径。每个 VV 注释只读 16,384 字节起始段和 196,608 字节末段，严格核对 HTTP 206 范围，解析 210 个 WGS84 定位点，覆盖 21 列与 10 行。COG 两份各只读 32,768 字节文件头，解析首 IFD 的尺寸与 210 个定位点对应的 tiepoint 条目。官方 `manifest.safe` 均公开可读。本次未读取测量瓦片。[公开 Sentinel-1 AWS GRD](https://registry.opendata.aws/sentinel-1/) · [第 15 景 VV 注释](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/6/16/IW/DV/S1A_IW_GRDH_1SDV_20200616T181812_20200616T181837_033046_03D3F4_9027/annotation/iw-vv.xml)

对第 14、15 景的 VV 和 VH 四张作者 JPEG，匿名读取原 ZIP 成员首 65,536 字节至 JPEG 的图像扫描起始标记。四张均为 24,000 × 16,000，只含 JFIF 应用段。两个 VOC XML 提供图像尺寸与像素框字段，未附 CRS、边界变换或格网。检查原 ZIP 的 18,061 项目录，文件类型仅 JPG、XML、TXT、PDF、PY，未有常见地理参考侧车。论文说明作者先作几何纠正，之后转成 JPEG 并重采样，未给出第 15 景 JPEG 到官方 AWS COG 的逐像元变换。在核验两栅格对应之前，源 COG 定位点只能解释其自身原生网格。本轮未做配准或检测评分。[作者几何预处理及重采样](https://www.mdpi.com/2072-4292/12/18/2997) · [作者归档](https://github.com/TianwenZhang0825/LS-SSDD-v1.0-OPEN)

复算入口为 `python -B probe.py AUTHOR_ZIP_CENTRAL_DIRECTORY`，只需已有作者原 ZIP 的尾部目录副本和相邻准入包的公共读取程序。报告仅保留源商品 ID、公开元数据摘要和传输收据。原图、框坐标与凭据均不包含在归档。
