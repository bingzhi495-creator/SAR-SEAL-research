# 同链 RD 的公开船舶标注与 Level‑0 归档筛查

在 DSSDD 的 2,472 个作者 XML 中恢复了 50 个完整 Sentinel‑1 IW SLC 产品名。三个标注裁片最多的来源均关联到 ASF 和 Copernicus 同时著录的 Level‑0 RAW。这是有独立作者框标注的同次采集候选。三个原始波形入口在匿名读取时均要求认证。本轮没有新增可评分 RD 范围或工程指标。 [DSSDD 原论文](https://doi.org/10.3390/s21248478) · [作者固定版本](https://github.com/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/tree/b93c0ae86dbfcb7548cc3113a54cf11736c3ed77)

## DSSDD 可定位的原始采集

- 公共目录共 4,957 个文件路径，其中有 1,236 个双极化 TIFF 与 2,472 个框标注 XML。六个均匀取样的 TIFF IFD 均缺少地理和采集时间标签。实际产品名在部分 XML 的正文中。稀疏获取全部两类 XML 共 3,498,744 字节，1,746 个 XML 含完整产品名。按发布划分和裁片编号合并水平框及旋转框后，1,187 个裁片至少有一种框携带完整来源，合计 50 个 SLC，日期覆盖 2020 年 12 月至 2021 年 4 月。
- 50 个 SLC 来源中有 49 个同时出现在作者发布的训练和测试目录。因此若把 DSSDD 用于跨采集验证，应按 SLC 或卫星、绝对轨道和 datatake 分组重划，再审查无法确定来源的 49 个裁片。原文 3.2 节的 R³Det 和 YOLOv4 成像域基线使用 50 epochs、batch 32。这可以作为历史训练预算参考，其图像裁片成绩无法直接比较当前原生 RD 扫描工作点。 [DSSDD 原论文的实施细节](https://www.mdpi.com/1424-8220/21/24/8478#sec3dot2-sensors-21-08478)
- 按卫星、绝对轨道和 datatake 与 145 项可用的普通 RFInject 产品作精确连接，得到 0 个共同采集。两边产品开端在尚未施加空间条件时的最小绝对时差为 2,306 秒。
- 对有来源标注裁片最多的三个 SLC，先筛同卫星、同绝对轨道和 datatake 的 CMR 科学 RAW，再优先选择与 SLC 时间交集最长的 RAW 段，使用 ASF 两个产品的目录轮廓报告名义重叠。三个产品也均由 CDSE 著录在线。重叠比例按名义经纬度多边形直接计算，限用于候选排序，不表示实际海面评分区域或标注船的位置。 [NASA CMR 官方目录](https://cmr.earthdata.nasa.gov/search/granules.json) · [Copernicus 官方产品 API](https://catalogue.dataspace.copernicus.eu/odata/v1/Products)

| SLC 后缀 | 可回溯裁片 | 对应 RAW 后缀 | 整秒 UTC 交集 | 名义 SLC 轮廓重叠 | ASF RAW CMR ID |
|---|---:|---|---:|---:|---|
| BA1E | 138 | 7EF8 | 27 秒 | 86.95% | G2026293098-ASF |
| 8C1E | 73 | 7296 | 27 秒 | 86.92% | G2031265657-ASF |
| 5102 | 51 | 90F7 | 30 秒 | 79.70% | G2026183772-ASF |

三个 RAW 发起了每路至多 256 字节的匿名请求。ASF 归档入口返回 307，规范域名随后返回 302 指向 Earthdata 登录域名。CDSE 下载均返回 401。读到的是登录跳转状态或服务错误正文，取得的原始波形为 0 字节。DSSDD 框在处理后的裁片坐标中，未来若取得相同采集的 RAW，还需检验裁片定位与 RD 投影误差，并为正式查准率及每千平方公里误报评估明确连续海面和可审计的空白覆盖。

## 另外三个公开来源

| 来源 | 实测范围 | 与现有 RFInject 的关联 |
|---|---|---|
| Wang 等 SAR-Ship-Dataset 的作者固定版本 | 分段读取 10,420,594 字节的 ZIP 目录和一个有 CRC 校验的标签文件。79,459 个目录成员，含 39,729 对图像与标注。19,582 对具有 Sentinel 命名，提取出 46 个日期码，始于 2016‑06‑11、止于 2018‑01‑26。发表论文所列总量为 43,819 个裁片，本表数字专指所读发布包。 | 归档路径无完整 Sentinel‑1 产品名；可解析日期码中与 145 项 RFInject 同日的为 0。969 对无传感器日期命名，未从路径确定来源。 |
| Earle 和 Seto Sentinel‑2 船舶框 | 读取完整的 852,768 字节 ZIP 目录以及五个表文件，校核 3,681 行中的 115 个不同 Sentinel‑2 产品名。作者用 Sentinel‑2 与 AIS 资料构建裁片。 | 两个同日产品对。以 RAW 时间区间前后各 5 分钟扩展进行预筛，得到 0 个产品对。尚未筛查地理范围时的最短时间差为 5,897 秒。 |
| DenseSARShip | 读取论文作者仓库固定版本的 3,569 字节发布说明，说明中给出归档入口。 | 说明中找不到完整 Sentinel‑1 产品名。归档成员和采集可连接性待查。 |

来源链接。 [Wang 等原论文](https://doi.org/10.3390/rs11070765) · [Wang 等固定作者仓库](https://github.com/CAESAR-Radi/SAR-Ship-Dataset/tree/1eb317d0ae735190a018b2c38797b724aa7f8b0a) · [Earle 和 Seto 的 Zenodo 数据](https://zenodo.org/records/15571607) · [DenseSARShip 发布页](https://github.com/ZhangJunjie-Coding/DiFE-TransOBB/blob/6974201669aa475802b808887d24564946583288/README.md)

## 复现

`probe.py` 复现作者 ZIP 目录、少量元数据和目录检索。`dssdd_acquisition_join.py` 需要 DSSDD 作者仓库固定提交的稀疏签出，可用 `git clone --depth 1 --filter=blob:none --sparse` 后运行 `git sparse-checkout set annotations/HorizontalBox annotations/RotatableBox`，并核对固定提交。使用本项目既有普通 RFInject 目录中的 `names.json` 作为输入。两个生成的 JSON 含来源地址和校核摘要。穷举 XML 后可清理临时稀疏签出，复现时由作者原库重新取得公开材料。

```text
python -B probe.py ORDINARY_RFINJECT_NAMES_JSON results.json
python -B dssdd_acquisition_join.py DSSDD_SPARSE_CHECKOUT ORDINARY_RFINJECT_NAMES_JSON dssdd_acquisition_join.json
```
