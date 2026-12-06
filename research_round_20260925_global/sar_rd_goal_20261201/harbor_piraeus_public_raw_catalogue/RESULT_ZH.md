# Piraeus AIS 的精确覆盖筛查与 CEDA 原始回波归档

本轮以 Piraeus 大学公开 AIS 的覆盖图层复核此前的粗筛范围，并核查英国 CEDA 的 Sentinel-1A IW Level‑0 试验归档。两个入口均未检出与 Piraeus AIS 名义范围相交且可匿名读取原始回波的采集。此结论对应下述索引和日期。 [Piraeus 原发布页](https://datascience.cs.unipi.gr/piraeus-ais/) · [CEDA 数据集说明](https://catalogue.ceda.ac.uk/uuid/76202b367af44b82a1c7ba1d1a39e7b9/)

## RFInject 原始产品的空间外边界

从大学的 `geodata.zip` 匿名分段实读 `spatial_coverage.shp` 和坐标定义，完成成员 CRC 校验并解析出 76 条多边形记录。其 WGS84 总包络为东经 22.992026°–24.030675°、北纬 37.436945°–38.046349°，整区落入此前粗筛的东经 22°–25°、北纬 36.9°–38.5°。公共 RFInject 顶层索引完整返回 145 个原始产品目录。与 AIS 公布期间 2017-05-09 至 2019-12-26 日期重叠的 5 个产品均已按同星、起止时刻、绝对轨号和 datatake 代码关联到 ASF 的唯一足迹，5 个具体足迹与精确总包络交叠均为 0。这一步只读了 448,773 字节的 AIS 静态地理资料。范围复核不涉及公开 AIS 时段内每日接收完整性。 [AIS 数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8749179/) · [大学静态地理归档](https://zenodo.org/records/6323416/files/geodata.zip) · [RFInject 列表](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree)

## CEDA 的历史原始档案

CEDA 目录标明一般公众可使用。实时文件树的 2019 目录为空，实际归档仅覆盖 2018-11-01 至 11-04。四天各列有 198、142、140 和 60 个原始 ZIP，合计 540 个，状态均为 `on_tape`。对 11 月 2 日一个异地 ZIP 的匿名首 32 字节控制请求收到 HTTP 500，无范围响应或 ZIP 文件头。此控制验证当前交付状态，单次错误不足以说明该档案所有文件都永远无法交付。 [CEDA 实时文件树](https://data.ceda.ac.uk/neodc/sentinel1a/data/IW/L0_RAW/?json=)

这四天内，ASF 目录有两个名义足迹触及上述精确包络的 Sentinel‑1A IW RAW，都是 2018-11-02 的同次 datatake。两件原文件名均未见于 CEDA 的 540 件完整清单，清单中同轨号和 datatake 的相邻原始切片也为 0。日期与几何仅用于归档检索，本轮未对两片时刻重新读 AIS 动态数据。

| ASF 目录 ID | UTC | 绝对轨号 | datatake |
|---|---|---:|---|
| G1568101664-ASF | 04:31:23–04:31:56 | 024404 | 02AC61 |
| G1568101660-ASF | 04:31:48–04:32:21 | 024404 | 02AC61 |

[两片之一](https://cmr.earthdata.nasa.gov/search/concepts/G1568101664-ASF.umm_json) · [两片之二](https://cmr.earthdata.nasa.gov/search/concepts/G1568101660-ASF.umm_json)

## 另一条民用参考的核查

KTH 2026 年论文用 Umbra CPHD 处理 Long Beach、Singapore、Rotterdam、Kaohsiung 和 Heping 五个港区，文中说明有手工船框，且多个成像配置共用相同的 YOLOv8 权重。固定公开代码树实读 10 项（含目录），只提供成像和 YOLO 代码及说明。主程序要求调用者传入 CPHD 文件路径，公开树没有用于回放这项评估的框文件或五景采集 ID。论文可作短孔径对照先例；当前无法从该发布物直接重放论文的船舶评分。 [KTH 论文](https://kth.diva-portal.org/smash/get/diva2%3A2065875/FULLTEXT01.pdf#page=27) · [固定代码树](https://github.com/TovaJahnke/focusing_SAR/tree/94bb792bfab5d2bf6ef7508c22395762da08f8e0)

以 Python、Requests 和 Shapely 运行 `python -B probe.py` 可复算前三处索引与试读，沿用同级既有公开 ZIP 匿名读取器。新增实读 RAW 科学字节、AIS 轨迹行与正式评分面积均为 0。 [聚合回执](receipt.json)
