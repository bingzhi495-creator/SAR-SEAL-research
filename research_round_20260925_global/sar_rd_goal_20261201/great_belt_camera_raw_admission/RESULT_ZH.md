# 大贝尔特海峡岸基相机文件与 Sentinel‑1 原始档案

**2025‑11‑22 16:53 UTC 有一个按文件时刻筛出的岸基图像候选。** 丹麦技术大学两路公开图像有 3 帧的发布时刻位于区域 IW1 突发包络，每帧实读到 1 条 AIS 关联图像框。只有 Sprogø 的 1 条关联位置落入其文件时刻对应的单个 IW1 突发足迹。后续实读三张原图后发现，画面时钟较文件时钟快约 1 小时 59 分，两个相机视角的差值也不同。三帧均为夜间场景，所查框内船体无法辨认。实际曝光时间、原始雷达波形及可用于完整评价的非 AIS 参照仍待核验。[原图时钟复核](../great_belt_camera_frame_validation/RESULT_ZH.md) · [DTU 作者档案及使用许可](https://zenodo.org/records/21218315) · [主要 RAW 科学文件的 CMR 条目](https://cmr.earthdata.nasa.gov/search/concepts/G3876521720-ASF.html)

## 成像产品与时钟

以大贝尔特海峡的区域范围查询 Copernicus OData 和 NASA CMR。两份官方目录共同确认当日两次 Sentinel‑1A IW VV/VH 采集，返回 4 个 RAW 母片和 24 个与区域相交的 IW1 突发/极化条目。下面的时间是区域内突发目录时段包络。某一位置可以只落入其中一个突发，其原始脉冲采样范围须另行反演。[Copernicus 目录接口](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [NASA CMR 突发目录](https://cmr.earthdata.nasa.gov/search/concepts/C2709161906-ASF.html)

| 轨道和采集 | 区域 IW1 UTC 包络 | RAW 官方后缀 | 相机文件时刻在包络内／两端各扩 30 s／各扩 180 s |
| --- | --- | --- | ---: |
| 061986 / 07C0D6 | 05:41:14.226–05:41:31.117 | `500D`、`4FA3` | 0／0／0 |
| 061993 / 07C123 | 16:53:23.005–16:53:39.883 | `01CF`、`92CD` | 3／15／75 |

晚间主要 RAW `S1A_IW_RAW__0SDV_20251122T165311_20251122T165343_061993_07C123_01CF.SAFE` 覆盖其区域突发包络，CDSE 目录 ID 为 `ececc5b1-24e1-49ba-afbe-2acdf0c43ed7`。后续切片 `92CD` 同属一次采集。NASA CMR 的科学 ZIP 条目分别为 `G3876521720-ASF` 和 `G3876500033-ASF`，原核验回执记载的 `G3876531610-ASF` 与 `G3876507332-ASF` 则属于同产品 ISO XML 元数据集合。四个 CDSE RAW 的匿名精确 64 字节请求均返回 HTTP 401，实读波形总量 0 B。既有 RFInject 公开目录的 145 个原始数组在该日的匹配数为 0。[主要科学 ZIP](https://cmr.earthdata.nasa.gov/search/concepts/G3876521720-ASF.html) · [后续科学 ZIP](https://cmr.earthdata.nasa.gov/search/concepts/G3876500033-ASF.html) · [读取路径复核](../great_belt_raw_delivery_crosscheck/RESULT_ZH.md)

## 图像标签及其独立性

匿名范围读取 `cameras.zip` 的目录、元数据表和四个实际邻近标签，共约 2.1 MB。目录中有 **8,742 张 JPG 和 8,742 个同秒配对标签文件**，来自 Sprogø（4,374 帧）与 Storebælt East（4,368 帧），时间约 08:00–20:09 UTC。晚间突发包络内是 Sprogø 1 帧和 Storebælt East 2 帧。两端扩 30 s 后共有 15 帧，其中 11 个标签文件非空，相应元数据共 14 条框记录。三条同时段记录的图像到广播时间差为 **0、2、3 s**，扩 30 s 的 14 条均关联 AIS，最大时间差 5 s。[作者公开 ZIP](https://zenodo.org/records/21218315/files/cameras.zip) · [匿名读取结果](receipt.json)

实际读取的三条图像框均为类别列加四个归一化图像坐标列，逐项与作者表一致，核对容差为 10⁻⁵。三条框各自关联的 AIS 位置均处于晚间 IW1 突发的名义空间并集。逐条使用发布的文件时刻与单个突发的精确目录多边形检验，Sprogø 命中 1 条，Storebælt East 命中 0 条。后者的两个框在该视角内关联同一 AIS 身份。此处用于空间判断的是作者关联的 AIS 位置，0–3 s 差值也属于发布时刻口径。公共回执没有保留身份、框坐标或报位坐标。[空间与时刻核查](receipt.json)

作者表的 `view_footprint` 是两条视向文字说明，缺少将图像框投影到海面的参数或有效海域多边形。两路光学帧能提供独立传感器观察。现有框的生成过程及人工审核覆盖还需要证据，无法据此确认无 AIS 船舶普查、空水域或召回和误警分母。DTU 同一分发另有 16–22 时段的开放 DAS 档，其 2,161 个 NPY 文件的索引标称每 10 秒一块。时区、声学观测及其船舶判读尚未核验。[DAS 公开记录](https://zenodo.org/records/21218273)

英吉利海峡的 MMDEC 是另一套数据。作者在 2023 年 7–9 月汇集 Sentinel‑1 GRD 机器预测、AIS 与环境资料，明确说明预测缺乏人工真值验证。既有 145 景 RFInject 核验对其时间与范围的交集为 0。该结果不能替代上述 2025 年两路图像的现场参照。[MMDEC 作者原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12969038/pdf/#page=5) · [已有数据重合核验](../new_public_reference_intake/RESULT_ZH.md)

程序不保留图像、声学信号、雷达波形、船舶身份或源位置。复算 `python -B screen.py <既有公开 inventory.csv> <输出 JSON>`，使用 `requests` 与 `shapely`。[复算代码](screen.py)
