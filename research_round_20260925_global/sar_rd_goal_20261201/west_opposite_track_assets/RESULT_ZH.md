# 四个开发母景的升轨 VH 影像和注记

已从公开 Sentinel‑1 档案定位 **20 个可匿名按范围读取的升轨 IW GRD 产品**。四个降轨开发母景各有两条可用的升轨相对轨道。每条轨道选校准前最近两个日期，每个日期的两幅相邻产品共同提供观测。亲测通过的 VH TIFF、原生定位 XML、校准 XML 和噪声 XML 地址，以及精确采集时间，见 [资产清单](assets.json)。[NASA ASF 产品目录字段](https://docs.asf.alaska.edu/api/keywords/) · [Element 84 Earth Search](https://github.com/Element84/earth-search) · [AWS Sentinel‑1 公开档案](https://registry.opendata.aws/sentinel-1/)

| 降轨开发日期（UTC） | 升轨相对轨道及两次日期（UTC，2020 年） | 至少在同一条升轨内两次覆盖的名义面积 |
| --- | --- | ---: |
| 2020-07-19 | 15 号 07-12、07-18<br>117 号 07-07、07-13 | 99.9957% |
| 2020-07-24 | 1 号 07-05、07-17<br>103 号 06-30、07-12 | 99.9909% |
| 2020-08-24 | 30 号 06-25、07-07<br>103 号 06-30、07-12 | 99.9924% |
| 2020-09-10 | 1 号 07-05、07-17<br>103 号 06-30、07-12 | 99.9910% |

搜索区间为 2020-06-01 至 2020-07-18，全部早于首个参考校准日期 2020-07-19。使用 Earth Search 的公开母景名义足迹，在 NASA ASF 产品多边形中求交。每条升轨取最近两个不同 UTC 日期，选择增量重复覆盖最大的轨道直到母足迹覆盖达 99.9%。覆盖率依赖产品多边形。候选级数据有效率、搜索区边缘、质量遮罩及对象身份仍待逐点验证。

全部 20 个 TIFF 的前 16 字节和三个 XML 类型的短前缀均返回 HTTP 206。VH 原生定位 XML 与 Earth Search 的产品起止微秒、绝对轨道、任务数据获取编号逐项一致。Copernicus 官方目录能找到 20 个完全同名的 SAFE 产品，UTC 起止时间与原生记录的差值均小于 1 毫秒，对应目录截到毫秒。清单的 `sensing_start_utc`、`sensing_end_utc` 表示采集窗口，`processing_utc` 表示处理时刻，产品日期以采集 UTC 为准。复算读取 21,440 字节的公开文件前缀、26,048 字节 ASF 响应及 6,028 字节 Copernicus 解码目录，不包括 Element 84 STAC 元数据。未读取 TIFF 像元、参考标签或评分。[Copernicus OData 目录和字段说明](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [ESA GRD 产品定义](https://sentiwiki.copernicus.eu/web/s1-processing)

## 复算

使用当前项目公开续作目录的普通源码，依赖 Requests 和 Shapely 2。只写 [资产清单](assets.json)，影像和 XML 不落盘。读取方可在清单的 `cases[日期].groups` 中找到每个轨道日期的产品 ID，再在 `assets[产品ID]` 取 `measurement` 与 `annotation`。同轨两期的持续性应分别验证，再合并不同轨道的有效结果。

```text
python -B -W error prepare_assets.py
```
