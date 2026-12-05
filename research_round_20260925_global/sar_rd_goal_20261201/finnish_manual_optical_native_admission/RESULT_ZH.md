# 芬兰海岸人工光学船框与 Sentinel-1 原始航段核验

芬兰环境研究所的公开人工标注可复核实际见到的民用船艇。针对该数据的 **18 景 Sentinel-2 瓦片、14 个 UTC 日期、8,866 个人工船框**，当前 145 景实际可读 Sentinel-1 RFInject 原始航段中同地同时配对为 **0**。对 Copernicus 原始产品目录另外按光学采集时刻前后各 180 秒查询，同地近时的产品也为 **0**。这批图像可以用于研究船只在光学图像中的表现，本次没有从中取得原生 RD 整水域评价的参考。[芬兰环境研究所论文](https://doi.org/10.1016/j.rse.2025.114791) · [标注版本 15019034](https://doi.org/10.5281/zenodo.15019034)

## 实测范围

- 从发布者清单读取 5 个 GeoPackage 的全部 **2,629,632 字节**，逐个验证仓库 MD5，统计 18 个标注图层。所有瓦片与日期都能对应到该版本清单中的完整 L1C 产品名，并由 Copernicus 目录返回相应产品的原始采集时间和足迹。仅保留图层计数、字节数与摘要校验值。8,866 是船框数，多景的同一对象和邻接瓦片的观测可能重复。[作者说明](https://mayrajeo.github.io/ship-detection/dataset_conversion.html) · [机器可读记录](screen.json)
- 两个目录的 18 × 145 个产品对中，有 3 对足迹相交，均来自同一个原始航段 EB0C。它们最近相差 **277.76 天**。唯一接受进一步检查的同日对是 2022 年 8 月 28 日 BAF1 与 34WFT，光学目录时间距 RAW 结束 **5,287.024 秒**，足迹无交集。
- 另外对全部已索引的 Sentinel-1 RAW 模式进行查询，四批请求共覆盖 14 个光学时钟，未发生后续分页。得到 41 景不同的全球 RAW，形成 47 个近时产品对，47 对均有目录足迹，实际相交 0 对。180 秒用于检索筛选。光学取景时刻与雷达波束的逐位置照射时刻仍各有定义，单靠落入该时间窗不足以证明船只同现。[Copernicus 数据目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [执行代码](screen_manual_optical.py)

## 评价范围

人工框覆盖的是光学图像中被辨识的船艇，部分框包含尾迹，受可见光分辨率、云层、海况与人工释读影响。这项核验没有把光学产品的目录足迹当成经确认的无船海面，也没有把未配对或未标区域计入漏检、虚警或已观测面积。该结论限定到这一版 18 景、这一批 145 景实测原始航段和官方目录的 180 秒查询。[作者制标说明](https://mayrajeo.github.io/ship-detection/data_creation-revision.html)

## 复现

使用项目的普通公开目录缓存作为参数，缓存应含 `cmr0.json` 至 `cmr14.json`、`cdse_20250331T094256.json`。脚本另从公开机构请求完整手工标注 GeoPackage 和目录结果。运行依赖 Python、Requests、Shapely 与 SQLite。GeoPackage 以只读方式临时检查，检查后删除临时文件。

```text
python -B screen_manual_optical.py --cache <ordinary-public-catalogue-cache> --output screen.json
```
