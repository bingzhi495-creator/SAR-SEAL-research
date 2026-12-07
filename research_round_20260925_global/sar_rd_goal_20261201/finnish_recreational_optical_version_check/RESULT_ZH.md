# 芬兰人工休闲船艇标注的历史版与当前版核验

Zenodo 总 DOI `10.5281/zenodo.10046341` 实际解析为此前已逐景核验的 `15019034`。旧版 `10046342` 确有不同标注，但其全部 15 个 Sentinel‑2 物理采集瓦片均在新版的 18 个瓦片内。此前对这 18 个瓦片和 145 个公开原生 Sentinel‑1 雷达母景逐一核对，同地同时配对为 0。本次核实了旧版也没有新增可配对的采集时间或位置。[Zenodo 总记录](https://doi.org/10.5281/zenodo.10046341) · [旧版](https://doi.org/10.5281/zenodo.10046342) · [新版](https://doi.org/10.5281/zenodo.15019034) · [此前 145 景核验](../finnish_manual_optical_native_admission/RESULT_ZH.md)

从 Zenodo 匿名读取旧版全部五个 GeoPackage，共 2,359,296 B，逐文件验证发行方的 MD5。读到 15 个几何图层及 7,867 行，原始坐标系为 WGS 84 / UTM 34N 或 35N，即 EPSG:32634、32635。发行说明含平台、曝光时刻、相对轨道及 MGRS 瓦片。旧版的 16 个完整产品名中有一对是同一次观测的不同处理版本。合并处理版本后，旧版 15 个物理瓦片全部对应到新版。五个文件在新版中均有改动，新增三个瓦片日期，旧有两个图层的行数发生变化。新版 GeoPackage 共有 8,866 行，论文报告其研究使用 8,768 个人工标注，两者沿用各自来源口径。[作者数据转换说明](https://mayrajeo.github.io/ship-detection/dataset_conversion.html) · [论文](https://doi.org/10.1016/j.rse.2025.114791)

原有光学采集目录曾与 145 个母景比较 2,610 对。同日唯一候选在不同海区，空间相交的三对都离同一芬兰原始母景至少 277.76 天。另一次官方原始产品目录查询在前后 180 秒的 47 个全球时间近邻中也未找到地理交集。这里复用了该公开目录结果，未重复请求雷达回波或逐笔解析光学船位。景级覆盖只能作为筛查，正式独立原生雷达评分新增 0 景、0 km²。[前次机器可读结果](../finnish_manual_optical_native_admission/screen.json)

复现时从当前目录运行以下命令。旧版 GeoPackage 在临时目录内完成校验后自动删除。[本次聚合结果](receipt.json)

```text
python -B probe.py --previous ../finnish_manual_optical_native_admission/screen.json --out receipt.json
```
