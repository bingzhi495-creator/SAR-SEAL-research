# 44A7 无 AIS 船舶参照与同次聚焦图盲阅核查

2024 年 10 月 26 日 **05:08:38–05:09:10 UTC** 的 44A7 母景没有找到可用的独立同期影像。四套仪器目录分别以真实母景足迹的外框查询采集时段前后各扩 180 秒及整个 UTC 日，八次查询均正常返回 **0 项**，四个全球阳性对照各返回一项有足迹的条目。NASA 已配准宇航员照片的四个区域公开瓦片均完整返回，共 763 条瓦片要素（可跨瓦片重复），按实际母景多边形匹配的同日和同窗照片均为 **0**。固定回执记录的成功回包为 **234,683 B**，其中影像像元和新雷达回波均为 **0 B**。 [NASA 母景](https://cmr.earthdata.nasa.gov/search/granules.json?concept_id=G3275891210-ASF) · [实测回执](receipt.json)

| 来源 | 名义像元或覆盖 | 同窗 / 同日 |
| --- | --- | ---: |
| [DLR EnMAP L2A](https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/ENMAP_HSI_L2A) | [30 m](https://www.dlr.de/en/research-and-transfer/projects-and-missions/enmap/facts-and-figures) | 0 / 0 |
| [DLR DESIS L2A](https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/DESIS_HSI_L2A) | [30 m](https://www.dlr.de/en/eoc/research-transfer/projects-missions/desis/instrument) | 0 / 0 |
| [NASA ASTER L1T](https://doi.org/10.5067/ASTER/AST_L1T.004) | [VNIR 15 m，SWIR 30 m，TIR 90 m](https://www.earthdata.nasa.gov/s3fs-public/2025-04/AST_L1T_Quick_Reference_Guide.pdf#page=2) | 0 / 0 |
| [NASA EMIT L1B](https://doi.org/10.5067/EMIT/EMITL1BRAD.001) | [60 m，公开说明的日照观测北界为 52°N](https://search.earthdata.nasa.gov/search?fi=EMIT%2BImaging%2BSpectrometer&q=%22EMIT%22) | 0 / 0 |
| [NASA 已配准宇航员照片](https://eol.jsc.nasa.gov/ExplorePhotos/) | [逐图分辨率不同](https://eol.jsc.nasa.gov/FAQ/JRS2002.pdf#page=1)，瓦片只覆盖部分摄影档案 | 0 / 0 |

母景南界 53.1966°N，EMIT 的空回包符合观测范围。其余目录的零结果只约束所查公开档案和时间，即使有 15–60 m 像元也需要现场可见性和小船检出限核验。以实际公开足迹内 1,226 个采样位置和采集两端时刻估算，太阳中心高度约 **−6.30° 至 −3.88°**，处在日出前。该数值不能确定实际相机对小船的可见性。 [NOAA 太阳位置计算](https://gml.noaa.gov/grad/solcalc/solareqns.PDF) · [NASA 摄影档案范围](https://eol.jsc.nasa.gov/BeyondThephotography/AutomatedGeolocalization/)

## 已有同次图像试阅能支持的结论

| 聚焦来源 | 两个视觉模型共同试阅 | 50 m 对应的图像标记 | 两边均判船状 |
| --- | ---: | ---: | ---: |
| 103D，当前 RAW 44A7 | 4 个格块，15.226 km² | 2 | 0 |
| E717，相邻 RAW A86F | 19 个格块，132.911 km² | 8 | 2 |

两次试阅独立查看图像，来源仍是同一 SAR 传感器。以 50 m 配对，两位标记数为 12 和 16，共配 10 处，标记集合 Dice 为 **0.714**，已配位置类别一致率为 **7／10**。放宽到 100 m 后配 12 处，Dice 为 **0.857**，类别一致率为 **8／12**，共同船状仍为 2 处。这两处都在邻片 E717，在后续 200 m 同窗对照中都有关联 AIS。两次试阅的样本为预先选定格块，现有试阅没有新增无 AIS 船舶参照。 [锁定的读者试点](../baltic_44a7_paired_reader_pilot/RESULT_ZH.md) · [三方配对回执](../baltic_44a7_paired_reader_pilot/triad.json)

现有同母聚焦片 103D 可供独立人工阅图的面积为 **178.236 km²、54 个图像格块**，位于第 4 组的独有区域。第 4 组的原生搜索范围有 **6,602 个 250 m 等积格、412.625 km²**，面积、网格和照射条件均与阅图区不同。现有专业读者完整导出 **0 份**。原离线套件可让两位具备海事 SAR 经验的读者先独立盲阅 103D，锁定逐格可见性与分类后再用 AIS 核对，没有合格 AIS 的位置保留为身份未决。随后的逐点脉冲覆盖核验可产生同次异处理的佐证，跨传感器真值仍需要带实际曝光时钟、可地理定位、且对所选海域有覆盖范围记录的独立观测。 [103D 盲审可见范围](../baltic_44a7_focused_blind_corpus/RESULT_ZH.md) · [第 4 组原生支持](../baltic_44a7_group4_blind_transfer/RESULT_ZH.md) · [专业盲审套件](../baltic_44a7_professional_adjudication_dry_run/HANDOFF_ZH.md)

新增独立参照和新增可评分面积均为 **0**。本轮几何查询及已锁定的聚合复核没有改动工作点、训练或评分。

```powershell
python -B probe.py D:/SAR_PUBLIC_RD_CONTINUATION_20261201/independent_pass_inventory/catalog_cache receipt.json
python -B verify.py
```
