# 加拿大与法国民用航拍船舶观测的原生 RD 配对核验

加拿大渔业及海洋部 DFO 的休闲渔船航拍公开发布 56,131 行，其中 53,050 行可定位。与现有 145 个匿名可读的 RFInject Sentinel‑1 IW 原始母景比较，观测范围没有目录足迹交集。法国 MEDOBS 的年度海上活动和锚泊图层也未带来可确认的同次覆盖。本轮没有新增可以进入整水域评分的参照，正式面积仍为 0 km²。 [DFO 正式发布](https://open.canada.ca/data/en/dataset/9c8cf8a6-7c19-450a-88be-3a1d3ce61677) · [MEDOBS 航拍方法](https://medtrix.fr/en/portfolio_page/medobs-2/) · [RFInject 原始目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

## 加拿大 DFO

实际匿名读取 1,481,079 B 英文 ZIP、2,235 B 官方字典，解析全部三年表格。一处落点常代表多艘位置接近的休闲船，作者限定在飞行经过的瞬时、成功调查和休闲渔船类别。行数包含 2023 表中没有观察日期与坐标的 3,081 行。船数是原数值列合计，不代表唯一船体或整个海面目标数。

| 飞行年 | 表行 | 有位置行 | 同一落点计数大于一 | Avenza 落点日比调查日晚的行 | 最晚落点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 17,951 | 17,951 | 8,068 | 7,245 | 迟 972 天 |
| 2022 | 18,825 | 18,825 | 6,919 | 1,595 | 迟 150 天 |
| 2023 | 19,355 | 16,274 | 6,266 | 1,700 | 迟 223 天 |

2021、2022 年表的两个坐标列按标题解释会使全部 36,776 有位置行的纬度落在 −128° 至 −123°。仅在两列按标题解释越出 WGS84 合法范围时交换，所得范围与 2023 年及官方温哥华岛调查区一致。三年坐标外框都在项目既有不列颠哥伦比亚宽框内，该宽框与 145 幅母场景足迹无交集。地图落点时间即便与飞行同日，也不能视为船真值的曝光 UTC。资料未提供逐飞行有效成像足迹与全船类别的分母。 [实际英文 CSV ZIP](https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/9c8cf8a6-7c19-450a-88be-3a1d3ce61677/attachments/overflight_observations_2021_2023_csv.zip) · [官方字段字典](https://api-proxy.edh-cde.dfo-mpo.gc.ca/catalogue/records/9c8cf8a6-7c19-450a-88be-3a1d3ce61677/attachments/Overflight%20Data_Dictionary_EN_new.csv)

## 法国 MEDOBS

官方 WMS 元数据读取 168,856 B，可识别 27 层年度活动或锚泊资料，均无时间维。点要素服务 WFS 的公开请求实际返回 HTTP 403 `Forbidden`。年度图层的外框表示数据范围，只能预筛，无法验证单次飞行经过和有效观察时间。即使使用更宽的检查框 2°–11°E、39°–45°N，也只有两幅母景相交。E642 的 2022 年、4C9A 的 2019 年有效年度外框均不与各自母景相交。2025 锚泊层所谓 WGS84 东北界超出经纬度范围，无法采用。2014 活动层的西南角为 0°、0°，未将它吸纳为法国区域覆盖。其余区域内年度外框合并后仍不与任何母景相交。未读取航拍图像或逐船要素。 [MEDOBS 官方公开地图](https://plateforme.medtrix.fr/index.php/view/map?repository=observatoiresetsitesateliers&project=medobs)

已有整景标注路径的结论保持独立。作者可映射的 SARFish 753 个分区景对与 RFInject 的 145 景无同次母景。原 xView3 中未被 SARFish 匹配的唯一公开景属于自动标注训练分区，验证与公开榜单的 200 个人工参与标注景都已检查，正式留出的 237 幅仍未公开。航拍路径核查没有增加同次的原生 RD 支持、船身份或阴性水面。 [公开 SARFish 全分区实测](../sarfish_ossdd_full_scope/RESULT_ZH.md) · [xView3 目录范围核查](../ls_ssdd_gibraltar_institutional_routes/RESULT_ZH.md)

运行 `python -B screen.py receipt.json` 离线核验回执。使用 `--catalogue 普通公开目录缓存` 及新的输出路径可实读重试，依赖 Python、Requests 和 Shapely。只保存匿名合计、官方场景名和响应摘要，无逐观测点坐标、原始资料或回波。
