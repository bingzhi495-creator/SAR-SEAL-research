# Savannah 同次足迹内固定民用航标核验

在 2024-10-04 Capella CPHD 和同采集 GEC 的 178.815 km² 官方足迹交集中，核验出 11 个固定民用航标。包括 3 个回旋池灯标、6 个航道灯标、2 个航道昼标，均为桩式结构。USCG 2024 和 2025 两版名录对这 11 条的坐标记载一致。与 NOAA 当前 ENC 港区图层做一对一配对后，11 条均在 10 m 内，最大差 0.895 m。ENC 记录来源引用早于采集的地方航海通告。最靠近共同边界的点距其约 3,012 m。历史资料提供固定位置、结构类型和时间夹证，现场可检测性由后续雷达支持决定。[USCG 2024 名录第 100 PDF 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2024.pdf#page=100) · [USCG 2025 名录第 36 PDF 页](https://www.navcen.uscg.gov/sites/default/files/pdf/lightLists/LightList_V3_2025.pdf#page=36) · [NOAA 港区海图图层](https://gis.charttools.noaa.gov/arcgis/rest/services/encdirect/enc_harbour/MapServer/1)

只在锁定后的同门槛雷达排名中检查固定航标附近高分响应。名录和海图无法确定具体散射源，也未完成场内所有非船目标或无船水域标注。复核只保存匿名计数和误差区间，位置不写入成果。[匿名结果](fixed_reference_receipt.json) · [参照程序](fixed_reference.py)

