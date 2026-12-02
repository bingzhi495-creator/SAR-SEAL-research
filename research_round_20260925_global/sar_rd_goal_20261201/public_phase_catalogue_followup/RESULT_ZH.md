# 公开原生相位历史和同期民船参考的进一步核验

**2024 年 11 月 28 日的纽瓦克商港观测可作为一份新的跨海域、跨极化样本。** Umbra 发布了同次 HH 原生相位历史和聚焦复图。美国政府历史 AIS 日包中，3 艘申报类别明确的民船有直接广播时间落在完整雷达发射区间内。两端各允许 60 秒时，制图水面内有 6 艘可在线性插值后比较。这些参考可用于另行锁定搜索范围后的关联检验。现有资料缺少逐船雷达像素标注和海域内穷尽的负例。[Umbra 开放数据](https://registry.opendata.aws/umbra-open-data/) · [纽瓦克商港简介](https://www.panynj.gov/port/en/our-port/history.html) · [NOAA 历史 AIS](https://www.fisheries.noaa.gov/inport/item/73064)

## 纽瓦克实际能观察多少

在发布方以该商港命名的目录下，203 个文件中只有一次 2025 年前的 CPHD。筛选依据为资料类型、商港和日期。共同产品的 UTC 起点为 02:42:53，首、末发射矢量间隔 16.522208 秒，正中时刻为 02:43:01.268103。产品内嵌采集名和 UTC 起点完全相同。实读 CPHD 首中末矢量时间、XML 及 128 个有限非零复样本。CPHD 的两维为 75,094 条脉冲矢量与每条 83,853 个频域样本；SICD 聚焦复图为 22,869 × 69,984 像素。该景 HH 与此前的萨凡纳 VV 构成不同场景和极化的外部观测。[纽瓦克官方条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/Port%20of%20Newark%20%28NY/NJ%29%2C%20United%20States/17237cc4-8aed-4ed8-a6d4-ddc949452bef/2024-11-28-02-42-52_UMBRA-08/2024-11-28-02-42-52_UMBRA-08.stac.v2.json)

CPHD、SICD 与公开产品足迹的交集为 25.00026 km²，其中制图水面为 8.16801 km²。SICD 自身有 66.61708 km²，双方 IoU 仅 0.3753，但小足迹全部位于大足迹内。已有萨凡纳读取器的 0.45 IoU 检查在本景未通过，因而另用产品身份、时钟及实际几何交集核验。水面由美国人口普查局 TIGER/Line 2024 年四县水域矢量与共同足迹相交取得。至本次核验为止，可评分雷达网格及有效搜索面积尚未生成。[TIGER/Line 水体](https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/)

| 共同孔径中点的时间条件 | 完整共同足迹内的民船数 | 其中制图水面内的民船数 |
|---|---:|---:|
| 最近直接广播距中点 ≤1 秒 | 0 | 0 |
| 直接广播落在整段实际发射区间内 | 3 | 3 |
| 前后各 ≤30 秒的两条广播插值 | 0 | 0 |
| 前后各 ≤60 秒的两条广播插值 | 6 | 6 |
| 前后各 ≤120 秒的两条广播插值 | 14 | 13 |

原始日包完整读至末尾并校验，共 8,266,527 行。按同一匿名广播标识要求民用类别稳定、同一时间没有矛盾位置。两端各 60 秒的六例中，两条原始记录的间隔为 61–71 秒，距中点较远端为 47.7–59.7 秒。直接观测的时间容差是根据全国日包的整秒时间戳和实际发射区间另做的诊断。直接报告和插值统计可能包含同一船，不能相加。未申报船、雷达散射中心偏移及精确的船端位置测量时间仍未决。全孔径的这三个直接参考也不能直接作为任意 64 脉冲短窗的同步观测数。[官方日包](https://chs.coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_11_28.zip)

## RCShip-1.0 与 2026 Data Fusion Contest

| 来源 | 核验结果 | 可支持的用途 |
|---|---|---|
| RCShip-1.0 | 训练和验证将 2,643 个聚焦船裁片嵌入海背景后逆成像；测试从 580 幅真实含船聚焦场景人工标注后，同样逆成像并距压，得到 3,112 个测试裁片。标注为单类目标框。 | 可研究有监督的重建距压目标检测；实测原生脉冲泛化需另设验证。 |
| IEEE GRSS DFC 2026 | 主办方说明中提及部分采集有 CPHD；但主办方示例代码实际指向的竞赛 STAC 当前列 789 个 GEO 和 789 个 SLC 条目，直接标作 CPHD 的条目数为 0。竞赛集合通用资产定义中也未列船框或掩模。 | 可用于聚焦高分辨率 SAR 时间序列。当前资料不足以将该目录作为带民船标注的原生距压基准。 |

RCShip 的 YOLO-RC 作者代码明确了归一化框坐标。实读指定提交的 31 个文件名，没有已列原生复数回波文件。期刊数据入口本次 HTTP 返回 403，未能独立核验数据授权、各图绝对时间及地域和全海面负例完整性。原论文测试集构造章节和后续复现实验均明确说明测试场景经过逆成像。原论文的组织图给出 JPEG、TIFF、XML 及训练测试清单；代码仓库访问成功并不等于获准再发布样本。[RCShip 原论文](https://doi.org/10.1109/LGRS.2024.3366749) · [作者代码](https://github.com/veastwa/YOLO-RC/tree/12d043f44639b074f4d0d98277d54097781a6bf4) · [FM-DETR 数据说明 §2.1](https://www.mdpi.com/2072-4292/18/21/3669)

竞赛检查停留在集合目录和产品名称。被列产品名的观测日期从 2021-03-13 至 2025-11-12。以卫星、成像模式、极化和文件名首末观测秒为键，得到 827 个键，其中 751 个有严格同键的 GEO 和 SLC。它们与发布方单列的 Maritime 目录 201 个产品条目的精确条目及采集键交集均为零，即使仅要求同模式、极化、平台且开始时间在两秒以内也未出现交集。目录外的同次兄弟产品可能存在；此核验未枚举其他区域的内容。竞赛目录通用许可值为 proprietary，同一目录明确链接 CC BY 4.0，发布方另列署名与出口合规要求。[GRSS 竞赛说明](https://www.grss-ieee.org/community/technical-committees/2026-data-fusion-contest/) · [正式竞赛目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-ieee-data-contest/collection.json) · [Capella 许可](https://support.capellaspace.com/what-is-the-licensing-for-capellas-open-data)

另有一项同行评议研究对塞得港同次 Capella 聚焦图报告了 61 艘船，并给出 GEO 文件名与 CPHD 条目。文中图例的框由检测器输出，研究报告目标总数，未在该文核实可用的独立逐船像素标注或完整负例，故未计入独立测试集。[作者论文，第 V 节](https://www.ecs.umass.edu/ece/tessier/madabhushi-oceans24.pdf)

## 复现范围

`catalogue.py` 复核作者仓库、两份 STAC 索引、同次产品时间及覆盖，并调用同级 `public_xband_phase_history` 的公开读取函数。`coincidence.py` 从官方日包和水面矢量复算匿名计数，依赖该读取函数及同级公开程序使用的 pyproj、Shapely、pyshp。数值分别保存在 `catalogue.json` 和 `coincidence.json`。Umbra 数据采用 CC BY 4.0，美国政府年表列出 CC0。该项目发布范围限于程序、链接和聚合统计。[Umbra 许可](https://registry.opendata.aws/umbra-open-data/) · [NOAA 年表许可](https://catalog.data.gov/dataset/nationwide-automatic-identification-system-2024)
